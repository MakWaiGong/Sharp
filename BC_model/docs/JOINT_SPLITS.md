# Joint metadata split plans

`src/bc_model/joint_split.py` is a stdlib-only, metadata-only planner. It does not
import `patient_split` or `task_protocol`, modify existing protocols, access files,
open data payloads, train models, set global random state, or provide a CLI.
The caller remains responsible for executing the read policy below.

## API

```python
from bc_model.joint_split import (
    propose_splits, validate_plan, validate_assignments, canonical_sha256,
)
plan = propose_splits(records, seed=20261208, large_min=20)
assert validate_plan(records, plan)
assert validate_assignments(records, plan["base_assignments"])
```

`records` is a nonempty **list** of metadata dictionaries. Required fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `record_id` | unique nonempty string | Stable record identity across modalities/tasks/timepoints |
| `source_id` | nonempty string | Canonical study/source identity, supplied by the caller |
| `patient_key` | string or null | Audited **global** patient identity; equal keys always co-locate across every source/task/timepoint |
| `identity_evidence` | string or null | Known patients require a substantive crosswalk/audit reference, not a source namespace |
| `isolation_key` | string or null | Shared isolation keys form transitive indivisible components |
| `source_role` | `public` or `sealed_external` | Unknown roles and conflicting roles are rejected |
| `stratum` | optional string or null | Source-local label; missing values are retained, never imputed |

Optional `phase`, `task`, `modality`, `path`, `source_path`, `source_alias`, and
other scalar string/null metadata are accepted and content-bound. `aliases` and
`source_aliases` additionally accept lists of strings. Nested objects, arrays
other than those alias lists, numbers, booleans, and payload objects are rejected.
No phase or modality is filtered out: all supplied records are partitioned.

All strings must be trimmed, nonempty, free of Unicode control characters, and
at most 4096 characters. Known identity fields and stratum reject placeholders
such as `unknown`, `N/A`, and `TBD`; use null for genuinely missing values.
Known patients with only `verified`, a bare patient/source ID, or a namespace /
raw-source / dataset-ID declaration as evidence are rejected. **Passing these
syntactic checks does not verify identity evidence**. The integrator must audit
cross-study identity before treating known groups as independent. In particular,
source-qualified IDs alone do not establish that two studies have no shared
patients. Arbitrary previously unknown source aliases cannot be inferred: the
caller must canonicalize non-hospital source IDs before invoking this API.

Limits: at most 100000 records, 40 metadata fields per record, 64 aliases per
alias field; `seed` is an integer in `[0, 2**64 - 1]`, `large_min` an integer in
`[3, 100000]`, never bool. Plans exceeding 2000000 `(record, run)` assignment
cells are rejected before expansion. Invalid inputs raise `ValueError`.

## Hospital and external protection

`hospital_tnbc_40`, `TNBC_hospital_40`, case/separator variants, and these names
as path components are recognized lexically. Metadata strings and declared
aliases are scanned; no path is resolved or opened. A hospital marker with
`source_role != "sealed_external"` is rejected. Hospital aliases are canonicalized
to `hospital_tnbc_40`. Every sealed-external source remains `external` in the base
and in **every** run, never train/validation/test.

If a public source shares a known patient or isolation group with a sealed
external source, the **entire connected study cluster** is quarantined external.
This intentionally conservative closure may withhold otherwise public records.
A warning documents this choice. Hospital data must never be used for development,
feature selection, tuning, early stopping, or any model selection.

## Grouping and planning

1. Union records by equal non-null global patient keys and equal non-null
   isolation keys, with transitive closure. Raw source IDs are never added as a
   namespace to patient keys.
2. If any record in a source has unknown patient identity, lock **all** that
   source's records together, including known members.
3. Connect sources sharing groups into study clusters. To avoid claiming that
   unidentified subjects are independent of known subjects in a linked study,
   lock the whole connected study whenever it contains an unknown identity.
4. Sealed-external clusters are quarantined first. All-known public clusters are
   independently planned using their number of unique independent **groups**.
   Group counts are not record counts and may differ from unique patient counts
   when isolation links connect several known patients.
5. Public unknown-identity study clusters are pooled into one exploratory pool.
   Each original connected study is one indivisible source/study group. With at
   least three groups, use source-group-level 70/15/15; with one or two, use
   train-only exploration. This uses available data without claiming patient
   independence. `study_clusters` retains the original study membership and
   warnings identify the unknown-identity sources. This is **not patient OOF**.

### All-known large clusters

For `N >= large_min`, allocate train/validation/test with largest remainder
70/15/15. Tie order is train, validation, test. If `N >= 3` and a split is empty,
transfer a group from the largest split so every split contains at least one.
At default threshold, N=20 gives 14/3/3.

Source-local stratum signatures are retained in `groups[].strata`. Identically
named labels from different sources are **not** equated. If every signature has
at least three groups and each global split can hold all signatures, reserve one
per signature in each split and fill the exact global quotas deterministically.
Within-stratum proportions may differ from 70/15/15 to respect global quotas and
coverage. Conflicting group labels, rare signatures, or inadequate split capacity
produce explicit `stratification_unavailable` warnings and unstratified fallback.
Null labels remain in metadata and generate `missing_stratum_retained`; when all
labels are missing there is no class-coverage claim. No labels are fabricated or
records discarded to make stratification appear feasible.

### All-known small clusters

For `2 <= N < large_min`, emit **all N** leave-one-group-out folds. One group is
test in each fold, so each group's records are anchor OOF exactly once. A group
may represent multiple linked patients/records; this is only patient-LOO when
there is exactly one independent patient per group.

For N>=4, a seed-fixed group priority is established before training. In each
fold, validation is the first K non-test groups from that fixed priority, where
`K = min(N-2, max(1, round_half_up(0.15 * (N-1))))`. Thus both train and validation
are nonempty. The validation membership is predeclared per fold, not chosen from
performance. It may change when the held-out test group belongs to the validation
priority prefix. For N=2/3, validation is empty and `fixed_hyperparameters` is
mandatory: hyperparameters and stopping schedules must be fixed **before any test
access**. Never tune on a fold's test outcomes, including using them to select
hyperparameters for another fold or choosing among runs after seeing their tests.
Small-fold class coverage is explicitly not guaranteed.

N=1 is `train_only_exploratory`; no test set or generalization claim is invented.

## Returned JSON contract

The return value is JSON-compatible and independent of input record order or
metadata dictionary insertion order. Assignment order uses seeded SHA-256
priorities; no `random.seed()` or global RNG manipulation is used.

```text
{
  schema_version: "bc_joint_splits_v1",
  seed, large_min,
  records_sha256,
  groups: [{
    group_id, record_ids, source_ids, patient_keys,
    identity_status: "known" | "unknown",
    strata: {source_id: [string | null, ...]}
  }],
  clusters: [{
    cluster_id, source_ids, group_ids, sealed, unknown,
    mode, validation_mode, warnings,
    folds: [{fold_id, test_group, validation_groups,
             group_assignments, validation_mode}],
    study_clusters: [...]  // present only for unknown source-group pool
  }],
  base_assignments: {record_id: "train" | "validation" | "test" | "external"},
  base: Run,
  runs: [Run, ...],
  warnings,
  execution_policy,
  plan_sha256
}
Run = {
  run_id, anchor_cluster: cluster_id | null,
  assignments: {record_id: split},
  train: [record_id, ...], val: [...], test: [...], external: [...],
  counts: {train, val, test, external},  // UNIQUE GROUP counts, not records
  anchor_test: [record_id, ...],
  warnings,
  validation_mode: {
    by_cluster: {cluster_id: validation_mode_string},
    tuning_policy,
    anchor: validation_mode_string  // only in anchored runs
  }
}
```

Assignment values use **`validation`**; ID-list/count keys use **`val`**. The base
uses each cluster's fixed 70/15/15 allocation, source/external policy, or LOO fold
0. `base.run_id == "base"`, `base.anchor_cluster == null`, `base.anchor_test == []`.
Every small-cluster fold has an anchored global run, including fold 0 even though
it duplicates the base assignments. A run replaces **only its anchor cluster**;
all non-anchor records keep the base assignment. With no small known clusters,
`runs` is empty and the caller uses `base` directly. Do not count base and fold 0
as two independent experiments.

### Aggregation and execution guardrails

- Initial training may read **only train and validation**, as declared in
  `execution_policy.initial_read_splits`. Test and external lists are frozen
  manifest allocations, **not authorization to read their payloads**.
- This planner does not itself enforce a downstream loader. The trainer must
  honor the policy and fail closed if a sealed/test record is requested during
  development. No training or loader is implemented here.
- An anchored run's performance contributes only its `anchor_test` records to
  that `anchor_cluster`'s OOF aggregation. Aggregate each independent anchor
  group once; multiple records/timepoints are not independent patients.
- Non-anchor test records repeat unchanged across runs; do not concatenate them
  into an inflated test/OOF cohort or treat repeated outcomes as independent.
- Validation/tuning policy is **per cluster**, not inferred just from a globally
  nonempty validation list. N=2/3 anchors remain fixed-hyperparameter experiments
  even when unrelated large clusters supply validation records.
- Model selection, hyperparameters, and stopping rules must be frozen before
  any approved later test evaluation. External hospital access remains subject
  to separate authorization and must never become development access.

## Validation and content binding

`validate_assignments(records, assignments)` returns True after checking exact
record coverage, allowed split names, all global patient/isolation/unknown-study
locks, and sealed-external closure. It deliberately does not enforce quotas or
fold design; use `validate_plan` for the complete generated protocol.

`validate_plan(records, plan)` deterministically regenerates the proposal with
its bound seed/threshold and compares the complete canonical content. This
rejects changed assignments, altered quotas/counts/lists, missing/extra folds,
non-anchor drift, rewritten warnings/read policies, metadata drift, and forged
or stale digests. Even a modified plan with a recomputed digest is rejected.
Custom manual assignments may use the narrower validator but cannot masquerade
as this exact generated plan.

`records_sha256` hashes the **original** records sorted by `record_id`, including
extra metadata and original aliases. An omitted stratum and explicit null have
the same split semantics but different content bindings. `plan_sha256` hashes the
whole plan excluding its own key. `canonical_sha256(value)` accepts JSON values,
sorts object keys, uses compact UTF-8 JSON, rejects nonfinite floats/nonstring
object keys/non-JSON types, and caps nesting at 32. Lists remain order-sensitive.
These digests are **content bindings, NOT cryptographic signatures**, evidence
verification, or authorization tokens. An actor able to change both metadata and
plan can generate new matching hashes.

## Focused CPU tests

Use an existing environment with pytest; no dependency installation is needed:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  python -m pytest -q -p no:cacheprovider tests/test_joint_split.py
```

The tests directly load the new module to avoid package initialization and model
imports. They cover ratios, rounding, N=1/2/3, validation size, every LOO fold,
global anchors/OOF, identity/isolation transitivity, unknown-source locking,
hospital aliases/path metadata, external closure, deterministic input-order
invariance, stratification fallback, invalid input/parameters, digest tampering,
size budgets, and a file/payload-access prohibition guard.
