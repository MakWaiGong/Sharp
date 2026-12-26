# Same-data / supervision / resource comparison budget (metadata only)

## Scope and status

`bc_model.joint_comparison` proposes a frozen **declaration**, not an experiment.
It performs no training, baseline launch, payload loading, payload hashing, model
loading, filesystem writes, or automatic test evaluation. It imports only stdlib
and the stdlib-only `joint_split` metadata validator. The caller is responsible
for append-only persistence, trusted-original retention, CLI integration and an
independently instrumented access recorder. No existing files/data/weights are
modified by these APIs.

The implementation follows `joint_data.split_records` and
`project_development` safety semantics without importing `joint_data` or its
numpy/torch loaders. It calls `joint_split.validate_assignments` on the **whole**
manifest projection before filtering. Global patient/isolation groups,
unknown-source connected groups and hospital/external closure therefore remain
intact. A bad global split raises `ValueError`, even if the offending record
would later be excluded from this task.

This is a distinct task-specific budget: it is deliberately narrower than
joint multi-task development. Never use a joint A+B+C trainer's extra labels to
claim equal supervision against an A-only native model.

## Public API

```python
from bc_model.joint_comparison import (
    propose_comparison_budget, verify_comparison_budget, audit_run_access,
)

budget = propose_comparison_budget(
    manifest, assignments,
    task="C", output_kind="patient_response", model_ids=["BCModel", "GraphST"],
    capability_catalog=catalog, endpoint_name="pCR",
    evaluation_mode="inductive", extra_resources=None,
    preprocessing_policy=None, selection_policy=None,
)
# With the current real catalog this example is UNAVAILABLE: GraphST has no
# native C output. It is NOT changed to an extension or an external classifier.
verify_comparison_budget(budget, manifest, assignments, catalog)  # True or raises
report = audit_run_access(budget, actual_run_record)
comparison = audit_run_access(budget, [actual_run_1, actual_run_2])
```

The return value is a JSON-compatible dictionary, not a serialized JSON string.
Invalid contracts raise `ValueError`; unsupported model/output comparisons return
an explicit `status="unavailable"` artifact with the full requested model set.
No fallback drops an unknown or unsupported model.

`verify_comparison_budget(budget)` checks only self-integrity. Supplying all three
trusted original inputs additionally regenerates and compares **every field**.
Passing only some originals is rejected. A SHA256 digest is not a signature;
retain the originally approved `budget_sha256` independently. If an attacker can
replace both an artifact and the trusted hash/inputs, this API cannot authenticate
it. Verification of an old artifact against a modified capability catalog fails.

### Status meanings

- `unavailable`: any requested model is unknown/native-unsupported, required
  tokens are unregistered, execution review explicitly conflicts with the mode
  or train-only fit, a prohibited resource is requested, or the common eligible
  universe is empty.
- `pending_execution_review`: native output exists but execution mode is not
  reviewed; exact axes/raw-count declarations are missing; a split is empty;
  or extra-resource provenance still requires review.
- `declared_budget_only`: declaration checks passed, with structured execution
  review. **Still not proof that any baseline ran or any data were accessed.**

The real `configs/task_models_v1.json` supplies `native_tasks`, `native_outputs`
and `required_inputs_by_output`; its prose `required_inputs` is descriptive only.
It currently lacks structured execution review, so an otherwise eligible native
A comparison is pending. In particular, GraphST is **not** asserted to support
frozen unseen-patient induction. Most native baselines provide only A outputs;
B/C classifier extensions are not registered and remain unavailable. Different
A outputs (domains/composition/superresolution) are not substituted for each other.

An optional future catalog review must be explicit, e.g. this **synthetic schema**:

```json
{
  "execution_review": {
    "status": "approved",
    "evaluation_modes": ["inductive"],
    "fit_scope": "train",
    "evidence": "review-artifact-id"
  }
}
```

This is merely a recognized review declaration, not authentication of the review.
`inductive` and `transductive` budgets/runs never mix. In **both** modes all learned
model/preprocessing/resource fits remain train-only. A transductive method that
requires heldout fitting is not authorized by this contract; a review declaring
that requirement makes the comparison unavailable. Renaming heldout fit as
"transform" does not make it legitimate and requires external code/IO audit.

## Eligible universe and supervision

Eligibility is computed once over prespecified metadata for the **entire** model
set. Every model receives the same `included_record_ids`, exact per-record axes,
train/validation/test IDs, task labels and resources. There is no model-specific
sample selection and no result-based sample selection. Other dataset suitability
analyses must remain separate from this strict-common artifact.

- **A**: baseline observations only. No post/on-treatment payloads, B pairs,
  clinical endpoint labels, response labels, or C auxiliary training budget.
- **B**: only originally declared `distribution_groups`, baseline sources and
  post/on-treatment targets; pooled-unit aggregation, pair evidence,
  organ-comparability and homogeneous modality/unit are required. Original group
  hashes and exact per-record source/target feature IDs are frozen. If one part
  of a pair is ineligible, the entire pair is excluded. Exclusion propagates
  through overlapping pairs to a fixed point. No newly invented pairs/targets.
- **C**: exactly one nonempty `endpoint_name`; only that endpoint's baseline
  observations and binary labels. `HCC_response` and `pCR` never merge, even if
  patient/baseline IDs overlap. Other endpoint groups appear as excluded IDs,
  not allowed labels. No post payloads.
- **All tasks**: hospital and `external` observations are excluded from every
  stage, including test. Hospital external evaluation is future work, not a
  tuning resource. Aliases and lexical hospital path markers are checked without
  opening anything; declarations cannot detect an unmarked disguised source.

All input observation IDs are partitioned into included and excluded records,
with reasons for each exclusion. All original assignments and identity/isolation
metadata are bound, including excluded records. `identity_scope="global"` plus
patient/evidence records a declared global key, not verified identity. Absent,
unknown or source-local scope is explicitly marked as **not evidence of patient
independence**; unknown-source groups stay locked by the split validator.

## Observation metadata additions

Existing manifest fields (record/source/sample/patient/isolation IDs, phase,
modality, unit, path, file hash, value transform and provenance) remain required.
The canonical source/sample IDs for comparison are the approved manifest's
`source_id` / `sample_id`; arbitrary renaming across run ledgers is a mismatch.
Do alias reconciliation before approving the manifest, not per model afterward.

Optional exact declarations used by this module:

```json
{
  "identity_scope": "global",
  "unit_ids": ["spot-001", "spot-002"],
  "feature_ids": ["gene:ENSG001", "gene:ENSG002"],
  "has_coordinates": true,
  "coordinate_unit": "micrometer",
  "coordinate_evidence": "metadata-audit-id",
  "declared_inputs": ["registered_histology"],
  "input_evidence": {"registered_histology": "registration-audit-id"}
}
```

These are **example metadata only**, not authenticated payload facts.
`feature_keys` is accepted as a fallback for `feature_ids`. Exact axis lists must
be nonempty and unique. Missing axes leave the proposal pending and prevent
access-equivalence claims, even if two submitted ledgers both use null axes.

Necessary input tokens are evaluated per output/per model/per row:

- `gene_expression`: row declares modality `rna`.
- `spatial_coordinates`: affirmative `has_coordinates` or `declared_inputs`
  token, plus coordinate unit/evidence. Explicit false is never overridden.
- `supported_spatial_lattice`: explicit token and `input_evidence`.
- `registered_histology`, `single_cell_reference`,
  `cell_type_reference_signatures`: explicit token/evidence **and** an applicable
  hashed shared resource for the record/stage.
- Unknown necessary tokens fail closed; natural-language requirements do not
  satisfy them. Missing tokens exclude the record for the common universe.

## Shared extra resources

Default `extra_resources=None` means **no** pretrained weights, STAIG context,
images, annotations or references. It is not permission to use hidden resources.
Each provided entry requires exactly these fields (**synthetic example**):

```json
{
  "resource_id": "reference-release-1",
  "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "role": "single_cell_reference",
  "input_token": "single_cell_reference",
  "record_ids": [],
  "allowed_stages": ["train", "validation", "test"],
  "fit_scope": "none"
}
```

An empty `record_ids` means all common records, not all external observations.
Nonempty IDs describe applicability explicitly. Allowed roles are
`pretrainedweights`, `STAIG`, `images`, `referenceannotations`,
`single_cell_reference`, `cell_type_reference_signatures`. Unknown roles and
hospital/external resource associations make the comparison unavailable.
`input_token` may be null for non-token resources. `fit_scope` is `train` or
`none`; stages are train/validation/test. Every resource is shared, not assigned
selectively to one model. The expected ledger requires identical declared use;
one model's omission is reported, not silently treated as equal access.

Resource hashes are caller declarations, not hashes calculated by this module.
Provenance of any extra resource remains pending review: e.g. pretrained data may
contain test patients, or annotations may contain forbidden endpoint supervision.
This API cannot infer absence of such contamination from a hash/role string.

## Preprocessing and selection

`preprocessing_policy=None` resolves to this immutable common contract:

```json
{
  "raw_counts": "same_declared_raw_counts_and_hash_per_record",
  "qc": "identical_prespecified_units_no_model_specific_filtering",
  "features": "identical_exact_feature_ids_per_record",
  "fit_scope": "train",
  "heldout": "frozen_transform_only",
  "native_methods": "allowed_with_same_inputs_qc_features_and_train_fit_scope"
}
```

Additional `qc_specification` and `native_method_details` may document prespecified
choices; the common invariants cannot be weakened. Native numerical methods can
differ, but raw counts/hash, QC units, exact features and train fit scope cannot.
Rows with value transforms other than `raw_counts`/`counts` require review; no
inverse transform or invented raw counts is performed. A dataset name alone is
never equality evidence. Metadata cannot prove what preprocessing code executed.

`selection_policy=None` resolves to:

```json
{
  "seed": 0,
  "selection_basis": "prespecified_metadata_only",
  "train_rule": "fit_only",
  "validation_rule": "checkpoint_selection_only",
  "test_rule": "frozen_evaluation_only",
  "trial_count": 1,
  "subsets": {}
}
```

Seeds and common positive trial count may be explicitly changed. Validation
selects checkpoints only, never refits preprocessing/model parameters. Test never
selects models, samples, hyperparameters or stopping rules. For subsampling,
`subsets` maps record IDs to exact `unit_ids` **and** `feature_ids` contained in
that record's declared full axes. `max_units`/`max_features`, even with the same
seed, do not prove an equal subset and are rejected. Lists are compared by exact
IDs (order-insensitive), not merely counts or shapes. Resource/label IDs are also
part of the budget.

## Artifact structure and binding

- `bindings`: SHA256 of full manifest, full assignments and full capability catalog.
- `budget_sha256`: canonical digest of **all** other artifact fields.
- `model_checks`, `unavailable_reasons`, `pending_reviews`: explicit feasibility.
- `global_assignments`, `global_split_records`: full global split/identity contract.
- `included_record_ids`, `excluded_records`, `split_record_ids`, `records`:
  common universe, all exclusions/reasons, selected axes and provenance.
- `groups`, `excluded_groups`: original B/C group scope and exclusions.
- `extra_resources`, `preprocessing_policy`, `selection_policy`: shared constraints.
- `expected_access`: exact expected payload/label/resource ledgers and fit ID lists.
- `limitations`: interpretation bounds retained in budget and audit outputs.

The artifact does not copy non-target clinical label values or payload bytes.
The full manifest hash still binds all metadata, including excluded metadata;
changing any such declaration invalidates trusted-input verification.

## Actual access recorder contract

`audit_run_access` accepts one run dict or exactly two run dicts. A run requires:

```text
model_id
ledger_kind = "actual"
budget_sha256
evaluation_mode
preprocessing_policy_sha256
selection_policy_sha256
selection_usage = {seed, trial_count, selection_split: "validation", test_tuning: false}
payload_access_ledger = [payload entry, ...]
label_access_ledger = [label entry, ...]  # explicit [] for A/B
resource_access_ledger = [resource entry, ...]  # explicit [] for no resources
fit_record_ids = [all included train record IDs]
fit_resource_ids = [all resources declared fit_scope=train]
```

These must be emitted by the execution instrumentor. **Do not generate an actual
ledger by copying `expected_access` and relabeling it.** Synthetic tests do that
only to construct test fixtures; they are not empirical execution evidence.
A declared ledger, a missing ledger, duplicate entries, omitted records and
extra records all fail the appropriate checks.

Payload entry schema (all fields compared):

```text
{stage, split, role, record_id, source_id, sample_id,
 unit_ids, feature_ids, sha256}
```

Stage and split must agree. Roles: baseline A/B/C uses `fit_input` for train,
`predict_input` for validation/test. B followup uses `fit_target` for train,
`score_target` for validation/test. A's label ledger is always empty.

C label entry:

```text
{stage, split, role, source_id, patient_key, endpoint_key, endpoint_name,
 baseline_record_ids, label_sha256}
```

The role is train `fit_target` or heldout `score_target`.
`label_sha256` binds `{response, label_evidence}`. Label evaluation is not model
input; labels reported as fit/input under another stage/role are excess and the
proper expected role is missing.

Resource entry:

```text
{stage, resource_id, sha256, role, fit, record_ids}
```

The recorder should emit one **union coverage** entry per stage/role/record
(or stage/resource) after aggregating repeated minibatch reads. Keep low-level
read events separately; this schema compares access coverage, not read counts,
epoch numbers or performance. Do not drop canonical identity/hash/axis fields or
merge different stage/role entries. Unrecognized extra fields also differ, so
store instrumentation timestamps/event details in a separate trace envelope.

Audit output includes `reported_access_matches_budget`, per-ledger `missing` /
`excess` / `errors`, contract mismatches, and `strict_comparison_eligible`.
The latter requires a declaration-ready budget plus matching reported access;
it is **not** an end-to-end scientific/clinical validation certificate.
For two runs, `same_reported_access` additionally requires matching canonical
source/sample/unit/feature IDs, endpoint label hashes, resource hashes, fit IDs,
mode and policy/selection declarations; equal incomplete or invalid ledgers do
not suffice. Pending/unavailable execution prevents strict eligibility even when
reported access matches. No submitted ledger proves there were no unrecorded
reads, side channels, pretrained contamination or post-hoc selection. Independent
code/IO audit and a trusted recorder remain necessary.

## Synthetic verification command

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /data/conda/miniconda3/envs/yat_bc/bin/python \
  -m unittest discover -s tests -p test_joint_comparison.py -v
```

Tests use newly generated synthetic metadata; the native-catalog contract test
reads only the existing source JSON configuration. No test/hospital payloads,
model weights or baseline training are accessed. The API deliberately includes
no CLI or artifact writer: the root caller can integrate append-only output
without modifying this module's data-access boundary.
