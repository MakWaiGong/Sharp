# 归档｜非空间 RNA 直接响应试验

> 下文只记录当时做法，旧任务代号、划分和授权不适用于当前实验。现行定义与结果见[科学任务协议](TASK_PROTOCOL.md)和[统一评测](BENCHMARK_RESULTS.md)。


`bc_model.c_development` is an additive, explicit development-only interface.
It does not change the old joint CLI or accept its complete split plans. It does
not open old full manifests, test labels, hospital data, or existing checkpoints.
This implementation task authorizes interface work and synthetic smoke tests
only, **not real training**.

## API

```python
from bc_model.c_development import preflight, fit

report = preflight(manifest_path, assignments_path, protected_roster_path,
                   data_root=approved_absolute_root,
                   inner_plan_path=None, fold_id=None)

# Only after separate real-training authorization; NOT executed by this task:
result = fit(manifest_path, assignments_path, protected_roster_path,
             data_root=approved_absolute_root, output=new_absolute_directory,
             authorize_training=True, model='BC', max_steps=100, seed=0,
             inner_plan_path=None, fold_id=None)
```

`preflight` is always metadata-only. There is no implicit training default, no
`--load-payloads` switch, and no split generation. CLI requires the explicit
`preflight` or `fit` subcommand. `fit` fails before metadata/payload access or
output creation unless `authorize_training is True` / `--authorize-training`.
The flag is an application-level explicit gate, not a substitute for user consent.

## Authorized metadata-only example

Run from `/home/yat/BC_model`, branch `feature/spatial-remodeling-metrics`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m bc_model.c_development preflight \
  --manifest /data/yat/BC/output/data_preparation_20261209/gse_c_experiment_plan_v1/development_manifest.json \
  --assignments /data/yat/BC/output/data_preparation_20261209/gse_c_experiment_plan_v1/development_assignments.json \
  --protected-roster /data/yat/BC/output/data_preparation_20261209/gse_c_experiment_plan_v1/protected_test_roster.json \
  --data-root /data/yat/BC
```

The summary goes to stdout: aggregate counts, manifest/assignment/roster/source
and code hashes, explicitly unverified payload/feature status. No patient-level
labels are printed. No real fit command is provided as a runnable example.

## Frozen input contract

* Only `TNBC_GSE246613`, `public`, baseline RNA/cell observations; exactly 22
  development records and one explicit endpoint per patient.
* Preserve the original 18 train / 4 validation assignments exactly. The IDs are
  embedded as an auditable constant, not inferred from source payloads.
* `GSE246613_source_R_NR` must propagate through manifest semantics, endpoint name,
  endpoint key, response vocabulary and weak `(source, endpoint)` head.
  `source_R_NR` must be exactly R/NR and match integer response R=1 / NR=0.
  Unknown/conflicting labels, bools, extra label fields, pCR renaming, follow-up
  inputs, B groups and drug/cohort transitions are rejected.
* Both classes must be present in every active fit and validation partition.
* The protected roster accepts only patient/record/optional isolation identities,
  partition and status. It must include all six frozen protected records (four
  original candidate test patients, plus two noncandidate source records). These
  are not six independent candidate test patients. No test labels/paths/hashes
  may be present. Cross-field patient/isolation/record intersections are rejected.
  Frozen development isolation keys equal their patient keys; arbitrary identity
  remapping is rejected. Identity declarations remain externally audited facts,
  not something a content hash can prove.
* The approved data root must be explicit and match the manifest. Existing
  absolute NPZ references are allowed only within that root, then normalized to
  relative paths in an in-memory copy for `prepare_development_data`. The original
  manifest is never edited. Traversal, URLs, backslashes, protected path markers,
  duplicate paths and symlink escape are rejected for **all rows before any
  payload read**. The shared loader repeats containment and SHA256 checks on each
  actual read. Filesystem metadata resolution is allowed during preflight;
  payload open, payload hashing and numpy loading are not.
* Only the explicitly supplied JSON files are read. The closed manifest schema
  rejects locators/extra payload fields; no metadata-linked JSON is followed.
  Metadata inputs reject duplicate keys, NaN, symlink files and oversized files.

## Optional preplanned inner CV

Supply both `--inner-plan <inner_cv_3fold_patient_plan.json>` and `--fold-id 0`
(or 1 or 2) to either subcommand. The plan must have the existing format:
`status=planned_not_executed`, `scope`, `algorithm`, and three `folds`, each with
unique `fold_id`, `fit_patient_keys`, `inner_validation_patient_keys`, and optional
matching class counts. This selects supplied patient lists; it does not run a
split algorithm or optimize a split.

Every fold must partition all and only the original 18 training patients. Each
training patient must occur in inner validation exactly once across three folds.
The four original validation patients are entirely absent from inner preparation,
training and evaluation. Existing `validate_assignments` also verifies patient
and isolation separation. The full original 22-record metadata is still checked
first, including protection and paths. Plan byte/content provenance is recorded.
A caller must supply an already approved plan; the interface cannot authenticate
an independently forged approval. No silently derived/repartitioned fallback.

## Authorized fit behavior (implementation, not current execution permission)

* CPU, seed 0, fixed existing small `ModelConfig` (16-dimensional model, 4 latent
  regions, 1 base/transition layer, dropout 0.1), 1..100 maximum optimizer steps,
  at most 20 epochs, learning rate 0.001, AdamW weight decay 0.01, gradient clip
  norm 1.0, 128 maximum units and 54 maximum features per record.
  The first reached epoch/step cap stops training. Actual steps are saved;
  no early stopping, threshold tuning, retry search or grid is performed.
* `model='BC'` constructs fresh `JointBCModel`; `model='weakC'` constructs fresh
  `WeakJointBCModel` with one block per patient. Task C only, A/B weights zero,
  no STAIG, no probe alternative, no checkpoint/pretraining input option.
* Reuse `prepare_development_data`, `train_joint`, `load_joint_checkpoint` and
  `evaluate_joint`. Train-only means/scales are fitted by the existing helper;
  no additional log1p is applied. Any dropped/unavailable observation/endpoint
  aborts instead of silently shrinking the frozen population.
* Requires OMP/MKL/OPENBLAS thread environment values all `1` at process start.
  PyTorch intra-op threads are set to 1. Package/environment versions are not
  changed. Cross-platform bitwise determinism is not promised.
* Output must be a new absolute path with existing nonsymlink parent; atomic
  mkdir refuses reuse. Metadata report and budget are written before loading.
  Partial failures leave a failure marker and cannot be resumed/overwritten.
* Save input hashes, effective assignments, code hashes of package Python files,
  feature registry and actual canonical/source feature-axis hashes, access ledger,
  preprocessing, model bindings, final-step checkpoint and summary. Reload only
  the freshly generated checkpoint inside this new run and compare validation
  result digest. No arbitrary or old checkpoint is loaded.

One invocation runs **one** fit. The preplanned future comparison is three inner
fits plus one final 18/4 fit per model (<=400 steps/model). The interface does not
launch or enforce a global multi-run quota; that remains an external approved
run ledger. Expanding seed/model/step/search budgets requires separate approval.

## Verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_c_development.py
```

All test payloads and labels are synthetic fixtures created in temporary
`cdev-synthetic-*` directories. Tests cover preflight with payload reads and
training patched to fail; protected patient/record/isolation intersections;
identity-only roster; class support; endpoint/timing/label/path/symlink rejection;
frozen assignments and train-only inner folds; explicit authorization and output
collision; two-step BC/weakC and one-step inner weakC saving/reloading.
Real preflight is permitted but cannot fit or load any real payload.

## Limits

This interface cannot establish strict pCR, independent biological identity, or
historical panel-selection/sample-selection blindness. Hashes only bind supplied
metadata and observed bytes; preflight explicitly cannot verify payload content
or compute an actual feature-axis hash. Payload mutation is checked at loading,
but external concurrent writers and filesystem races require an immutable input
snapshot/OS controls for stronger guarantees. The implementation does not sandbox
an untrusted Python caller.

No test labels, test observations, fake test responses or clinical estimates are
created. Validation has four patients and one NR; metrics are development-only,
not evidence of clinical utility, convergence or reliable generalization. The
source scale remains unknown. Repeated use of original validation for tuning is
not authorized by this interface.
