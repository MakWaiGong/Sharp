# 归档｜TONIC 蛋白均值统计试验

> 只支持历史 38 通道技术结果追溯，不能代表核心区密度。旧许可不适用于新训练。现行定义与结果见[科学任务协议](TASK_PROTOCOL.md)和[统一评测](BENCHMARK_RESULTS.md)。


## Status and boundary

This module adds an independent **patient-summary regression contract**. It is
**not** an adapter for the original BC cell/spot B model. It neither fabricates a
single cell from a patient mean nor samples pseudocells from means/variances.
One row of each array is one independent patient. No RNA, hospital, outcome,
response class or survival field is consumed. `baseline -> on_nivo` is descriptive
longitudinal prediction, not a causal effect of nivolumab, same-lesion pairing,
spatial registration or independent-test validation.

The current request authorizes implementation and **synthetic tests only**.
Real fitting remains **not authorized / not executed**. A plan's
`training_authorized: true` alone can never unlock the entry. No dependencies are
installed. There is no fit CLI and no final all-candidate model refit. No MLP was
added: the stable, preregistered simple models take priority.

Only these source deliverables are introduced:
- `src/bc_model/summary_b.py`
- `tests/test_summary_b.py`
- `docs/SUMMARY_B_ENTRY.md`

## Metadata-only preflight

```bash
cd /home/yat/BC_model
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /data/conda/miniconda3/envs/yat_bc/bin/python -m bc_model.summary_b \
  --plan-dir /data/yat/BC/output/data_preparation_20261209/tonic_b_experiment_plan_v1
```

This reads **only** pinned `plan.json`, `cv_group_plan.json`, and
`patient_roles.csv` plus this module's source for its hash. It does not open the
shared `protein_summary.csv`, source expression, clinical metadata or predictions.
It does not fit, impute or standardize any data. It returns `ready_for_fit=false`
even if a `Panel` is supplied via the Python `preflight` API. It validates the
fixed 23 train candidates, 15 test-protected, 16 conflict-hold crosswalk, with
historical test taking priority. All three complete metadata file hashes are
pinned in code; editing the plan (including setting a flag true) is not an
approval mechanism. ID-containing outputs must retain restricted access.

Exactly 5 outer and 3 inner folds are checked. Train/validation sets must be
unique, disjoint and exhaustive. Every candidate validates exactly once across
outer folds, and each outer-training patient exactly once in its inner folds.
Unknown/protected/held IDs and outer-to-inner crossing are rejected. The locked
CV file is label-independent SHA256 ordering, never outcome stratification.
This is regression: there are no classification classes or class stratification.

## Explicit frozen main panel

`Panel(channels=(...), confirmed_by=..., annotation_statement=..., qc_policy=...)`
has **no default channel list**. A user must explicitly confirm the selected
main panel, annotation, original scale, and predeclared quality policy before a
fit request. The QC string records the approved policy; this version performs
contract checks only, not arbitrary patient exclusion. The exact 23 candidates
must remain present, including explicit missing-value rows when applicable.

Au, Fe, Noodle are always forbidden from the main panel. ChyTr is forbidden
unless separately confirmed by `chytr_confirmed=True`. The provisional 38
channels are not automatically approved; all 42 must not be called biological
features. Unknown channels are rejected. The panel, data, metadata and code
hashes are bound into the authorization and cannot change after approval. Outer
OOF results never select or reorder a panel, algorithm, seed or hyperparameter.
A changed scientific protocol requires separate review, not another score sweep.

## Array contract (synthetic only)

Use `synthetic_metadata(ids, channels, cv)`, `synthetic_summary(...)`, and
`fit_synthetic(summary, metadata, panel, authorization, output_dir=None)`.
IDs must start with `synthetic:` and must exactly match the declared patient set.
Arrays `baseline[N,C]` and `on_nivo[N,C]` must follow the explicit panel order.
Masks are boolean arrays with the same dimensions. NaN means unknown when a
mask is omitted; explicitly observed values must be finite. False-mask payloads
are erased, not fitted, scored or exported. IDs are checked **before numeric
conversion**. Arrays and masks are copied and made read-only; their hash is
recomputed on entry to reject later mutation. Duplicate patients are forbidden.

Production TONIC arrays are deliberately disallowed. The real entry only accepts
an already isolated and provenance-bound training-only file. Test helpers use
synthetic numbers even when exercising the fixed role-ID contract.

## Future real entry: authorization required (do not run now)

`fit_train_file(*, plan_dir, train_csv, isolation, panel, authorization, output_dir)`
is a library interface, not permission to execute it. `Authorization` must be an
explicit caller-supplied object with:
- `statement` exactly equal to the module's `REAL_STATEMENT` (the full statement
  explicitly permits only 23 locked candidates, never test or hold);
- nonempty `approved_by`, the exact candidate tuple;
- `metadata_sha256`, `panel_sha256`, `data_sha256`, `code_sha256`.

There is no function to mint a real authorization from a plan flag. The runtime
cannot cryptographically authenticate a human signer: this is an explicit API
approval/audit gate, not a replacement for organizational permission. Do not
create an Authorization on the user's behalf without their explicit fit approval.
All bindings are checked **before opening training expression**. Output records
the authorization and hashes. Existing metadata files remain unchanged.

### Strict isolated CSV

The dedicated CSV must have exactly these columns:

```text
patient_id,timepoint,channel,mean,observed,split,unit
```

- All 23 candidates × (`baseline`, `on_nivo`) × exactly the confirmed panel;
  one row per key. `split=train`; `unit=patient_timepoint`.
- `observed` is exactly `true` or `false`. Unknown means require explicit false
  rows; targets are never imputed. False rows' numeric strings are not converted.
- Only original-scale patient means belong in `mean`. No cell matrices, FOV rows,
  variance, cell-count weights, outcome, hospital or extra columns are allowed.
- A strict first pass validates every ID, split, timepoint, unit, channel and
  duplicate key before the second pass converts **any** numeric value. A mixed
  file is rejected, not silently filtered. No protected numeric value is echoed
  in errors. The original shared basename `protein_summary.csv` is refused.
- `isolation` must include `training_only=True`, `unit=patient_timepoint`,
  `source_sha256` matching the plan's original shared-source hash,
  `isolated_sha256` matching the dedicated file, and `isolation_statement`.
  The original shared source is **never opened** by the fitting entry. Isolation
  is a separately authorized preparation operation through `export_train_input`,
  never an implicit part of fitting (see below).

This contract is intentionally narrower than the existing prepared shared CSV.
It does not pretend that an existing protein_summary file is already train-safe.
`export_train_input` filters the pinned crosswalk-approved IDs **before numeric
conversion**, and records source provenance. It is independently authorized and
must not be called on the real source under the current implementation-only grant.

## Models and leakage prevention

All channels are continuous regression outputs. Models use identical paired
baseline+on_nivo validity masks and the same frozen main panel:

1. Identity: predicted followup = baseline, predicted delta = 0. No fitting.
2. Train-mean-delta: per-channel mean of observed paired training deltas, equal
   patients. No cell-count expansion or weighting.
3. Ridge-delta: baseline predictors standardized using the current training fold;
   target delta divided by that same channel's training baseline SD. Unpenalized
   intercept; alpha in **(0.1, 1, 10)** only. Each output uses only training rows
   with an observed paired delta. With complete targets this equals multioutput
   ridge; masks permit a separate observed row subset per output.

For each inner fold, baseline missing values use only that fold's training
median. Baseline mean/SD are computed after this training-only imputation;
exactly zero SD becomes 1. Missing-indicator columns accompany standardized
inputs (all-zero if complete). Target values/masks never determine the scaler.
A completely missing training input channel or training delta channel fails
closed rather than inventing a default target or dropping the main channel.

A missing baseline cannot define an observed delta. Predictions can still be
formed from a fold-median baseline, but that channel is excluded from **all
models'** paired scoring, and its reported predicted delta is null. Missing
followup is never imputed. Patients with zero paired observed main channels
fail closed. With partial masks, each patient has equal weight and its available
main channels have equal within-patient weight (missingness changes the available
channel set; compare coverage counts, not just a single score).

Inner selection pools held-out per-patient standardized MAE across all 3 inner
folds, so unequal fold sizes do not change patient weights. Exact ties choose
larger alpha. The selected alpha is refit only on outer training; outer targets
are used only for scoring, never alpha selection. There are exactly 45 inner
ridge fits + 5 outer refits, 5 mean-delta fits, and zero identity fits. No final
refit is implemented, even though the source plan discusses a later 60-fit cap.

## Metrics and semantics

Primary: equal-patient, equal-observed-main-channel baseline-SD standardized
followup MAE, equivalent to delta MAE on observed pairs. Each OOF patient uses
its own outer-training SD. Secondary: original-unit per-channel MAE/RMSE with
patient counts, macro standardized channel RMSE, and paired per-patient OOF MAE
differences of ridge versus each control. An auditable fit patient-ID trace and
OOF table retain masks and selected alpha. OOF is **nested development CV**, not
independent-test generalization; no confirmation p-values are generated.

Population variance from the original summary is neither read nor used as a
prediction target, mean standard error, model variance or predictive uncertainty.
There are no uncertainty intervals. Patient means can be cell-count-weighted
upstream, but this model gives independent patients equal evaluation weight.
No log(mean) is described as mean(log(cell)).

## Resource and output safeguards

Set these **before starting Python**:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

Fit checks all five variables and enters `threadpoolctl.threadpool_limits(1)`.
No GPU is used. Missing threadpoolctl fails closed; nothing auto-installs.
The fit count is fixed, but the source plan's 10-minute/2-GiB suggestions are
**not hard OS resource limits in this module**; an approved executor should set
external walltime/memory limits. This implementation makes no runtime-budget
benchmark claim.

Output must be a **new directory under an existing parent**. Symlink inputs,
outputs and ancestors are refused. Existing output directories are rejected,
never emptied or overwritten. The directory is exclusively reserved before fit;
a failed validation/fit can leave an empty new directory for audit. The result
uses exclusive `x` creation of `summary_b_result.json`. No shared mutable model
file or checkpoint is written. Output must remain restricted because patient IDs
and approved candidate values are sensitive. Production entry records original
and isolated data provenance, metadata, code and panel hashes. Synthetic output
is labeled synthetic. Preflight writes nothing.

## Synthetic test command

```bash
cd /home/yat/BC_model
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m pytest \
  -q -p no:cacheprovider tests/test_summary_b.py
```

Tests cover nested leakage, repeated/unknown/protected patients, fold crossing,
complete inner/outer coverage, unknown masks, constant/missing channels,
regression (not categorical classification), parameter/panel freezing,
authorization binding, no-fit preflight, source provenance, strict reader order,
new-directory/no-overwrite/symlink protections and variance semantics. All fit
inputs are synthetic. No real expression or clinical/outcome file is needed.

## Separately authorized static preparation (no fitting)

`export_train_input(*, plan_dir, source_summary_csv, panel, output_dir,
explicit_prepare_authorization=False)` is an optional **preparation-only** API.
It requires the caller to explicitly pass the boolean `True` after the user
approves that data preparation, independently of any fit authorization. The
current implementation-only request does not authorize real preparation either;
only synthetic source fixtures were used to test it.

The preparation API loads pinned plan/crosswalk/fold metadata, checks the explicit
panel, checks the original shared source's SHA256 against the plan, and then:

1. Filters `Patient_ID` to the locked 23 train candidates (the 15 protected and
   16 held patients are never eligible), `level=patient_timepoint`,
   `Timepoint in {baseline,on_nivo}`, and the confirmed panel's `feature` values.
2. Only **after those metadata filters**, converts allowed `n_observed` and
   `mean`. No excluded numeric field is converted or returned. `n_observed=0`
   produces an explicit false mask with blank mean; positive counts require a
   finite original-scale mean. Duplicate and incomplete allowed grids fail.
3. Writes a new directory containing `isolated_train_summary.csv` and
   `isolation_provenance.json`, with exact file hash, source hash/path,
   metadata/panel/code hashes and counts. No prohibited numeric values are in
   these outputs. `fit_authorized=false`, `fit_performed=false` are recorded.

The known source schema is `level,Patient_ID,Timepoint,fov,feature,n_observed,
n_missing,mean,variance_population`. It is not a cell matrix. Population variance
is not numerically parsed, exported, fitted or interpreted as uncertainty. The
full shared file's bytes are hashed for provenance; byte hashing is not statistical
fitting and does not authorize access to its excluded numeric values. The parser
only examines excluded rows' filtering metadata. A single byte snapshot prevents
hash/parse mismatch if the source path is concurrently replaced; no shared source
is modified. No scaler, imputer, model, CV scoring or real fit is invoked.

Hospital/clinical/outcome input path components (case-insensitive English tokens,
plus 医院/结局) are rejected by both preparation and fitting, even with a fit
grant. This name-based scope guard is defense-in-depth, not proof of content
classification; the frozen source hash remains the production provenance check.

### Python invocation template — not current permission to execute

The following placeholders intentionally do **not** constitute a valid grant or
panel. They must be replaced only after explicit user approval of each stage.
Do not run real preparation or fitting in the current task. Thread environment
variables must already be set as documented above before launching Python.

```python
import hashlib
import json
from pathlib import Path
from bc_model import summary_b as sb

plan_dir = Path('/APPROVED/PINNED/PLAN_DIRECTORY')
meta = sb.load_metadata(plan_dir)          # metadata-only
panel = sb.Panel(
    channels=('<USER-CONFIRMED-CHANNEL>',), # exact frozen ordered main panel
    confirmed_by='<PANEL-APPROVER>',
    annotation_statement='<CONFIRMED-ANNOTATION-AND-ORIGINAL-SCALE>',
    qc_policy='<PREDECLARED-QC-POLICY>',
    chytr_confirmed=False,
)

# OPTIONAL preparation stage; never implies permission to fit.
# Keep False until the user separately approves this preparation operation.
prepared = sb.export_train_input(
    plan_dir=plan_dir,
    source_summary_csv='/APPROVED/SOURCE/protein_summary.csv',
    panel=panel,
    output_dir='/EXISTING/PARENT/NEW-ISOLATION-DIRECTORY',
    explicit_prepare_authorization=False,
)

# For a separately prepared approved artifact, instead load its provenance:
# isolation = json.loads(Path('/APPROVED/isolation_provenance.json').read_text())
# train_csv = '/APPROVED/isolated_train_summary.csv'
isolation, train_csv = prepared['isolation'], prepared['train_csv']

# FIT STAGE — only after explicit candidate-fit approval, never derive from a flag.
# The exact scope sentence must be user-issued and equal to sb.REAL_STATEMENT;
# do not substitute that constant automatically to manufacture approval.
grant = sb.Authorization(
    statement='<EXACT-USER-APPROVED-FIT-SCOPE-STATEMENT>',
    approved_by='<FIT-APPROVER>',
    patient_ids=meta.patient_ids,
    metadata_sha256=meta.digest,
    panel_sha256=sb.panel_digest(panel),
    data_sha256=isolation['isolated_sha256'],
    code_sha256=hashlib.sha256(Path(sb.__file__).read_bytes()).hexdigest(),
)
result = sb.fit_train_file(
    plan_dir=plan_dir, train_csv=train_csv, isolation=isolation,
    panel=panel, authorization=grant,
    output_dir='/EXISTING/PARENT/NEW-FIT-DIRECTORY',
)
```

Neither interface authenticates an organizational signer; these are explicit,
fail-closed scope and audit gates, not a permission to self-authorize. Preparation
and fit artifacts must remain in restricted storage. There is no automatic
pipeline that turns an exported training file into a fitted model.
