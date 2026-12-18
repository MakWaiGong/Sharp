# Coverage-gated joint inference (research only)

This additive module performs **pure in-memory, CPU-only inference** on an existing
`JointBCModel` and the **loaded observation list** produced by `joint_data`.
It never opens payloads, hospitals, checkpoints, or metadata files; never calls an
optimizer, fits preprocessing, uses labels, samples a mask, or creates another model.
No training parameters or existing modules are changed.

Import directly (no change to package exports):

```python
from bc_model.joint_inference import (
    predict_joint_patient,
    compare_candidate_conditions,
)
```

## Patient API

```python
predict_joint_patient(
    model, observations, *, coverage, endpoint_name=None,
    transition_mode="disabled", condition_name=None, preprocessing=None,
) -> dict
```

### Input contract

- `model` is the existing `JointBCModel`; the same `model.virtual` and
  `model.virtual.core` objects are reused. All parameters, buffers, and input
  tensors must already be **CPU and finite**, including masked input values.
  Floating inputs must use the model dtype; no implicit transfer/downcast occurs.
- `observations` is a nonempty **list of loaded dictionaries**, not paths, arrays,
  a training bundle, or a manifest. Every entry includes `block: ObservationBlock`,
  `record_id`, `source_id`, `patient_key`, `sample_id`, `phase`, `modality`, `unit`,
  and `metric_scale="train_feature_standardized_v1"` as produced by `joint_data`.
  Other ordinary provenance fields such as `source_sha256` are retained by the
  caller and are not interpreted as verified evidence.
- All blocks belong to **one explicitly known patient**; record IDs and sample IDs
  must be unique. Every observation and block metadata phase is `baseline`;
  identities, modality, unit and canonical feature IDs must agree. Placeholder
  patients/samples are rejected. Multiple samples of the same patient are allowed;
  pooling different patients is not.
- `targets` and `target_masks` must be empty dictionaries. Labels/outcomes in
  observation dictionaries or top-level block metadata are rejected. Loaded blocks
  must have neutral `condition_id=-1`, `transition_mode="disabled"`, `endpoint_id=0`;
  custom priors, regimens, horizon, density and target-area assumptions are rejected.
  No outcome field is consumed by the inference path.
- Registry hash, size, selected keys/IDs, fixed condition/endpoint vocabularies and
  the frozen model semantic contract are checked before forward execution.
- Supported requested modes are `disabled`, `cohort`, `drug`. Disabled requires a
  null condition. Drug requires a named condition from the fixed vocabulary;
  cohort permits null (existing training contract) or a known condition. Sentinel
  `__no_trained_condition__` is not an actual treatment. Endpoint names are exact
  fixed-vocabulary names, never aliases. `__no_supervised_endpoint__` is rejected.
- The API does not accept caller-supplied `context_key` or condition/endpoint IDs.
  It constructs `json.dumps([mode, name], separators=(",", ":"))` exactly as
  `joint_data` does (including default ASCII escaping), then reuses training's
  `_context_key` and `_a_key`. Arbitrary context strings used by other clients do
  not authorize predictions under this API.

### Coverage and returned fields

`coverage` must be the registry-bound `bc-joint-coverage-v1` ledger with `A/B/C`
mappings and nonnegative integer update/count fields. A positive global step count
and positive entry update count are necessary. These are **caller-declared consumed
supervision records**, not cryptographic authentication or independent validation.
Fabricated coverage can satisfy the API: this is deliberately explicit in the
synthetic tests and is not evidence that a random model is trained.

The result is a JSON-safe dictionary of CPU-derived lists/scalars; unavailable
predictions use `status="unavailable"` and a reason, never an unsupported probability.
All numerics are finite; masked expression cells are `None` rather than apparent
zero predictions.

| Root field | Meaning / release gate |
| --- | --- |
| `format`, `status`, `patient_key`, `context`, `registry_sha256` | Contract and requested context. Root `status="completed"` means the call finished, **not** that every output is available. |
| `baseline_domains` | One entry per block. Coordinates, the exact A **spatial** modality/unit route and positive A target coverage for **every observed feature** are required. Conservative all-feature gating avoids describing a partially uncovered panel as a trained domain map. Returns `domain_ids`, `slot_probabilities`, `baseline_anchor` only when supported. Domains are **research latent slots**, not named regions/pathology. |
| `anchored_post_expression` | One entry per block. Requires B exact context/mode/condition/modality/unit coverage and a conditional stage. `mask` intersects observed baseline feature mask, virtual expression mask and **positive B mean feature counts**. `values` are only released at valid cells. Includes feature IDs/keys, baseline values/mask, scale, coverage key and optional anchor. B's unpaired distribution loss does not validate each anchor's individual treatment trajectory. |
| `post_expression_distribution` | Patient-level `groups` pool **covered predicted expression values** by canonical feature, separately within each modality/unit. Gives `mean`, `variance`, `counts`, `mean_mask`, `variance_mask` and record IDs. It does not silently mix modalities or observation scales. Missing features contribute no values. Mean requires one covered unit; population variance requires two. |
| `response` | Only when an endpoint is explicitly requested and the exact C context/mode/condition/endpoint key, stage, endpoint ID/name and positive updates agree. Disabled uses `baseline`; drug/cohort uses `conditional`. Available output has `probability`, `calibrated=False`, and `aggregation="equal_block_mean"`. |
| `composition`, `named_region_state`, `uncertainty`, `geometry` | Explicitly unavailable: current joint training does not supervise them. No random TaskHeads values or virtual uncertainty head outputs are returned. |
| `warnings`, `coverage_status` | Research limitations, provenance and input/source/modality shift warnings, caller-declared coverage. |

`post_expression_distribution.variance` is the population **dispersion of predicted
expression across covered baseline anchors**, calculated from expression values.
It is **not** `expression_std`, prediction uncertainty, a confidence interval, or a
claim that variance supervision exists. `variance_supervised_features` in each
anchored block separately reports B variance-loss feature coverage. Even mean-only
coverage can yield a descriptive across-anchor variance; that does not validate it.

Baseline coordinates are always labelled **baseline anchors**, never measured
post-treatment geometry, new sections or migration. Without coordinates, B
expression/distribution can still be supported; domains and coordinates remain
unavailable. No coordinate imputation occurs.

A drug/cohort pCR request **never falls back** to a disabled baseline head. If C was
only trained disabled, conditional `response` is unavailable even if B supports
that drug. There is no implicit `baseline_response`. A caller who explicitly wants
the baseline endpoint may make a **separate** call with `transition_mode="disabled"`,
`condition_name=None`, and the endpoint; its baseline probability must not be used
as drug-specific evidence. `HCC_response` remains `HCC_response`, never pCR.

### Optional inverse preprocessing

Inputs must already be standardized by the frozen training transform. Optional
`preprocessing` uses the actual `joint_data` spelling **`means`**, not `mean`:

```python
{
    "version": "train_feature_standardized_v1",
    "keys": [...],          # exactly model.registry.keys, same order
    "means": [...],         # finite, registry length
    "scales": [...],        # finite, strictly positive, registry length
    "source_transforms": ["the_declared_adapter_transform"],
    # Existing loader metadata may contain fit_record_ids, measured_counts, etc.
}
```

The supplied object is not mutated. The baseline block's `value_transform` must
match a declared source transform. When `preprocessing_sha256` is present in block
metadata it must match the complete provided preprocessing object using the loader's
canonical JSON digest. No fitting/statistical estimation happens during inference.

Main outputs remain on the frozen standardized scale. Additional `adapter_scale`
fields inverse-transform **both baseline and predictions** as `z * scales + means`;
the adapter distribution is computed from those decoded predictions, so variance
scales by `scales**2`. This only restores the declared adapter-scale measurement,
**not raw counts**. If covered blocks declare differing adapter transforms, the
adapter-level patient distribution is unavailable rather than pooled across scales.

## Candidate-condition API

```python
compare_candidate_conditions(
    model, observations, *, coverage, endpoint_name,
    candidates, comparability_declaration,
) -> dict
```

This is a **research ranking of uncalibrated probabilities**, not causal treatment
benefit, clinical recommendation or prescription generation.

- Endpoint is mandatory, exact and in the fixed model vocabulary. Comparison also
  requires an explicit `pCR` token in that endpoint name and the reviewed pCR
  declaration below. Generic response/HCC labels cannot be relabelled as pCR.
  Arbitrarily named endpoints without a pCR token are conservatively rejected.
- `candidates` is a nonempty list containing only
  `{"condition_name": "...", "transition_mode": "drug"}` (or `"cohort"`). Every
  condition must be known, named, and distinct by `(mode, name)`; `disabled`, labels,
  custom IDs or context strings are rejected.
- One unchanged, label-free baseline observation list is shared by all candidates.
- Every candidate requires **exact conditional C coverage for the same endpoint**.
  Any missing coverage makes the **entire comparison unavailable**. Every candidate
  is retained with its status/reason; **no probabilities, ranking or maximum** are
  emitted in that case. Supported candidates are not secretly retained as a smaller
  comparison, and baseline probabilities are never substituted.
- If all are covered, returns `candidates`, descending `ranking`,
  `ranking_metric="highest_model_probability"`, and `highest_model_probability`
  with **all ties**. This term means nothing more than highest model probability.
  Endpoint and baseline record IDs are explicit. No prescription or benefit claim.

Required declaration (caller assertion, **not independently verified**):

```python
comparability_declaration = {
    "endpoint_name": "pCR",          # exactly the requested fixed-vocabulary name
    "endpoint_type": "pCR",
    "endpoint_reviewed": True,
    "endpoint_review_evidence": "description of the endpoint review",
    "same_endpoint": True,
    "same_clinical_setting": True,
    "clinical_setting": "declared common clinical scenario",
    "time_window_scope": "declared common assessment window/range",
}
```

The returned `comparability_status` is always `caller_declared_not_verified`.
Registry compatibility and training coverage do **not** establish cross-platform,
source, modality, temporal or clinical comparability; warnings remain even when
all computational gates pass. Review assertions cannot authenticate themselves.

## State preservation and verification

Every call uses `model.eval()` under `torch.inference_mode()` and restores every
module's original train/eval flag, including mixed child modes and failure paths.
A CPU RNG fork preserves torch RNG; Python/NumPy RNG states are also saved and restored around optional dependency execution.
The existing shared model, parameters, buffers, gradients, `_extra_state`, inputs
and coverage are not changed. No stochastic A reconstruction mask is generated.
Only explicitly gated fields are serialized; arbitrary latent TaskHeads outputs
are never copied into the result.

Synthetic-only tests build a fresh small model and fabricated coverage, with no
optimizer, checkpoint or real data reads. Run with the approved interpreter:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/yat/BC_model/src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_joint_inference.py
```

These tests check gating, mixed masks/panels, lack of coordinates, identity/labels,
registry/vocabulary/endpoint rejection, stage/context/feature consistency,
HCC/pCR separation, no conditional baseline fallback, inverse scaling, same-endpoint
candidate ranking, no ranking when any candidate is unsupported, no file I/O in
prediction, deterministic CPU results, eval/inference-mode use, and preservation
of parameters/extra state/gradients/coverage/RNG/modes. They establish implementation
contracts, **not biological validity, model quality, calibration or clinical safety**.


## Public development prediction loader (frozen access ledger)

The in-memory predictor above remains file-free. A **separate**, narrowly scoped
loader now prepares those inputs from authorized **public train/validation** NPZs:

```python
from bc_model.joint_prediction_data import (
    project_public_baselines,
    load_public_prediction_inputs,
)

input_manifest = project_public_baselines(
    development_manifest, assignments, patient_key,
)
loaded = load_public_prediction_inputs(
    input_manifest,
    model=model,
    training_metadata=training_metadata,
    preprocessing=preprocessing,
    assignments=assignments,
    access_ledger=original_complete_training_loader_access_ledger,
    patient_key=patient_key,
    max_units=None,  # default original frozen budget; smaller positive prefix allowed
)
result = predict_joint_patient(
    model, loaded['observations'], coverage=coverage,
    endpoint_name=endpoint_name, preprocessing=preprocessing,
)
```

`access_ledger` is mandatory and must be the **complete original training-loader
log**, not the selected patient's subset. Its canonical digest must match
`training_metadata.plan.bindings.payload_access_ledger_sha256`; the plan itself must
match `contract_sha256`, and its model contract must equal the loaded model's exact
semantic contract (including optional STAIG adapter contract). Assignments, registry
and preprocessing hashes must match the frozen checkpoint bindings.

Before **any data-root/payload resolve, hash, or open**, the loader checks all
requested rows and the entire supplied ledger. The prediction manifest has a strict
whitelist; response/labels, strata, arbitrary provenance blobs, post/followup data,
held-out test/external and hospital records are refused. Every record must be the
same known baseline patient with a distinct record/sample, and match the ledger's
**unique record_id/source_id/split/file hash** entry. The payload path must also be
the frozen path. All resolved paths are checked before the first payload read.

After each allowed read, raw **feature keys/order must exactly equal the frozen
selected feature axis**. Unit IDs/order must equal the frozen selected unit axis,
or an explicitly requested `max_units` fixed prefix (positive and no larger than
the frozen budget). No record or unit is silently dropped or replaced. If projecting
to the frozen registry leaves fewer than two known features, or any all-missing
known-feature unit, the request fails instead of shrinking the patient. Unknown
feature projection is explicitly reported, while the raw axis remains frozen.

Scaling is the same existing training-loader transformation:
`where(mask, (x - frozen_means) / frozen_scales, 0).astype(float32)`.
No vocabulary/statistic is fitted, and neither supplied preprocessing nor the
original ledger is modified. Any source-specific adapter transform must already
have happened upstream and be declared in the frozen preprocessing.

Returns:
- `observations`: the loaded, label-free baseline dictionaries accepted by prediction;
- `access_ledger`: a new baseline-read receipt with purpose
  `frozen_baseline_inference_no_fit_no_labels` (no outcome labels);
- `feature_coverage`: raw/model feature axes and counts, frozen/loaded unit counts,
  explicit fixed-prefix selection;
- `preprocessing_sha256`, `frozen_access_ledger_sha256`,
  `statistical_fit_performed=False`, and a provenance limitation notice.

The access ledger verifies consistency with caller-supplied checkpoint-bound
records. It is **not independent biological-patient identity authentication**, and
public development predictions are not prospective/external clinical validation.

### Source feature IDs for optional STAIG

When the underlying payload really contains `source_feature_keys`, the root
`joint_data._read_observation` reader returns that aligned original source axis.
The prediction loader copies only the selected columns into
`block.metadata['staig_source_feature_keys']`. Canonical registry keys are **never
substituted** as invented original source IDs. When the payload lacks the source
axis, that metadata field remains absent; the adapter decides eligibility/fallback.
The loader also sets `staig_preprocessing_sha256=digest(preprocessing)` and retains
the original `preprocessing_sha256` binding.

## Optional STAIG execution status and untrained-projection protection

Prediction calls `JointBCModel.forward_context`, **not**
`model.virtual.forward_patient` directly. With an adapter configured, this public
model method computes adapter context for every block and injects the contexts
into the same shared virtual/core model. BC-only behavior stays on its original
route. Inference imports no optional STAIG package by itself.

The additional root `staig_fusion` result includes `configured`, `actual_mode`,
`used_block_count`, `total_blocks`, and ordered `blocks` with record/source identity:

- `bc_only`: no adapter configured;
- `bc_fallback`: adapter configured, none of these blocks actually fused;
- `mixed_fused_and_bc_fallback`: only some input blocks fused;
- `staig_fused`: every input block actually fused.

Per-block entries preserve actual `status='fused'` with `projection_status`, source
panel names and unit-axis hash, or `status='not_fused'` with an explicit reason
(e.g. no coordinates, missing source IDs, incomplete panel, or untrained native
net). **Configured, used and trained are distinct facts**; no configured/trained
mode flag is treated as proof that the adapter was used for a specific input.
Fallback predictions are labelled BC fallback, never silently described as
STAIG-enhanced.

**Fail closed for an actually fused but untrained downstream projection:** its
block-level domains and B expression are unavailable even if ordinary A/B coverage
is present. If any baseline block is affected, the patient response and patient
expression distribution are unavailable without dropping the affected block or
falling back to baseline probabilities. Candidate comparison keeps all candidates
but withholds all probabilities/rankings if actual inference support fails. A
legitimate `not_fused` BC fallback may still use ordinary BC task coverage and is
explicitly recorded as such. Comparison candidate rows preserve actual fusion
status when executed.

Inference preserves Torch, Python and NumPy RNG states, even if an optional graph
dependency consumes randomness, and restores all original submodule train/eval
flags on success/failure. No adapter fit or optimizer is called.

### Added synthetic verification scope

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=/home/yat/BC_model/src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_joint_inference.py tests/test_joint_prediction_data.py
```

Loader tests use only generated temporary NPZs and fabricated frozen metadata,
including tampered ledger/file hashes/axes and before-IO rejection guards. Fusion
routing/projection tests reuse the real local STAIGNet **source implementation**,
with an explicitly synthetic graph and source-contract fixture, and fabricated
training-state declarations. They run **no pretraining/optimizer** and do **not**
claim full native-graph/native-training or real-data integration was verified.
The root's separately authorized native/pilot checks are outside these tests.
