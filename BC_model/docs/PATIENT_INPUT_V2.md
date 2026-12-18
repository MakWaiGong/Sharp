# Patient input v2: explicit in-memory patient bags

This is **patient input orchestration**, not a new learned multimodal fusion model or an image encoder. Existing RNA/protein/image-embedding value encoders and the explicit probe encoder are reused. It opens no files, reads no labels, fits no transforms, trains nothing, infers no identity or clinical labels, and does not establish authorization. All source/patient/split/timepoint declarations require independent review before any payload is loaded. A forbidden declared split is rejected; this cannot identify secretly protected data or verify the truth of declarations.

## Public signatures

```python
@dataclass(frozen=True)
class PatientBlockInput:
    block: ObservationBlock
    source_id: str
    source_file: str
    transform_version: str
    patient_id: str | None
    timepoint: str | None
    input_phase: str  # baseline/on_treatment/post/unknown
    split: str        # train/development/validation; val normalized to validation
    isolation_key: str
    observation_unit: str  # cell/spot/aoi/roi/fov; patch for image_embedding only
    unit_ids: tuple[str, ...]  # source-global row identities, not categorical unit_id
    row_patients: tuple[str | None, ...]
    row_timepoints: tuple[str | None, ...]
    row_sources: tuple[str, ...]
    row_metadata: Mapping[str, Sequence] = field(default_factory=dict)
    typed_labels_available: bool = False

from_multimodal(data: MultimodalInput, registry: FeatureRegistry, *,
                sample_id: str, assay_id: int, unit_id: int, split: str,
                isolation_key: str, dtype=torch.float32) -> PatientBlockInput

build_patient_bags(inputs: Sequence[PatientBlockInput], registry: FeatureRegistry, *,
                   bag_size: int, n_bags: int, seed: int = 0,
                   task: str | None = None) -> PatientBags

validate_split_isolation(inputs: Sequence[PatientBlockInput]) -> None

@dataclass(frozen=True)
class PatientBags:
    patient_id: str | None
    split: str
    bags: tuple[ObservationBlock, ...]
    availability: dict
```

`from_multimodal` reuses existing `prepare_input` / `to_observation_block`. Prepared adapters can pass `PreparedBatch.data` and `.sample_id/.split/.isolation_key` explicitly (known patients also need an explicit nonempty isolation key at this new layer). Existing prepared adapters remain train-only; the new layer does not expand their access policy. Entirely unusable rows are dropped by the existing bridge, with surviving IDs recovered from `retained_row_indices`; an entirely unusable block raises instead of fabricating an observation. Float32 is explicit in this wrapper; use float64 to preserve the existing bridge default precision. Raw input values remain in metadata.

## Sampling and validation contract

- For [current research tasks](TASK_PROTOCOL.md) use `spatial_ecology`, `treatment_remodeling` or `remodeling_assisted_response`. With coordinates, each input spatial group becomes one bag in group-ID order. **All supplied rows** stay in their own field. If any group exceeds `bag_size` or their number exceeds `n_bags` per block, the call fails instead of subsampling. Upstream QC, completeness before the bridge, coordinate calibration and field boundaries must be audited separately. Do not split a field across input blocks.
- `task=None` is generic engineering sampling (`research_task_declared=False`), not a research task. Retired letter codes are rejected. Generic calls and nonspatial controls rank rows by SHA-256 of seed, identity/source/sample/unit IDs; successive disjoint chunks contain at most `bag_size` rows, with at most `n_bags` chunks **per input block**. No padding, replacement or duplicated cells. This path does not guarantee preserved neighborhoods.
- Output tensors and metadata are copied. Row masks, coordinates, spatial groups, pi prior/valid/confidence, LR prior/valid, u, observation IDs and declared row metadata are sliced together. Feature IDs and scalar categorical assay/unit IDs remain unchanged. `feature_mask` is always required, and pi/LR priors require explicit validity masks.
- The bridge's original values, reasons, presence, coordinates, spatial groups, reason details and record IDs are sliced using the original retained-row map. Output raw provenance is bag-local, `retained_row_indices` is rebased, and `original_row_indices` retains the input raw positions. Unrecognized block metadata is rejected, not heuristically sliced. Extra non-label row fields must be declared in `row_metadata` with exactly N rows; label/target/outcome/response/clinical keys are rejected there.
- Output `targets` and `target_masks` are empty. Regimen, condition, transition, endpoint, horizon, density and target-area settings are reset to neutral values. Supplied pi/LR/u remain declared input features; the caller must ensure these are truly baseline/label-independent and not derived from outcomes. The interface cannot detect mislabeled numerical leakage.
- Output `sample_id` is a stable JSON encoding of `[source_id, original_sample_id, bag_index]`, avoiding same-name cross-source collisions. `metadata['patient_input_v2']` retains `original_sample_id`, `parent_sample_id`, selected indices, unit IDs and source/timepoint/split/isolation declarations.
- A patient call accepts one patient, split, and (for multiple blocks) one **explicit non-None timepoint and phase**. Multiple sources/modalities are not automatically paired, registered or co-spatial merely because these strings match. Different timepoints must be separate calls; this interface does not implement target-side pairing.
- The full Chinese name is also accepted for each research task. All require a known patient, timepoint and **baseline only**. Known sealed hospital/derivative and NeoTRIP aliases are rejected even for generic encoding. For multi-block spatial inputs explicitly supply source-global `spatial_group_labels`; repeated names within a source/modality cannot be treated as independent fields. Unknown patients with an explicit isolation key or a standalone non-baseline block are only for generic encoding. The lexical exclusions are not identity verification. This gate does not validate the treatment plan, pair a follow-up target, fit a remodeling model or verify cross-fitting.
- IDs must be unique per block and per source/modality across blocks. The same physical unit may be declared in different modalities, but this does not imply alignment. Raw images and patient summary units are rejected; finite embedding vectors must use the independent `IMAGE_EMBEDDING:<encoder>:<dimension>` namespace, never RNA/probe/protein.
- Call `validate_split_isolation` on the **complete** training/development/validation declarations before separate patient calls. It rejects patient **or** isolation-key cross-split overlap, including unknown patients with reused isolation keys. `val` is normalized to `validation`; test/hold/protected declarations are unsupported. An omitted partition cannot be checked. Sampling does not replace partition governance.
- Missing coordinates are rejected for `spatial_ecology`. Other modes can supply nonspatial controls; coordinates without explicit group IDs are never accepted. `availability.sampling` distinguishes intact input groups from nonspatial samples for research tasks.

## Availability is not trained capability

`availability` contains `bag_count`, `row_counts`, per-bag `spatial_input_available`, `typed_input_available`, `lr_input_available`, and `trained_capability=False`.

Spatial requires coordinates and group IDs. Typed availability requires the explicit `typed_labels_available` declaration plus a valid pi prior; absent labels are never inferred from a prior or a model output. LR additionally requires spatial input and a valid LR mask. These flags describe input prerequisites only, not correct biological labels, registered spaces, complete task eligibility, successful forward execution, trained weights, validation, or clinically useful prediction. No clinical response label is inferred. Randomly initialized heads can emit finite numbers without having learned anything.

## Minimal reproducible synthetic example

```python
import torch
from bc_model.multimodal_input import Feature, prepare_input
from bc_model.feature_registry import FeatureRegistry
from bc_model.patient_input_v2 import from_multimodal, build_patient_bags
from bc_model.schemas import ModelConfig
from bc_model.probe_model import ProbeBCModel, ProbeJointBCModel

# Synthetic/example data only. Registry must be the frozen training registry in real use.
registry = FeatureRegistry.from_training_keys(['PROBE:panel-v1:p1'], 'example-v1')
data = prepare_input(
    source_id='example', source_file='in-memory', transform_version='identity-v1',
    modality='probe', unit='cell', scale='explicit-example-units',
    record_ids=['u0', 'u1', 'u2', 'u3', 'u4'],
    features=[Feature('PROBE:panel-v1:p1', 'p1')],
    values=[[0.], [1.], [2.], [3.], [4.]],
    reasons=[['observed']] * 5, record_present=[[True]] * 5,
    patient_id='example-patient', timepoint='t0', input_phase='baseline')
item = from_multimodal(data, registry, sample_id='sample-1', assay_id=0,
                       unit_id=0, split='train', isolation_key='example-isolation')
patient = build_patient_bags([item], registry, bag_size=2, n_bags=3, seed=7,
                             task='remodeling_assisted_response')  # nonspatial control input only
assert [b.n_obs for b in patient.bags] == [2, 2, 1]
config = ModelConfig(n_features=registry.n_features,
                     feature_registry_sha256=registry.sha256)
core = ProbeBCModel(config, registry).eval()  # RANDOM, untrained parameters
with torch.no_grad():
    per_bag = [core(b) for b in patient.bags]
    patient_output = core.forward_patient(patient.bags)

joint = ProbeJointBCModel(config, registry,
    condition_names=['c0', 'c1', 'c2'], response_endpoint_names=['e0', 'e1']).eval()
from dataclasses import replace
# Explicit fixed MODEL vocabulary binding, not clinical labels or patient outcomes.
# Do this after bag construction: the input interface does not infer model vocabularies.
bound = [replace(b, metadata={**b.metadata,
    'condition_names': list(joint.virtual.condition_names),
    'response_endpoint_names': list(joint.virtual.response_endpoint_names)})
    for b in patient.bags]
with torch.no_grad():
    context_output = joint.forward_context(bound)
# Engineering execution only. No prediction quality, training or target pairing is established.
```

Use ordinary `BCModel` / `JointBCModel` for compatible RNA/protein/image inputs; probe blocks require `ProbeBCModel` / `ProbeJointBCModel`. Generic blocks with unknown phase can run per-block reconstruction/encoding, **not** `forward_patient` or `forward_context` because those existing APIs require baseline.

`forward_patient` and the existing weak supervisor use equal-block means. Passing sub-bags therefore gives **equal-bag weighting**, not equal-original-biological-sample weighting. A larger original sample can contribute more bags, and a short last bag gets the same weight as a full one. Preserve `original_sample_id` when designing a separately validated aggregation policy; this module does not introduce a learned MIL/fusion head or claim that its sampling defines an unbiased clinical estimator.

For image embeddings, construct `ObservationBlock(modality='image_embedding', ...)` directly with explicit mask, registry IDs, and metadata `{'input_phase': ..., 'spatial_unit': 'patch'}` (or actual cell/ROI unit), then wrap it in `PatientBlockInput` with all row/source/time declarations. `build_patient_bags` attaches the validated frozen-registry binding metadata. `prepare_input` still only supports RNA/probe/protein; no raw-image encoder is introduced.

## Tests

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -q -p no:cacheprovider tests/test_patient_input_v2.py tests/test_multimodal_input_contract.py tests/test_prepared_multimodal.py tests/test_probe_model.py tests/test_probe_cli_contract.py tests/test_weak_supervision_contract.py
```

Tests use synthetic in-memory inputs. The standalone input check also defaults to synthetic inputs; prior public small-block checks require explicit historical replay. They cannot establish intact spatial neighborhoods or estimate clinical utility.
