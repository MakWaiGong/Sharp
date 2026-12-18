# Optional native STAIG + joint BC (research development only)

This additive integration does not alter the existing `staig_context.py`,
`staig_virtual_bridge.py`, preprocessing, core model, or virtual pipeline. It does
not claim biological/clinical validity. No training happens on import or restore.
BC-only is still the default, including restore, and does not import STAIG.

## APIs and environment

Use `/data/conda/miniconda3/envs/yat_bc/bin/python` and
`PYTHONPATH=/home/yat/BC_model/src:/home/yat/cross_platform/STAIG-main`.
Environment installation and real-data runs belong to the root agent, not this
module. Native API inspected in the local STAIG 2.0.0 source:

```python
from staig.model import STAIGNet
# x [N,F], edge_index [2,E], encoder z [N,hidden_dim], projection h [N,hidden_dim]
net = STAIGNet(in_dim=50, hidden_dim=64, proj_dim=64, n_layers=1, activation="prelu")
z, h = net(x, edge_index)
from staig.graph import spatial_neighbors
from staig.augment import EdgeSampler, drop_features
from staig.loss import GraphStructure, neighbor_contrastive_loss
```

Native dependency declaration: numpy>=1.24, scipy>=1.10, pandas>=2.0,
scikit-learn>=1.3, scanpy>=1.9.6, scikit-misc>=0.3, anndata>=0.10,
torch>=2.1, tqdm>=4.65, pyyaml>=6.0, matplotlib>=3.7, h5py>=3.8,
umap-learn>=0.5.3, requests>=2.31. Image/R/clustering extras are not used.
Imports are lazy and fail explicitly if dependencies are missing.

```python
from bc_model.joint_staig import JointSTAIGAdapter, fit_joint_staig
from bc_model.joint_model import JointBCModel
from bc_model.joint_training import train_joint, load_joint_checkpoint

adapter = JointSTAIGAdapter(
    feature_names=common_rna_panel,              # ordered canonical RNA:... keys
    preprocessing_sha256=preprocessing_digest,  # same frozen train-fit transform
    d_model=config.d_model,
    net_config={"hidden_dim": 64, "proj_dim": 64, "n_layers": 1, "activation": "prelu"},
    n_neighbors=5,
)
model = JointBCModel(config, registry, condition_names=conditions,
                     response_endpoint_names=endpoints, staig_adapter=adapter)
pretrain_contract = fit_joint_staig(model, approved_train_bundle, steps=8, seed=17)
result = train_joint(model, approved_train_bundle, validation_data=validation_bundle,
                     output_dir=new_exclusive_output, epochs=32,
                     max_optimizer_steps=32, seed=17)
restored, metadata = load_joint_checkpoint(result["checkpoint"], trust_checkpoint=True)
```

The values above describe a proposed budget, not a completed training run.
Joint step count also depends on available events and epochs. Root must record
actual successful steps and resource declarations. The STAIG pretrain budget is
independent of the joint optimizer budget. Native pretrain is CPU-only initially.
The factory allowlist contains only `staig.model.STAIGNet` and its five original
constructor fields: `in_dim`, `hidden_dim`, `proj_dim`, `n_layers`, `activation`.
Checkpoint content cannot request an arbitrary class import or constructor.

## Input identity and qualification

Root must prepare one fixed common RNA panel (current prechecked pilot: 50 genes) with unique original
source fields and real unit IDs, then supply **identical input arrays and split
membership** to BC-only and STAIG+BC comparisons. STAIG may select the declared
subpanel from the complete BC registry, but may not see any gene absent from BC.

ObservationBlock.x is already transformed with the frozen train-fit statistics;
there is no second HVG selection, normalization, PCA, or standardization fit.
Every qualified block carries:

- `feature_ids` bound to the frozen model registry and
  `metadata.selected_canonical_keys` in exactly the same column order.
- `metadata.staig_source_feature_keys`: one unique nonempty ORIGINAL source
  feature key per current block column. These are not invented canonical aliases.
- `metadata.staig_preprocessing_sha256`: the shared train-fit transform digest.
- `metadata.unit_ids`: unique real string IDs in exact row order.
- Measured real `pos` and explicit physical `group_ids` in that same row order.

The adapter checks IDs, feature order, complete measurement, preprocessing SHA,
finite coordinates, and source-key uniqueness before fusion. Non-RNA, missing
coordinates/groups, absent or nonunique IDs/source fields, absent/incompletely
measured panel, or preprocessing mismatch returns explicit `not_fused` with a
reason, retaining BC-only numerical inference. It never invents coordinates,
unit IDs, or zero-filled missing panel genes. Provenance assertions still require
root's preparation audit: string/shape checks alone cannot prove source honesty.

## Reconstruction leakage invariant

`forward_reconstruction` first calls `masked_view`. Only this masked x and its
visible mask enter the STAIG network, via the same clean masked block used by
`virtual.core(masked_block, unit_context=context)`. The original measurement
**mask** is passed separately only to determine complete source-panel eligibility.
Original unmasked x, priors, targets, or cached unmasked embeddings never enter
the adapter. Hidden values are explicitly replaced with zero according to the
visible mask, not interpreted as measured missing-panel expression. Context is
recomputed on every A forward.

B/C take baseline blocks only, and inject contexts in matching block/row order
through existing `STAIGVirtualBCModel.forward_patient(..., unit_contexts=...)`.
There is exactly one `model.virtual` object; A/B/C share its core parameters.
The legacy wrapper is unchanged.

## Native fit and frozen downstream policy

`fit_joint_staig` rechecks the approved loaded train bundle using the same strict
joint bundle guard; test/external and sealed hospital identities are rejected.
There is no dataset IO or validation parameter. Each step consumes one eligible
train observation. The official spatial graph builder receives real group IDs;
all graph edges are checked for same-group endpoints. Contrastive negatives use
native `mask_mode="batch"`, so they also remain within physical groups. Record
selection is seeded **source-balanced** round-robin, then seeded record cycling
inside each source. A source with 25 records cannot suppress a source with one
record; when steps >= eligible sources, every source gets at least one step.
Only actually consumed record/source IDs are listed as fitted; eligible source
IDs, per-source successful exposures and per-step record/source events are retained. The function calls actual `STAIGNet`, `EdgeSampler`,
`drop_features`, `GraphStructure`, and `neighbor_contrastive_loss(variant="full")`.
The fit seed controls fresh native-network initialization and augmentation.

After successful pretraining, native net parameters are frozen and the net stays
in eval mode even when the joint model enters train mode. A bias-free downstream
projection remains trainable in the existing single whole-JointBCModel AdamW.
Only successful optimizer steps with finite nonzero projection gradient increment
`projection_consumed_steps`. Native pretraining alone does **not** make the
projection trained. Validation only infers; it cannot fit or update net, BC,
projection parameters, fit ledgers, or coverage. Validation records/patients/
isolation IDs overlapping native pretraining are explicitly rejected.

## Contract, coverage and checkpoints

Enabled checkpoints contain both native network and projection tensors. The
fusion contract records ordered feature names/count, native constructor config,
preprocessing SHA, local STAIG source version and per-file SHA, train record/
source/patient/isolation IDs and source-balanced exposure events, unit hashes, per-record graph/input/position/group hashes,
feature-mask policy, successful pretrain steps/loss history, frozen status,
projection consumed steps, and native parameter SHA. Fusion coverage records
fallback reasons by observation and projection training status. Loading validates
source hash, constructor allowlist, complete semantic contract, tensor shapes,
native parameter SHA, and coverage consistency.

Disabled `get_extra_state()` retains its original exact structure: no new null
field is inserted. Old BC-only state_dicts/checkpoints remain strictly loadable.
Root's existing inference/CLI restore entrypoints must opt into this helper for
enabled checkpoints; this implementation does not edit CLI or inference files.
All trainer output directories must be new; JSON uses exclusive creation and
checkpoint files use `xb`. Do not overwrite earlier BC-only checkpoints.

## Tests and verification boundary

Contract tests use **synthetic data**, loading the actual local model.py encoder
without package imports and substituting a tiny test graph builder. They are
explicitly **NOTrealSTAIG integration**: no fake encoder is substituted, but these
tests do not establish that native graph/fit or real-data training ran.

```sh
PYTHONPATH=/home/yat/BC_model/src /data/conda/miniconda3/envs/yat_bc/bin/python \
  -m pytest tests/test_joint_training.py tests/test_joint_staig.py -k 'not native_fit' -q
```

After root prepares dependencies, the separately selectable synthetic native
integration test exercises actual graph + native contrastive fit + joint update
+ strict save/reload. Missing dependencies produce a failure, not a skip:

```sh
PYTHONPATH=/home/yat/BC_model/src:/home/yat/cross_platform/STAIG-main \
  /data/conda/miniconda3/envs/yat_bc/bin/python -m pytest \
  tests/test_joint_staig.py -k native_fit -q
```

No real-data training, test split, external cohort, or hospital payload is used by
these tests. Passing synthetic tests is not evidence of completed real fitting.

## Current integration scope

The currently eligible real-data spatial RNA studies (HCC, TNBC, BRAF, GSE302)
are all Visium. Describe subsequent runs as a **multi-source Visium integration
pilot**, not validated cross-platform performance. Inputs, splits, and shared BC
initial weights must match the BC-only comparison; root owns preparation and
verifies the shared-weight equality. Adapter construction happens before the
joint constructor, which does not reset existing BC parameters for fusion.

On the prepared yat_bc environment, the explicitly selected native synthetic
test passed: four synthetic sources, eight native pretrain steps (two per source),
actual native parameter change, frozen net through joint training, real projection
update, strict reload, and validation with unchanged net/BC/projection/fit ledger.
This is integration evidence on synthetic data, not a real-data performance run.
