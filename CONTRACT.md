# BC model v0.1 — frozen engineering contract

Status: first runnable research prototype, NOT validated therapeutic/biological performance. Final project root: `/home/yat/BC_model`; initial staging was `/data/yat/BC/bc_model`. Raw datasets, existing `*_input` packages, root audit files, and download processes are read-only/out of scope. Remote tools only (`rw_*`); local mirror writes do NOT affect the server.

Runtime: `/data/conda/miniconda3/envs/cell2location/bin/python`; PyTorch/numpy/scipy/pandas/h5py/anndata installed, pytest absent. Run standard-library unittest using `PYTHONPATH=src .../python -m unittest discover -s tests -v`. No package installs without lead coordination. Use CPU small tests; set torch threads=2 for tests/smokes.

## Ownership
- Lead: this contract, schemas.py, model.py, data/, training.py, cli.py, configs/, README/packaging/artifacts.
- Backbone implementer: encoders.py, backbone.py only.
- Heads/losses implementer: heads.py, losses.py only.
- Math QA: tests/test_math_contract.py and tests/test_gradients.py.
- Data QA: tests/test_data_contract.py and tests/test_cli.py.
No agent edits another scope or changes frozen APIs independently. Notify lead about discrepancies. Team board workflow: list -> get -> claim at current revision -> work -> complete with evidence. Teammates can take another ready scoped task after finishing; lead sends messages to trigger idle agents.

## Schema (defined in src/bc_model/schemas.py)

`ModelConfig` dataclass (defaults are engineering choices, not biological constants):
- n_features=2048 (canonical feature vocabulary length)
- n_cell_types=5, n_phenotypes=4, d_model=32, n_regions=4
- n_layers_base=2, n_layers_transition=2, n_conditions=3
- n_programs=4, n_spatial_stats=3, n_response_endpoints=2, n_comm=6
- n_distribution_points=16, n_assays=16, n_unit_types=4, u_dim=8
- k_neighbors=4, max_distance=None, tau=1.0, dropout=0.0
- use_pi_branch=True, feature_chunk_size=512

`ObservationBlock` dataclass:
- x: float Tensor [N,F], already explicitly transformed according to metadata; RNA/protein/precomputed image-feature block (not raw image pixels).
- feature_ids: long Tensor [F], unique canonical IDs within [0,config.n_features).
- feature_mask: bool Tensor [F] or [N,F]. True=measured, INCLUDING observed zero. False values may be arbitrary/NaN and must have zero effect. At least one measured feature per observation; all-missing observations invalid.
- pos: optional float Tensor [N,2]. Must be real coordinates; no UMAP substitution.
- group_ids: optional long Tensor [N], default all zero. Separate spatial scopes (FOV/core/slide). Unit and region messages NEVER cross groups.
- sample_id='sample', patient_id='patient', assay_id=0, unit_id=0, modality='rna' (rna|protein|image_embedding).
- pi_prior: optional float Tensor [N,K]. pi_valid optional bool Tensor [N], default true for all rows if prior exists. Valid rows finite/nonnegative/sum1; invalid rows ignored and may be zero/NaN. No pi -> bypass H, not fill uniform/zero proportions.
- pi_confidence: optional float Tensor [N] in [0,1]; absent means valid-gate only, NOT a claim of calibrated confidence. pi_source='unavailable', pi_kind='unavailable' describe provenance.
- u: optional float Tensor [N,config.u_dim]; precomputed fixed spatial features, not fixed external region labels.
- lr_prior: optional float Tensor [N,K,K], already validated baseline LR compatibility summary. lr_valid optional bool Tensor [N] or [N,K,K]. Never derive type-specific expression or LR prior from pi alone.
- condition_id=-1 (unknown; ID 0 is a legitimate known category). horizon=0.0, horizon_known=False. transition_mode='disabled'|'cohort'|'drug'. drug mode requires known condition; cohort mode explicitly predicts observed-cohort temporal state, not a specific drug effect.
- endpoint_id=0. density_enabled=False. target_area=None or positive float; counts prediction only when density_enabled and target_area known, area is for the specified sampled ROI, not whole tumor.
- targets: dict[str,Tensor], target_masks: dict[str,bool|Tensor]. Explicit false masks override target presence; missing target means no loss.
- metadata: dict; provenance, feature names, unit/coordinate units, label source, follow-up comparability.
Methods: `.validate(config=None) -> self` raises ValueError for inconsistent input; `.to(device) -> new ObservationBlock` recursively moves tensors, `.n_obs` and `.n_features` properties. Targets are NEVER read inside encoders/backbone/heads.

`StageOutput` dataclass:
- z: [N,D], h: optional [N,K,D], s: optional [N,R]
- pooled: [D] (group-balanced block representation)
- edge_index: long [2,E] (source,destination)
- region_tokens: optional [B,R,D], region_mass optional [B,R], region_graph optional [B,R,R]
- group_values: long [B]
- layer_assignments: list of [N,R] (one per layer; recomputed, not reused final labels)
- spatial_enabled: bool

## Public APIs

`FeatureEncoder(config)` in encoders.py: `.forward(block) -> Tensor[N,D]`. Order-invariant masked aggregation over canonical feature identities and assay-specific value encoders; use a distinct value encoder for rna/protein/image_embedding. Feature ID vocabulary is namespaced upstream. Avoid N*F*D full allocation using feature chunks. Missing u/pi must not invent observations.

`build_spatial_graph(pos, group_ids=None, k=4, max_distance=None)` in data/graphs.py -> long Tensor[2,E], symmetric no-self sparse edges; empty for pos=None. Group boundaries strict. No dependency on outcomes or conditions.

`HierarchicalBackbone(config)` in backbone.py: `.forward(block) -> {'baseline': StageOutput, 'conditional': StageOutput|None}`.
- Base and transition are separate parameter stacks.
- a=0 baseline is exactly independent of condition_id/horizon/mode. a=1 uses condition/horizon with availability masks; cohort permits unknown drug but is explicitly nonspecific. disabled -> conditional None.
- Missing pos: produce nonspatial z/pool, s and region outputs None; no fabricated physical domains.
- Recompute learned S=softmax(F_part(Z,U,A)/tau) each layer. Soft S participates differentiably in region pooling, S^T A S graph, gated region interaction and backflow; argmax only for reporting.
- Per group independently: type optional interaction -> type-to-unit -> sparse unit spatial interaction -> soft region pooling -> region graph -> region-to-unit -> optional backflow into type nodes -> residual FFNs. No cross-group z interaction even though a patient pool may later combine groups.
- H nodes are latent type/state slots, NOT located single cells. Activate per valid pi row with provenance. Invalid pi rows contribute zero through the H branch; absent pi gives h=None. LR mask distinct from zero LR values.
- All heads must work without H. Empty region masses and one-node/empty-edge graphs must stay finite.

`TaskHeads(config)` in heads.py:
`.forward(base, conditional, block) -> dict[str,Tensor|None]` with exact keys:
- region_probs: base.s (None with noP)
- phenotype_logits [N,n_phenotypes]
- composition_base [N,K], softmax, auxiliary prediction (not a truth/pi-provider)
- post_composition [K], softmax, only with conditional state
- post_density [K], softplus, only conditional + density_enabled
- post_counts [K] = post_density * target_area, else None
- post_programs [n_programs], only conditional
- post_distribution [n_distribution_points,n_programs], only conditional; first prototype uses fixed program descriptor space, not reconstructed post coordinates
- post_spatial [n_spatial_stats], only conditional + real P
- response_logit scalar, from predicted conditional+baseline or explicit baseline fallback; endpoint-specific heads indexed by endpoint_id, never observed post input
- communication_delta [n_comm], only conditional + valid pi AND LR prior. Computational score change, not true signaling.
Also expose `.response_from_pooled(base_pooled, conditional_pooled, block) -> scalar` so lead can pool baseline blocks per patient and call response once.

`BCModel(config)` in model.py (lead): validate inputs -> backbone -> heads; return flat output dict above plus `'baseline'`, `'conditional'` StageOutputs. `.forward_patient(blocks)` processes multiple baseline blocks for exactly one patient, checks endpoint/condition consistency, pools representations once for response, returns block outputs and one patient response; no multiple clinical labels treated as independent cells.

`compute_losses(pred, block, weights=None)` in losses.py -> `{'total': scalarTensor, 'components':dict[str,scalarTensor], 'active_tasks':list[str]}`.
Targets exact keys: region_labels [N] (arbitrary partition IDs, -1 missing); phenotype [N] long; composition_base [N,K]; post_composition [K]; post_density [K]; post_counts [K]; post_programs [P]; post_distribution [M,P]; post_spatial [S]; response scalar 0/1; communication_delta [C]. Masks use SAME target keys and can be row/dimension masks.
- No target/mask-false -> no supervised loss for that target. Invalid/NaN masked target values must not leak into computations.
- region_labels supervision must be permutation-invariant co-membership pair loss (not CE tying arbitrary slots to semantic labels). Named classes use phenotype_logits.
- Automatic regularizers on spatial S only: smoothness on true within-group edges, entropy, weak non-collapse occupancy. Default weights region_smooth=.1, region_entropy=.01, region_occupancy=.05; can be explicitly 0 to disable. Other active supervised weights default1. Weight keys equal component names, target loss components use target keys.
- Distribution MMD in fixed program space; composition KL/MSE with appropriate masks; numeric heads regression; response binary BCE per endpoint/patient.
- Baseline composition auxiliary supervision excludes rows where the same pi is fed as prior (conservative anti-copy guard); use none/invalid-prior samples for this head's supervised test.
- No enabled losses at all -> differentiable zero connected to model output, not a detached constant. Density/comm loss only if respective output enabled. Normalize active supervised tasks so missing labels don't inflate loss. No pseudo biological labels for real smokes.

## Lead data/CLI API (implement concurrently)
`make_synthetic(config, seed=0, n_units=32, n_post=24, with_pi=True, spatial=True, condition_id=0, patient_id='synthetic')` in data/synthetic.py -> ObservationBlock; clearly marked synthetic targets; allheads valid on synthetic density/area/LR data. with_pi=False disables LR/comm; cell-type supervision remains. Distinct patient IDs for split tests.
`load_h5ad_block(path, sample_id=None, max_units=128, max_genes=128, seed=0, layer='counts', use_pi=False)` in data/h5ad.py -> (ObservationBlock, metadata dict). Select one actual sample, never concatenate unrelated slices; read sparse selected rows/columns, record exact selected IDs. Default real unknown condition=-1 transition disabled, no fake clinical targets. `layer=None` means use stored X as provided-expression with no guessed re-normalization; layer='counts' permits nonnegative-count library log normalization. Clinical targets absent unless explicit verified labels supplied. Feature IDs locally0..F-1 for smoke with recorded vocabulary, not a cross-dataset registry claim.

CLI commands:
`python -m bc_model.cli smoke --output <new-or-owned-artifacts-dir> --steps 5 --seed 7 --device cpu`
`python -m bc_model.cli smoke --input <BRAF_h5ad> --sample primary --max-units 64 --max-genes 128 --output <artifacts-dir> --steps 3`
`python -m bc_model.cli evaluate --checkpoint <run/checkpoint.pt> --output <result.json>` (saved synthetic/BRAF smoke specification, no new clinical claims).
Artifacts: resolved config, input provenance/vocabulary, metrics.json, checkpoint.pt (state dict + config + optimizer + rng/smoke spec). No writes outside bc_model except system temp used by libraries. Basic packaging uses PYTHONPATH=src; no need editable install.

## Required proof and honest limits
Tests and synthetic loss descent demonstrate tensor/gradient/mask/serialization correctness only. A real BRAF smoke uses measured data and q05 prior only if requested, unknown treatment and response disabled. First-generation supported input contract != every raw dataset has a native reader or each task has labels. Protein and precomputed-image blocks may exercise encoders; raw image tiling, STAIG training/frozen checkpoint provider, end-to-end external deconvolution and causal treatment identification are out of v0.1 and must be explicitly documented, not silently fabricated.

## Clarifications frozen after initial dispatch
- StageOutput.region_graph is the diagnostic **raw per-group S^T A S, including diagonal**. Internal region message passing separately removes diagonal, masks tiny masses and normalizes.
- layer_assignments has one S used in messages per layer. StageOutput.s is an extra final readout from final z; its region_mass/region_tokens/region_graph are computed with that same s and final z. Final readout may reuse the stage's last partition head. pooled is equal-weight mean of group means of final z.
- Loader metadata keys: input_path, source_layer, transform, selected_obs_names, selected_spot_ids, selected_gene_ids (original var_names), gene_symbols, sample_id, patient_id, patient_mapping_verified, source_size_bytes, source_mtime_ns, pi_cell_types, selection_seed. Multiple samples and sample_id=None is an error; single-sample file may omit it. Sample rows are seeded then sorted; first max_genes selected deterministically and vocabulary recorded. This is a smoke slice, not an outcome-driven gene selection protocol.
- **Normalization correction:** counts loader computes library size over ALL source feature columns for the selected rows, then selects genes and computes log1p(CP10k). Do not normalize by only the truncated smoke gene panel. Sparse source reading must remain bounded; no whole-matrix dense conversion. layer=None uses stored X unchanged. Real clinical targets/conditions are disabled unless an explicit verified adapter populates them.
- Communication head may use evidence masks without requiring h to be non-None (allows disabling the pi message branch in an ablation), but requires compatible valid pi and LR input evidence. Same-source pi auxiliary targets are excluded on prior-fed rows.

## v0.1 integration additions
- `load_h5ad_block(..., registry=None, canonical_column='canonical_gene_id', namespace='RNA')`: without registry, IDs are explicitly `local_smoke_only`; with a frozen training `FeatureRegistry`, selected features are encoded globally and vocabulary reference/hash recorded. `canonical_column` must be an explicit disambiguated ID column. Unknown/missing/duplicate selected canonical IDs fail, no automatic alias mapping. Validation covers only the selected feature subset, not the entire source feature axis. A `PROBE:` key never becomes an RNA gene without the panel mapping.
- For counts, any explicit per-gene/per-row measurement mask applies to all source genes before computing library totals; unmeasured values cannot change normalized measurements even if they are NaN or large. Consecutive source scopes are keyed as tuples, not delimiter-joined strings. `pi_valid` accepts actual booleans or numeric 0/1, never text truthiness.
- Patient aggregation: `BCModel.forward_patient` requires nonempty matching patient IDs, unique sample IDs, consistent endpoint/condition/mode/horizon, and metadata `input_phase='baseline'`; it emits one patient response logit. `compute_patient_response_loss` accepts one binary scalar per patient. Caller must independently establish patient mapping, phase, reference/STAIG/preprocessing provenance and split hygiene; the flag is not a clinical authenticity proof.
- CLI `--layer X` reads stored H5AD X unchanged when counts layer does not exist; the default counts path uses full measured-source library before feature subsetting. Real H5AD smoke does not load clinical targets or report a clinical probability.
- Registry-bound `BCModel`: configure `ModelConfig.feature_registry_sha256` and pass the actual `FeatureRegistry` to the constructor. The forward path checks its hash/size against the block provenance and re-encodes selected canonical keys to verify `feature_ids`. A block marked `frozen_train_registry` is rejected by an unbound model. Multi-block patient aggregation rejects `local_smoke_only` inputs unless a shared registry is used. These checks protect identity consistency, but do not prove biological canonical mapping or train/test provenance.
- Checkpoint security: `evaluate` requires `--trust-checkpoint`, or `evaluate_checkpoint(..., trusted=True)`, and rejects legacy/non-ZIP containers. This is a human trust declaration and container check, not authentication or proof that a malicious file is safe. The currently installed PyTorch 2.5.1 is affected by CVE-2025-32434 even with `weights_only=True`; only load self-produced/trusted checkpoints. Smoke reloads the checkpoint it just generated. No silent environment upgrade is performed.
