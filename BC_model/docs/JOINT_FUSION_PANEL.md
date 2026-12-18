# 归档｜旧版跨来源手工基因面板

> 下文为历史运行记录。原命令已不再默认执行；工程复现需单独授权并显式选择 --legacy-replay。现行定义与结果见[科学任务协议](TASK_PROTOCOL.md)和[统一评测](BENCHMARK_RESULTS.md)。


## Scope and scientific interpretation

`tools/prepare_joint_fusion_panel.py` creates **only a new, exclusively created**
`/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/prepared/fusion_panel_v1`.
It does not modify old prepared data, plans, pilot output, source data, or existing
scripts. It does not train, fit statistics, read predictions/test results, or
access hospital payloads. This is a static data-budget-preserving preparation.

`RNA:JOINT_SYMBOL_V1:<percent-encoded exact symbol>` means **exclusive original
annotation symbol sharing**: unique, exact, source-declared gene symbols are
shared under an explicit research assumption. It is **not independently verified
full HGNC harmonization**, does not assert reference/build equivalence, and always
records `reference_verified: false`. A local mapping snapshot may be consulted
to veto known ambiguity; that does not promote the snapshot to verified status.

The candidate list is the ordered union of the following lists, deduplicated by
exact string in this order (54 candidates). No expression, HVG, labels, variance,
source performance, or clinical outcome selects a candidate.

- Immune36: NKG7 GNLY PRF1 GZMB GZMH CTSW STAT1 IRF1 ISG15 IFIT1 CXCL9 CXCL10 B2M HLA-A HLA-B HLA-C TAP1 TAP2 CD3D CD3E TRAC CD247 CD8A CD8B PDCD1 LAG3 TIGIT HAVCR2 CTLA4 TOX LST1 TYROBP FCER1G S100A8 S100A9 CTSS
- Fixed HCC32: EPCAM KRT8 KRT19 ALB AFP GPC3 CD3D CD3E CD4 CD8A TRAC CD68 CD163 MS4A1 NKG7 GNLY IFNG CXCL9 CXCL10 GZMB PDCD1 CD274 CTLA4 LAG3 HAVCR2 TIGIT FOXP3 MKI67 VIM COL1A1 ACTA2 PECAM1

## Source contracts

| Source | Exact original gene annotation | Row identity and values |
| --- | --- | --- |
| HCC Zenodo | source cache H5AD `var/_index` | existing sample + unit IDs to original CSR rows; declared log1p applied once from source X |
| TNBC Zenodo | each original matrix single-column features TSV | original barcodes in existing unit order; magic-byte-safe TAR/MTX stream; log1p source integer counts |
| BRAF | original input H5AD `var/gene_symbol`, retaining original `feature_id` | sample + unit identity to avoid repeated barcode across sample; existing input X preserved, no second log |
| GSE246613 | original H5AD `var/gene_symbol` | existing unit IDs to original CSR rows only; declared source X scale preserved |
| GSE302960 | original selected GSM9114808 features TSV column 2, Gene Expression only | exactly the old selected 100 barcodes; stream original MTX; log1p original integer counts |
| GSE249568 | original exact whole `ID_REF` in `roi.npz/feature_original_ids` | existing unit IDs to `sample_ids`, preserve unknown processed scale; compound IDs never split |
| HNSCC | **PROBE**, not genes | byte-for-byte copy, no gene panel / STAIG claim |
| TONIC | **PROTEIN**, not genes | byte-for-byte copy, no gene panel / STAIG claim |

Duplicate exact symbols are excluded, never summed. Ambiguous original IDs and
BRAF raw name/ID or one-to-many HGNC-target conflicts are excluded. `mapping_status`
alone is not evidence. Every retained feature records source, matrix, member,
original feature index, matrix column index, raw ID, raw name, and mapping basis.
Missing genes are absent columns, not fabricated measured zeros. Sparse zeros in
an actually present measured gene column remain true measured zeros. Existing
nontrivial masks are not guessed: extraction fails closed if a new mask cannot
be derived honestly. Source-scale comparability remains a risk for a later,
strictly training-only scaler.

## Payload and fusion interface

All 458 original record IDs, order, patient/isolation identities, phases, labels,
B/C groups, source coverage, and relative payload paths are preserved. Original
`unit_ids`, order, real `pos`, `group_ids`, and non-feature extra arrays are copied
without semantic or byte changes. No cell/spot is replaced or expression-selected.
HCC patient 85567 cross-organ B exclusion and the GSE246613 26 true endpoints / 33
raw patient labels / Patient03 shared isolation remain the original declarations.
They are never recomputed from outcomes.

RNA payloads contain:

- `x[N,F]`: re-extracted original source values with the old adapter transform once;
- `feature_keys[F]`: ordered JOINT_SYMBOL keys for measured eligible candidates;
- `source_feature_keys[F]`: original-source-qualified raw ID keys,
  `RNA:<source_id>:<percent-encoded raw_id>`, exactly aligned with those columns;
- `feature_mask[F]`: actual measured candidate columns, not missing-gene padding;
- unchanged unit/coordinate/group/extra arrays.

`staig_panel.json.feature_keys` is the candidate-order **intersection across every
already-adapted RNA record with actual `pos`**. Native encoder experimentation is
statically eligible only at >=8 shared genes and no extraction errors.
`native_encoder_static_eligible` means a data contract precondition, **not that an
encoder was run or validated**. No-coordinate PCR cell and ROI records retain
source-specific candidate panels but do not enter STAIG. PROBE/PROTEIN are never
included in the intersection even if coordinates exist.

**BC and STAIG must use exactly the same shared panel keys for the fusion input.**
No additional 32-gene branch and no hidden genes are permitted. The downstream
loader must slice `source_feature_keys` using the identical feature selector and
put it into `block.metadata['staig_source_feature_keys']`; selected canonical keys
and registry validation bind the shared column order. A broader source-specific
candidate panel is merely cached availability, not permission for a hidden STAIG
branch. Do not truncate BC to its old first64 or a separately ordered source panel.

## Outputs and failure behavior

- `full_manifest.json`: copied record/task metadata, updated RNA paths' SHA and
  feature provenance, unchanged non-RNA SHA. Relative path tree includes
  `namespace_probe_v2/` exactly as before.
- `staig_panel.json`: ordered common keys, candidate lists, complete per-matrix
  available/missing/ambiguous audit, provenance, research assumptions, errors.
- `split_plan.json`: `joint_data.split_records` + `propose_splits(seed=20261208,
  large_min=20)`; original base and all 17 run assignments must be identical.
- `validation.json`: static identity, payload, hash, task-group, coverage, and split
  verification; no model results.

An existing output directory, role change, or split assignment change is a hard
stop. A source extraction failure remains recorded as `failed_no_training`, keeps
the original record and where possible its original payload, and prohibits native
encoder eligibility. It is never fixed by silently dropping records or replacing
the training set. The directory is not deleted or overwritten on failure.

## Commands

```bash
PYTHONDONTWRITEBYTECODE=1 /data/conda/miniconda3/envs/yat_bc/bin/python -m unittest discover -s /home/yat/BC_model/tests -p test_prepare_joint_fusion_panel.py -v
PYTHONDONTWRITEBYTECODE=1 /data/conda/miniconda3/envs/yat_bc/bin/python /home/yat/BC_model/tools/prepare_joint_fusion_panel.py --inspect-only
PYTHONDONTWRITEBYTECODE=1 /data/conda/miniconda3/envs/yat_bc/bin/python /home/yat/BC_model/tools/prepare_joint_fusion_panel.py
```

No packages are installed. TAR streaming and actual generation must use managed
background jobs with the requested 600000ms budget; collect job results rather
than kill at short polling timeouts. The separate synthetic parser tests cover
fixed ordering, exact/duplicate matching, raw identity provenance, BRAF conflicts,
sample-scoped CSR rows, magic-safe MTX, one-time transforms, path containment,
exclusive output creation, and all-run assignment comparison.

## Execution evidence

Actual generation completed successfully with `status: static_prepared`, zero
errors, 458 preserved records from 8 adapted sources, 68 re-extracted RNA payloads,
and 390 byte-identical non-RNA payloads. The final synthetic suite passed **17 tests** (0.259 seconds); no training was performed by this tool.

The final intersection has **50 genes across all 33 spatial RNA records**. HCC
has 50 eligible candidates and lacks exact HLA-A/HLA-B/HLA-C/CD8B; BRAF, GSE246613,
GSE302960 and all six TNBC matrices each have 54. GSE249568 has 47 and lacks exact
LST1/TYROBP/KRT8/ALB/AFP/GPC3/VIM; it has no coordinates and does not limit STAIG.
All retained symbols follow the fixed candidate order. Native-encoder *static
eligibility* is true, not a model validation claim.

BRAF original and input feature maps are byte-identical, 81,498,678 bytes each,
SHA256 `bd1e6ad047c5cef105105dc75068d07c872eba2fde8906b745a645af19fbd5fd`.
Known original one-to-many examples ENSG00000250413 (SLC2A9-AS1/SLC2A9-AS3) and
ENSG00000230417 (LINC00595/LINC00856) are not in the fixed candidates. The actual
candidate scan retains all original map rows and rejects multi-HGNC targets,
raw-ID/name conflicts, alias/previous status, and raw Ensembl/target mismatches.
The old HGNC reference snapshot was not located; its declaration is not upgraded
to verification. There are no such conflicts among the 54 retained BRAF candidates.

A separate post-generation read-only audit passed all 458 payload hashes and
record identities, checked every non-feature array's dtype/shape/bytes, all 390
non-RNA whole-file bytes, RNA source/canonical-key alignment, candidate ordering,
and every spatial record's coverage of the shared keys. Existing overlapping
source columns were exactly equal after the original declared transforms across
all six RNA sources. The complete new split-plan JSON equals the original JSON,
not just base + all 17 assignments; original manifest and plan hashes are unchanged.

| Artifact | SHA256 |
| --- | --- |
| full_manifest.json | 43abf7157ab696bb2ea3e2186a50829d7e346151c02dec119c16c3a9cfe9e049 |
| validation.json | a9d5d98cd95c4aa29d09804e8e663a9a689f5493d7c0a04413b084dd3e9121fe |
| staig_panel.json | 836db2dcdc94c621c955a3f2f0f76e7b1dab9162f59fc01135dd9905fd6cda10 |
| split_plan.json | bd52041773f638f50362069a9610c06e2ea2870866bf699fba9716c39d002f93 |

Old source manifest SHA256:
`b756c589ad7980b72ad6dbd98cd45323dbe56b9dfb3b62cba89b5c7af20121d7`.
