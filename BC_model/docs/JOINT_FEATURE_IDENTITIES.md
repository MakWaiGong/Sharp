# Joint public feature identities: conservative static contract

## Scope

`bc_model.joint_features` provides pure identity diagnostics and an explicitly invoked,
append-only HNSCC namespace correction. It does **not** canonicalize/aggregate genes,
filter probes/controls, fit statistics, select features from values/labels, train a model,
read hospital/model evaluation results, or migrate existing model weights/registries.
The original public_v1 manifest, original NPZs, split_plan_v1 and pilot01 remain untouched.

RNA, PROTEIN and PROBE are distinct namespaces. The measurement modality `rna` in an
observation remains unchanged for GeoMx RNA assays; its feature identity namespace is
`PROBE`, not an RNA gene identity. Protein marker PD1/PDL1/LAG3 is not an RNA measurement.

## Source-local key and evidence contract

Keys are `NAMESPACE:source_id:urllib.parse.quote(raw_id, safe='')`. Decode with a bounded
three-way split and `unquote`, never `unquote_plus`; validate exact roundtrip. Preserve
raw IDs/version suffixes, original names, matrix member, raw row index and feature order.
A matrix-specific source_scope is mandatory. Source names or matching strings alone do
not prove equivalent biology, assembly or mapping. Never join different TNBC sample
matrices by symbol alone. Feature-map `source_row_index` is one-based; selected NPZ
indices are zero-based.

The `identity_decision(evidence)` input has `source_key`, `source_scope`, `raw_id`,
`raw_name`, `feature_type`, `mapping_status`, `raw_target_candidates`, `hgnc_candidates`,
`ensembl_candidates`, and `reference={mode,sha256,provenance}`. Candidate lists must
include **all original candidates**, not just IDs that survived a reference join.
This version supports `mode=none` or `mode=reference-declared` only. It rejects unsupported
snapshot-verified assertions. An exact unique candidate is diagnostic, not a shared token:
`merge_allowed=false`, `reference_verified=false`, `canonical_key=null` in every result.
Unknown, ambiguous, alias/previous-symbol, unmatched, probe and protein identities remain
source-local. No reference bytes are fetched or silently substituted by this API.

`validate_source_key` catches RNA-prefixed RTS identifiers and protein/probe feature-type
mismatches. `validate_identity_decision` prevents upgrading a diagnostic into merge or
reference-verification permission. This does not authenticate a malicious caller's
clinical or mapping evidence; the evidence must remain independently auditable.

## Verified local pitfalls (read-only audit)

- HGNC source manifests declare snapshot 2026-12-03, 45,585 rows, SHA256
  `93072525b78fe9af096a1ce20faf94aaa2f82344ee45bf690bd7111cf8937d6f`.
  The actual snapshot file was not located in the audited scope. The declaration is
  **not** a freshly verified approved-symbol reference.
- `/data/conda/miniconda3/envs/yat_bc/lib/R/library/org.Hs.eg.db/extdata/org.Hs.eg.sqlite`
  is an actual readable supplementary reference: SHA256
  `7b88d1cf970e8acef5da60b0535bbc1b53768381940d2b4fd538524f9b612d18`,
  taxon 9606, Ensembl date 2024-May14, Entrez date 2024-Sep20. It does not replace the
  declared HGNC snapshot or prove an Ensembl release.
- BRAF `ensembl_id_direct` includes two multi-HGNC IDs in each matrix:
  ENSG00000250413 -> HGNC:40636/SLC2A9-AS1 and HGNC:59109/SLC2A9-AS3;
  ENSG00000230417 -> HGNC:31430/LINC00595 and HGNC:45111/LINC00856.
  The H5AD var symbol uses `|`, while mapping_status remains direct. The var fields are
  `_index,feature_id,gene_symbol,canonical_gene_id,hgnc_symbol,mapping_status`.
  canonical_gene_id equals the original index; it does not make HGNC equivalence true.
- BRAF has 51 `exact_approved_symbol` fallbacks whose mapped Ensembl differs from the
  raw Ensembl (e.g. ENSG00000256374/PPIAL4D -> ENSG00000289549). Those need historical
  identity/assembly evidence and cannot overwrite the original ID.
- HNSCC PKC `/data/yat/BC/hnscc_geomx/Hs_R_NGS_WTA_v1.0.pkc.tar.gz`, actual member
  `Hs_R_NGS_WTA_v1.0.pkc` (not `._Hs_R_NGS_WTA_v1.0.pkc`), has payload SHA256
  `44c079773c5d1ea2366f802550fa2f656f4b74fa5cde1c1f5d31d18fe468c971`.
  It matches the declared payload hash and the SMART PKC content. Archive bytes hash to
  `b43337866a2b6880c7800e8bd2d3c27bacc98c3fff01514bbff0a0db161384f2`.
- All 18,815 RTS codes map to exactly one PKC probe record, but `GeneID` belongs to
  `Targets[].Probes[]`: 18,040 single-value, 636 multi-value and 139 negative controls
  with empty arrays. Only 18,034 of the single-value probes have the existing ordinary
  HGNC mapped status. Fifty multi-GeneID probes nevertheless appear as ordinary mapped
  after partial HGNC resolution. Checking status or surviving candidate count is unsafe.
  RTS0037299/CD8B has GeneID [926,927], targeting CD8B2 and CD8B.

## Append-only namespace_probe_v2 correction

Call `correct_hnscc_namespace(old_manifest, old_plan, output_plan_path=new_plan)` explicitly.
Defaults require 96 HNSCC records and 17 split runs, seed 20261208, large_min 20.
All target paths must be absent, including symlinks. Existing targets stop execution;
there is no overwrite/resume/cleanup behavior. A failure may leave new partial artifacts
for inspection; do not replace them silently.

Preflight validates the old manifest, original deterministic split plan and every public
payload SHA256. Sealed/hospital payloads are forbidden. Only HNSCC static payload arrays
are materialized; unchanged-source payloads are hashed but not interpreted. Each new
HNSCC NPZ changes only `RNA:HNSCC_GEOMX_GSE226134:RTS...` to `PROBE:...`. Every other
array, including x, masks, units, coordinates, labels and embedded metadata, must retain
its exact dtype, shape and C-order bytes (including NaN representation). Controls and
multi-target values are retained: this correction does not make a gene program valid.
The embedded NPZ metadata array is deliberately unchanged; corrected feature_keys and
new manifest feature_namespace are authoritative about the feature namespace.

Only these new dataset artifacts are produced:

- `prepared/public_v1/namespace_probe_v2/*.npz`
- `prepared/public_v1/full_manifest_probe_v2.json`
- `prepared/public_v1/namespace_probe_v2_audit.json`
- explicitly supplied `split_plan_probe_v2.json`

New rows retain modality=RNA assay but declare feature_namespace=PROBE and correction
provenance. HNSCC source_coverage explicitly says probe-level, not RNA gene identity.
All other record data, patient/source/isolation identities, roles, phase, labels, B/C
groups and observation ordering remain exact. The original NPZs/manifest/plan hashes are
rechecked after conversion. A fresh metadata-only `propose_splits(split_records(new),
seed=20261208,large_min=20)` binds the new paths. Base and **every** run assignment,
run identity, group and cluster must equal the old plan, or execution stops. This does
not read test results: it checks frozen split metadata and performs authorized static
public array copying without parameter fitting.

Audit and new split plan are published with exclusive-create; the new manifest is the
last publication marker. The audit includes old/new hashes, per-record array-equality
receipts, unchanged identity/task/split invariants, and explicit no-fit/no-training flags.
Old model weights are **not** compatible merely because array shapes are unchanged;
create a new registry/model run under the new namespace contract if separately authorized.

## Synthetic verification

Use only the designated interpreter, without creating repository bytecode/cache files:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -q -p no:cacheprovider tests/test_joint_features.py
```

Tests exercise namespace protection, original multi-target evidence, BRAF ID/symbol
conflicts, unverified reference declarations, no-overwrite/hash gates, array preservation,
identity/role/phase/B/C stability and assignment-change hard failures. They use synthetic
fixtures only, not hospital data or model evaluation outputs.
