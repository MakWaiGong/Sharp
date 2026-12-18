# Patient split utility

This utility only partitions an explicitly audited patient/sample mapping. It does not verify true identities, label reliability, authorization, or cross-cohort overlap, and does not produce a complete training manifest. Do not use invented labels. SMART and STHELAR are outside this round. TNBC473, BRAF, Melanoma, pan-cancer ICI and GSE111672 must be external; HNSCC may be development after audit. Only explicitly whitelisted cohort IDs are accepted. Development-capable IDs are hcc, tonic, cscc, hnscc, gse246613 and their recognized local directory aliases. External-only IDs and local aliases include tnbc473/tnbc_4739739, braf/braf_gbm_nuclei_spatial, melanoma/melanoma_slideseq, pan-cancer-ici/pancancer_immunotherapy and gse111672. smart/tnbc_chemo_geomx and sthelar/sthelar_multitissue are excluded. Case and punctuation are normalized for matching; multiple aliases of one cohort cannot coexist. Unknown IDs are rejected, not inferred. Development eligibility still requires independent audit. External test records must be excluded from both training and model selection.

Input UTF-8 JSON has exactly cohorts and records, for example (all values synthetic):

    {"cohorts":[{"dataset_id":"hcc","role":"development"}],"records":[
      {"dataset_id":"hcc","patient_id":"p1","sample_id":"s1","stratum":"A"},
      {"dataset_id":"hcc","patient_id":"p2","sample_id":"s2","stratum":"A"},
      {"dataset_id":"hcc","patient_id":"p3","sample_id":"s3","stratum":"A"}]}

Each sample appears once. A development stratum must be a reliable, nonempty, patient-level label consistent across all samples, with at least three distinct patients per class. External role may use null stratum, consistent per patient. Include every intended sample/timepoint; omissions cannot be detected. IDs and labels must be nonempty trimmed strings. No automatic fallback or label inference is performed.

    cd /home/yat/BC_model
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m bc_model.patient_split --input audited.json --output split-new.json --seed 7

The output is exclusively created and never overwrites an existing file. It contains seed, desired proportions, per-cohort and per-stratum patient counts, and each sample assignment with both raw and namespaced IDs. JSON tuple encoding of [dataset_id, raw_id] prevents separator collisions and keeps IDs traceable. Handle the output as sensitive. Cohorts are assumed independent as specified; a namespace does not prove independence.

Each class is sorted and deterministically shuffled with a SHA-256-derived seed. The algorithm first minimizes squared deviation from 70/15/15 for the overall cohort with at least one patient per class in each split, then minimizes the sum of within-class squared deviations subject to those totals. If multiple overall totals tie, the secondary objective compares all of them; remaining ties use lexicographic class allocations and totals. Small classes can deviate substantially; three patients yield 1/1/1. Two classes of ten yield 14/3/3 overall. Sorting makes results independent of input order.

For a future virtual manifest, join on dataset_id and raw_sample_id; copy only dataset_id, namespaced patient_id, namespaced sample_id and split into the corresponding validated record. Existing virtual_data.py also requires real baseline and endpoint_id and rejects unknown fields: do not insert raw IDs or stratum into its strict record schema. Payloads, provenance, endpoint and authorization must come from separately verified sources. The split output alone is not a valid training manifest or evidence of data readiness.

