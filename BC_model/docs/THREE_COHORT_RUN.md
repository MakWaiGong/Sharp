# TONIC-only real-data preparation and fit entry

This is **not** the full three-cohort main experiment. Only TONIC baseline → on_nivo cell-level distribution mean/variance supervision is enabled; HCC and HNSCC remain explicitly disabled in status.json. No observed response or survival label is invented, no cells are paired across visits, and no common physical ROI is declared. Patient-level unstratified 70/15/15 with seed 7 was explicitly authorized for TONIC only. This does not alter the HCC/HNSCC stratification policy.

The existing v2 package was prepared by:

    cd /home/yat/BC_model
    PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 /data/conda/miniconda3/envs/yat_bc/bin/python tools/prepare_three_cohorts.py

It refuses an existing tonic_ready directory. Do not rerun without choosing a separately reviewed new destination; never overwrite. The script reads the complete TONIC cell table, uses the fixed 40 source-specific protein channels in the training registry, splits patients before feature-registry creation, and rejects invalid measured values or excessive block sizes rather than truncating. Each baseline FOV is a distinct block; the same patient's observed on_nivo cells form its follow-up distribution. Follow-up FOVs are assigned separate group IDs, but no cross-visit FOV or cell correspondence is asserted. The clinical response field is null.

Source join is by the exact FOV in harmonized_metadata and the explicit patient/timepoint fields; it is a declaration requiring independent scientific identity, treatment, processing and temporal audit. Feature keys are TONIC channel labels, not a claim of cross-platform protein mapping. Cohort shift is not causal treatment effect. HCC H5AD was extracted to v2 for audit: 104418 unique obs IDs, all 54133 spot-summary rows find an ID, but repeated spot IDs across regions prevent asserting region pairing solely from ID. HNSCC workbook AOIs are not automatically mapped to the DCC records. Both stay disabled and original data untouched.

To start the explicitly user-controlled **TONIC-only** 1-epoch fit after reviewing inputs:

    /home/yat/BC_model/tools/run_three_cohorts.sh

Equivalent command:

    cd /home/yat/BC_model
    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 /data/conda/miniconda3/envs/yat_bc/bin/python -m bc_model.virtual_cli fit --manifest /data/yat/BC/output/three_cohort_preparation/v2/tonic_ready/manifest.json --registry /data/yat/BC/output/three_cohort_preparation/v2/tonic_ready/registry.json --config /data/yat/BC/output/three_cohort_preparation/v2/tonic_ready/model.json --validation-config /data/yat/BC/output/three_cohort_preparation/v2/tonic_ready/validation.json --output /data/yat/BC/output/three_cohort_preparation/v2/tonic_fit --device cuda:0 --epochs 1 --seed 7 --no-publication-figures

The destination must not exist. The execution may be computationally expensive: all selected cells are retained, not a 128×128 smoke sample. Loader checks succeeded, but neither this command nor a model forward has been run; GPU memory/runtime, validation baseline and scientific validity remain unverified. Failure is not automatically retried or downgraded to CPU.
