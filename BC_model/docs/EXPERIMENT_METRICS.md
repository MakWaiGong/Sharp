# Experiment aggregate evaluation (research only)

The optional `--curve-config` JSON is passed to `bc-virtual evaluate`. It contains only `calibration_edges` (strictly increasing from 0 to 1) and `km_rules` (list). Example:

```json
{"calibration_edges":[0,0.25,0.5,0.75,1],"km_rules":[{"dataset_id":"cohort-A","endpoint":{"type":"string","value":"PFS"},"rule":{"threshold":0.5,"source":"externally frozen protocol reference","bin_index":0,"time_edges":[0,6,12],"terminal_definition":"declared event and censoring definition"}}]}
```

The caller must freeze threshold, source, bin and terminal definition externally before evaluation. No threshold or bin is selected using evaluation data; missing configuration makes the corresponding curve unavailable. The file SHA-256 binds its bytes, not the time or independence of freezing. KM risk groups are descriptive, not causal.

`evaluation.json.experiment_aggregates` includes schema_version, config, binding hashes, and by_dataset. Each dataset has patient totals, response_by_endpoint with ROC and PR points (ties grouped; non-interpolated average precision), calibration bins including counts and null for empty bins; survival_by_endpoint_bin gives group counts and time, at-risk, event, censor and survival points; matched_no_change compares the same samples and eligible feature masks using equal sample weights. Missing data or classes are marked unavailable, never imputed. Hashes bind manifest, registry, checkpoint, prediction artifacts, selected payload digests, split and configuration; they are not signatures. No individual records are added by this field, although the legacy evaluation report already contains individual records.

With a complete curve context, [binding verification](../src/bc_model/experiment_binding.py) projects only validated aggregates to the [curve renderer](../src/bc_model/experiment_curve_plots.py). Newer reports also supply `moment_comparisons_by_dataset`. Mean and variance controls use patient-weighted MAE/MSE and separate axes, not sample-weighted distribution metrics. A zero reference makes the ratio undefined, not zero. Missing full-distribution predictions never produce a Wasserstein result. Older reports without this optional branch are still accepted. These engineering curves are not scores for the [TNBC density experiment](TASK_PROTOCOL.md).
