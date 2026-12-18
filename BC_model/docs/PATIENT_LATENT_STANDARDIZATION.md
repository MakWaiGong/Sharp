# Explicit patient-latent standardization

`bc_model.patient_latent_standardization.PatientLatentStandardization(n_features, floor=1e-6)` is an opt-in PyTorch module. No existing model or script is changed or automatically wired to it.

```python
scaler = PatientLatentStandardization(16).to(z.device)
scaler.fit(z[train_indices])  # caller is responsible for fold isolation
head_inputs = torch.cat([scaler(z), torch.zeros(len(z), 5, device=z.device)], dim=1)
```

- `fit` accepts only a nonempty finite floating-point tensor `[training_patients, n_features]` on the module device. It detaches the training matrix, computes mean and population standard deviation (`correction=0`) in float64, and clamps standard deviation to a positive floor (default `1e-6`).
- `forward` rejects unfitted modules. It **never fits automatically**, in either train or eval mode. It checks dimensions, finite inputs/statistics/output, and device compatibility. Output keeps the input dtype; gradients can flow through the transform, not through fitted statistics.
- Persistent buffers `mean`, `scale`, `std_floor`, `fitted`, `n_fit` support state-dict serialization. There are no trainable parameters. Instantiate the same feature dimension before `load_state_dict`.
- **The caller owns train/heldout isolation.** The module does not inspect IDs, labels, or splits. Explicit repeated `fit` is supported but is a new fit; do not invoke it during head training or on evaluation patients. Keep per-fold fit IDs with experiment provenance.
- Constant coordinates transform to zero for matching values. A one-patient fit uses the floor in every coordinate. Small scales amplify differences and can amplify noise; this is not a guarantee of discrimination, calibration, or clinical value.

## Fixed hospital C ablation

`tools/run_hospital_c_latent_scale_ablation_v1.py` implements exactly one authorized experiment under `/data/yat/BC/output/hospital_c_latent_scale_ablation_20261216`; an existing directory causes refusal. It runs synthetic tests first and writes the preregistered plan before fitting. It reuses only already exported baseline NPZ, fold-specific training RNA scalers, original private fold/target records, and SHA-verified own RNA-only checkpoints. It never calls the original raw export, fit, or audit functions.

Each original fold's frozen encoder is evaluated once over all 17 patients. Two newly initialized seed-0 heads receive either the raw 16-dimensional patient-mean latent or its train-fold-only standardization, followed by the same five zero channels. Both use the original 21→8→1 ReLU architecture, full-training-patient mean BCE, Adam lr 0.001, weight decay 0, no dropout/class weights, and exactly 25 steps. Total: six fits and 150 updates. No selection, early stopping, hyperparameter search, or encoder retraining is performed.

Initial head state hashes must match across paired branches. Encoder and complete source-model states must remain unchanged. Latent scaler state must remain unchanged across both head fits. All 17 patients receive exactly one heldout prediction per branch at threshold 0.5. The historical end-to-end RNA-only model is reproduced as a **separate reference**, never as the raw-latent intervention baseline.

Private artifacts (directory 0700, files 0600) retain fit IDs, latent matrices, scaler states, initial/final head checkpoints, optimizer state, complete per-fold predictions/losses, and input hashes. Stdout and summary reports contain aggregate metrics only. The experiment is repeated development on n=17: even a favorable result would show readout-scale sensitivity in fixed trained encoders, not prove the unique cause of poor learning, stable end-to-end improvements, external generalization, or clinical effectiveness.

## Synthetic tests

```bash
PYTHONPATH=/home/yat/BC_model/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data/conda/miniconda3/envs/yat_bc/bin/python -m unittest discover \
-s /home/yat/BC_model/tests -p test_patient_latent_standardization.py -v
```
