# Virtual fit device selection

The fit CLI and Python run_fit default to cuda:0. Select CPU explicitly with --device cpu or run_fit(..., device='cpu'); other GPUs require explicit cuda:N. Unsupported, unavailable or unusable devices fail before artifacts are written; there is no automatic CPU fallback. Device selection is for fit only, not demo, prediction or evaluation.

The existing fit algorithm enables deterministic PyTorch operations. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the process environment **before Python starts** for CUDA, for example:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 /data/conda/miniconda3/envs/yat_bc/bin/python -m bc_model.virtual_cli fit --manifest MANIFEST --registry REGISTRY --config CONFIG --validation-config VALIDATION --output NEW_DIR --device cuda:0 --no-publication-figures
```

Inputs shown above are placeholders, not approved experiment inputs. CUDA errors are not silently downgraded. Model parameters, observation tensors, target tensors and validation tensors are transferred to the requested device; provenance records the actual parameter device. PyTorch Adam's non-capturable scalar step counter may remain on CPU; parameter-sized optimizer state resides with the parameter. Checkpoints can be loaded on CPU with `map_location='cpu'`; only load trusted checkpoints.

Run the synthetic tests from the project root with an isolated temporary location:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests /data/conda/miniconda3/envs/yat_bc/bin/python -m unittest -v test_virtual_gpu
```

These synthetic tests do not validate patients, labels, spatial registration, biological validity, or a real main experiment.

CUDA survival uses a deterministic on-device parallel prefix sum of log survival; addition order differs from CPU cumsum, so floating-point results can differ within rounding tolerance. CPU behavior is unchanged. The existing validation selection supports expression_mean and response_log_loss, not a survival-specific validation metric. Synthetic survival fits can therefore run existing expression/response validation but do not demonstrate survival-specific selection.
