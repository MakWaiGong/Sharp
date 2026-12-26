# Flat joint training artifacts

`train_joint(..., output_dir=existing_directory, artifact_prefix="A_unique")`
opts into flat output. `artifact_prefix=None` retains the historical new-directory
behavior and historical checkpoint/plan contents. The returned mapping additionally
reports `output_mode` (`new_directory` or `flat_prefixed`) and `artifact_prefix`.

The prefix must fully match `[A-Za-z0-9][A-Za-z0-9_-]{0,79}`. The supplied and
artifact-mapped directory paths must already be directories, have no symlink
components and contain no `..`. Flat mode never creates directories. Only these
six artifact names are used, each prefixed with `PREFIX__`:

- loss_history.json
- config.json
- bindings.json
- coverage.json
- validation.json
- checkpoint.pt

Before optimizer steps, all six paths and `PREFIX__reservation.json` must be
absent (including dangling symlinks). The reservation is created first with
exclusive `x` mode, followed by another six-file collision check. Competing
calls using the same directory and prefix are refused. All JSON files use `x`;
checkpoint uses `xb`. Existing files are never overwritten, deleted or moved.
Use separate unique prefixes for independent A/B runs in the same directory.

The reservation is an immutable claim, NOT a success log. Its status remains
`reserved` even after success. Errors propagate; interrupted or failed runs
retain the reservation and any partial artifacts. Do not retry that prefix.
There is no rollback, cleanup, atomic six-file publication, or automatic restart.
A completed call returning its checkpoint is the API completion signal;
reservation presence alone does not establish completion. Loading a partial
checkpoint will fail. This protects cooperating callers and exclusive file
creation, not hostile replacement of directory ancestors during execution.

Flat mode adds actual mode, prefix, directory, six artifact paths and reservation
path under `plan.bindings.output_layout` (also exported in bindings.json); that
key is reserved and callers must not supply it. All train/validation behavior,
checkpoint format, losses, and selection logic remain unchanged. The returned
`checkpoint` is the actual prefixed path and can be passed directly to
`load_joint_checkpoint(..., trust_checkpoint=True)`.

Synthetic tests only (pytest creates temporary directories):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
/data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -q -p no:cacheprovider tests/test_flat_joint_output.py
```

No real training, hospital data, or test-label reads are required by these tests.
