#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/yat/BC_model
PREP=/data/yat/BC/output/three_cohort_preparation/v2/tonic_ready
OUT=/data/yat/BC/output/three_cohort_preparation/v2/tonic_fit
PY=/data/conda/miniconda3/envs/yat_bc/bin/python
for f in manifest.json registry.json model.json validation.json status.json; do
  test -f "$PREP/$f" || { echo "Missing $PREP/$f" >&2; exit 2; }
done
if test -e "$OUT" || test -L "$OUT"; then echo "Output already exists: $OUT" >&2; exit 2; fi
export PYTHONPATH="$ROOT/src" PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$ROOT"
exec "$PY" -m bc_model.virtual_cli fit --manifest "$PREP/manifest.json" --registry "$PREP/registry.json" --config "$PREP/model.json" --validation-config "$PREP/validation.json" --output "$OUT" --device cuda:0 --epochs 1 --seed 7 --no-publication-figures
