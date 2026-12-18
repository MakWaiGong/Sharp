"""Convenience entrypoint for the BC research prototype.

The implementation is in src/bc_model; this file does not contain or overwrite
patient data. Running `python model.py --help` exposes the same CLI as
`python -m bc_model.cli`.
"""
from pathlib import Path
import sys

_SOURCE = str(Path(__file__).resolve().parent / 'src')
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)

if __name__ != '__main__':
    from bc_model import BCModel, FeatureRegistry, ModelConfig, ObservationBlock
from bc_model.cli import main  # noqa: E402

__all__ = ['BCModel', 'FeatureRegistry', 'ModelConfig', 'ObservationBlock']

if __name__ == '__main__':
    raise SystemExit(main())
