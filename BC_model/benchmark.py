"""Source checkout entry for the offline evaluator. No training or checkpoint imports."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from bc_model.benchmark_cli import main

if __name__ == '__main__':
    raise SystemExit(main())
