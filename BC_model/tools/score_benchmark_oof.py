"""Legacy invocation: delegate to the project offline benchmark; do not score here."""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from bc_model.offline_benchmark import evaluate, load_bound, score, validate_design

if __name__ == '__main__':
    from bc_model.benchmark_cli import main
    raise SystemExit(main(['score', *sys.argv[1:]], legacy=True))
