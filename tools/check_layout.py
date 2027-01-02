"""Validate repository metadata offline, without importing models or touching data roots."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from experiments.inventory import Inventory, load


def check(root=ROOT):
    project = Inventory(root, loader=load)
    counts = project.audit(require_sdk=project.root == ROOT)['counts']
    return (f"{counts['methods']} method records, {counts['sources']} source records, "
            f"{counts['protocol_versions']} forecasting protocols, {counts['experiments']} experiment plans; "
            + ', '.join(f"{name}: {plan['status']}" for name, plan in project.plans.items()))


if __name__ == "__main__":
    try:
        print(check())
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Layout check failed: {exc}")
