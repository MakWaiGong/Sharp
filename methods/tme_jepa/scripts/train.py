"""TME-JEPA training entrypoint. Explicit offline synthetic runs only in this release."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import BadZipFile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--synthetic', action='store_true', required=True,
                        help='use the built-in artificial cohort only; no private inputs or GPU')
    parser.add_argument('--stage', required=True, choices=['1', '2', '3', 'all'])
    parser.add_argument('--output', required=True, type=Path, help='new absolute run directory outside the repository')
    parser.add_argument('--steps', type=int, help='total AdamW updates per fit, including resumed updates')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--width', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--learning-rate', type=float)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument('--parent', type=Path, help='previous-stage checkpoint for stages 2 or 3')
    checkpoints.add_argument('--resume', type=Path, help='same-stage checkpoint to extend into a new directory')
    parser.add_argument('--expected-sha256', help='independently retained checkpoint digest')
    parser.add_argument('--checkpoint-at', type=int, help='also save one intermediate update per selected stage')
    args = parser.parse_args(argv)
    if (args.parent is not None or args.resume is not None) != (args.expected_sha256 is not None):
        parser.error('checkpoint and --expected-sha256 must be supplied together')
    from ..src.config import recipe
    from ..src.training import run_synthetic
    import torch

    stage = args.stage if args.stage == 'all' else int(args.stage)
    options = {k: v for k, v in vars(args).items() if v is not None and k in
               ('steps', 'seed', 'width', 'batch_size', 'learning_rate')}
    try:
        torch.set_num_threads(1)
        result = run_synthetic(stage, args.output, recipe(**options),
                               checkpoint_at=args.checkpoint_at,
                               parent=(args.parent, args.expected_sha256) if args.parent else None,
                               resume=(args.resume, args.expected_sha256) if args.resume else None)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, OverflowError, BadZipFile) as exc:
        print(json.dumps({'status': 'failed', 'error': type(exc).__name__,
                          'reason': str(exc) if type(exc) is ValueError else 'check inputs, run ID and environment'}),
              file=sys.stderr)
        return 2
    print(json.dumps({'status': 'completed', 'stages': result}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
