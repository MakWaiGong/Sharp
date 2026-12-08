"""Non-executing task protocol CLI. Reads JSON and writes JSON only to stdout.

Run directly for a stdlib-only path:
    python src/bc_model/task_cli.py validate --manifest draft.json --catalog sources.json
No command starts training, selects a split, or writes an output file. A caller
may explicitly redirect stdout; existing project CLIs do not use this guard.
"""
from __future__ import annotations

import argparse
import json
import sys

if __package__:
    from . import task_protocol as protocol
else:
    import task_protocol as protocol


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def _read(path):
    if path == '-':
        text = sys.stdin.read()
    else:
        with open(path, encoding='utf-8') as handle:
            text = handle.read()
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_constant)


def _base(parser, *, models=False):
    parser.add_argument('--manifest', required=True, help='JSON file or - for stdin')
    parser.add_argument('--catalog', help='explicit task source catalog JSON')
    if models:
        parser.add_argument('--models', required=True, help='model capability catalog JSON')
    else:
        parser.add_argument('--models', help='optional model capability catalog JSON')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Validate declarative A/B/C protocols; never run models')
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate')
    _base(validate)
    freeze = commands.add_parser('freeze', help='freeze an explicitly assigned draft; output is stdout only')
    _base(freeze, models=True)
    route = commands.add_parser('route')
    route.add_argument('--models', required=True)
    route.add_argument('--model', required=True)
    route.add_argument('--task', required=True, choices=protocol.TASKS)
    route.add_argument('--output-kind', required=True)
    route.add_argument('--mode', choices=('native', 'extension'), default='native')
    route.add_argument('--use-staig', action='store_true')
    plan = commands.add_parser('plan')
    _base(plan, models=True)
    plan.add_argument('--model', required=True)
    plan.add_argument('--task', required=True, choices=protocol.TASKS)
    plan.add_argument('--output-kind', required=True)
    plan.add_argument('--mode', choices=('native', 'extension'), default='native')
    plan.add_argument('--use-staig', action='store_true')
    plan.add_argument('--scope', choices=('common_test', 'external'), default='common_test')
    plan.add_argument('--external-record-id', action='append')
    plan.add_argument('--evaluation-mode', choices=('inductive', 'transductive'), required=True)
    authorization = commands.add_parser('authorize')
    _base(authorization, models=True)
    authorization.add_argument('--operation', required=True)
    authorization.add_argument('--record-id', action='append', required=True)
    authorization.add_argument('--evaluation-mode', choices=('inductive', 'transductive'))
    authorization.add_argument('--task', choices=protocol.TASKS)
    args = parser.parse_args(argv)
    try:
        models = _read(args.models) if args.models else None
        if args.command == 'route':
            result = protocol.route_capability(models, args.model, args.task, args.output_kind,
                                               mode=args.mode, use_staig=args.use_staig)
        else:
            manifest = _read(args.manifest)
            catalog = _read(args.catalog) if args.catalog else None
            if args.command == 'validate':
                result = protocol.validate_manifest(manifest, catalog)
                if models is not None:
                    protocol._model_index(models)
                if result['status'] == 'frozen':
                    result = protocol.verify_frozen(result, catalog, models)
            elif args.command == 'freeze':
                result = protocol.freeze_manifest(manifest, catalog, models)
            elif args.command == 'plan':
                result = protocol.build_run_plan(manifest, catalog, models, model_id=args.model,
                    task=args.task, output_kind=args.output_kind, mode=args.mode, use_staig=args.use_staig,
                    scope=args.scope, external_record_ids=args.external_record_id,
                    evaluation_mode=args.evaluation_mode)
            else:
                result = protocol.authorize_operation(manifest, catalog, models, operation=args.operation,
                    record_ids=args.record_id, evaluation_mode=args.evaluation_mode, task=args.task)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print('task_cli: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
