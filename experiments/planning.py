"""Offline information-budget checks. No training, data access or permission grants."""
import hashlib
import json

from data_pipeline.local import check, token


def validate_plan(plan, benchmark, methods):
    check(isinstance(plan, dict) and isinstance(benchmark, dict) and isinstance(methods, dict),
          'expected plan, protocol and method inventory')
    token(plan.get('id'))
    check(token(plan.get('benchmark')) == benchmark.get('id'), 'Protocol reference mismatch')
    check(plan.get('status') in ('pending', 'approved') and benchmark.get('status') in ('pending', 'approved'),
          'unknown plan or protocol status')
    check(plan['status'] != 'approved' or benchmark['status'] == 'approved',
          'approved experiment references pending protocol')
    check(isinstance(plan.get('variants'), list) and all(isinstance(v, dict) for v in plan['variants']),
          'expected a list of variants')
    variants = plan['variants']
    ids = {token(row.get('id')) for row in variants}
    check(len(ids) == len(variants), 'Duplicate variant ID')
    contrast = plan.get('contrast')
    check(isinstance(contrast, list) and len(contrast) == 2 and all(isinstance(k, str) for k in contrast)
          and len(set(contrast)) == 2 and set(contrast) <= ids, 'Expected two distinct registered variants')
    forbidden = {token(benchmark.get('target')).casefold(), 'truth', 'label', 'outcome', 'target'}
    allowed = benchmark.get('allowed_features')
    check((allowed is None and benchmark['status'] == 'pending') or isinstance(allowed, list),
          'expected a protocol feature allowlist')
    for row in variants:
        check(token(row.get('method')) in methods, 'unknown method')
        features = row.get('features')
        check(isinstance(features, list) and features, 'empty features')
        keys = {token(f).casefold() for f in features}
        check(len(keys) == len(features), 'duplicate feature')
        check(not keys.intersection(forbidden), 'target in inputs')
        if allowed is not None:
            check(all(f in allowed for f in features), 'feature outside protocol')


def preview(plan, benchmark, methods, *, fold, stage):
    """An experiment preview never issues credentials or creates a run directory."""
    validate_plan(plan, benchmark, methods)
    check(stage in ('train', 'val', 'test'), 'invalid stage')
    entries = []
    for row in plan['variants']:
        item = dict(experiment=token(plan['id']), task=token(plan['benchmark']),
                    variant=row['id'], method=row['method'], fold=token(fold),
                    stage=stage, features=list(row['features']))
        identity = json.dumps(item, sort_keys=True, separators=(',', ':')).encode()
        entries.append(dict(item, preview_id=hashlib.sha256(identity).hexdigest()))
    return dict(preview_only=True, task_status=benchmark['status'], plan_status=plan['status'],
                entries=entries)


def preview_fields(entry, available):
    """Project a synthetic row for contract tests, not for publishing authorized inputs."""
    fields = entry['features']
    check(set(fields) <= available.keys(), 'missing planned feature')
    return {key: available[key] for key in fields}
