"""Offline information-budget checks. No training, data access or permission grants."""
import hashlib
import json

from data_pipeline.local import check, token


def validate_plan(plan, benchmark, methods):
    check(plan['benchmark'] == benchmark['id'], 'Protocol reference mismatch')
    variants = plan['variants']
    ids = {token(row['id']) for row in variants}
    check(len(ids) == len(variants), 'Duplicate variant ID')
    contrast = plan['contrast']
    check(isinstance(contrast, list) and len(contrast) == len(set(contrast)) == 2
          and set(contrast) <= ids, 'Expected two distinct registered variants')
    forbidden = {token(benchmark['target']).casefold(), 'truth', 'label', 'outcome', 'target'}
    for row in variants:
        check(token(row['method']) in methods, 'unknown method')
        features = row['features']
        check(isinstance(features, list) and features, 'empty features')
        keys = {token(f).casefold() for f in features}
        check(len(keys) == len(features), 'duplicate feature')
        check(not keys.intersection(forbidden), 'target in inputs')
        if 'allowed_features' in benchmark:
            check(set(features) <= set(benchmark['allowed_features']), 'feature outside protocol')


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
