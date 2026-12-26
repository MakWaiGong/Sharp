"""Private bridge to the existing offline freeze -> submit -> score contract.

Only use the audited public development loaders. Keep the directory private:
rosters, submissions (including fit membership) and state archives are NOT
reports. Retain prepare_* locks before fitting and score_* reports separately
for replay. Method names and budget must be non-identifying protocol text.

Each records[method] contains predictions (Stanford integer vector in original
row order, or GSE patient -> probability), states (fold -> archive Path or its
previously recorded SHA-256), train_patients (fold -> actual list), code_sha256
and config_sha256. This adapter never infers membership or loads a model.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from bc_model import offline_benchmark as api
from bc_model.benchmark_suite import groups, require

_STANFORD = ('patient_macro_f1', 'field_patient_jsd')
_GSE = ('log_loss',)


def _path(path):
    api.check_source(path)
    path = Path(path).absolute()
    api.check_source(path, path.resolve())
    require(path == path.resolve() and not path.is_symlink(), 'links not allowed')
    return path


def _bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def _save(path, obj):
    payload = _bytes(obj)
    with os.fdopen(os.open(_path(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as f:
        f.write(payload)
    return hashlib.sha256(payload).hexdigest()


def _state(value):
    if api._sha(value):
        return value
    require(isinstance(value, (str, Path)), 'expected state archive or SHA-256')
    path = _path(value)
    require(path.is_file(), 'missing state archive')
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _design(metric):
    if metric in _STANFORD:
        return dict(task='spatial_ecology', source='Stanford', window='cross-sectional',
                    endpoint='cell_cluster_broad', unit='patient', metric=metric, n_classes=7)
    require(metric == 'log_loss', 'unexpected metric')
    return dict(task='remodeling_assisted_response', source='GSE246613', window='baseline',
                endpoint='GSE246613_source_R_NR', unit='patient')


def _layout(data, metrics):
    """Bind original row order separately from grouped roster order. No truth needed."""
    for name in ('source', 'source_id', 'source_aliases', 'endpoint'):
        api.check_source(getattr(data, name, ''))
    folds = data.folds
    api.check_source(*folds, *folds.values())
    digest = hashlib.sha256(_bytes(list(folds.items())))
    columns = ('patients', 'fields', 'cells') if metrics == _STANFORD else ('patients', 'bags')
    n = len(data.patients)
    for name in columns:
        keys = np.asarray(getattr(data, name))
        require(n and keys.shape == (n,) and keys.dtype.kind in 'UO', 'expected aligned string keys')
        for start in range(0, n, 65536):
            digest.update(_bytes(keys[start:start + 65536].tolist()))
    patients, pid = np.unique(data.patients, return_inverse=True)
    require(set(patients) == set(folds), 'patient coverage changed')
    layout = {p: [] for p in folds}
    if metrics == _STANFORD:
        fields, fid = np.unique(data.fields, return_inverse=True)
        # Stable within each (patient, field), even when original rows interleave.
        for ix in groups(pid.astype(np.int64) * len(fields) + fid):
            first = ix[0]
            layout[patients[pid[first]]].append((fields[fid[first]], ix, data.cells[ix].tolist()))
    return layout, '; row_order_sha256=' + digest.hexdigest()


def _rows(data, layout, values, column, *, graph=False):
    n = len(data.patients)
    spatial = any(layout.values())
    if spatial:
        values = np.asarray(values)
        require(values.shape == (n,) and values.dtype.kind in 'iu', 'expected one integer class per cell')
        if graph:
            edges = np.asarray(data.neighbors)
            require(edges.shape == (n, 8) and edges.dtype.kind in 'iu', 'invalid directed graph')
    else:
        require(isinstance(values, dict) and values.keys() == layout.keys(), 'expected one value per patient')
    rows = []
    for p, fields in layout.items():
        if spatial:
            value = []
            for field, ix, cells in fields:
                item = dict(field=field, cells=cells, labels=values[ix].tolist())
                if graph:
                    global_rows = edges[ix]
                    local = np.searchsorted(ix, global_rows)
                    require((local < len(ix)).all() and np.array_equal(ix[local], global_rows),
                            'neighbor outside original field')
                    item['neighbors'] = local.tolist()
                value.append(item)
        else:
            value = values[p]
            if isinstance(value, np.generic):
                value = value.item()
            require(type(value) is int if column == 'target' else type(value) in (int, float),
                    'expected binary outcome or probability')
        rows.append({'patient': p, 'fold': data.folds[p], column: value, 'reason': None})
    return rows


def _prepare(out, data, methods, reference, budget, metrics):
    out = _path(out)
    methods = list(methods)
    api.check_source(*methods, reference, budget)
    require(api._text(budget), 'expected non-identifying budget text')
    layout, binding = _layout(data, metrics)
    require(not set(methods).intersection(layout), 'method identifiers must not be patient keys')
    targets = data.labels if metrics == _STANFORD else data.outcomes
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    locks = {}
    for metric in metrics:
        root = out / metric
        root.mkdir(mode=0o700)
        spec = dict(_design(metric), methods=methods, reference=reference, budget=budget + binding)
        _save(root / 'spec.json', spec)
        _save(root / 'roster.json', _rows(data, layout, targets, 'target', graph=metric == 'field_patient_jsd'))
        plan = api.freeze(root / 'spec.json', root / 'roster.json')
        locks[metric] = _save(root / 'plan.json', plan)
    _save(out / 'locks.json', locks)
    return locks


def prepare_stanford(out, data, methods, reference, *, budget=None):
    if budget is None:
        budget = '35 markers, fixed training centers, all cells, directed field 8-NN; one fixed fit per fold'
    return _prepare(out, data, methods, reference, budget, _STANFORD)


def prepare_gse(out, data, methods, reference, *, budget=None):
    if budget is None:
        budget = '54 baseline RNA features, development training subset only; one fixed fit per fold'
    return _prepare(out, data, methods, reference, budget, _GSE)


def _plans(out, locks, metrics):
    require(set(locks) == set(metrics) and api.load_bound(out / 'locks.json')[0] == locks,
            'missing or changed design locks')
    plans = {}
    for metric in metrics:
        root = out / metric
        require(api._sha(locks[metric]), 'missing independent lock')
        plan, _ = api.load_bound(root / 'plan.json', locks[metric])
        api.validate_design(plan)
        require(all(plan.get(k) == v for k, v in _design(metric).items())
                and plan.get('fit_policy') == dict.fromkeys(plan['methods'], 'outer_train'), 'unexpected track')
        plans[metric] = plan
    return plans


def _trace(record):
    states, members = record['states'], record['train_patients']
    require(states.keys() == members.keys(), 'inconsistent state and training folds')
    return dict(code_sha256=record['code_sha256'], config_sha256=record['config_sha256'],
                folds=[dict(fold=k, train_patients=members[k], state_sha256=_state(states[k])) for k in states])


def _submission(root, index):
    return root / f'submission-{index:03d}.json'


def _evaluate(root, plan, receipt):
    names = plan['methods']
    paths = [_submission(root, i) for i in range(len(names))]
    hashes = [receipt['prediction_sha256'][m] for m in names]
    return api.score(root / 'plan.json', receipt['design_sha256'], root / 'roster.json', paths, hashes)


def _score(out, data, records, locks, metrics):
    out = _path(out)
    plans = _plans(out, locks, metrics)
    layout, binding = _layout(data, metrics)
    names = plans[metrics[0]]['methods']
    require(records.keys() == set(names) and all(p['methods'] == names and p['budget'].endswith(binding)
            for p in plans.values()), 'different input order, folds or method registry')
    receipts = {m: dict(design_sha256=locks[m], prediction_sha256={}) for m in metrics}
    # Pack one method at a time, sharing its cell keys and labels across both designs.
    for i, name in enumerate(names):
        record = records[name]
        trace = _trace(record)
        rows = _rows(data, layout, record['predictions'], 'value')
        for metric, plan in plans.items():
            locked = dict(trace, method=name, design_sha256=locks[metric])
            submission = api.make_submission(plan, locks[metric], name, rows, locked)
            digest = _save(_submission(out / metric, i), submission)
            receipts[metric]['prediction_sha256'][name] = digest
            del submission
        del rows
    reports = {}
    for metric, plan in plans.items():
        root = out / metric
        _save(root / 'receipt.json', receipts[metric])
        reports[metric] = _evaluate(root, plan, receipts[metric])
        _save(root / 'report.json', reports[metric])
    return reports


def score_stanford(out, data, records, locks):
    return _score(out, data, records, locks, _STANFORD)


def score_gse(out, data, records, locks):
    return _score(out, data, records, locks, _GSE)


def replay(out, reports):
    """Read only. Pin score inputs to the separately retained score_* result."""
    out = _path(out)
    metrics = _GSE if set(reports) == set(_GSE) else _STANFORD
    require(set(reports) == set(metrics), 'unexpected report registry')
    locks = {m: reports[m]['design_sha256'] for m in metrics}
    result = {}
    for metric, plan in _plans(out, locks, metrics).items():
        root = out / metric
        expected = reports[metric]
        receipt = {k: expected[k] for k in ('design_sha256', 'prediction_sha256')}
        require(api.load_bound(root / 'receipt.json')[0] == receipt, 'submission receipts changed')
        result[metric] = _evaluate(root, plan, receipt)
        require(result[metric] == expected == api.load_bound(root / 'report.json')[0], 'replay mismatch')
    return result
