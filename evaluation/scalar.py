"""Custodian-only, all-or-nothing scoring of frozen, comparable v1 scalar submissions."""
import csv
import hashlib
import io
import json
from statistics import fmean

from data_pipeline.catalog import pinned_view
from data_pipeline.local import check, fingerprint, grants, numeric, parse, read, root, token
from data_pipeline.protocols import forecast
from experiments.submission import checked_submission


ENGINE = 'patient_mae_complete_v1'
_ROOTS = ('benchmark_root', 'view_root', 'run_root', 'evaluation_root')
_PLAN = {'schema', 'purpose', 'batch_id', 'dataset_id', 'version', 'task', 'split_version',
         'catalog_sha256', 'protocol_sha256', 'truth_sha256', 'roster', 'runs'}
_RUN = {'run_id', 'method', 'view_sha256', 'code_sha256', 'config_sha256'}


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _keys(obj, keys):
    check(isinstance(obj, dict) and obj.keys() == keys, 'invalid evaluation fields')
    if 'schema' in keys:
        check(type(obj['schema']) is int and obj['schema'] == 1, 'invalid evaluation schema')


def _number(value):
    check(numeric(value) and (type(value) is not int or abs(value) <= 2**53), 'unsafe evaluation number')
    return float(value)


def _prepare(cfg, batch):
    check(cfg.get('role') == 'evaluator_v1', 'explicit evaluator configuration required')
    _keys(cfg, {*_ROOTS, 'role', 'evaluations', 'receipts'})
    pin = grants(cfg, 'evaluations', ('batch_id',)).get((token(batch),))
    check(pin is not None, 'no evaluation grant')
    receipts = {run: digest for (bid, run), digest in grants(cfg, 'receipts', ('batch_id', 'run_id')).items()
                if bid == batch}
    check(receipts, 'no independent receipts')
    paths = [root(cfg, k) for k in _ROOTS]
    check(all(not a.is_relative_to(b) for i, a in enumerate(paths) for j, b in enumerate(paths) if i != j),
          'evaluation roots overlap')
    benchmarks, views, runs, custody = paths
    folder = custody / batch
    plan = parse(read(folder / 'plan.json', pin))
    _keys(plan, _PLAN)
    check(plan['purpose'] in ('synthetic', 'development') and plan['batch_id'] == batch, 'wrong batch or use')
    for k in ('dataset_id', 'version', 'task', 'split_version'):
        token(plan[k])
    for k in ('catalog_sha256', 'protocol_sha256', 'truth_sha256'):
        fingerprint(plan[k])
    spec, card = forecast(benchmarks, plan['task'])
    check(spec['status'] == 'approved' and spec['metric'] == 'patient_mae'
          and spec['failure_rule'] == 'require_complete' and spec['cohort_version'] == plan['version']
          and spec['split_version'] == plan['split_version'] and card['protocol_sha256'] == plan['protocol_sha256'],
          'protocol not approved for full-roster scoring')
    roster = {}
    check(isinstance(plan['roster'], list) and plan['roster'], 'missing frozen roster')
    for row in plan['roster']:
        _keys(row, {'patient', 'fold'})
        patient = token(row['patient'])
        check(patient not in roster, 'duplicate roster identity')
        roster[patient] = token(row['fold'])
    check(isinstance(plan['runs'], list) and plan['runs'], 'missing planned runs')
    seen = set()
    for item in plan['runs']:
        _keys(item, _RUN)
        rid = token(item['run_id'])
        token(item['method'])
        for k in ('view_sha256', 'code_sha256', 'config_sha256'):
            fingerprint(item[k])
        check(rid not in seen, 'duplicate planned run')
        seen.add(rid)
    check(seen == receipts.keys(), 'receipt set does not match frozen plan')
    values = _check_batch(plan, spec, card, roster, receipts, views, runs)
    return plan, pin, roster, receipts, folder, values


def _check_batch(plan, spec, card, roster, receipts, views, runs):
    """No truth path is passed here. Validate ALL methods before opening any answers."""
    expected_input = None
    predictions = []
    for item in plan['runs']:
        key = (plan['dataset_id'], plan['version'], plan['task'], item['method'])
        context = pinned_view(views, key, item['view_sha256'], spec, card)
        rows = context.pop('rows')
        check([(r['patient'], r['fold']) for r in rows] == list(roster.items()), 'frozen roster mismatch')
        # View files contain method IDs and thus different byte pins. Compare actual inputs too.
        input_digest = _digest(rows)
        if expected_input is None:
            expected_input = input_digest
        check(input_digest == expected_input, 'different method inputs: use a separate batch')
        context['catalog_sha256'] = plan['catalog_sha256']
        rid = item['run_id']
        obj = checked_submission(runs, rid, context, roster, receipts[rid])
        check(all(obj[k] == item[k] for k in ('code_sha256', 'config_sha256')), 'method snapshot mismatch')
        check(all(r['value'] is not None for r in obj['predictions']), 'failed predictions block scoring')
        predictions.append([_number(r['value']) for r in obj['predictions']])
    return predictions


def _load_truth(folder, plan, roster):
    obj = parse(read(folder / 'truth.json', plan['truth_sha256']))
    _keys(obj, {'schema', 'batch_id', 'protocol_sha256', 'rows'})
    check(obj['batch_id'] == plan['batch_id'] and obj['protocol_sha256'] == plan['protocol_sha256'],
          'truth binding mismatch')
    rows = obj['rows']
    check(isinstance(rows, list) and len(rows) == len(roster), 'incomplete truth')
    answers = {}
    for row in rows:
        _keys(row, {'patient', 'fold', 'value'})
        patient = token(row['patient'])
        check(patient in roster and patient not in answers and row['fold'] == roster[patient],
              'invalid truth roster')
        answers[patient] = _number(row['value'])
    return [answers[p] for p in roster]


def _summary(predictions, answers, folds):
    by_fold = {}
    errors = []
    for y, ref, fold in zip(predictions, answers, folds, strict=True):
        error = _number(abs(y - ref))
        by_fold.setdefault(fold, []).append(error)
        errors.append(error)
    # Overall denominator is the number of patients, NOT the number of folds.
    return dict(n=len(errors), mae=_number(fmean(errors)),
                folds=[dict(fold=k, n=len(v), mae=_number(fmean(v))) for k, v in sorted(by_fold.items())])


def check_batch(settings, batch_id):
    """Stop at the custody boundary. Success does not attest to the sealed answers."""
    plan, pin, roster, receipts, _, _ = _prepare(settings, batch_id)
    return dict(batch_id=batch_id, purpose=plan['purpose'], plan_sha256=pin, engine=ENGINE,
                n_patients=len(roster), n_runs=len(receipts), n_predictions=len(roster) * len(receipts),
                truth_opened=False, scored=False, rankable=False)


def score(settings, batch_id):
    plan, pin, roster, receipts, folder, values = _prepare(settings, batch_id)
    answers = _load_truth(folder, plan, roster)
    reports = []
    for item, preds in zip(plan['runs'], values, strict=True):
        result = _summary(preds, answers, roster.values())
        reports.append(dict(run_id=item['run_id'], method=item['method'],
                            submission_sha256=receipts[item['run_id']], **result))
    body = dict(engine=ENGINE, batch_id=batch_id, purpose=plan['purpose'], plan_sha256=pin,
                protocol_sha256=plan['protocol_sha256'], metric='patient_mae', direction='lower',
                n_patients=len(roster), n_runs=len(reports), n_scored=len(roster) * len(reports),
                rankable=False, runs=reports)
    return dict(body, report_sha256=_digest(body))


def replay(settings, batch_id, expected_sha256):
    pin = fingerprint(expected_sha256)
    report = score(settings, batch_id)
    check(report['report_sha256'] == pin, 'recomputed report mismatch')
    return dict(batch_id=batch_id, report_sha256=pin, matched=True, purpose=report['purpose'],
                n_scored=report['n_scored'], rankable=False)


def as_tsv(report):
    """Output only summary cells. A scope column keeps a fold named 'all' unambiguous."""
    out = io.StringIO()
    writer = csv.writer(out, delimiter='\t', lineterminator='\n')
    fields = ('batch_id', 'purpose', 'engine', 'metric', 'direction', 'rankable', 'report_sha256')
    writer.writerow([*fields, 'method', 'run_id', 'scope', 'fold', 'n', 'mae'])
    for run in report['runs']:
        common = [report[k] for k in fields] + [run['method'], run['run_id']]
        writer.writerow([*common, 'overall', '', run['n'], run['mae']])
        for row in run['folds']:
            writer.writerow([*common, 'fold', row['fold'], row['n'], row['mae']])
    return out.getvalue()
