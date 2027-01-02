"""Custodian-only native scoring. One frozen view per batch; no method or weight loading."""
import hashlib
import json
import math

from data_pipeline.local import check, fingerprint, grants, parse, read, token
from data_pipeline.native import exact
from data_pipeline.native_views import View, bounded_document, roots
from experiments.native_runs import checked, run_identity


PLAN_KEYS = {'schema', 'purpose', 'batch_id', 'entry_id', 'protocol_sha256', 'view_id',
             'view_sha256', 'truth_sha256', 'runs'}


def _prepare(settings, batch_id):
    paths = roots(settings, evaluator=True)
    batch_id = token(batch_id)
    pin = grants(settings, 'evaluations', ('batch_id',)).get((batch_id,))
    check(pin is not None, 'missing native evaluation grant')
    folder = paths[-1] / batch_id
    plan = parse(read(folder / 'plan.json', pin))
    exact(plan, PLAN_KEYS)
    check(type(plan['schema']) is int and plan['schema'] == 1 and plan['batch_id'] == batch_id
          and plan['purpose'] == settings['purpose'] and type(plan['runs']) is list and plan['runs'],
          'invalid native plan')
    fingerprint(plan['truth_sha256'])
    view = View(settings, paths, plan['view_id'], plan['view_sha256'])
    view.verify_inputs()
    check(plan['entry_id'] == view.row['entry_id'] and plan['protocol_sha256'] == view.row['protocol_sha256'],
          'native plan scope mismatch')
    expected = {rid: sha for (batch, rid), sha in grants(settings, 'receipts', ('batch_id','run_id')).items()
                if batch == batch_id}
    ids = [run_identity(r)['run_id'] for r in plan['runs']]
    check(set(ids) == expected.keys() and len(set(ids)) == len(ids), 'frozen plan differs from receipts')
    # All inputs, identities, coverage and shapes are checked BEFORE any answer is read.
    # Keep these exact validated predictions. No second open after crossing that boundary.
    runs = []
    for run in plan['runs']:
        rid = run['run_id']
        pred, engine = checked(view, rid, run['method'], expected[rid], planned=run)
        runs.append((dict(**run, submission_sha256=expected[rid]), pred, engine))
    context = dict(**view.binding, batch_id=batch_id, plan_sha256=pin, task_key=view.row['task_key'],
                   n_runs=len(runs), n_units=len(view.roster['units']),
                   n_inputs=sum(len(u['sample_ids']) for u in view.roster['units'].values()), rankable=False)
    return context, view, runs, folder, plan['truth_sha256']


def check_batch(settings, batch_id):
    context, *_ = _prepare(settings, batch_id)
    return dict(**context, truth_opened=False, scored=False)


def _answers(folder, pin, context):
    obj = bounded_document(folder / 'truth.json', pin)
    exact(obj, {'schema', 'batch_id', 'view_sha256', 'units'})
    check(type(obj['schema']) is int and obj['schema'] == 1 and obj['batch_id'] == context['batch_id']
          and obj['view_sha256'] == context['view_sha256'], 'wrong native truth scope')
    return {'units': obj['units']}


def digest(report):
    raw = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def score(settings, batch_id):
    context, view, runs, folder, pin = _prepare(settings, batch_id)
    truth = _answers(folder, pin, context)
    results = []
    for identity, predictions, engine in runs:
        result = engine.score(view.protocol, view.roster, predictions, truth)
        metrics = result['metrics']
        check(type(metrics) is dict and (metrics or not result['complete']) and type(result['complete']) is bool and
              all(isinstance(k, str) and k and (v is None or (type(v) in (int,float) and math.isfinite(v)))
                  for k, v in metrics.items()), 'invalid native summary')
        check(isinstance(result['counts'], dict), 'missing denominators')
        # Never expose raw model output, individual losses, roster or label arrays.
        allowed = {'per_unit', 'per_donor', 'status', 'evaluation_status', 'skipped_metrics', 'undefined_metrics',
                   'oracle_k', 'aggregation_scope', 'diagnostic_only', 'completion_scope', 'fold_complete',
                   'evaluation_scope', 'paired', 'metric_directions', 'gammas', 'coverage', 'coverage_complete',
                   'frozen_model_required', 'pretraining_exclusion_verified', 'target_scale', 'donor_isolation'}
        details = {k: result[k] for k in sorted(allowed.intersection(result))}
        results.append(dict(**identity, metrics=metrics, counts=result['counts'], complete=result['complete'],
                            details=details))
    report = dict(**context, truth_opened=True, scored=True, complete=all(x['complete'] for x in results),
                  runs=results)
    report['report_sha256'] = digest(report)
    return report


def replay(settings, batch_id, *, expected_sha256):
    fingerprint(expected_sha256)
    report = score(settings, batch_id)
    check(report['report_sha256'] == expected_sha256, 'recomputed native report mismatch')
    return dict(batch_id=batch_id, matched=True, report_sha256=expected_sha256, rankable=False,
                n_runs=report['n_runs'], purpose=report['purpose'])
