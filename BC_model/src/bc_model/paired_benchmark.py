"""Strict patient-paired, out-of-fold scoring. No files, fitting or fold assignment.

Call once per declared cohort, endpoint, window and information budget. Registry
and training provenance must be audited separately: scores cannot prove isolation.
"""
import math
from statistics import fmean

from .metrics import masked_mae, patient_response_metrics
from .task_protocol import REMODELING, RESPONSE, task_id


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError('Expected a finite number')
    return x


def _index(rows, expected):
    index = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'patient', 'fold', expected, 'reason'}:
            raise ValueError('Unexpected row fields')
        patient = row['patient']
        if not all(isinstance(s, str) and s.strip() == s and s for s in (patient, row['fold'])):
            raise ValueError('Explicit patient and outer fold are required')
        if patient in index:
            raise ValueError('Duplicate patient: pool fields and repeated predictions before evaluation')
        if row[expected] is None:
            if not isinstance(row['reason'], str) or not row['reason'].strip():
                raise ValueError('Missing value requires an explicit reason')
        elif row['reason'] is not None:
            raise ValueError('Do not attach an exclusion reason to a scored value')
        else:
            _number(row[expected])
        index[patient] = row
    return index


def compare_oof(task, roster, predictions, *, reference):
    """One roster row per candidate (target or exclusion), one model row per eligible patient.

    Predictions are independent of the roster until scoring. Failed predictions
    must have value=None and a reason; an incomplete method receives no rank.
    """
    task = task_id(task)
    if task not in (REMODELING, RESPONSE):
        raise ValueError('This scorer is for patient regression or response only')
    if not isinstance(predictions, dict) or reference not in predictions or len(predictions) < 2:
        raise ValueError('Predeclare a reference and at least one comparator')
    candidates = _index(roster, 'target')
    ids = sorted(p for p, row in candidates.items() if row['target'] is not None)
    if not ids or len({candidates[p]['fold'] for p in ids}) < 2:
        raise ValueError('Out-of-fold comparison requires eligible patients in at least two folds')
    truth = [candidates[p]['target'] for p in ids]
    clinical = task == RESPONSE
    if any(y not in (0, 1) if clinical else y < 0 for y in truth):
        raise ValueError('Expected binary outcomes or nonnegative measured densities')
    reports, losses = {}, {}
    for method, rows in predictions.items():
        pred = _index(rows, 'value')
        if set(pred) != set(ids) or any(pred[p]['fold'] != candidates[p]['fold'] for p in ids):
            raise ValueError('Models must use identical eligible patients and outer folds')
        failed = {p: pred[p]['reason'] for p in ids if pred[p]['value'] is None}
        if clinical and any(not 0 <= pred[p]['value'] <= 1 for p in ids if p not in failed):
            raise ValueError('Expected probabilities in [0,1]')
        report = reports[method] = {'n_predicted': len(ids) - len(failed), 'failed': failed, 'score': None}
        if failed:
            continue
        values = [pred[p]['value'] for p in ids]
        if clinical:
            report.update(patient_response_metrics(truth, values, patient_ids=ids,
                                                   endpoint_ids=[0] * len(ids))['by_endpoint'][0])
            # Clip for log loss only, not for discrimination or Brier scoring.
            probabilities = [min(1 - 1e-7, max(1e-7, v)) for v in values]
            losses[method] = [-math.log(p) if y else -math.log1p(-p) for y, p in zip(truth, probabilities)]
            report['score'] = fmean(losses[method])
        else:
            report['score'] = masked_mae(truth, values)
            losses[method] = [abs(y - v) for y, v in zip(truth, values)]
    for name, report in reports.items():
        if name == reference:
            continue
        report['mean_improvement'] = None
        if name not in losses or reference not in losses:
            continue
        delta = [a - b for a, b in zip(losses[reference], losses[name])]
        report.update(mean_improvement=fmean(delta), patient_improvement=dict(zip(ids, delta)),
                      wins=sum(d > 0 for d in delta), ties=sum(d == 0 for d in delta),
                      losses=sum(d < 0 for d in delta))
    return {'task': task, 'metric': 'log_loss' if clinical else 'patient_mae', 'reference': reference,
            'n_candidates': len(candidates), 'n_eligible': len(ids), 'eligible_fraction': len(ids)/len(candidates),
            'excluded': {p: row['reason'] for p, row in candidates.items() if row['target'] is None},
            'methods': reports}
