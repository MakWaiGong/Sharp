"""Score a locked set of external predictions locally; never fit or publish results.

The design hash must be recorded separately *before* evaluation. The roster and
predictions stay in the evaluation environment. This does not grant data access
or establish that a third-party model actually followed its training contract.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from bc_model.benchmark_suite import require, summarize
from bc_model.artifact_paths import resolve_artifact_path
from bc_model.joint_features import file_sha256
from bc_model.paired_benchmark import compare_oof
from bc_model.research_access import check_development_source
from bc_model.task_json import read_json
from bc_model.task_protocol import REMODELING, RESPONSE, describe_task, task_id


def load_bound(path, sha=None):
    check_development_source(path)
    actual = resolve_artifact_path(path)
    check_development_source(actual, actual.resolve())
    require(actual == actual.resolve(), 'unexpected symlink in evaluation input')
    digest = file_sha256(actual)
    require(sha is None or digest == sha, 'changed input or incorrect SHA-256')
    obj = read_json(actual)
    require(file_sha256(actual) == digest, 'input changed while scoring')
    return obj, digest


def validate_design(plan):
    fields = {'task', 'source', 'window', 'endpoint', 'unit', 'budget', 'roster_sha256', 'methods', 'reference'}
    require(isinstance(plan, dict) and set(plan) == fields
            and all(isinstance(plan[k], str) and plan[k] and plan[k] == plan[k].strip() for k in fields-{'methods'}),
            'one explicit protocol per evaluation')
    check_development_source(plan['source'])
    require(task_id(plan['task']) in (REMODELING, RESPONSE), 'expected a scalar prediction task')
    if 'tonic' in plan['source'].casefold():
        raise PermissionError('TONIC clinical design is not released; use the locked technical replay only')
    require(len(plan['roster_sha256']) == 64 and set(plan['roster_sha256']) <= set('0123456789abcdef'), 'invalid roster hash')
    names = plan['methods']
    require(isinstance(names, list) and len(names) >= 2 and all(isinstance(k, str) and k and k==k.strip() for k in names)
            and len(set(names)) == len(names) and plan['reference'] in names, 'invalid method registry')


def evaluate(plan, roster, predictions):
    validate_design(plan)
    names = plan['methods']
    require(isinstance(roster, list) and isinstance(predictions, dict) and set(names) == set(predictions)
            and all(isinstance(rows, list) for rows in predictions.values()), 'changed method roster')
    ref = plan['reference']
    result = compare_oof(plan['task'], roster, predictions, reference=ref)
    index = {r['patient']: r for r in roster if r['target'] is not None}
    ids = sorted(index)
    folds = np.array([index[i]['fold'] for i in ids])
    finished = [k for k in names if not result['methods'][k]['failed']]
    scores, aux = {}, {}
    y = np.array([index[i]['target'] for i in ids], dtype=float)
    for k in finished:
        by_patient = {r['patient']: r['value'] for r in predictions[k]}
        pred = np.array([by_patient[i] for i in ids], dtype=float)
        if result['task'] == RESPONSE:
            prob = np.clip(pred, 1e-7, 1-1e-7)
            scores[k] = -np.log(np.where(y == 1, prob, 1-prob))
            aux[k] = {v: result['methods'][k][v] for v in ('brier','auroc','auprc','n_positive','n_negative')}
            aux[k]['mean_probability_minus_observed'] = float(np.mean(pred-y))
        else:
            scores[k] = np.abs(y-pred)
        require(np.isclose(scores[k].mean(), result['methods'][k]['score'], atol=1e-10, rtol=0), 'score mismatch')
    # A failed reference voids all paired contrasts, never select a replacement.
    rows = []
    if ref in finished:
        spec = dict(reference=ref, methods=finished, metric=result['metric'], task=result['task'])
        cfg = dict(seed=20261218, resamples=5000, tracks={'external_oof': spec})
        rows = summarize('external_oof', folds, scores, cfg, aux)
    return {'scope': 'external_predictions_only_not_admitted_to_matrix', 'task': describe_task(result['task'])['name'],
            'n_candidates': result['n_candidates'], 'n_eligible': len(ids), 'n_excluded': len(roster)-len(ids),
            'outer_sizes': np.unique(folds, return_counts=True)[1].tolist(), 'reference_complete': ref in finished,
            'failures': {k: len(result['methods'][k]['failed']) for k in names}, 'rows': rows}


def score(plan_path, lock, roster_path, prediction_paths):
    require(isinstance(lock, str) and len(lock) == 64, 'missing design lock')
    plan, _ = load_bound(plan_path, lock)
    validate_design(plan)  # fail before opening the roster or any submitted predictions
    roster, _ = load_bound(roster_path, plan['roster_sha256'])
    predictions, digests = {}, {}
    for path in prediction_paths:
        entry, digest = load_bound(path)
        require(isinstance(entry, dict) and set(entry) == {'method', 'design_sha256', 'predictions'}
                and entry['design_sha256'] == lock and entry['method'] in plan['methods'],
                'mismatched design, endpoint or information budget')
        key = entry['method']
        require(key not in predictions, 'duplicate submission')
        predictions[key] = entry['predictions']
        digests[key] = digest
    return {**evaluate(plan, roster, predictions), 'design_sha256': lock, 'prediction_sha256': digests}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan','roster','out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--lock', required=True)
    p.add_argument('--pred', required=True, type=Path, action='append')
    args = p.parse_args()
    os.umask(0o077)
    check_development_source(args.out, args.out.resolve())
    require(not args.out.exists() and not args.out.is_symlink(), 'report already exists')
    report = score(args.plan, args.lock, args.roster, args.pred)
    with args.out.open('x', encoding='utf8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
