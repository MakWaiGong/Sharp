"""Score a locked set of external predictions locally; never fit or publish results.

The design hash must be recorded separately *before* evaluation. The roster and
predictions stay in the evaluation environment. This does not grant data access
or establish that a third-party model actually followed its training contract.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from .benchmark_suite import require, summarize
from .paired_benchmark import _index, compare_oof
from .research_access import check_development_source
from .task_json import _pairs, _bad_constant
from .task_protocol import ECOLOGY, REMODELING, RESPONSE, describe_task, task_id

SEED, RESAMPLES = 20261218, 5000


def check_source(*values):
    check_development_source(*values)
    for value in values:
        key = re.sub('[^a-z0-9]', '', unicodedata.normalize('NFKC', str(value)).casefold())
        if any(alias in key for alias in ('tonic', '17065908', '14112852', 'nct02499367', '7990870', 'hospital')):
            raise PermissionError('restricted or frozen source; no new submissions')


def _sha(value):
    return isinstance(value, str) and bool(re.fullmatch('[0-9a-f]{64}', value))


def _text(value):
    return isinstance(value,str) and value.strip() == value and value and value.isprintable()


def load_bound(path, sha=None):
    check_source(path)
    # Independent submissions must reference their actual bytes, not historical
    # Linux training-output relocations (which are not valid Windows paths).
    actual = Path(path).expanduser().absolute()
    check_source(actual, actual.resolve())
    require(actual == actual.resolve() and actual.is_file(), 'expected a regular evaluation input without links')
    raw = actual.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(sha is None or digest == sha, 'changed input or incorrect SHA-256')
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_bad_constant)
    return obj, digest


def validate_design(plan):
    fields = {'task', 'source', 'window', 'endpoint', 'unit', 'budget', 'roster_sha256', 'methods', 'reference'}
    require(isinstance(plan, dict) and fields <= plan.keys(), 'incomplete design')
    require(all(_text(plan[k]) for k in fields-{'methods'}), 'invalid design text')
    check_source(plan['source'],plan['endpoint'])
    if task_id(plan['task']) == ECOLOGY:
        fields.update({'metric','n_classes'})
        require(plan.get('metric') in ('patient_macro_f1','field_patient_jsd') and type(plan.get('n_classes')) is int
                and 2 <= plan['n_classes'] <= 1024, 'expected fixed class count and ecological metric')
    names = plan['methods']
    require(isinstance(names, list) and len(names) >= 2 and all(_text(k) for k in names)
            and len(set(names)) == len(names) and plan['reference'] in names, 'invalid method registry')
    if 'fit_policy' in plan:
        fields.add('fit_policy')
        policy=plan['fit_policy']
        require(isinstance(policy,dict) and set(policy)==set(names)
                and all(v in ('outer_train','no_fit') for v in policy.values()), 'invalid training policy')
    require(set(plan) == fields and _sha(plan['roster_sha256']), 'unexpected design fields or roster hash')


def _validate_rows(plan, rows, column):
    require(isinstance(rows,list) and rows,'empty or invalid rows')
    task=task_id(plan['task'])
    if task==ECOLOGY:
        from .benchmark_spatial import _fields, _patients
        index=_patients(rows,column)
        for row in rows:
            if row[column] is not None:
                _fields(row[column],plan['n_classes'],with_graph=column=='target' and plan['metric']=='field_patient_jsd')
    else:
        index=_index(rows,column)
        for row in rows:
            n=row[column]
            if n is None:
                continue
            if task==RESPONSE:
                require((n in (0,1) if column=='target' else 0<=n<=1),'binary labels or probabilities expected')
            elif column=='target':
                require(n>=0,'negative density target')
    if column=='target':
        require(len({r['fold'] for r in index.values() if r[column] is not None})>=2,'insufficient eligible folds')


def freeze(spec_path, roster_path):
    spec,_=load_bound(spec_path)
    require(isinstance(spec,dict) and 'roster_sha256' not in spec,'expected unlocked spec')
    validate_design(dict(spec,roster_sha256='0'*64))  # check restrictions before opening truth
    spec.setdefault('fit_policy',dict.fromkeys(spec['methods'],'outer_train'))
    roster,sha=load_bound(roster_path)
    _validate_rows(spec,roster,'target')
    return dict(spec,roster_sha256=sha)


def validate_trace(plan, lock, method, trace, membership):
    """Check declared fitting sets, first against prediction IDs, then against evaluator IDs."""
    require(isinstance(trace,dict) and set(trace)=={'design_sha256','method','code_sha256','config_sha256','folds'}
            and trace['design_sha256']==lock and trace['method']==method
            and _sha(trace['code_sha256']) and _sha(trace['config_sha256'])
            and isinstance(trace['folds'],list), 'missing run provenance')
    seen=set()
    for run in trace['folds']:
        require(isinstance(run,dict) and set(run)=={'fold','train_patients','state_sha256'}, 'invalid fold receipt')
        key=run['fold']; train=run['train_patients']
        require(_text(key) and key in membership.values() and key not in seen and isinstance(train,list)
                and all(map(_text,train)) and len(set(train))==len(train), 'invalid fold membership')
        seen.add(key)
        if plan['fit_policy'][method]=='no_fit':
            require(not train and run['state_sha256'] is None, 'no-fit rule has training state')
        else:
            require(_sha(run['state_sha256']) and set(train)=={p for p,k in membership.items() if k!=key},
                    'training set differs from the eligible outer training fold')
    require(len(seen)>=2 and seen==set(membership.values()), 'missing training receipts')


def make_submission(plan, lock, method, rows, trace):
    """Pack predictions only. Both baseline and research models use this exact envelope."""
    validate_design(plan)
    require(_sha(lock) and method in plan['methods'] and 'fit_policy' in plan,'expected a newly frozen design')
    _validate_rows(plan,rows,'value')
    validate_trace(plan,lock,method,trace,{r['patient']:r['fold'] for r in rows})
    return dict(method=method,design_sha256=lock,predictions=rows,trace=trace)


def response_row(result, *, patient, fold, source, endpoint, mode='disabled', condition=None):
    """Adapter for predict_joint_patient and predict_weak_validation_patient. Never infer a fold."""
    check_source(source,endpoint)
    require(all(_text(s) for s in (patient,fold,source,endpoint)) and isinstance(result,dict),'explicit prediction identity required')
    require(mode in ('disabled','cohort','drug') and (mode!='disabled' or condition is None)
            and (mode!='drug' or _text(condition)),'invalid requested condition')
    if result.get('format')=='bc-joint-inference-v1':
        context=result.get('context',{})
        origins=result.get('baseline_domains')
        require(result.get('status')=='completed' and result.get('patient_key')==patient
                and origins and all(o.get('source_id')==source for o in origins)
                and context.get('endpoint_name')==endpoint and context.get('transition_mode')==mode
                and context.get('condition_name')==condition,'joint context mismatch')
        item=result['response']
        if item.get('status')=='available':
            require(item.get('stage')==('baseline' if mode=='disabled' else 'conditional')
                    and item.get('endpoint_id')==context.get('endpoint_id'),'joint stage mismatch')
    else:
        require(mode=='disabled' and result.get('source_id')==source and 'format' not in result
                and (result.get('patient_id')==patient or ('patient_id' not in result and result.get('status')=='unavailable')),
                'weak validation context mismatch')
        item=result
    require(item.get('endpoint_name')==endpoint and item.get('status') in ('available','unavailable'),'response mismatch')
    missing=item['status']=='unavailable'
    value=None if missing else item['probability']
    require(missing or (type(value) in (float,int) and 0<=value<=1),'invalid response probability')
    return dict(patient=patient,fold=fold,value=value,reason='unavailable' if missing else None)


def scalar_values(task, roster, predictions, reference):
    result = compare_oof(task, roster, predictions, reference=reference)
    index = {r['patient']: r for r in roster if r['target'] is not None}
    # Roster bytes fix the sampling order. Never sort arbitrary IDs (e.g. '10' before '2').
    ids = list(index)
    folds = np.array([index[i]['fold'] for i in ids])
    failures = {k: len(v['failed']) for k,v in result['methods'].items()}
    scores, aux = {}, {}
    y = np.array([index[i]['target'] for i in ids], dtype=float)
    for k in predictions:
        if failures[k]:
            continue
        by_patient = {r['patient']: r['value'] for r in predictions[k]}
        pred = np.array([by_patient[i] for i in ids], dtype=float)
        if result['task'] == RESPONSE:
            prob = np.clip(pred, 1e-7, 1-1e-7)
            scores[k] = -np.where(y == 1, np.log(prob), np.log1p(-prob))
            aux[k] = {v: result['methods'][k][v] for v in ('brier','auroc','auprc','n_positive','n_negative')}
            aux[k]['mean_probability_minus_observed'] = float(np.mean(pred-y))
        else:
            scores[k] = np.abs(y-pred)
            aux[k] = dict(rmse=float(np.sqrt(np.mean(scores[k]**2))), negative_predictions=int((pred<0).sum()))
        require(np.isclose(scores[k].mean(), result['methods'][k]['score'], atol=1e-10, rtol=0), 'score mismatch')
    return scores,aux,failures,folds,len(roster)-len(ids)


def aggregate(task, metric, methods, ref, values):
    """The only patient aggregation path, also used for pinned historical replays."""
    scores,aux,failures,folds,excluded = values
    finished = [k for k in methods if not failures[k]]
    rows = []
    if ref in finished:
        spec = dict(reference=ref, methods=finished, metric=metric, task=task)
        cfg = dict(seed=SEED, resamples=RESAMPLES, tracks={'external_oof':spec})
        rows = summarize('external_oof',folds,scores,cfg,aux)
        for row in rows:
            row.pop('fold_scores')  # singleton folds expose an individual's error
            mid = row['method']
            if mid != ref:
                delta = (scores[mid]-scores[ref]) * (1 if metric=='patient_macro_f1' else -1)
                jack = (delta.sum()-delta)/(len(delta)-1)
                row['leave_one_patient_out_range'] = [float(jack.min()),float(jack.max())]
    return dict(scope='development_oof_only', formal=False, task=describe_task(task)['name'], metric=metric,
                n_candidates=len(folds)+excluded, n_eligible=len(folds), n_excluded=excluded,
                outer_sizes=np.unique(folds, return_counts=True)[1].tolist(), reference=ref,
                reference_complete=ref in finished, failures=failures, rows=rows,
                bootstrap=dict(unit='patient',seed=SEED,resamples=RESAMPLES,conditional_on_fixed_oof=True))


def evaluate(plan, roster, predictions):
    validate_design(plan)
    names = plan['methods']
    require(isinstance(roster, list) and isinstance(predictions, dict) and set(names) == set(predictions)
            and all(isinstance(rows, list) for rows in predictions.values()), 'changed method roster')
    ref = plan['reference']
    task = task_id(plan['task'])
    if task == ECOLOGY:
        from .benchmark_spatial import spatial_scores
        metric = plan['metric']
        values = spatial_scores(plan,roster,predictions)
    else:
        metric = 'patient_mae' if task==REMODELING else 'log_loss'
        values = scalar_values(task,roster,predictions,ref)
    return aggregate(task,metric,names,ref,values)


def score(plan_path, lock, roster_path, prediction_paths, prediction_hashes=None):
    require(_sha(lock), 'missing design lock')
    plan, _ = load_bound(plan_path, lock)
    validate_design(plan)  # fail before opening the roster or any submitted predictions
    require(len(prediction_paths)==len(plan['methods']), 'wrong number of submissions')
    if prediction_hashes is not None:
        require(len(prediction_hashes)==len(prediction_paths) and all(_sha(h) for h in prediction_hashes),
                'expected one independent SHA-256 per submission')
    traced='fit_policy' in plan
    require(not traced or prediction_hashes is not None,'new plans require independent submission hashes')
    fields={'method','design_sha256','predictions'} | ({'trace'} if traced else set())
    predictions, digests, traces = {}, {}, {}
    for i,path in enumerate(prediction_paths):
        entry, digest = load_bound(path,None if prediction_hashes is None else prediction_hashes[i])
        require(isinstance(entry, dict) and set(entry) == fields
                and entry['design_sha256'] == lock and entry['method'] in plan['methods'],
                'mismatched design, endpoint or information budget')
        key = entry['method']
        require(key not in predictions, 'duplicate submission')
        predictions[key] = entry['predictions']
        digests[key] = digest
        if traced:
            traces[key]=entry['trace']
    roster, _ = load_bound(roster_path, plan['roster_sha256'])
    if traced:
        _validate_rows(plan,roster,'target')
        membership={r['patient']:r['fold'] for r in roster if r['target'] is not None}
        for key,trace in traces.items():
            validate_trace(plan,lock,key,trace,membership)
    return {**evaluate(plan,roster,predictions), 'design_sha256':lock, 'roster_sha256':plan['roster_sha256'],
            'prediction_sha256':digests, 'predictions_pinned':prediction_hashes is not None,
            'declared_folds_checked':traced, 'training_provenance_verified':False,
            'protocol':{k:plan[k] for k in ('source','window','endpoint','unit','budget')}}
