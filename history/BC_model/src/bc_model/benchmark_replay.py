"""Read-only adapter for the closed 12-person pilot. No feature, model or checkpoint imports."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .offline_benchmark import aggregate, require, scalar_values
from .task_protocol import REMODELING

ROOT = Path('/data/yat/BC/benchmarks/tnbc_eval_609d3ea')
FREEZE = '69146a25f734e93afa0553fcabd295b7ac643cd1311bff80a1efc8b8dbb8bc32'


def _bound(path, digest):
    require(path == path.resolve() and path.is_relative_to(ROOT) and path.is_file(), 'unexpected archive location')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==digest,'changed frozen artifact')
    return raw


def _json(path,digest):
    return json.loads(_bound(path,digest))


def _archive(raw, names, slots, folds, truth):
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        expected = {'slots','folds','y',*names}
        require(len(z.files)==len(expected) and set(z.files)==expected, 'changed method roster')
        for key,values in [('slots',slots),('folds',folds),('y',truth)]:
            require(np.array_equal(z[key],values),'archive key, fold or target mismatch')
        arrays={m:z[m] for m in names}
        require(all(x.shape==truth.shape and x.dtype.kind in 'iuf' and np.isfinite(x).all()
                    for x in arrays.values()), 'incomplete frozen predictions')
        return arrays


def _match(a,b):
    require(np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=0,atol=1e-12), 'frozen score drift')


def replay_tonic():
    """Replay the pinned method list only. Never accept user-supplied archives or new methods."""
    old, new = ROOT/'tonic_density_tech_v4', ROOT/'tonic_niche_v5'
    frozen=_json(new/'release/baseline_freeze.json',FREEZE)
    prior=_json(old/'summary.json',frozen['prior'])
    ext=_json(new/'summary.json',frozen['summary'])
    report=_json(new/'run/report.json',frozen['report'])
    audit=_json(old/'measurement/audit.json',prior['measurement'])
    require(not frozen['formal'] and frozen['status']=='closed_development_pilot' and not prior['uses_treatment_arm']
            and ext['previous']==frozen['prior'] and ext['report']==frozen['report']
            and ext['design']==report['design']==frozen['design']
            and audit['projected_fold_hash']==frozen['cohort_sha256']==ext['split'], 'broken pilot lineage')
    # Ground truth belongs to the evaluator, not the prediction arrays.
    measured=_json(old/'measurement/restricted.json',audit['hashes']['restricted.json'])['rows']
    slots=np.array([row['slot'] for row in measured]);folds=np.array([row['fold'] for row in measured])
    truth=np.array([row['density'][3] for row in measured])
    require(len(set(slots))==len(slots)==12 and np.bincount(folds).tolist()==[4,1,3,1,3], 'pilot coverage')
    names=frozen['methods'];sources=[prior,ext]
    require([r['method'] for src in sources for r in src['rows']]==names and len(set(names))==20,'pilot registry')
    hashes=[prior['oof'],report['artifacts']['oof.npz']]
    arrays={}
    for folder,source,digest in zip((old,new),sources,hashes):
        arrays.update(_archive(_bound(folder/'run/oof.npz',digest),[v['method'] for v in source['rows']],slots,folds,truth))

    def rows(column,x):
        return [{'patient':str(i),'fold':str(k),column:float(v),'reason':None} for i,k,v in zip(slots,folds,x)]
    inputs=scalar_values(REMODELING,rows('target',truth),{m:rows('value',a) for m,a in arrays.items()},'no_change')
    # Score the 12-person replay once; return only the pre-registered contrasts, not a new leaderboard.
    def relative(ref):
        return aggregate(REMODELING,'patient_mae',names,ref,inputs)
    base=relative('no_change')
    scores=[]
    for row,anchor in zip(base['rows'],prior['rows']+ext['rows']):
        for key,v in [('score',row['score']),('rmse',row['aux']['rmse']),('negative_predictions',row['aux']['negative_predictions'])]:
            _match(v,anchor[key])
        scores.append(dict(method=row['method'],score=row['score'],n=row['n'],n_failed=0,**row['aux']))
    by_ref={}
    def contrasts(source):
        result=[]
        for expected in source['contrasts']:
            ref,mid=expected['reference'],expected['method']
            if ref not in by_ref:
                by_ref[ref]={r['method']:r for r in relative(ref)['rows']}
            row=by_ref[ref][mid]
            pair=dict(reference=ref,method=mid)
            for key in ('improvement','median','interval','wins','ties','losses','leave_one_patient_out_range'):
                _match(row[key],expected[key]);pair[key]=row[key]
            result.append(pair)
        return result
    current=contrasts(ext);historical=contrasts(prior)
    require([[c['reference'],c['method']] for c in current]==frozen['paired_contrasts'] and len(historical)==6,
            'unexpected paired comparisons')
    return dict(scope='closed_tonic_development_replay',formal=False,uses_treatment_arm=False,
                task=base['task'],endpoint='on_nivo CD8T cancer_core density',unit=prior['unit'],
                n_candidates=audit['n_candidates'],n_excluded=sum(audit['exclusions'].values()),
                n_eligible=base['n_eligible'],outer_sizes=base['outer_sizes'],metric=base['metric'],
                bootstrap=base['bootstrap'],rows=scores,contrasts=current,historical_contrasts=historical,
                freeze_sha256=FREEZE,measurement_sha256=prior['measurement'],prediction_sha256=hashes,
                status='verified',new_submissions=False)
