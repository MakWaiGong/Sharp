"""Train then submit two fixed public development protocols; no external path options.

From the verified code snapshot run: python tools/tme_run.py stanford stanford01
and python tools/tme_run.py gse gse01. Run IDs are exclusive. Only aggregate.json
may be exported. In particular the fit receipts and OOF arrays remain private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import time

import numpy as np
import sklearn
import torch

import run_public_benchmarks as base
import tme_fit as fit
import tme_score as bridge
from tme_gse import load_gse
from tme_stanford import load_stanford
from bc_model.benchmark_suite import require
from bc_model.joint_features import file_sha256
from bc_model.task_json import read_json

ROOT = base.WORK/'tme_jepa_20261219'
BUDGET = {
    'stanford': '35 markers; 512 fixed centers/training patient; all held-out cells. No graph for dictionary and no_graph; within-field directed 8-NN for spatial and EMA; fixed shuffled coordinates for permuted; missing_xy reuses spatial at inference without edges. JSD always uses genuine edges.',
    'gse': '18 development patients only; 54 baseline RNA features; no coordinates. Source R/NR. Cell mean or mean shared latent/probe; training prevalence is intercept-only.'}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def signature(name):
    paths = ['src/bc_model/tme_jepa.py','src/bc_model/tme_future.py',
             *['tools/tme_'+s+'.py' for s in ['fit','run','score','gse','stanford']]]
    originals = read_json(ROOT/'base.json')
    for k,v in originals.items():
        if k.endswith(('.py','.json')):
            base.check(base.PROJECT/k,v)
    sources = {k:file_sha256(base.PROJECT/k) for k in paths}
    return dict(base_sha256=digest(originals),sources=sources,config=fit.RECIPES[name],name=name,
                environment=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                                 sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda))


def partitions(d, spatial):
    keys,inv = np.unique(d.patients,return_inverse=True)
    require(set(keys)==set(d.folds), 'fold coverage')
    assignment = np.array([d.folds[k] for k in keys])[inv]
    selected = d.train_mask if spatial else np.ones(len(inv),bool)
    for fold in sorted(set(d.folds.values())):
        test = np.flatnonzero(assignment==fold)
        train = np.flatnonzero((assignment!=fold)&selected)
        members, counts = np.unique(d.patients[train],return_counts=True)
        require(set(members)=={k for k,v in d.folds.items() if v!=fold} and
                (not spatial or (counts==512).all()), 'training budget or membership')
        yield fold,train,test,members.tolist()


def train(out, name, d, sig):
    cfg = sig['config']
    spatial = name=='stanford'
    fit_fold = fit.stanford_fold if spatial else fit.gse_fold
    n = len(d.x) if spatial else len(d.folds)
    keys = np.unique(d.patients)
    pred = {m:np.full(n,-1,dtype=np.int16 if spatial else float) for m in cfg['methods']}
    records = {m:dict(states={},train_patients={},config_sha256=digest(cfg),code_sha256=digest(sig)) for m in pred}
    for fold,train,test,members in partitions(d,spatial):
        dest = test if spatial else np.searchsorted(keys,np.unique(d.patients[test]))
        for m,values,state in fit_fold(d,train,test,fold,cfg,'cuda'):
            require((pred[m][dest]==-1).all() and values.shape==dest.shape and np.isfinite(values).all()
                    and values.min()>=0 and values.max()<=(6 if spatial else 1), 'bad or duplicate predictions')
            if spatial:
                require(values.dtype.kind in 'iu','noninteger class')
            pred[m][dest] = values
            path = out/f'{m}.{fold}.npz'
            if m=='tme_missing_xy':
                # Inference intervention, not another set of fitted weights.
                source = out/f'tme_spatial.{fold}.npz'
                require(source.exists(),'missing spatial model')
                path = source
            else:
                base.save(path,**state)
            records[m]['states'][fold] = file_sha256(path)
            records[m]['train_patients'][fold] = members
            print(name, 'fold',fold,m,'saved',flush=True)
    require(all((v>=0).all() for v in pred.values()),'incomplete out-of-fold predictions')
    if spatial:
        require(np.array_equal(pred['marker_dictionary'],d.reference), 'refit != archived dictionary')
    else:
        with np.load(base.WORK/'public_v1/gse/oof.npz',allow_pickle=False) as old:
            for m in ('train_prevalence','rna_logistic'):
                require(np.allclose(pred[m],old[m],rtol=0,atol=1e-12),'refit != archived GSE prediction')
    base.save(out/'oof.npz',**pred)
    base.put(out/'fit.json',dict(records=records,oof_sha256=file_sha256(out/'oof.npz')))
    return file_sha256(out/'fit.json')


def submission(out, d, name, fit_sha):
    doc = read_json(base.check(out/'fit.json',fit_sha))
    records = doc['records']
    keys = np.unique(d.patients).tolist()
    with np.load(base.check(out/'oof.npz',doc['oof_sha256']),allow_pickle=False) as a:
        for m,r in records.items():
            for fold,sha in r['states'].items():
                source = 'tme_spatial' if m=='tme_missing_xy' else m
                base.check(out/f'{source}.{fold}.npz',sha)
            r['predictions'] = a[m] if name=='stanford' else dict(zip(keys,a[m].tolist()))
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name',choices=sorted(BUDGET))
    ap.add_argument('run_id')
    args=ap.parse_args()
    name = args.name
    require(re.fullmatch(name+'[0-9]{2,4}',args.run_id) and base.PROJECT==ROOT/'BC_model' and ROOT.resolve()==ROOT,
            'use a fresh run ID and the verified snapshot')
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    sig = signature(name)
    cfg = sig['config']
    out=ROOT/args.run_id
    out.mkdir(mode=0o700)
    base.put(out/'recipe.json',sig)
    loader,prepare,score = ((load_stanford,bridge.prepare_stanford,bridge.score_stanford) if name=='stanford' else
                            (load_gse,bridge.prepare_gse,bridge.score_gse))
    data=loader()
    budget=BUDGET[name]+' Fixed seed plus fold, one recipe, final epoch; recipe_sha256='+digest(sig)
    locks=prepare(out/'eval',data,cfg['methods'],cfg['methods'][0],budget=budget)
    base.put(out/'design.json',dict(locks=locks,recipe_sha256=digest(sig)))
    print('pre-fit design',file_sha256(out/'design.json'),locks,flush=True)
    fit_sha=train(out,name,data,sig)
    require(sig==signature(name) and read_json(out/'recipe.json')==sig,'code or config drift')
    print('fit verified; independent scoring',fit_sha,flush=True)
    reports=score(out/'eval',data,submission(out,data,name,fit_sha),locks)
    print('replaying locked scores',flush=True)
    require(bridge.replay(out/'eval',reports)==reports and all(
            not any(v['failures'].values()) and v['n_eligible']==len(data.folds) for v in reports.values()),'incomplete evaluation')
    for report in reports.values():
        for row in report['rows']:
            for key in ('cells','fields'):
                if key in row['aux']:
                    row['aux']['n_'+key]=int(row['aux'].pop(key))
    result=dict(name=name,config=cfg,environment=sig['environment'],fingerprint=digest(sig),
                elapsed=round(time.monotonic()-start,2),design=locks,summary=reports,replay=True,
                checks=dict(refit_matches_archive=True,states_rehashed=True,fit_sha256=fit_sha,
                            design_sha256=file_sha256(out/'design.json'),n_cells=len(data.x)))
    base.put(out/'aggregate.json',result)
    print('aggregate',file_sha256(out/'aggregate.json'),result['elapsed'],'s',flush=True)


if __name__=='__main__':
    main()
