"""Secondary diagnostics: bind exported aggregates to internal reports and check rank.

Compute ranks on training centers separately for each fitted network. Never mix
features across independently trained outer folds. No score or model selection.
"""
import argparse
import os
import re
from copy import deepcopy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from bc_model.benchmark_suite import require
from bc_model.tme_jepa import TMEJEPA
from tme_run import ROOT, base, digest, read_json, signature, load_gse, load_stanford, file_sha256, partitions


def internal_report(report):
    result=deepcopy(report)
    for row in result['rows']:
        for key in ('cells','fields'):
            if 'n_'+key in row['aux']:
                row['aux'][key]=row['aux'].pop('n_'+key)
    return result


def effective_rank(z):
    z=np.asarray(z,dtype=float)
    eig=np.linalg.eigvalsh(np.cov(z,rowvar=False)).clip(0)
    if eig.sum()==0:
        return 0.
    p=eig[eig>0]/eig.sum()
    return float(np.exp(-p@np.log(p)))


@torch.inference_mode()
def features(path,d,idx,graph,cfg,name):
    sc=StandardScaler().fit(d.x[idx])
    net=TMEJEPA({name:d.x.shape[1]},d=cfg['d'],projections=cfg['projections'])
    with np.load(path,allow_pickle=False) as a:
        require(np.array_equal(a['center'],sc.mean_) and np.array_equal(a['scale'],sc.scale_),'training scale drift')
        net.load_state_dict({k[4:]:torch.from_numpy(a[k]) for k in a.files if k.startswith('net.')},strict=True)
    net=net.eval().cuda()
    def convert(sub):
        x=d.x[sub]
        v=torch.as_tensor(sc.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape),dtype=torch.float32,device='cuda')
        return v,torch.ones_like(v,dtype=torch.bool)
    result=[]
    for start in range(0,len(idx),8192):
        take=idx[start:start+8192]
        state,_=net.local(name,*convert(take),None if graph is None else convert(graph[take]))
        result.append(state.shared.cpu().numpy())
    return np.concatenate(result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');parser.add_argument('sha256')
    args=parser.parse_args()
    require(re.fullmatch(r'(gse|stanford)[0-9]{2,4}',args.run_id) and ROOT.resolve()==ROOT,'unexpected run')
    os.umask(0o077);torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    out=ROOT/args.run_id
    agg=read_json(base.check(out/'aggregate.json',args.sha256))
    name=agg['name'];spatial=name=='stanford'
    require(digest(signature(name))==agg['fingerprint'] and agg['replay'],'recipe mismatch')
    for metric,report in agg['summary'].items():
        root=out/'eval'/metric
        require(internal_report(report)==read_json(root/'report.json'),'report drift')
        plan=read_json(base.check(root/'plan.json',report['design_sha256']))
        base.check(root/'roster.json',report['roster_sha256'])
        for i,m in enumerate(plan['methods']):
            base.check(root/f'submission-{i:03d}.json',report['prediction_sha256'][m])
    records=read_json(base.check(out/'fit.json',agg['checks']['fit_sha256']))['records']
    d=load_stanford() if spatial else load_gse()
    graphs=({'tme_spatial':d.neighbors,'tme_permuted':d.permuted,'tme_no_graph':None,'ema_spatial':d.neighbors}
            if spatial else {'tme_rna':None,'ema_rna':None})
    ranks={m:[] for m in graphs}
    for fold,idx,_,_ in partitions(d,spatial):
        for m,graph in graphs.items():
            path=base.check(out/f'{m}.{fold}.npz',records[m]['states'][fold])
            z=features(path,d,idx,graph,agg['config'],'protein' if spatial else 'rna')
            ranks[m].append(effective_rank(z))
    report=dict(name=name,fingerprint=args.sha256,checks=dict(report_verified=True,
        diagnostic_sha256=file_sha256(base.PROJECT/'tools/tme_check.py')),
        summary={m:dict(mean=float(np.mean(v)),minimum=min(v),maximum=max(v),n_models=len(v)) for m,v in ranks.items()})
    dest=ROOT/(args.run_id+'_rank');dest.mkdir(mode=0o700);base.put(dest/'aggregate.json',report)
    print('report binding and effective rank',name,file_sha256(dest/'aggregate.json'))


if __name__=='__main__':
    main()
