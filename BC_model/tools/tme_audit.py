"""Independent cross-check from saved states, without refitting or calling the scorer.

Validate the supplied aggregate SHA before reading the fit tree. Only summary
contrasts and counts leave the private run. Never import a pickle checkpoint.
"""
from __future__ import annotations

import argparse
import os
import re
import numpy as np
from scipy.special import expit, softmax, xlogy
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
import torch

from bc_model.benchmark_suite import require
from bc_model.tme_jepa import TMEJEPA
from tme_run import ROOT, base, digest, read_json, signature, load_gse, load_stanford, file_sha256


def close(a,b):
    require(np.allclose(a,b,rtol=0,atol=1e-10),'independent verification mismatch')


def group_indices(ids):
    keys,inverse,n=np.unique(ids,return_inverse=True,return_counts=True)
    return dict(zip(keys,np.split(np.argsort(inverse,kind='stable'),n.cumsum()[:-1])))


def logistic(s,x):
    z=(x-s['probe_mu'])/s['probe_scale']
    logits=z@s['coef'].T+s['intercept']
    return expit(logits[:,0]) if logits.shape[1]==1 else logits.argmax(1)


@torch.inference_mode()
def restore(s,d,idx,method,spatial,cfg):
    name='protein' if spatial else 'rna'
    net=TMEJEPA({name:d.x.shape[1]},d=cfg['d'],projections=cfg['projections'])
    net.load_state_dict({k[4:]:torch.from_numpy(s[k]) for k in s.files if k.startswith('net.')},strict=True)
    net=net.eval().cuda()
    edges={'tme_spatial':getattr(d,'neighbors',None),'ema_spatial':getattr(d,'neighbors',None),
           'tme_permuted':getattr(d,'permuted',None)}.get(method)
    # Match the fitted transform's float32 rounding, not NumPy's in-place
    # subtraction of float64 stats. No values are fitted on held-out rows.
    scaler=StandardScaler()
    scaler.mean_,scaler.scale_,scaler.n_features_in_=s['center'],s['scale'],d.x.shape[1]
    def standard(rows):
        raw=d.x[rows]
        values=scaler.transform(raw.reshape(-1,raw.shape[-1])).reshape(raw.shape)
        x=torch.as_tensor(values,device='cuda',dtype=torch.float32)
        return x,torch.ones_like(x,dtype=torch.bool)
    out=[]
    for start in range(0,len(idx),8192):
        take=idx[start:start+8192]
        state,local=net.local(name,*standard(take),None if edges is None else standard(edges[take]))
        value=net.classify(state,local).argmax(1) if spatial else state.shared
        out.append(value.cpu().numpy())
    z=np.concatenate(out)
    if spatial:
        return z
    avg=np.array([z[i].mean(0,dtype=float) for i in group_indices(d.patients[idx]).values()])
    return logistic(s,(avg-s['pca_center'])@s['pca_components'].T)


def verify_states(d,out,agg,spatial):
    doc=read_json(base.check(out/'fit.json',agg['checks']['fit_sha256']))
    cfg=agg['config']
    with np.load(base.check(out/'oof.npz',doc['oof_sha256']),allow_pickle=False) as a:
        oof={m:a[m] for m in cfg['methods']}
    keys,inv=np.unique(d.patients,return_inverse=True)
    folds=np.array([d.folds[k] for k in keys])
    for k in np.unique(folds):
        idx=np.flatnonzero(folds[inv]==k)
        train=np.flatnonzero((folds[inv]!=k)&(d.train_mask if spatial else True))
        sc=StandardScaler().fit(d.x[train])
        for m,p in oof.items():
            rec=doc['records'][m]
            require(sorted(rec['train_patients'][k])==keys[folds!=k].tolist() and rec['config_sha256']==digest(cfg)
                    and rec['code_sha256']==agg['fingerprint'],'training identity or configuration')
            source='tme_spatial' if m=='tme_missing_xy' else m
            path=base.check(out/f'{source}.{k}.npz',rec['states'][k])
            with np.load(path,allow_pickle=False) as s:
                if m=='train_prevalence':
                    close(s['counts'],np.bincount([d.outcomes[q] for q in keys[folds!=k]]))
                    y=s['counts'][1]/s['counts'].sum()
                elif m=='rna_logistic':
                    raw=d.x[idx]
                    y=logistic(s,np.array([raw[ix].mean(0,dtype=float) for ix in group_indices(d.patients[idx]).values()]))
                else:
                    close(sc.mean_,s['center']);close(sc.scale_,s['scale'])
                    if m=='marker_dictionary':
                        z=sc.transform(d.x[idx]).astype(float)
                        mu,pr=s['means'],s['precision']
                        mahal=(z*z)@(pr**2).T-2*z@(mu*pr**2).T+np.sum((mu*pr)**2,axis=1)
                        post=softmax(-.5*mahal+np.log(pr).sum(1)+np.log(s['mix']),axis=1)
                        y=logistic(s,np.column_stack([d.x[idx],post]))
                        close(y,d.reference[idx])
                    else:
                        require(int(s['seed'])==cfg['seed']+int(k) and np.isfinite(s['loss_history']).all()
                                and len(s['loss_history'])==cfg['warmup']+cfg['joint'],'training history')
                        y=restore(s,d,idx,m,spatial,cfg)
                close(y,p[idx] if spatial else p[folds==k])
    return oof


def spatial_values(d,oof):
    patients=group_indices(d.patients)
    fields=group_indices(d.fields)
    def histogram(index,labels):
        rows=labels[d.neighbors[index]].astype(np.int64)+np.arange(len(index))[:,None]*7
        return np.bincount(rows.ravel(),minlength=len(rows)*7).reshape(-1,7)/8.
    def entropy(p):
        return -xlogy(p,p).sum(1)/np.log(2.)
    errors={p:{m:[] for m in oof} for p in d.folds}
    for ix in fields.values():
        target=histogram(ix,d.labels)
        for m,v in oof.items():
            prob=histogram(ix,v)
            err=entropy((target+prob)/2)-(entropy(target)+entropy(prob))/2
            errors[d.patients[ix[0]]][m].append(err.mean())
    jsd={m:np.array([np.mean(errors[p][m]) for p in d.folds]) for m in oof}
    f1={m:np.array([f1_score(d.labels[patients[p]],v[patients[p]],average='macro') for p in d.folds]) for m,v in oof.items()}
    return dict(patient_macro_f1=f1,field_patient_jsd=jsd),{}


def response_values(d,oof,agg):
    y=np.array([d.outcomes[p] for p in sorted(d.folds)])
    aux={}
    for row in agg['summary']['log_loss']['rows']:
        m=row['method'];v=oof[m]
        aux[m]=dict(brier=float(np.mean((y-v)**2)),auroc=float(roc_auc_score(y,v)),auprc=float(average_precision_score(y,v)),
                    mean_probability_minus_observed=float((v-y).mean()))
        for key,value in aux[m].items():
            close(value,row['aux'][key])
        aux[m].update(specificity_05=float(np.mean(v[y==0]<.5)),sensitivity_05=float(np.mean(v[y==1]>=.5)))
    losses={m:-np.log(np.clip(np.where(y==1,v,1-v),1e-7,1-1e-7)) for m,v in oof.items()}
    return dict(log_loss=losses),aux


def contrasts(values,agg):
    result={}
    primary=agg['config']['primary']
    for metric,sc in values.items():
        src=agg['summary'][metric]
        sign=1 if metric=='patient_macro_f1' else -1
        rng=np.random.default_rng(src['bootstrap']['seed'])
        n=src['n_eligible']
        draws=rng.integers(0,n,size=(5000,n))
        rows=[]
        for row in src['rows']:
            m=row['method']
            close(sc[m].mean(),row['score'])
            if m!=src['reference']:
                close(np.quantile(sign*(sc[m]-sc[src['reference']])[draws].mean(1),[.025,.975]),row['interval'])
            if m==primary:
                continue
            delta=sign*(sc[primary]-sc[m])
            jack=(delta.sum()-delta)/(n-1)
            rows.append(dict(primary=primary,control=m,improvement=float(delta.mean()),
                             interval=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                             wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum()),
                             leave_one_out=[float(jack.min()),float(jack.max())]))
        result[metric]=rows
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id');parser.add_argument('aggregate_sha')
    args=parser.parse_args()
    require(re.fullmatch(r'(gse|stanford)[0-9]{2,4}',args.run_id) and ROOT.resolve()==ROOT,'unexpected run')
    os.umask(0o077)
    torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
    out=ROOT/args.run_id
    agg=read_json(base.check(out/'aggregate.json',args.aggregate_sha))
    name=agg['name'];spatial=name=='stanford'
    require(args.run_id.startswith(name) and digest(signature(name))==agg['fingerprint'] and agg['replay'],'wrong recipe')
    d=load_stanford() if spatial else load_gse()
    oof=verify_states(d,out,agg,spatial)
    values,aux=spatial_values(d,oof) if spatial else response_values(d,oof,agg)
    report=dict(name=name,fingerprint=args.aggregate_sha,checks=dict(all_states_checked=True,all_predictions_reproduced=True,
                metric_tolerance=1e-10,independent_score_verified=True,audit_sha256=file_sha256(base.PROJECT/'tools/tme_audit.py')),
                metadata=aux,summary=contrasts(values,agg))
    output=ROOT/(args.run_id+'_audit')
    output.mkdir(mode=0o700)
    base.put(output/'aggregate.json',report)
    print('state reconstruction, independent scores and paired intervals passed',name,file_sha256(output/'aggregate.json'))


if __name__=='__main__':
    main()
