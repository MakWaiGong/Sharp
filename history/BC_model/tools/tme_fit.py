"""Single-recipe, outer-training-only fits for the two public development tracks.

A fit sees only its training matrix, its labels if supervised, and optionally
same-field neighbor markers. No inner tuning, validation callback or checkpoint
selection. Held-out classes are not arguments to any fit or readout.
"""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from bc_model.benchmark_suite import require
from bc_model.tme_jepa import TMEJEPA

COMMON = dict(d=32, projections=128, mask=.30, sig_weight=.02, reconstruction=.1,
              lr=.0025, weight_decay=.01, clip=1., ema_decay=.99, seed=20261219)
RECIPES = {
    'stanford': dict(**COMMON, batch=1536, warmup=3, joint=16, graph_drop=.2, jepa_weight=.1,
                     class_exponent=.25, methods=['marker_dictionary','tme_spatial','tme_no_graph',
                                                  'tme_permuted','tme_missing_xy','ema_spatial'],
                     primary='tme_spatial'),
    'gse': dict(**COMMON, batch=384, warmup=16, joint=0, components=3, probe_C=.01, raw_C=.1,
                methods=['train_prevalence','rna_logistic','tme_rna','ema_rna'], primary='tme_rna')}


def _tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def train_encoder(x, labels, neighbor_values, cfg, fold, device, *, ema=False):
    """Learn a fresh representation. Scale on selected training centers only."""
    name = 'rna' if labels is None else 'protein'
    require(len(x) >= 2 and np.isfinite(x).all() and bool(cfg['joint']) == (labels is not None), 'training input')
    seed = cfg['seed'] + int(fold)
    torch.manual_seed(seed)
    streams = [torch.Generator(device=device).manual_seed(seed + i*100) for i in (1,2,3)]
    order, masking, drop = streams
    sc = StandardScaler().fit(x)
    t = _tensor(sc.transform(x), device)
    neighbors = None
    if neighbor_values is not None:
        require(neighbor_values.shape == (len(x), 8, x.shape[1]) and np.isfinite(neighbor_values).all(), 'graph values')
        neighbors = _tensor(sc.transform(neighbor_values.reshape(-1,x.shape[1])).reshape(neighbor_values.shape),device)
    if labels is not None:
        y = torch.as_tensor(labels,device=device,dtype=torch.long)
        counts = np.bincount(labels, minlength=7)
        require(len(counts)==7 and counts.min()>0 and len(labels)==len(x), 'training label coverage')
        weights = _tensor(counts.astype(float)**-cfg['class_exponent'],device)
    net = TMEJEPA({name:x.shape[1]}, d=cfg['d'], projections=cfg['projections']).to(device)
    teacher = copy.deepcopy(net).requires_grad_(False).eval() if ema else None
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    epochs = cfg['warmup']+cfg['joint']
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0002)
    history = []
    for epoch in range(epochs):
        losses = []
        batches = list(torch.randperm(len(x),device=device,generator=order).split(cfg['batch']))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for ids in batches:
            v = t[ids]
            measured = torch.ones_like(v,dtype=torch.bool)
            graph = present = None
            if neighbors is not None:
                nx = neighbors[ids]
                graph = nx, torch.ones_like(nx,dtype=torch.bool)
                present = torch.rand(len(v),device=device,generator=drop) >= cfg['graph_drop']
            opt.zero_grad(set_to_none=True)
            loss,state,spatial,parts = net.masked_objective(name,v,measured,graph,generator=masking,
                    probability=cfg['mask'],sig_weight=cfg['sig_weight'],reconstruction=cfg['reconstruction'],
                    context_present=present,ema_control=teacher)
            ce = v.new_zeros(())
            if epoch >= cfg['warmup']:
                logits = net.classify(state,spatial)
                if present is not None:
                    # Whole-neighborhood dropout, not permutation of labels or of split membership.
                    plain = net.classify(*net.local(name,v,measured))
                    logits = torch.where(present[:,None],logits,plain)
                ce = F.cross_entropy(logits,y[ids],weight=weights)
                loss = ce + cfg['jepa_weight']*loss
            losses.append(torch.cat((loss.detach()[None],parts,ce.detach()[None])))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
            opt.step()
            if teacher is not None:
                with torch.no_grad():
                    for old,fresh in zip(teacher.parameters(),net.parameters()):
                        old.lerp_(fresh,1-cfg['ema_decay'])
        schedule.step()
        history.append(torch.stack(losses).mean(0).cpu().numpy())
    require(np.isfinite(history).all(), 'nonfinite loss')
    state = {f'net.{k}':v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    state.update(center=sc.mean_, scale=sc.scale_, loss_history=np.asarray(history), seed=np.asarray(seed))
    return net.eval(), sc, state


@torch.inference_mode()
def encode(net, sc, name, x, ids, graph, device):
    """Return shared features for RNA, hard classes for protein; never read a label."""
    out = []
    for start in range(0,len(ids),8192):
        i = ids[start:start+8192]
        v = _tensor(sc.transform(x[i]), device)
        neighbor = None
        if graph is not None:
            raw = x[graph[i]]
            nx = _tensor(sc.transform(raw.reshape(-1,x.shape[1])).reshape(raw.shape), device)
            neighbor = nx,torch.ones_like(nx,dtype=torch.bool)
        z,s = net.local(name,v,torch.ones_like(v,dtype=torch.bool),neighbor)
        out.append((z.shared if name=='rna' else net.classify(z,s).argmax(-1)).cpu().numpy())
    return np.concatenate(out)


def probe(x, y, test, strength, state):
    sc = StandardScaler().fit(x)
    model = LogisticRegression(C=strength, max_iter=600, tol=1e-5, solver='lbfgs').fit(sc.transform(x),y)
    require(model.n_iter_.max()<600 and np.array_equal(model.classes_,np.arange(len(model.classes_))), 'probe fit')
    state.update(probe_mu=sc.mean_,probe_scale=sc.scale_,coef=model.coef_,intercept=model.intercept_,classes=model.classes_)
    return model.predict_proba(sc.transform(test))


def dictionary(x, y, test, seed, strength):
    if __package__:
        from .stanford_extension import GMM
    else:
        from stanford_extension import GMM
    sc = StandardScaler().fit(x)
    z = sc.transform(x).astype(float)
    gmm = GaussianMixture(random_state=seed,**GMM).fit(z)
    require(gmm.converged_, 'dictionary did not converge')
    state = dict(center=sc.mean_,scale=sc.scale_,mix=gmm.weights_,means=gmm.means_,precision=gmm.precisions_cholesky_)
    pred = probe(np.column_stack([x,gmm.predict_proba(z)]),y,
                 np.column_stack([test,gmm.predict_proba(sc.transform(test).astype(float))]),strength,state)
    return pred.argmax(1),state


def stanford_fold(data, fit, test, fold, cfg, device):
    x, y = data.x[fit],data.labels[fit]
    pred, state = dictionary(x,y,data.x[test],data.seed,data.linear_C)
    yield 'marker_dictionary',pred,state
    for method, graph in [('tme_spatial',data.neighbors), ('tme_no_graph',None),
                          ('tme_permuted',data.permuted), ('ema_spatial',data.neighbors)]:
        if graph is not None:
            # Context can include other training centers or non-centers, never an outer-test field.
            for part in (fit,test):
                require((data.fields[graph[part]]==data.fields[part,None]).all() and
                        (data.patients[graph[part]]==data.patients[part,None]).all() and
                        (graph[part]!=part[:,None]).all(), 'invalid graph boundary')
        nx = None if graph is None else data.x[graph[fit]]
        net,sc,state = train_encoder(x,y,nx,cfg,fold,device,ema=method.startswith('ema_'))
        yield method,encode(net,sc,'protein',data.x,test,graph,device),state
        if method=='tme_spatial':
            yield 'tme_missing_xy',encode(net,sc,'protein',data.x,test,None,device),state


def gse_fold(data, fit, test, fold, cfg, device):
    train_ids, test_ids = np.unique(data.patients[fit]),np.unique(data.patients[test])
    y = np.array([data.outcomes[p] for p in train_ids])
    require(set(y)=={0,1} and not set(train_ids)&set(test_ids), 'invalid response fit')
    def pooled(z, ix, keys):
        return np.array([z[data.patients[ix]==key].mean(0,dtype=float) for key in keys])
    yield 'train_prevalence', np.full(len(test_ids),y.mean()), dict(counts=np.bincount(y))
    state = {}
    raw = probe(pooled(data.x[fit],fit,train_ids),y,pooled(data.x[test],test,test_ids),cfg['raw_C'],state)
    yield 'rna_logistic',raw[:,1],state
    for method in ['tme_rna','ema_rna']:
        net,sc,state = train_encoder(data.x[fit],None,None,cfg,fold,device,ema=method.startswith('ema_'))
        def features(ix,keys):
            return pooled(encode(net,sc,'rna',data.x,ix,None,device),ix,keys)
        x = features(fit,train_ids)
        pca = PCA(n_components=cfg['components'],svd_solver='full').fit(x)
        state.update(pca_center=pca.mean_,pca_components=pca.components_)
        p = probe(pca.transform(x),y,pca.transform(features(test,test_ids)),cfg['probe_C'],state)
        yield method,p[:,1],state
