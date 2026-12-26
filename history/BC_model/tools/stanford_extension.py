"""Stanford-only development extension. No clinical source or new split is accepted."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from importlib.metadata import version
from itertools import combinations
import os
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import run_public_benchmarks as base
from bc_model.benchmark_suite import require
from bc_model.joint_split import canonical_sha256
from bc_model.task_json import read_json

TRACK = 'stanford_annotation'
REF = 'markers_linear'
FREQ = ('field_frequency', 'permuted_frequency', 'quiche_frequency')
MIX = ('marker_dictionary', 'permuted_dictionary', 'cellcharter_dictionary')
METHODS = FREQ + MIX
PREVIOUS = base.WORK/'public_v1'
PRIOR_SHA = '8885aa341488e703916601faecf03ca96e520ea6a2c99e5c035887f24a4555e2'
QUICHE = base.ASSETS/'upstream/jranek__QUICHE'
SOURCE = '5f97f764b42a384f34c96d7356bb58684582becb9f1c0b420aff8bb3331fcb54'
LICENSE = 'a754a027fa279f372300b25504b03412516b20bdf89dea05fd8ca031f3449f65'
GMM = dict(n_components=12, covariance_type='diag', reg_covar=1e-4, n_init=1, max_iter=300, tol=.001)


def quiche_kernel():
    """Keep only the audited MIT function, without importing R, notebooks or the package."""
    code = base.check(QUICHE/'src/quiche/tools/metrics.py', SOURCE).read_text().splitlines(True)
    license_text = base.check(QUICHE/'LICENSE', LICENSE).read_text().splitlines()
    text = ''.join('# '+line+'\n' for line in license_text)
    text += '# QUICHE a9077f24, metrics.py lines 14–65 only.\n'
    text += 'import pandas as pd\nimport numpy as np\nimport anndata\nfrom scipy.sparse import csr_matrix\n'
    return (text + ''.join(code[13:65])).encode('utf8')


def design():
    prior = read_json(base.check(PREVIOUS/'verification.json', PRIOR_SHA))
    lock = read_json(base.check(PREVIOUS/'design.lock.json', prior['lock']))
    for name, digest in lock['sources'].items():
        base.check(base.PROJECT/name, digest)
    for path in (base.STANFORD, base.WORK/'deps/cc_public_kernel.py'):
        base.check(path, base.PINNED[path])
    for path in ('stanford/oof.npz', 'stanford/fit_trace.json'):
        report = read_json(base.check(PREVIOUS/'stanford/report.json', prior['reports']['stanford']))
        base.check(PREVIOUS/path, report['file_sha256'][Path(path).name])
    cfg = lock['design']
    require(cfg['scope'] == 'public_technical_development_only' and cfg['tonic']['eligible_for_main'] is False,
            'technical scope required')
    cfg['tracks'] = {TRACK: {**cfg['tracks'][TRACK], 'methods': [REF, *METHODS]}}
    runtime = {k: version(k) for k in ('numpy', 'scipy', 'h5py', 'scikit-learn', 'pandas', 'anndata')}
    runtime['python'] = sys.version
    require(all(v == prior['runtime'][k] for k,v in runtime.items() if k in prior['runtime']), 'runtime drift')
    return dict(protocol='stanford_primary_annotation_extension_1', prior=PRIOR_SHA, split=lock['splits']['stanford'],
                cfg=cfg, gmm=GMM, runtime=runtime, source=SOURCE, license=LICENSE,
                kernel=hashlib.sha256(quiche_kernel()).hexdigest(), runner=base.file_sha256(Path(__file__).resolve()))


def load_kernel(root, lock):
    path = base.check(root/'quiche_numeric.py', lock['kernel'])
    spec = importlib.util.spec_from_file_location('quiche_numeric', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_niche_composition


def nested_predictions(x, y, selected, fold, frozen, strength, probe=base.suite.train_probe):
    """At (outer, query), exclude both groups. Reuse one fit for each unordered pair."""
    levels = np.unique(fold)
    require(len(levels) >= 3 and np.array_equal(levels, np.arange(len(levels))), 'invalid folds')
    nested = np.full((len(levels), len(y)), -1, dtype=np.int16)
    for k in levels:
        nested[k, fold == k] = frozen[fold == k]
    trace = []
    for a, b in combinations(levels, 2):
        query = (fold == a) | (fold == b)
        train = selected & ~query
        require(train.any() and set(y[train]) == set(range(7)), 'incomplete inner class support')
        p = probe(x[train], y[train], x[query], strength)
        require(p.shape == (query.sum(), 7) and np.isfinite(p).all(), 'inner prediction failure')
        z = p.argmax(1)
        nested[a, fold == b] = z[fold[query] == b]
        nested[b, fold == a] = z[fold[query] == a]
        trace.append(dict(held=[int(a),int(b)], fit=int(train.sum()), query=int(query.sum())))
    require(nested.min() >= 0 and nested.max() < 7, 'incomplete cross-fit')
    return nested, trace


def context_frequency(labels, edges, fields, kernel):
    import anndata
    import pandas as pd
    n, k = edges.shape
    require(n == len(labels) and k == 8 and labels.min() >= 0 and labels.max() < 7, 'invalid context')
    obs = anndata.AnnData(shape=(n, 0))
    obs.obs['cell_cluster'] = pd.Categorical(labels, categories=range(7))
    obs.obsp['spatial_connectivities'] = csr_matrix((np.ones(n*k, dtype=np.int8), edges.ravel(),
                                                   np.arange(0, n*k+1, k)), shape=(n,n))
    result, missing = kernel(obs)
    values = np.asarray(result.X)
    require(not missing and values.shape == (n,7), 'QUICHE coverage failure')
    eye = np.eye(7)
    for ix in fields:
        require(np.array_equal(values[ix], eye[labels[edges[ix]]].mean(1)), 'composition kernel disagreement')
    return values


def dictionary_features(x, context, train, test, seed):
    # Fit unsupervised transforms only on the selected centers from the outer training patients.
    def features(mask):
        return x[mask] if context is None else np.column_stack([x[mask],context[mask]])
    fit = features(train)
    scaler = StandardScaler().fit(fit)
    z = scaler.transform(fit).astype(float)
    model = GaussianMixture(random_state=seed, **GMM).fit(z)
    require(model.converged_, 'dictionary did not converge; no replacement fit')
    return model.predict_proba(z), model.predict_proba(scaler.transform(features(test)).astype(float)), int(model.n_iter_)


def run(root, lock, out):
    cfg = lock['cfg']
    s = cfg['stanford']
    kernel = load_kernel(root, lock)
    import cc_public_kernel
    require(Path(cc_public_kernel.__file__).resolve() == base.WORK/'deps/cc_public_kernel.py', 'unexpected kernel')
    with np.load(PREVIOUS/'stanford/oof.npz', allow_pickle=False) as data:
        patient, fov, folds, y, selected, xy, edges, frozen = (
            data[key] for key in ('patient','fields','folds','y','selected','xy','neighbors',REF))
    with h5py.File(base.STANFORD, 'r') as f:
        ids, assignment, source_patient, source_fov = base.stanford_index(f,cfg)
        require(np.array_equal(assignment, folds) and np.array_equal(patient, source_patient)
                and np.array_equal(source_fov, fov) and np.array_equal(f['obs/'+s['labels']+'/codes'][:], y)
                and canonical_sha256([[p,int(k)] for p,k in zip(ids,folds)]) == lock['split']['assignment_sha256'],
                'Stanford rows or patient folds changed')
        keep = ~np.isin(f['var/_index'].asstr()[:], s['excluded_markers'])
        x = f['X'][:,keep].astype(np.float32)
    require(x.shape == (len(y),35) and np.isfinite(x).all() and selected.dtype == bool
            and np.all(np.bincount(patient[selected]) == s['train_cells_per_patient']), 'input or sampling drift')
    near, _, rings = base.stanford_features(x,xy,fov,cfg)
    require(np.array_equal(near, edges), 'graph changed')
    fold = folds[patient]
    nested, inner = nested_predictions(x,y,selected,fold,frozen,s['linear_C'])
    print('10 nested fits complete',flush=True)
    fields = list(base.suite.groups(fov))
    pred = {name: np.full_like(y,-1) for name in METHODS}
    outer = []
    for k in np.unique(folds):
        test = fold == k
        train = selected & ~test
        trace = dict(fold=int(k),train=np.flatnonzero(folds!=k).tolist(),test=np.flatnonzero(folds==k).tolist(),em={})
        def fit_readout(name, tr, te):
            p = base.suite.train_probe(np.column_stack([x[train],tr]), y[train],
                                       np.column_stack([x[test],te]), s['linear_C'])
            require(p.shape == (test.sum(),7) and np.isfinite(p).all(), 'invalid outer predictions')
            pred[name][test] = p.argmax(1)
        for name, graph in zip(FREQ, (None,edges[1],edges[0])):
            if graph is None:
                values = np.empty((len(y),7))
                for ix in fields:
                    onehot = np.eye(7)[nested[k,ix]]
                    values[ix] = (onehot.sum(0)-onehot)/(len(ix)-1)
            else:
                values = context_frequency(nested[k],graph,fields,kernel)
            fit_readout(name,values[train],values[test])
        for name, context in zip(MIX, (None,rings[1],rings[0])):
            tr, te, steps = dictionary_features(x,context,train,test,cfg['seed'])
            trace['em'][name] = steps
            fit_readout(name,tr,te)
        outer.append(trace)
        print('held fold',int(k),'complete',flush=True)
    base.save(out/'oof.npz',folds=folds, **pred)
    base.put(out/'fit_trace.json',dict(inner=inner,outer=outer))
    scores, aux = {}, {}
    people = list(base.suite.groups(patient))
    for name,v in {REF:frozen,**pred}.items():
        pooled, cm = base.suite.classification_scores(y,v,7)
        scores[name] = np.array([base.suite.classification_scores(y[ix],v[ix],7)[0] for ix in people])
        aux[name] = dict(pooled_macro_f1=pooled, cells=len(y), confusion=cm.tolist())
    return base.suite.summarize(TRACK,folds,scores,cfg,aux)


def run_directory(name):
    require(name.isascii() and name.replace('_','').isalnum(), 'invalid run name')
    root = base.WORK/name
    require(root.resolve() == root and name.startswith('stanford_ext_'), 'unexpected path')
    return root


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['freeze','run'])
    cli.add_argument('--run', required=True)
    cli.add_argument('--lock')
    args = cli.parse_args()
    os.umask(0o077)
    root = run_directory(args.run)
    path = root/'design.lock.json'
    if args.action == 'freeze':
        lock = design()
        root.mkdir(exist_ok=False)
        with (root/'quiche_numeric.py').open('xb') as f:
            f.write(quiche_kernel())
        base.put(path,lock)
        print('lock',base.file_sha256(path))
        return
    lock = read_json(base.check(path,args.lock))
    require(lock == design(), 'design drift')
    out = root/'results'
    out.mkdir(exist_ok=False)
    rows = run(root,lock,out)
    hashes = {n:base.file_sha256(out/n) for n in ('fit_trace.json','oof.npz')}
    base.put(out/'report.json',dict(lock=args.lock,rows=rows,files=hashes))
    print('report',base.file_sha256(out/'report.json'))


if __name__ == '__main__':
    main()
