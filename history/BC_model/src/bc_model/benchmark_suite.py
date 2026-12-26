"""Grouped development benchmarks. Arrays stay local; summaries contain no keys.

All fits are called with train targets only. Each method must return one value
for every evaluation unit. Unavailable studies belong in the gap ledger, not
in the denominator of a different study.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import rel_entr

from .joint_split import canonical_sha256
from .paired_benchmark import compare_oof
from .task_protocol import REMODELING, RESPONSE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def groups(keys):
    keys = np.asarray(keys)
    order = np.argsort(keys, kind='stable')
    for part in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
        yield part


def split_folds(ids, partitions):
    """Bind a fixed outer development fold to every unique patient, without resplitting."""
    require(len(ids) == len(set(ids)) and len(partitions) >= 2, 'duplicate patient or insufficient folds')
    universe, assignments = set(ids), {}
    for fold, (train, held) in enumerate(partitions):
        require(train and held and len(set(train)) == len(train) and len(set(held)) == len(held),
                'empty or repeated fold member')
        require(not set(train).intersection(held) and set(train).union(held) == universe, 'patient leakage or missing fold member')
        require(not set(held).intersection(assignments), 'duplicate held-out patient')
        assignments.update(dict.fromkeys(held, fold))
    require(set(assignments) == universe, 'incomplete out-of-fold coverage')
    return np.array([assignments[i] for i in ids], dtype=np.int32)


def hash_folds(ids, count, seed):
    order = sorted(ids, key=lambda key: canonical_sha256([seed, str(key)]))
    held = [order[i::count] for i in range(count)]
    return split_folds(ids, [([x for x in order if x not in set(test)], test) for test in held])


def crossfit_feature(x, paired_target, outer, held_fold, inner, predictor):
    """Build one feature for one outer split, retaining response-only patients.

    Inputs here are patient-level baseline rows, never post-treatment features.
    The callback must refit its entire pipeline on the supplied training rows.
    Neither missingness nor the target is included in the returned features.
    """
    n = len(outer)
    require(x.ndim == 2 and len(x) == n and outer.shape == inner.shape == paired_target.shape == (n,),
            'invalid nested inputs')
    require(np.isfinite(x).all() and not np.isinf(paired_target).any(), 'invalid nested measurements')
    train = outer != held_fold
    require(train.any() and (~train).any() and len(np.unique(inner[train])) >= 2, 'insufficient nested folds')
    out = np.full(n, np.nan)
    trace = []
    for query in [train & (inner == k) for k in np.unique(inner[train])] + [~train]:
        fit = train & ~query & np.isfinite(paired_target)
        require(fit.any() and query.any(), 'empty nested fitting or prediction set')
        values = np.asarray(predictor(x[fit], paired_target[fit], x[query]))
        require(values.shape == (int(query.sum()),) and np.isfinite(values).all(), 'invalid nested predictions')
        out[query] = values
        trace.append({'fit': np.flatnonzero(fit).tolist(), 'query': np.flatnonzero(query).tolist()})
    require(np.isfinite(out).all(), 'missing cross-fitted prediction')
    return out, trace


def field_graph(xy, k):
    """One complete field only. Exclude self explicitly, including distance ties."""
    from scipy.sparse import csr_matrix
    n = len(xy)
    require(xy.shape == (n, 2) and n > k > 0 and np.isfinite(xy).all(), 'invalid field')
    idx = cKDTree(xy).query(xy, k=k + 1, workers=1)[1]
    self_mask = idx == np.arange(n)[:, None]
    require(np.all(self_mask.sum(axis=1) == 1), 'ambiguous coincident coordinates')
    neighbors = idx[~self_mask].reshape(n, k)
    row = np.repeat(np.arange(n), k)
    directed = csr_matrix((np.ones(n*k, dtype=bool), (row, neighbors.ravel())), shape=(n, n))
    return neighbors, directed.maximum(directed.T)


def train_probe(x, y, test, strength):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=strength, max_iter=600, tol=1e-5, solver='lbfgs')
    model.fit(scaler.transform(x), y)
    require(np.max(model.n_iter_) < model.max_iter, 'probe did not converge')
    require(np.array_equal(model.classes_, np.arange(len(model.classes_))), 'class dictionary mismatch')
    return model.predict_proba(scaler.transform(test))


def cat_probe(x, y, test, config):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(**config['catboost'], random_seed=config['seed'],
                               allow_writing_files=False, verbose=False)
    model.fit(x, y)
    require(np.array_equal(model.classes_, np.arange(len(model.classes_))), 'class dictionary mismatch')
    return model.predict_proba(test, thread_count=1)


def response_predictions(cell_mean, bag_mean, labels, folds, cfg):
    names = cfg['tracks']['gse_static']['methods']
    require(len(labels) == len(folds) == len(cell_mean) == len(bag_mean), 'length mismatch')
    result = {name: np.full(len(labels), np.nan) for name in names}
    for fold in np.unique(folds):
        fit, test = folds != fold, folds == fold
        y = labels[fit]
        require(set(y.tolist()) == {0, 1}, 'training fold missing a class')
        result['train_prevalence'][test] = y.mean()
        for key, features in [('rna_logistic', cell_mean), ('bag_equal_logistic', bag_mean)]:
            result[key][test] = train_probe(features[fit], y, features[test], cfg['gse']['logistic_C'])[:, 1]
        result['rna_catboost'][test] = cat_probe(cell_mean[fit], y, cell_mean[test], cfg)[:, 1]
    return result


def regional_controls(baseline, followup, folds, cfg):
    """Fit controls on audited data only. Caller must externally verify all clinical evidence.

    Columns: whole, baseline core, border, followed by already known plan indicators
    and any predeclared baseline adjustment columns. Never accept future covariates.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from catboost import CatBoostRegressor
    require(baseline.ndim == 2 and baseline.shape[1] >= 3 and len(folds) == len(baseline)
            and followup.shape == (len(folds),) and len(np.unique(folds)) >= 2, 'invalid design')
    require(np.isfinite(baseline).all() and np.isfinite(followup).all() and (followup >= 0).all(), 'invalid data')
    out = {}
    for fold in np.unique(folds):
        fit, test = folds != fold, folds == fold
        y = followup[fit]
        predictions = constants(baseline[fit, 1], y, baseline[test, 1])
        for name, end in [('nonspatial', 1), ('core', 2), ('border', 3)]:
            z = np.column_stack([baseline[:, :end], baseline[:, 3:]])
            sc = StandardScaler().fit(z[fit])
            model = Ridge(alpha=1.).fit(sc.transform(z[fit]), y)
            predictions[name+'_ridge'] = model.predict(sc.transform(z[test]))
            if end >= 2:
                model = CatBoostRegressor(**cfg['catboost'], random_seed=cfg['seed'],
                                          verbose=False, allow_writing_files=False)
                predictions[name+'_catboost'] = model.fit(z[fit], y).predict(z[test], thread_count=1)
        for key, value in predictions.items():
            out.setdefault(key, np.full(len(folds), np.nan))[test] = value
    return out


def constants(x_train, y_train, x_test):
    output = {'no_change': x_test.copy()}
    for name, stat in [('mean', np.mean), ('median', np.median)]:
        output[f'train_{name}_followup'] = np.broadcast_to(stat(y_train, axis=0), x_test.shape).copy()
        output[f'train_{name}_delta'] = x_test + stat(y_train - x_train, axis=0)
    return output


def classification_scores(y, pred, n_classes):
    require(y.shape == pred.shape and y.ndim == 1 and y.size and y.dtype.kind in 'iu'
            and pred.dtype.kind in 'iu' and 0 <= min(y.min(), pred.min())
            and max(y.max(), pred.max()) < n_classes, 'invalid class labels')
    cm = np.bincount(y.astype(int)*n_classes + pred, minlength=n_classes**2).reshape(n_classes, n_classes)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    valid = denom > 0
    return float(np.mean(2 * np.diag(cm)[valid] / denom[valid])), cm


def composition_errors(counts, estimates):
    """Per-center base-2 JSD (not its square root), vectorized for full fields."""
    require(counts.shape == estimates.shape and counts.ndim == 2, 'composition mismatch')
    require(all(np.isfinite(v).all() and (v >= 0).all() and (v.sum(1) > 0).all()
                for v in (counts, estimates)), 'invalid composition')
    p = counts / counts.sum(axis=1, keepdims=True)
    q = estimates / estimates.sum(axis=1, keepdims=True)
    m = (p+q)/2
    return ((rel_entr(p, m) + rel_entr(q, m)).sum(1) / (2*np.log(2))).clip(0, 1)


def summarize(track, folds, patient_scores, cfg, secondary=None):
    """Same patients and same bootstrap indices for every contrast in one track."""
    spec = cfg['tracks'][track]
    ref = spec['reference']
    require(set(patient_scores) == set(spec['methods']) and ref in patient_scores, 'method set mismatch')
    n = len(folds)
    require(len(np.unique(folds)) >= 2 and folds.shape == (n,), 'invalid patient folds')
    for v in patient_scores.values():
        require(v.shape == (n,) and np.isfinite(v).all(), 'incomplete patient coverage')
    boot = np.random.default_rng(cfg['seed']).integers(0, n, (cfg['resamples'], n))
    direction = 1 if spec['metric'] == 'patient_macro_f1' else -1
    rows = []
    for name in spec['methods']:
        v = patient_scores[name]
        d = direction*(v-patient_scores[ref])
        row = {'track': track, 'task': spec['task'], 'method': name, 'metric': spec['metric'],
               'n': n, 'score': float(v.mean()), 'reference': ref,
               'fold_scores': [float(v[folds == k].mean()) for k in np.unique(folds)],
               'aux': (secondary or {}).get(name, {})}
        if name != ref:
            row.update(improvement=float(d.mean()), median=float(np.median(d)),
                       interval=np.quantile(d[boot].mean(axis=1), [.025, .975]).tolist(),
                       wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))
        rows.append(row)
    return rows


def scalar_report(task, folds, truth, outputs, reference):
    """Bridge aligned arrays to the strict project-level patient scorer."""
    require(task in (RESPONSE, REMODELING) and truth.shape == folds.shape and truth.ndim == 1, 'invalid scalar task')
    def rows(values, key):
        require(values.shape == truth.shape, 'prediction shape mismatch')
        return [{'patient': str(i), 'fold': str(f), key: float(v), 'reason': None}
                for i, (v, f) in enumerate(zip(values, folds))]
    return compare_oof(task, rows(truth, 'target'), {k: rows(v, 'value') for k, v in outputs.items()}, reference=reference)
