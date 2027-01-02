"""Two synthetic batches, two fixed methods. Never reads a production view or submits real runs."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
from multiprocessing import get_context
from pathlib import Path
from statistics import correlation, fmean
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from methods.tme_jepa.src.adt import fit_rna_to_adt, predict_rna_to_adt
from methods.tme_jepa.src.artifacts import digest, encode, source_digest
from methods.tme_jepa.src.config import METHOD, check_design, recipe
from methods.tme_jepa.src.inputs import require
from tme_lab import Lab

sys.path.insert(0, str(METHOD.parents[1] / 'tests'))
try:
    from test_native_end_to_end import Batch, store
    from test_native_representation import ADT_BATCHES, ADT_SCALE, csr
finally:
    sys.path.pop(0)


ENTRY = 'rna_to_adt_citeseq'
SEED, CELLS, GENES, PROTEINS = 20270102, 256, 24, 6
RIDGE = dict(alpha=1.0, intercept=True, input='log1p', nonnegative_output=True)


def _generate():
    # Shared low-rank signal, independently sampled batches and a small batch shift.
    axes = np.random.default_rng(SEED).normal(0, .35, (4, GENES + PROTEINS))
    data = {}
    for index, uid in enumerate(ADT_BATCHES):
        rng = np.random.default_rng(SEED + 1 + index)
        latent = rng.standard_normal((CELLS, 4))
        shift = rng.normal(0, .12, (1, GENES + PROTEINS))
        counts = rng.poisson(np.exp(np.clip(1 + latent @ axes + shift, -2, 3)))
        data[uid] = counts[:, :GENES], counts[:, GENES:]
    return data


def _freeze(root, fold, data, cfg):
    b = Batch(root, ENTRY, stages=['train', 'test'], fold=fold)
    prepared = b.payload / 'prepared/zplatform_v1'
    folder = prepared / 'training' / f'fold_{fold}'
    folder.mkdir(parents=True)
    genes = [f'g{i}' for i in range(GENES)]
    symbols = [f'p{i}' for i in range(PROTEINS)]
    names = ['ADT_' + s for s in symbols]
    barcodes = [f'toy{i:03d}' for i in range(CELLS)]
    for uid, (x, y) in data.items():
        ids = [uid + ':' + key for key in barcodes]
        store(prepared / f'{uid}.json', dict(schema_version='1.0', dataset_id=b.row['dataset_id'], unit_id=uid,
              paired=True, cell_ids=ids, barcodes=barcodes, batch_ids=[uid] * CELLS, input_scale='raw_counts',
              target_scale=ADT_SCALE, feature_names=genes, protein_feature_names=names, protein_feature_symbols=symbols))
        with h5py.File(prepared / f'{uid}.rna.h5', 'w') as h:
            csr(h, sparse.csr_matrix(x, dtype=np.float32))
        if uid == ADT_BATCHES[fold]:
            ref = dict(sample_ids=ids, feature_names=names)
            b.doc['roster']['units'] = {uid: ref}
            b.truth = {'units': {uid: dict(**ref, raw_counts=y.tolist())}}
        else:
            with h5py.File(folder / f'{uid}.protein.h5', 'w') as h:
                csr(h, sparse.csr_matrix(y, dtype=np.float32))
                h['sample_ids'], h['feature_names'] = ids, names
    b.register()
    b.grant['views'] = []
    for method, code, config in [('tme_jepa', source_digest(), asdict(cfg)),
                                 ('ridge', digest(Path(__file__).read_bytes()), RIDGE)]:
        b.grant['views'].append(dict(method=method, view_id='view1', sha256=b.pin))
        b.identities.append(dict(run_id=method + '_run', method=method, code_sha256=code,
                                 config_sha256=digest(encode(config))))
    store(b.operator, b.grant)
    b.freeze()
    return b


def _predict(method, train, test, cfg):
    """Fresh process per fit. Receives only the two projections and fixed settings."""
    if method == 'tme_jepa':
        net, log = fit_rna_to_adt(train, cfg)
        require(len(log) == cfg.steps, 'incomplete training')
        return predict_rna_to_adt(net, test)
    require(method == 'ridge', 'unknown control')
    uid, unit = next(iter(test['inputs'].items()))
    source, inputs = next(iter(train['inputs'].items()))
    target = train['targets'][source]
    require(inputs['sample_ids'] == target['sample_ids'] and inputs['feature_names'] == unit['feature_names']
            and target['feature_names'] == unit['target_feature_names'] and target['scale'] == ADT_SCALE,
            'control axis mismatch')

    def design(record):
        return np.log1p(record['modalities']['rna']['expression'].toarray().astype(np.float64))

    x, y = design(inputs), target['values'].toarray().astype(np.float64)
    xc = x - x.mean(axis=0)
    w = np.linalg.solve(xc.T @ xc + RIDGE['alpha'] * np.eye(x.shape[1]), xc.T @ (y - y.mean(axis=0)))
    values = (design(unit) - x.mean(axis=0)) @ w + y.mean(axis=0)
    return {uid: dict(sample_ids=list(unit['sample_ids']), feature_names=list(target['feature_names']),
                      scale=ADT_SCALE, values=values.clip(min=0).tolist())}


def _seal(b, cfg):
    op, fold = Lab(b.operator), b.doc['fold']
    for identity in b.identities:
        method = identity['method']
        task = op.tasks.open(ENTRY, project=METHOD.parents[1], method=method, view_id='view1')
        train, test = task.load('train', fold=fold), task.load('test', fold=fold)
        require(set(train['inputs']) == set(train['targets']) == {ADT_BATCHES[1-fold]}
                and set(test['inputs']) == {ADT_BATCHES[fold]} and test['targets'] is None
                and not test['test_labels_included'] and test['view_sha256'] == train['view_sha256'] == b.pin,
                'wrong fold or unmasked projection')
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as worker:
            units = worker.submit(_predict, method, train, test, cfg).result()
        options = dict(view_id='view1', method=method, run_id=identity['run_id'])
        predictions = dict(units=units, view_sha256=b.pin, code_sha256=identity['code_sha256'],
                           config_sha256=identity['config_sha256'])
        r = op.runs.submit_native(**options, predictions=predictions)
        require(r['rows'] == CELLS and not r['scored'] and not r['truth_opened']
                and r == op.runs.verify_native(**options, expected_sha256=r['sha256']), 'invalid receipt')
        b.receipts.append(dict(batch_id='batch1', run_id=r['run_id'], sha256=r['sha256']))
    store(b.custodian, b.ev)
    check = Lab(b.custodian).evaluation.check_native_batch('batch1')
    require(check['n_runs'] == 2 and not check['truth_opened'] and not (b.batch / 'truth.json').exists(),
            'failed pre-score check')


def _recompute(b, row):
    uid = ADT_BATCHES[b.doc['fold']]
    truth = b.answers['units'][uid]
    raw = (b.run / row['run_id'] / 'submission.json').read_bytes()
    require(digest(raw) == row['submission_sha256'], 'prediction changed after scoring')
    pred = json.loads(raw)['units'][uid]
    require(all(pred[k] == truth[k] for k in ('sample_ids', 'feature_names')), 'unexpected output order')
    actual = [[math.log1p(x) for x in line] for line in truth['raw_counts']]
    pairs = list(zip(zip(*actual), zip(*pred['values'])))

    def ranks(x):
        return pd.Series(x).rank(method='average').tolist()

    metrics = dict(mae=fmean(abs(a - p) for y, z in pairs for a, p in zip(y, z)),
                   pearson_macro_feature=fmean(correlation(y, z) for y, z in pairs),
                   spearman_macro_feature=fmean(correlation(ranks(y), ranks(z)) for y, z in pairs))
    require(row['counts'] == dict(n_cells=CELLS, n_features=PROTEINS, defined_correlation_features=PROTEINS,
                                  undefined_correlation_features=0), 'wrong denominators')
    require(metrics.keys() == row['metrics'].keys() and all(abs(v - row['metrics'][k]) < 1e-10
            for k, v in metrics.items()), 'independent metric check failed')


def _score(b):
    store(b.batch / 'truth.json', b.answers)
    evaluator = Lab(b.custodian).evaluation
    report = evaluator.score_native('batch1')
    pin = report['report_sha256']
    require(report['purpose'] == 'synthetic' and not report['rankable'] and report['complete']
            and evaluator.replay_native('batch1', expected_sha256=pin)['matched'], 'incomplete report or replay')
    for row in report['runs']:
        _recompute(b, row)
    return dict(fold=b.doc['fold'], report_sha256=pin, plan_sha256=report['plan_sha256'],
                metrics={r['method']: r['metrics'] for r in report['runs']}, replayed=True, recomputed=True)


def run():
    check_design(1)
    cfg = recipe(seed=17, steps=160, batch_size=64, width=32)
    data = _generate()
    with TemporaryDirectory() as tmp:
        batches = [_freeze(Path(tmp).resolve() / str(i), i, data, cfg) for i in range(2)]
        for b in batches:
            _seal(b, cfg)
        results = [_score(b) for b in batches]
    mean = {m: {k: fmean(r['metrics'][m][k] for r in results) for k in scores}
            for m, scores in results[0]['metrics'].items()}
    return dict(purpose='synthetic', rankable=False, entry_id=ENTRY, seed=SEED, cells_per_batch=CELLS,
                genes=GENES, proteins=PROTEINS, model=asdict(cfg), ridge=RIDGE, folds=results, fold_mean=mean)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
