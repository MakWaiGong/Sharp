"""Offline replay of development OOF predictions, without fitting or using the suite scorers.

Only the aggregate receipt leaves the run directory. A lock and four independent
report digests are required, not trusted just because they appeared on disk.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path
import zipfile

import h5py
import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn import metrics

from audit_benchmark_assets import checked, public_results
from run_public_benchmarks import (ASSETS, CFG, GSE, OLD, PROJECT, ROOT, STANFORD,
                                   TONIC_META, WORK, check, file_sha256, legacy, put)
from bc_model.joint_split import canonical_sha256


def ensure(condition, what):
    if not condition:
        raise ValueError(what)


def close(x, y, what, tol=1e-10):
    a, b = np.asarray(x), np.asarray(y)
    ensure(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
           and np.allclose(a, b, rtol=0, atol=tol), what)


def document(path):
    return json.loads(path.read_bytes())


def verify_split(split, keys, folds, held):
    ensure(len(set(keys)) == len(keys) == split['n'] and len(folds) == len(keys), 'split size')
    ensure([len(g) for g in held] == split['outer_sizes'], 'fold sizes')
    pairs = [[p, int(k)] for p, k in zip(keys, folds)]
    ensure(canonical_sha256(pairs) == split['assignment_sha256'], 'assignment digest')
    for k, ids in enumerate(held):
        ensure({p for p, f in pairs if f == k} == set(ids), 'held patient membership')


def contrast(delta, draws):
    return dict(improvement=float(np.mean(delta)), median=float(np.median(delta)),
                interval=np.percentile(np.mean(delta[draws], axis=1), [2.5, 97.5]).tolist(),
                wins=int(sum(delta > 0)), ties=int(sum(delta == 0)), losses=int(sum(delta < 0)))


def replay(track, rows, values, folds, design):
    spec = design['tracks'][track]
    subset = [r for r in rows if r['track'] == track]
    ensure([r['method'] for r in subset] == spec['methods'] and set(values) == set(spec['methods']), 'method coverage')
    n, ref = len(folds), spec['reference']
    sign = 1 if track == 'stanford_annotation' else -1
    draws = np.random.default_rng(design['seed']).choice(n, size=(design['resamples'], n), replace=True)
    tol = 1e-7 if track == 'stanford_neighborhood' else 1e-10
    for r in subset:
        name = r['method']
        v = values[name]
        ensure(v.shape == (n,) and r['n'] == n and r['reference'] == ref
               and all(r[key] == spec[key] for key in ('metric', 'task')), 'protocol mismatch')
        close(r['score'], np.average(v), name, tol)
        close(r['fold_scores'], [np.average(v[folds == k]) for k in sorted(set(folds))], name+' folds', tol)
        if name != ref:
            for key, value in contrast(sign * (v - values[ref]), draws).items():
                close(r[key], value, name+' '+key, tol)
    return draws


def group_indices(codes):
    result = defaultdict(list)
    for i, c in enumerate(codes):
        result[int(c)].append(i)
    return [np.asarray(result[k]) for k in sorted(result)]


def stanford(base, out, rows, lock):
    design = lock['design']
    patient, field, folds, y = (out[k] for k in ('patient', 'fields', 'folds', 'y'))
    with h5py.File(STANFORD, 'r') as f:
        unique, source = np.unique(f['obs/Patient_ID'][:], return_inverse=True)
        ids = list(map(str, unique))
        close(source, patient, 'patient index')
        close(f['obs/fov/codes'][:], field, 'field index')
        close(f['obs/cell_cluster_broad/codes'][:], y, 'label index')
        categories = f['obs/cell_cluster_broad/categories'].asstr()[:].tolist()
        xy = np.stack([f['obsm/spatial/centroid-'+str(i)][:] for i in (0, 1)], axis=1)
    close(out['xy'], xy, 'coordinates')
    order = sorted(ids, key=lambda p: canonical_sha256([design['seed'], p]))
    verify_split(lock['splits']['stanford'], ids, folds, [order[k::5] for k in range(5)])
    people = group_indices(patient)
    selected = out['selected']
    rng = np.random.default_rng(design['seed'])
    expected = np.zeros(len(y), dtype=bool)
    for ix in people:
        expected[rng.choice(ix, 512, replace=False)] = True
    ensure(np.array_equal(expected, selected), 'sampling mismatch')
    trace = document(base/'fit_trace.json')
    ensure(len(trace) == 5, 'missing fit trace')
    for k, record in enumerate(trace):
        test = folds[patient] == k
        ensure(record == {'fold': k, 'patient_train': np.where(folds != k)[0].tolist(),
                          'patient_test': np.where(folds == k)[0].tolist(), 'test_cells': int(test.sum()),
                          'fit_cells': int((~test & selected).sum())}, 'fit trace mismatch')
    score = {}
    for r in rows:
        if r['track'] != 'stanford_annotation':
            continue
        name = r['method']
        pred = out[name]
        ensure(len(y) == r['aux']['cells'] == len(pred) and set(np.unique(pred)) <= set(range(7)), 'classes')
        score[name] = np.array([metrics.f1_score(y[ix], pred[ix], average='macro', zero_division=0) for ix in people])
        close(r['aux']['pooled_macro_f1'], metrics.f1_score(y, pred, average='macro'), 'pooled F1')
        close(r['aux']['confusion'], metrics.confusion_matrix(y, pred), 'confusion matrix')
    draws = replay('stanford_annotation', rows, score, folds, design)
    edges = out['neighbors']
    ensure(edges.shape == (2, len(y), 8) and edges.min() >= 0 and edges.max() < len(y), 'graph shape')
    predicted = out['markers_linear']
    by_method = {k: defaultdict(list) for k in design['tracks']['stanford_neighborhood']['methods']}
    rng = np.random.default_rng(design['seed']+1)
    eye = np.eye(7)
    for ix in group_indices(field):
        who = int(patient[ix[0]])
        ensure((patient[ix] == who).all(), 'mixed field')
        for j, points in enumerate((xy[ix], rng.permutation(xy[ix]))):
            near = edges[j, ix]
            ensure((field[near] == field[ix, None]).all() and (near != ix[:, None]).all()
                   and np.all(np.diff(np.sort(near), axis=1) > 0), 'cross-field, self or repeated edge')
            # Brute-force distance check at three centers per field for each graph; allow boundary ties.
            for pos in (0, len(ix)//2, len(ix)-1):
                dist = np.sum((points.astype(float)-points[pos])**2, axis=1)
                actual = dist[np.searchsorted(ix, near[pos])]
                close(np.sort(actual), np.sort(dist)[1:9], 'k-nearest distances', 1e-6)
        target = eye[y[edges[0, ix]]].sum(1)
        pred = eye[predicted[ix]]
        counts = {'field_pool': pred.sum(0)-pred,
                  'actual_neighbors': eye[predicted[edges[0, ix]]].sum(1),
                  'shuffled_neighbors': eye[predicted[edges[1, ix]]].sum(1)}
        for key, values in counts.items():
            by_method[key][who].append(np.mean(jensenshannon(target, values, axis=1, base=2)**2))
    scores = {key: np.array([np.mean(v[i]) for i in range(len(ids))]) for key, v in by_method.items()}
    replay('stanford_neighborhood', rows, scores, folds, design)
    return {'classes': categories, 'support': np.bincount(y).tolist(), 'fields': len(set(field)),
            'true_vs_permuted_annotation': contrast(score['cellcharter_hops_linear']-score['shuffled_hops_linear'], draws),
            'true_vs_permuted_neighborhood': contrast(scores['shuffled_neighbors']-scores['actual_neighbors'], draws)}


def gse(out, rows, lock):
    design = lock['design']
    def load(name):
        return document(check(GSE/(name+'.json'), design['gse'][name]))
    index, labels = load('development_split_index'), load('frozen_development_labels')
    ids = sorted(r['patient_key'] for r in index['records'] if r['partition'] == 'train')
    folds, y = out['folds'], out['y']
    verify_split(lock['splits']['gse'], ids, folds, [f['inner_validation_patient_keys'] for f in index['inner_folds']])
    records = {r['patient_key']: r for r in labels['records'] if r['partition'] == 'train'}
    ensure(set(records) == set(ids) and index['positive_class'] == 'R', 'R/NR label map')
    close(y, [int(records[p]['source_R_NR'] == 'R') for p in ids], 'R must be positive')
    close(y, [records[p]['response'] for p in ids], 'response mismatch')
    close(out['train_prevalence'], [np.mean(y[folds != k]) for k in folds], 'fold prevalence')
    scores = {}
    for r in rows:
        key = r['method']
        p = out[key]
        ensure(p.shape == y.shape and np.min(p) >= 0 and np.max(p) <= 1, 'invalid probabilities')
        clipped = np.clip(p, 1e-7, 1-1e-7)
        scores[key] = np.array([metrics.log_loss([target], [value], labels=[0, 1]) for target, value in zip(y, clipped)])
        close(r['score'], metrics.log_loss(y, clipped), 'pooled log loss')
        for name, value in {'brier': metrics.brier_score_loss(y, p), 'auroc': metrics.roc_auc_score(y, p),
                            'auprc': metrics.average_precision_score(y, p), 'n_positive': sum(y),
                            'n_negative': sum(1-y), 'sensitivity': metrics.recall_score(y, p >= .5),
                            'specificity': metrics.recall_score(y, p >= .5, pos_label=0)}.items():
            close(r['aux'][name], value, key+' '+name)
    replay('gse_static', rows, scores, folds, design)


def tonic(out, rows, lock, meta):
    folds, y, x, scale = (out[k] for k in ('folds', 'y', 'no_change', 'scale'))
    held = [f['validation_patient_ids'] for f in json.loads(meta.cv_json)['outer_folds']]
    verify_split(lock['splits']['tonic'], meta.patient_ids, folds, held)
    hist = document(check(OLD/'run/summary_b_result.json', lock['design']['tonic']['old_oof_sha256']))
    table = {(r['patient_id'], r['channel']): r for r in hist['oof']}
    for arr, key in [(x, 'identity_on_nivo'), (y, 'on_nivo_observed'), (out['ridge_delta'], 'ridge_delta_on_nivo')]:
        close(arr, [[table[i, c][key] for c in hist['panel']['channels']] for i in meta.patient_ids], key)
    for i, k in enumerate(folds):
        a, b = x[folds != k], y[folds != k]
        close(scale[i], a.std(axis=0, ddof=0), 'train SD')
        for name, stat in [('median', np.median), ('mean', np.mean)]:
            close(out['train_'+name+'_followup'][i], stat(b, axis=0), name+' followup')
            close(out['train_'+name+'_delta'][i], x[i]+stat(b-a, axis=0), name+' change')
    values = {r['method']: np.array([metrics.mean_absolute_error(target/sd, pred/sd)
              for target, pred, sd in zip(y, out[r['method']], scale)]) for r in rows}
    replay('tonic_panel', rows, values, folds, lock['design'])


def areas(meta, cfg, report):
    index = check(TONIC_META/'record_source_index.csv', cfg['index_sha256'])
    with index.open(encoding='utf8') as handle:
        mapping = {f: (r['Patient_ID'], r['Timepoint']) for r in csv.DictReader(handle)
                   if r['Patient_ID'] in meta.patient_ids for f in r['fov_ids'].split(';')}
    stages = [('baseline', 'all'), ('baseline', 'cancer_core'), ('baseline', 'cancer_border'), ('on_nivo', 'cancer_core')]
    positives = defaultdict(set)
    with zipfile.ZipFile(check(ROOT/'tnbc_tonic_imaging/TONIC_Cohort.zip', cfg['archive_sha256'])) as z:
        with z.open('TONIC_Cohort/intermediate_files/mask_dir/fov_annotation_mask_area.csv') as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding='utf8')):
                f = row['fov']
                if f not in mapping:
                    continue
                person, phase = mapping[f]
                pair = phase, row['compartment']
                if pair in stages and row['area'] and 0 < float(row['area']) < float('inf'):
                    positives[pair, person].add(f)
    keep = set(meta.patient_ids)
    counts = []
    for stage in stages:
        group = {p: len(positives[stage, p]) for p in meta.patient_ids if positives[stage, p]}
        keep.intersection_update(group)
        counts.append(dict(phase=stage[0], region=stage[1], positive_fields=sum(group.values()), patients=len(group),
                           multiple_fields=sum(k >= 2 for k in group.values()), cumulative_patients=len(keep)))
    repeat = sum(all(len(positives[s, p]) >= 2 for s in (stages[1], stages[3])) for p in keep)
    ensure(report == dict(stages=counts, candidate_n=len(meta.patient_ids), fields=len(mapping), area_only=True,
                          cells_read=False, training=False, clinical_eligibility=None, common_positive_area_n=len(keep),
                          both_core_repeated_n=repeat), 'area screen mismatch')


def verify(root, digest, hashes):
    lock = document(check(root/'design.lock.json', digest))
    ensure(lock['design'] == document(CFG) and lock['design']['scope'] == 'public_technical_development_only', 'scope')
    for path, sha in lock['sources'].items():
        check(PROJECT/path, sha)
    for path, sha in lock['pins'].items():
        check(ROOT/path, sha)
    meta = legacy.load_metadata(TONIC_META)
    result = {'lock': digest, 'scope': lock['design']['scope'], 'splits': lock['splits'], 'runtime': lock['runtime'],
              'verifier_sha256': file_sha256(Path(__file__)), 'reports': hashes, 'oof_sha256': {}, 'rows': []}
    for action, sha in hashes.items():
        folder = root/action
        rep = document(check(folder/'report.json', sha))
        ensure((rep['action'], rep['lock'], rep['scope']) == (action, digest, result['scope']), 'report binding')
        for name, value in rep['file_sha256'].items():
            check(folder/name, value)
        ensure(document(folder/'started.json') == {'action': action, 'lock': digest}, 'execution binding')
        rows = rep['results']
        if action == 'region_qc':
            areas(meta, lock['design']['tonic'], rows)
            result['area_screen'] = rows
        else:
            result['oof_sha256'][action] = rep['file_sha256']['oof.npz']
            with np.load(folder/'oof.npz', allow_pickle=False) as out:
                if action == 'stanford':
                    result['stanford_checks'] = stanford(folder, out, rows, lock)
                elif action == 'gse':
                    gse(out, rows, lock)
                elif action == 'tonic':
                    tonic(out, rows, lock, meta)
            result['rows'].extend(rows)
    ensure(len(result['rows']) == 19, 'row count')
    archives = {a['kind']: checked(ASSETS, a['path'], a['sha256'], a['bytes'])
                for a in document(PROJECT/'configs/benchmark_assets_v1.json')['artifacts'] if a['kind'].startswith('published_')}
    result.update(public_results(archives['published_probe_results'], archives['published_dynamics_results']))
    result['aggregate_reader_sha256'] = file_sha256(PROJECT/'tools/audit_benchmark_assets.py')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--lock', required=True)
    for action in ('stanford', 'tonic', 'gse', 'region_qc'):
        parser.add_argument('--'+action, required=True)
    parser.add_argument('--save', action='store_true', help='create verification.json once, never overwrite')
    args = parser.parse_args()
    os.umask(0o077)
    ensure(args.run.isascii() and args.run.replace('_', '').isalnum(), 'run name')
    folder = WORK/args.run
    receipt = verify(folder, args.lock, {k: getattr(args, k) for k in ('stanford', 'tonic', 'gse', 'region_qc')})
    path = folder/'verification.json'
    if args.save:
        put(path, receipt)
    ensure(document(path) == receipt, 'aggregate receipt changed')
    print('Verified', len(receipt['rows']), 'rows and area screen;', file_sha256(path))
