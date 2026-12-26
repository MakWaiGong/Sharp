"""Check the extension against the frozen Stanford OOF rows; no fitting, no patient export."""
import argparse
from itertools import combinations
import os
from pathlib import Path

import numpy as np
from sklearn import metrics

import stanford_extension as ext
import verify_public_benchmarks as replay
from run_public_benchmarks import check, file_sha256, put
from verify_public_benchmarks import close, document, ensure


def verify_trace(trace, folds, patient, selected):
    levels = range(5)
    ensure(set(trace) == {'inner','outer'} and len(trace['outer']) == 5, 'outer coverage')
    pairs = []
    for a,b in combinations(levels,2):
        query = np.isin(folds[patient], [a,b])
        pairs.append(dict(held=[a,b],fit=int(np.count_nonzero(selected & ~query)),query=int(query.sum())))
    ensure(trace['inner'] == pairs, 'cross-fitting coverage')
    for k,row in enumerate(trace['outer']):
        ensure(row['fold'] == k and row['train'] == np.flatnonzero(folds != k).tolist()
               and row['test'] == np.flatnonzero(folds == k).tolist(), 'patient fold drift')
        ensure(set(row['em']) == set(ext.MIX) and all(0 < n <= ext.GMM['max_iter'] for n in row['em'].values()),
               'incomplete dictionary fits')


def verify(name, lock_sha, report_sha):
    root = ext.run_directory(name)
    lock = document(check(root/'design.lock.json', lock_sha))
    ensure(lock == ext.design(), 'lock mismatch')
    check(root/'quiche_numeric.py', lock['kernel'])
    out = root/'results'
    report = document(check(out/'report.json',report_sha))
    ensure(report['lock'] == lock_sha and set(report['files']) == {'fit_trace.json','oof.npz'}, 'report binding')
    for file,sha in report['files'].items():
        check(out/file,sha)
    old = document(check(ext.PREVIOUS/'verification.json', ext.PRIOR_SHA))
    ensure(old['splits']['stanford'] == lock['split'], 'wrong split')
    with np.load(ext.PREVIOUS/'stanford/oof.npz', allow_pickle=False) as z:
        y, patient, folds, selected, ref = (z[k] for k in ('y','patient','folds','selected',ext.REF))
    verify_trace(document(out/'fit_trace.json'),folds,patient,selected)
    rows = report['rows']
    old_ref = next(r for r in old['rows'] if r['method'] == ext.REF)
    ensure(rows[0] == {k:v for k,v in old_ref.items() if k != 'name'}, 'reference drift')
    people = replay.group_indices(patient)
    scores = {}
    with np.load(out/'oof.npz', allow_pickle=False) as z:
        ensure(set(z.files) == {'folds',*ext.METHODS} and np.array_equal(z['folds'],folds), 'method or fold drift')
        for r in rows:
            mid = r['method']
            v = ref if mid == ext.REF else z[mid]
            ensure(v.shape == y.shape and v.dtype.kind in 'ui' and v.min() >= 0 and v.max() < 7
                   and len(v) == r['aux']['cells'] == 1073456, 'invalid or missing cell predictions')
            close(r['aux']['confusion'], metrics.confusion_matrix(y,v,labels=range(7)), 'pooled confusion')
            close(r['aux']['pooled_macro_f1'], metrics.f1_score(y,v,average='macro'), 'pooled F1')
            scores[mid] = np.array([metrics.f1_score(y[ix],v[ix],average='macro',zero_division=0) for ix in people])
    draws = replay.replay(ext.TRACK,rows,scores,folds,lock['cfg'])
    comparisons = []
    for group in (ext.FREQ,ext.MIX):
        for control in group[:2]:
            comparisons.append(dict(method=group[2],reference=control,
                                    **replay.contrast(scores[group[2]]-scores[control],draws)))
    return dict(lock=lock_sha, design=lock, report=report_sha, files=report['files'],
                verifier=file_sha256(Path(__file__).resolve()), rows=rows[1:], paired=comparisons)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('run','lock','report'):
        cli.add_argument('--'+k,required=True)
    cli.add_argument('--save',action='store_true')
    args = cli.parse_args()
    os.umask(0o077)
    result = verify(args.run,args.lock,args.report)
    path = ext.run_directory(args.run)/'verification.json'
    if args.save:
        put(path,result)
    ensure(document(path) == result, 'receipt drift')
    print('Verified',len(result['rows']),'methods;',file_sha256(path))
    for row in result['rows']+result['paired']:
        print(row['method'],row.get('score'),row['reference'],row['improvement'],row['interval'],row['wins'],row['losses'])
