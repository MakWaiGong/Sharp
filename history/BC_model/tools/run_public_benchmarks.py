"""Fixed, local-only development runs. This runner cannot open external clinical cohorts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile
from collections import Counter, defaultdict
from importlib.metadata import version

import h5py
import numpy as np

from bc_model import benchmark_suite as suite
from bc_model import summary_b as legacy
from bc_model.benchmark_suite import require
from bc_model.joint_features import file_sha256
from bc_model.joint_split import canonical_sha256
from bc_model.task_json import read_json
from bc_model.task_protocol import RESPONSE, describe_task

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path('/data/yat/BC')
ASSETS = ROOT/'benchmarks/tnbc_spatial_20261218'
WORK = ROOT/'benchmarks/tnbc_eval_609d3ea'
CFG = PROJECT/'configs/benchmark_public_v1.json'
GSE = ROOT/'output/gse_baseline_bags_v2_20261216'
TONIC_META = ROOT/'output/data_preparation_20261209/tonic_b_experiment_plan_v1'
OLD = ROOT/'output/output_2nd_full_1209/tonic_b'
STANFORD = ASSETS/'assets/14290163/stanford_preprocessed.h5ad'
PINNED = {
    WORK/'deps/cc_public_kernel.py': '412546d16a13eb5fd93af60b3b29b08faeab27e20616094ce33536c288906e79',
    WORK/'deps/catboost/core.py': '9c478404e7e1957181c2bdd5bb67b19dd351de6623ee4f8f2fbe63a45b8eba55',
    WORK/'deps/catboost/_catboost.so': 'ae97794ee4b51d8a264d3d3544c1fa61615a02bd67ee2f3ae3bf755841bfdd3b',
    STANFORD: 'b6bcf96598cbecb2a0ae8842109e13a33d35c09163391f7f604f1c0733fbb11f',
}


def check(path, sha):
    require(path.resolve() == path and path.is_file() and file_sha256(path) == sha,
            'untrusted path or changed input: ' + path.name)
    return path


def put(path, doc):
    with path.open('x', encoding='utf8') as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def save(path, **arrays):
    require(all(not np.asarray(a).dtype.hasobject for a in arrays.values()), 'pickle not allowed')
    with path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)


def metadata():
    meta = legacy.load_metadata(TONIC_META)
    cv = json.loads(meta.cv_json)['outer_folds']
    return meta, suite.split_folds(meta.patient_ids, [(f['train_patient_ids'], f['validation_patient_ids']) for f in cv])


def gse_index(cfg):
    d = read_json(check(GSE/'development_split_index.json', cfg['gse']['development_split_index']))
    require(d['endpoint'] == cfg['gse']['endpoint'] and d['positive_class'] == 'R', 'response definition changed')
    records = d['records']
    require(Counter(r['partition'] for r in records) == {'train': 18, 'validation': 4}
            and all(len({r[k] for r in records}) == 22 for k in ('patient_key', 'record_id', 'isolation_key')),
            'unexpected development cohort')
    allowed = {r['patient_key']: r for r in records if r['partition'] == 'train'}
    ids = sorted(allowed)
    folds = suite.split_folds(ids, [(r['fit_patient_keys'], r['inner_validation_patient_keys'])
                                  for r in d['inner_folds']])
    require(len(np.unique(folds)) == 3, 'unexpected fold count')
    return allowed, ids, folds


def stanford_index(handle, cfg):
    obs = handle['obs']
    patients, patient = np.unique(obs['Patient_ID'][:], return_inverse=True)
    ids = [str(p) for p in patients]
    fov = obs['fov/codes'][:].astype(int)
    require(len(ids) == 142 and len(patient) == 1073456 and len(np.unique(fov)) == 277 and fov.min() >= 0,
            'Stanford identity scope changed')
    require(all(np.unique(patient[ix]).size == 1 for ix in suite.groups(fov)), 'field mixes patients')
    return ids, suite.hash_folds(ids, cfg['stanford']['folds'], cfg['seed']), patient, fov


def freeze(cfg):
    require(cfg['scope'] == 'public_technical_development_only' and cfg['tonic']['eligible_for_main'] is False,
            'cannot expand scope in this runner')
    for path, sha in PINNED.items():
        check(path, sha)
    from catboost import __file__ as cb_path
    from cc_public_kernel import __file__ as cc_path
    require(Path(cb_path).resolve().parent == WORK/'deps/catboost' and Path(cc_path).resolve() == WORK/'deps/cc_public_kernel.py',
            'unverified runtime')
    with h5py.File(STANFORD, 'r') as f:
        ids, folds, _, _ = stanford_index(f, cfg)
    _, g_ids, g_folds = gse_index(cfg)
    meta, t_folds = metadata()
    def assignment(keys, indices):
        return {'assignment_sha256': canonical_sha256([[p, int(k)] for p, k in zip(keys, indices)]),
                'n': len(keys), 'outer_sizes': np.bincount(indices).tolist()}
    files = [Path(__file__).resolve(), CFG, PROJECT/'configs/benchmark_assets_v1.json']
    files += [PROJECT/'src/bc_model'/n for n in ('benchmark_suite.py','paired_benchmark.py','metrics.py',
                                               'summary_b.py','task_protocol.py','joint_split.py','joint_features.py','task_json.py')]
    return {'design': cfg, 'sources': {str(p.relative_to(PROJECT)): file_sha256(p) for p in files},
            'runtime': {'python': sys.version, **{n: version(n) for n in ('numpy','scipy','h5py','scikit-learn','catboost')}},
            'pins': {str(p.relative_to(ROOT)): sha for p, sha in PINNED.items()},
            'splits': {'stanford': assignment(ids,folds), 'gse': assignment(g_ids,g_folds),
                       'tonic': assignment(meta.patient_ids,t_folds)}}


def stanford_features(x, xy, fov, cfg):
    # Vendored numerical functions only; no clustering, global fit or imputation.
    from cc_public_kernel import _aggregate_neighbors
    k = cfg['stanford']['neighbors_per_field']
    rng = np.random.default_rng(cfg['seed']+1)
    neighbors = np.empty((2, len(x), k), dtype=np.int32)
    means = np.empty_like(x)
    rings = np.empty((2, len(x), x.shape[1]*2), dtype=np.float32)
    for idx in suite.groups(fov):
        means[idx] = x[idx].mean(0, dtype=np.float64)
        for j, coords in enumerate((xy[idx], rng.permutation(xy[idx], axis=0))):
            near, adj = suite.field_graph(coords, k)
            neighbors[j,idx] = idx[near]
            rings[j,idx] = _aggregate_neighbors(adj, x[idx], [1,2], ['mean'])
    return neighbors, means, rings


def neighborhood_targets(y, z, neighbors, fields, classes):
    # Measured neighbor annotations are accessed only on the scoring side.
    truth = np.eye(classes, dtype=np.float32)[y]
    predicted = np.eye(classes, dtype=np.float32)[z]
    actual = np.empty_like(truth)
    estimates = {k: np.empty_like(truth) for k in ('field_pool','actual_neighbors','shuffled_neighbors')}
    for idx in suite.groups(fields):
        estimates['field_pool'][idx] = (predicted[idx].sum(0)-predicted[idx])/(len(idx)-1)
        actual[idx] = truth[neighbors[0,idx]].mean(1)
        for j, key in enumerate(('actual_neighbors','shuffled_neighbors')):
            estimates[key][idx] = predicted[neighbors[j,idx]].mean(1)
    return actual, estimates


def stanford(out, cfg):
    s = cfg['stanford']
    with h5py.File(STANFORD, 'r') as f:
        ids, folds, patient, fov = stanford_index(f,cfg)
        names = f['var/_index'].asstr()[:]
        keep = ~np.isin(names, s['excluded_markers'])
        require(sum(keep) == 35 and len(set(names)) == 36, 'marker schema changed')
        x = f['X'][:,keep].astype(np.float32)
        y = f['obs/'+s['labels']+'/codes'][:].astype(np.int16)
        require(np.array_equal(f['obsm/spatial/_index'][:], f['obs/_index'][:]), 'coordinate order mismatch')
        xy = np.column_stack([f['obsm/spatial/centroid-'+str(i)][:] for i in (0,1)])
    nclass = s['n_classes']
    require(np.isfinite(x).all() and np.array_equal(np.unique(y), np.arange(nclass)), 'invalid Stanford input')
    neighbors, means, rings = stanford_features(x, xy, fov, cfg)
    selected = np.zeros(len(y), dtype=bool)
    rng = np.random.default_rng(cfg['seed'])
    for idx in suite.groups(patient):
        selected[rng.choice(idx, s['train_cells_per_patient'], replace=False)] = True
    pred = {name: np.full(len(y), -1, dtype=np.int16) for name in cfg['tracks']['stanford_annotation']['methods']}
    reduced = ~np.isin(names[keep], s['ablate_markers'])
    require(int(reduced.sum()) == 20, 'marker ablation mismatch')
    train_trace = []
    for fold in np.unique(folds):
        test = folds[patient] == fold
        fit = selected & ~test
        require(set(y[fit]) == set(range(nclass)), 'training vocabulary incomplete')
        train_trace.append({'fold':int(fold),'fit_cells':int(fit.sum()),'test_cells':int(test.sum()),
                            'patient_train':np.flatnonzero(folds!=fold).tolist(), 'patient_test':np.flatnonzero(folds==fold).tolist()})
        for name in pred:
            def design(mask):
                if name == 'marker_ablation_linear':
                    return x[mask][:,reduced]
                if name in ('markers_linear','markers_catboost'):
                    return x[mask]
                context = {'field_mean_linear':means, 'cellcharter_hops_linear':rings[0],
                           'shuffled_hops_linear':rings[1]}[name]
                return np.column_stack([x[mask], context[mask]])
            tr, te = design(fit), design(test)
            prob = (suite.cat_probe(tr,y[fit],te,cfg) if name=='markers_catboost'
                    else suite.train_probe(tr,y[fit],te,s['linear_C']))
            require(np.isfinite(prob).all() and prob.shape == (int(test.sum()),nclass), 'invalid probe output')
            pred[name][test] = prob.argmax(1)
            print('stanford', int(fold)+1, name, 'complete', flush=True)
    require(all((v >= 0).all() for v in pred.values()), 'unscored cells')
    put(out/'fit_trace.json',train_trace)
    save(out/'oof.npz', patient=patient, fields=fov, folds=folds, selected=selected, y=y,
         xy=xy, neighbors=neighbors, **pred)
    indices = list(suite.groups(patient))
    scores = {name: np.array([suite.classification_scores(y[i],v[i],nclass)[0] for i in indices]) for name,v in pred.items()}
    extra = {}
    for name, v in pred.items():
        pooled, cm = suite.classification_scores(y,v,nclass)
        extra[name] = {'pooled_macro_f1':pooled, 'cells':len(y), 'confusion':cm.tolist()}
    rows = suite.summarize('stanford_annotation', folds, scores,cfg,extra)
    truth, estimates = neighborhood_targets(y,pred['markers_linear'],neighbors,fov,nclass)
    scores = {}
    fields = list(suite.groups(fov))
    for name, est in estimates.items():
        loss = suite.composition_errors(truth.astype(float), est.astype(float))
        by_patient = defaultdict(list)
        for ix in fields:
            by_patient[patient[ix[0]]].append(float(loss[ix].mean()))
        scores[name] = np.array([np.mean(by_patient[i]) for i in range(len(ids))])
    return rows + suite.summarize('stanford_neighborhood', folds, scores,cfg)


def gse(out,cfg):
    allowed, ids, folds = gse_index(cfg)
    def load(name):
        return read_json(check(GSE/(name+'.json'),cfg['gse'][name]))
    manifest = load('manifest')
    require(manifest['status']=='passed', 'unverified GSE bags')
    combined, by_bag, seen = defaultdict(list), defaultdict(list), set()
    axis = None
    for row in manifest['bags']:
        if row['partition'] != 'train':
            continue
        key = row['patient_key']
        require(key in allowed and allowed[key]['record_id']==row['original_record_id']
                and allowed[key]['isolation_key']==row['isolation_key'] and row['input_phase']=='baseline'
                and not row['spatial'], 'GSE role or identity mismatch')
        path = GSE/row['path']
        require(path.parent == GSE/'bags' and path.suffix=='.npz', 'invalid bag path')
        with np.load(check(path,row['sha256']),allow_pickle=False) as z:
            x, mask = z['x'].astype(float), z['feature_mask']
            features, units = z['feature_keys'].tolist(), z['unit_ids'].tolist()
            require(x.shape==(row['n_cells'],54) and mask.shape==x.shape and mask.dtype==bool
                    and mask.all() and np.isfinite(x).all() and features==(axis or features)
                    and len(set(features))==54 and units==row['unit_ids'] and not seen.intersection(units)
                    and len(set(units))==len(x), 'GSE shape, mask, axis or unit mismatch')
            seen.update(units)
            axis = features
            combined[key].append(x)
            by_bag[key].append(x.mean(0))
    require(set(combined)==set(ids) and len(seen)==7482, 'GSE coverage mismatch')
    cells = np.array([np.vstack(combined[i]).mean(0) for i in ids])
    bags = np.array([np.mean(by_bag[i],axis=0) for i in ids])
    labels = load('frozen_development_labels')
    require(labels['endpoint']==cfg['gse']['endpoint'], 'wrong source endpoint')
    lookup = {}
    for r in labels['records']:
        if r['partition'] != 'train':
            continue
        key = r['patient_key']
        require(key in allowed and key not in lookup and r['record_id']==allowed[key]['record_id']
                and r['label_status']=='verified_from_redacted_exact_join' and r['response'] in (0,1)
                and r['source_R_NR']==('R' if r['response'] else 'NR'), 'invalid source label')
        lookup[key]=r['response']
    require(set(lookup)==set(ids),'GSE missing label')
    y = np.array([lookup[k] for k in ids])
    preds = suite.response_predictions(cells,bags,y,folds,cfg)
    save(out/'oof.npz',folds=folds,y=y,**preds)
    report = suite.scalar_report(RESPONSE,folds,y,preds,'train_prevalence')
    scores, secondary = {}, {}
    for name, values in preds.items():
        v=np.clip(values,1e-7,1-1e-7)
        scores[name] = -np.where(y==1,np.log(v),np.log1p(-v))
        stats=report['methods'][name]
        require(abs(scores[name].mean()-stats['score']) < 1e-12, 'log loss disagreement')
        secondary[name]={k:stats[k] for k in ('brier','auroc','auprc','n_positive','n_negative')}
        secondary[name].update(cells=len(seen), bags=sum(map(len, combined.values())),
                               specificity=float(np.mean(values[y==0]<.5)), sensitivity=float(np.mean(values[y==1]>=.5)))
    return suite.summarize('gse_static',folds,scores,cfg,secondary)


def tonic(out,cfg):
    # Reuse the signed-off development OOF artifact; do not invoke the old trainer,
    # refit its ridge, read mixed numeric source data, or reuse an old fit grant.
    meta, folds = metadata()
    history = read_json(check(OLD/'run/summary_b_result.json',cfg['tonic']['old_oof_sha256']))
    require(history['metadata_sha256']==meta.digest and history['patient_order']==list(meta.patient_ids)
            and history['independent_unit']=='patient' and history['final_model_refit'] is False,
            'old report binding mismatch')
    channels=history['panel']['channels']
    require(len(channels)==len(set(channels))==38 and set(channels)==set(meta.allowed_channels)-{'ChyTr'}, 'unexpected panel')
    items={(r['patient_id'],r['channel']):r for r in history['oof']}
    require(len(items)==len(history['oof'])==23*38 and all(r['scored'] for r in items.values()),'unscored or repeated patient-channel')
    def matrix(key):
        a=np.array([[items[i,c][key] for c in channels] for i in meta.patient_ids],dtype=float)
        require(np.isfinite(a).all(), 'nonfinite old measurement')
        return a
    x, y, scale = matrix('identity_on_nivo'),matrix('on_nivo_observed'),matrix('baseline_sd')
    require((scale>0).all(),'invalid old scale')
    preds={'ridge_delta':matrix('ridge_delta_on_nivo')}
    for k in np.unique(folds):
        fit,test=folds!=k,folds==k
        require(np.allclose(legacy.FoldTransform.fit(x[fit]).scale, scale[test]), 'old fold preprocessing mismatch')
        for name, v in suite.constants(x[fit], y[fit], x[test]).items():
            preds.setdefault(name,np.full_like(y,np.nan))[test]=v
    require(np.allclose(preds['train_mean_delta'],matrix('train_mean_delta_on_nivo')),'mean delta mismatch')
    scores={name:np.mean(abs(v-y)/scale,axis=1) for name,v in preds.items()}
    for name in ('no_change','train_mean_delta','ridge_delta'):
        old='identity' if name=='no_change' else name
        require(abs(scores[name].mean()-history['metrics'][old]['patient_equal_channel_equal_standardized_mae'])<1e-10,
                'historical anchor mismatch')
    save(out/'oof.npz',folds=folds,y=y,scale=scale,**preds)
    return suite.summarize('tonic_panel',folds,scores,cfg)


def region_qc(out,cfg):
    """Descriptive positive-area screen only. No labels, raw cells or density fits."""
    meta, _=metadata()
    path=check(TONIC_META/'record_source_index.csv',cfg['tonic']['index_sha256'])
    fields={}
    with path.open(encoding='utf8') as handle:
        for row in csv.DictReader(handle):
            if row['Patient_ID'] not in meta.patient_ids:
                continue
            fovs=row['fov_ids'].split(';')
            require(row['role']=='train_candidate_not_authorized' and row['Timepoint'] in ('baseline','on_nivo')
                    and len(fovs)==int(row['n_fov']), 'invalid development index')
            for f in fovs:
                require(f and f not in fields,'repeated field')
                fields[f]=(row['Patient_ID'],row['Timepoint'])
    require(len(fields)==93 and len(set(fields.values()))==46,'unexpected candidate field mapping')
    archive=check(ROOT/'tnbc_tonic_imaging/TONIC_Cohort.zip',cfg['tonic']['archive_sha256'])
    good=Counter(); seen=set()
    with zipfile.ZipFile(archive) as z:
        with z.open('TONIC_Cohort/intermediate_files/mask_dir/fov_annotation_mask_area.csv') as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw,encoding='utf8')):
                if r['fov'] not in fields:
                    continue  # filter identifiers before parsing any numeric field in this mixed CSV
                person,phase=fields[r['fov']]
                zone=r['compartment']
                if zone not in ('all','cancer_core','cancer_border') or (phase=='on_nivo' and zone!='cancer_core'):
                    continue
                key=r['fov'],zone
                require(key not in seen,'duplicate area row')
                seen.add(key)
                if r['area'] and np.isfinite(float(r['area'])) and float(r['area'])>0:
                    good[person,phase,zone]+=1
    stages=[('baseline','all'),('baseline','cancer_core'),('baseline','cancer_border'),('on_nivo','cancer_core')]
    report={'candidate_n':23,'fields':93,'cells_read':False,'training':False,'clinical_eligibility':None,
            'area_only':True,'stages':[]}
    keep=set(meta.patient_ids)
    for phase,zone in stages:
        counts=[good[p,phase,zone] for p in meta.patient_ids]
        keep={p for p in keep if good[p,phase,zone]>0}
        report['stages'].append({'phase':phase,'region':zone,'positive_fields':sum(counts),
                                 'patients':sum(n>0 for n in counts),'multiple_fields':sum(n>1 for n in counts),
                                 'cumulative_patients':len(keep)})
    report['common_positive_area_n']=len(keep)
    report['both_core_repeated_n']=sum(min(good[p,t,'cancer_core'] for t in ('baseline','on_nivo'))>=2 for p in keep)
    return report


RUNNERS={'stanford':stanford,'gse':gse,'tonic':tonic,'region_qc':region_qc}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze',*RUNNERS])
    parser.add_argument('--run',required=True,help='new run directory name under the isolated benchmark root')
    parser.add_argument('--lock',help='SHA256 printed by freeze; required to execute')
    args=parser.parse_args()
    require(args.run.isascii() and args.run.replace('_','').isalnum(),'invalid run name')
    os.umask(0o077)
    base=WORK/args.run
    require(base.resolve()==base,'unexpected run path')
    lock=base/'design.lock.json'
    cfg=read_json(CFG)
    if args.action=='freeze':
        document=freeze(cfg)
        base.mkdir(exist_ok=False)
        put(lock,document)
        print(file_sha256(lock),document['splits'])
        return
    require(args.lock and read_json(check(lock,args.lock))==freeze(cfg),'design, dependencies or split changed')
    out=base/args.action
    out.mkdir(exist_ok=False)
    put(out/'started.json',{'lock':args.lock,'action':args.action})
    value=RUNNERS[args.action](out,cfg)
    if isinstance(value,list):
        for row in value:
            row['name']=describe_task(row['task'])['name']
    report={'scope':cfg['scope'],'action':args.action,'lock':args.lock,'results':value,
            'file_sha256':{p.name:file_sha256(p) for p in out.iterdir() if p.is_file()}}
    put(out/'report.json',report)
    print(args.action,'complete',file_sha256(out/'report.json'),flush=True)


if __name__=='__main__':
    main()
