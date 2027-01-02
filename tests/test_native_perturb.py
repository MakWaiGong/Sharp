"""Synthetic populations only; never use deployment settings, raw data or answers."""
from copy import deepcopy
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


_CASES = {
    'perturbation_kang': ('cellot_GSE96583', 'GSE96583', 'kang', 'ood:101', 'ctrl', ['stim'],
               'datasets/scrna-lupuspatients/kang-hvg.h5ad'),
    'perturbation_gbm': ('cellot_GSE148842', 'GSE148842', 'gbm', 'ood:PW034', 'control', ['panobinostat'],
               'datasets/scrna-gbm/handoff-log1p-top1k.h5ad'),
    'perturbation_sciplex': ('cellot_ethz_609681', 'ethz_sciplex3', 'sciplex3', 'iid', 'control',
               'abexinostat belinostat dacinostat entinostat givinostat mocetinostat pracinostat '
               'tacedinaline trametinib'.split(), 'datasets/scrna-sciplex3/hvg.h5ad'),
}
_FEATURES = ['f1', 'f2', 'f3']
_SUBSET = ['PW034', 'PW036', 'PW040', 'PW051', 'PW053']
_GAMMAS = [2, 1, .5, .1, .01, .005]


def _protocol(entry_id):
    dataset, name, family, fold, source, targets, path = _CASES[entry_id]
    exp = dict(path=path, input_scale='synthetic', source=source, condition='condition')
    cfg = dict(version=1, default_fold=fold, evaluation_max_cells=256, evaluation_scope='synthetic',
               experiments={family: exp})
    protocol = dict(entry_id=entry_id, dataset_id=dataset, protocol_id=f'T2_cellot_{name}_v1',
                    task_key='perturbation_distribution_prediction', task_id='T2', fold=None,
                    evaluation_mode='nonpaired_perturbation_distribution_handoff', cellot=cfg,
                    split=dict(paired=False), model_input=dict(test_target_expression=False),
                    labels=dict(used_as_model_input=False), metrics=dict(
                        mmd_rbf=dict(gammas=list(_GAMMAS), direction='minimize'),
                        l2_means=dict(direction='minimize'), r2_means=dict(direction='maximize'),
                        subsampling=dict(max_cells_per_distribution=256, seed=0, all_metrics_use_same_selected_cells=True)))
    if entry_id == 'perturbation_sciplex':
        protocol['unit_allowlist'] = [f'{family}/{target}' for target in targets]
        exp.update(condition='drug', targets_file='datasets/scrna-sciplex3/drugs.txt')
    else:
        exp.update(targets=list(targets), patient_key='sample_id')
        if entry_id == 'perturbation_gbm':
            exp.update(condition='perturbation', patient_key='sample')
            cfg.update(allowed_holdouts=['PW034'])
            protocol['split']['subset'] = list(_SUBSET)
    return protocol


def example(entry_id):
    """Return new JSON documents for the default fold, including all nine sci-Plex3 units."""
    if entry_id not in _CASES:
        raise ValueError('not a distribution task')
    _, _, family, fold, _, targets, _ = _CASES[entry_id]
    ns, nt = {'perturbation_kang': (3, 4), 'perturbation_gbm': (307, 293), 'perturbation_sciplex': (1000, 1000)}[entry_id]
    roster, predictions, truth = {}, {}, {}
    for j, target in enumerate(targets):
        unit = f'{family}/{target}'
        source_ids = [f'{family}:{i}:b{i % 7}' for i in range(ns)]
        target_ids = [f'{family}:{i}:b{i % 7}' for i in range(ns + j * nt, ns + (j + 1) * nt)]
        roster[unit] = dict(fold=fold, sample_ids=source_ids, target_sample_ids=target_ids,
                            feature_names=list(_FEATURES))
        predictions[unit] = dict(sample_ids=list(source_ids), feature_names=list(_FEATURES),
                                 values=[[i % 5, (i + j) % 4, 5] for i in range(ns)])
        truth[unit] = dict(sample_ids=list(target_ids), feature_names=list(_FEATURES),
                           values=[[i % 7 + .1, (i + j) % 3, 4] for i in range(nt)])
    return {'units': roster}, {'units': predictions}, {'units': truth}


@unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'optional distribution dependencies')
class DistributionMetrics(unittest.TestCase):
    def setUp(self):
        from evaluation import perturb
        self.api = perturb
        self.p = _protocol('perturbation_kang')
        self.r, self.y, self.t = example('perturbation_kang')
        self.unit = 'kang/stim'

    def test_exact_scope_and_json(self):
        for entry in _CASES:
            with self.subTest(entry=entry):
                p = _protocol(entry)
                r, y, t = example(entry)
                snapshot = deepcopy((p, r, y, t))
                with patch('builtins.open', side_effect=AssertionError('unexpected file access')):
                    self.api.validate(p, r, y)
                    result = self.api.score(p, r, y, t)
                self.assertEqual((p, r, y, t), snapshot)
                self.assertTrue(result['complete'])
                self.assertEqual(result['fold'], _CASES[entry][3])
                self.assertEqual(set(result['metrics']), {f'{unit}/{metric}' for unit in r['units']
                                                          for metric in ('mmd_rbf', 'l2_means', 'r2_means')})
                self.assertNotIn(':b0', json.dumps(result, allow_nan=False))
                if entry == 'perturbation_sciplex':
                    self.assertEqual(result['counts']['n_units'], 9)
                    self.assertIn('::units=3ec48c19a8f1a494fb', result['evaluation_scope'])

    def test_independent_reference_and_subsampling(self):
        import numpy as np
        from scipy.spatial.distance import cdist

        def selected(item, dtype):
            keys = item['sample_ids']
            order = sorted(range(len(keys)), key=lambda i: hashlib.sha256(
                ('cellot-handoff-v1:0:' + keys[i]).encode()).hexdigest())[:256]
            return np.array(item['values'], dtype=dtype)[order].astype(float)

        for entry in ('perturbation_kang', 'perturbation_gbm'):
            p, (r, y, t) = _protocol(entry), example(entry)
            unit = next(iter(r['units']))
            result = self.api.score(p, r, y, t)
            a, b = selected(t['units'][unit], np.float32), selected(y['units'][unit], float)
            aa, bb, ab = (cdist(u, v, 'sqeuclidean') for u, v in ((a, a), (b, b), (a, b)))
            expected = np.mean([np.exp(-g * aa).mean() + np.exp(-g * bb).mean()
                                - 2 * np.exp(-g * ab).mean() for g in _GAMMAS])
            values = result['metrics']
            self.assertAlmostEqual(values[unit + '/mmd_rbf'], expected, places=13)
            self.assertAlmostEqual(values[unit + '/l2_means'], np.linalg.norm(a.mean(0) - b.mean(0)), places=13)
            self.assertAlmostEqual(values[unit + '/r2_means'], np.corrcoef(a.mean(0), b.mean(0))[0, 1], places=13)
            self.assertEqual(result['counts']['per_unit'][unit]['n_prediction_scored'], len(b))
            self.assertEqual(result['counts']['per_unit'][unit]['n_target_scored'], len(a))

    def test_permutation_and_fold_scope(self):
        score = lambda: self.api.score(self.p, self.r, self.y, self.t)
        original = score()
        for doc in (self.y, self.t):
            unit = doc['units'][self.unit]
            unit['sample_ids'].reverse()
            unit['feature_names'].reverse()
            unit['values'] = [row[::-1] for row in reversed(unit['values'])]
            self.assertEqual(score(), original)
        self.p['fold'] = 'iid:101'
        with self.assertRaises(ValueError):
            score()
        self.r['units'][self.unit]['fold'] = 'iid:101'
        self.assertNotEqual(score()['evaluation_scope'], original['evaluation_scope'])

    def test_pearson_is_signed_and_constant_is_partial(self):
        for row in self.t['units'][self.unit]['values']:
            row[:] = [3, 2, 1]
        for row in self.y['units'][self.unit]['values']:
            row[:] = [1, 2, 3]
        result = self.api.score(self.p, self.r, self.y, self.t)
        self.assertAlmostEqual(result['metrics'][self.unit + '/r2_means'], -1.)
        for row in self.y['units'][self.unit]['values']:
            row[:] = [1, 1, 1]
        result = self.api.score(self.p, self.r, self.y, self.t)
        self.assertFalse(result['complete'])
        self.assertEqual(result['undefined_metrics'], {self.unit: ['r2_means']})
        self.assertIsNone(result['metrics'][self.unit + '/r2_means'])
        json.dumps(result, allow_nan=False)

    def test_missing_duplicate_wrong_type_and_extra_field(self):
        for mutate in (lambda u: u['sample_ids'].pop(), lambda u: u['values'].pop(),
                       lambda u: u['sample_ids'].__setitem__(0, u['sample_ids'][1]),
                       lambda u: u['sample_ids'].__setitem__(0, 'kang:7:wrong'),
                       lambda u: u['feature_names'].__setitem__(1, 'f1'),
                       lambda u: u['feature_names'].__setitem__(0, 'other'),
                       lambda u: u['values'][0].pop(), lambda u: u.update(label='unexpected')):
            for doc in (self.y, self.t):
                damaged = deepcopy(doc)
                mutate(damaged['units'][self.unit])
                with self.assertRaises(ValueError):
                    if doc is self.y:
                        self.api.validate(self.p, self.r, damaged)
                    else:
                        self.api.score(self.p, self.r, self.y, damaged)
        for value in (True, None, '1', float('nan'), float('inf'), 10**900):
            self.y['units'][self.unit]['values'][0][0] = value
            with self.assertRaises(ValueError):
                self.api.validate(self.p, self.r, self.y)
        self.y['units'][self.unit]['values'][0][0] = 1e308
        with self.assertRaises(ValueError):
            self.api.score(self.p, self.r, self.y, self.t)

    def test_reject_unscored_rows_and_overlap_before_truth(self):
        p, (r, y, t) = _protocol('perturbation_gbm'), example('perturbation_gbm')
        u = next(iter(y['units'].values()))
        excluded = max(range(len(u['sample_ids'])), key=lambda i: hashlib.sha256(
            ('cellot-handoff-v1:0:' + u['sample_ids'][i]).encode()).digest())
        u['values'][excluded][2] = None
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.api.score(p, r, y, {})
        u['values'][excluded][2] = 0
        m = next(iter(r['units'].values()))
        m['target_sample_ids'][0] = 'gbm:0:different_barcode'
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.api.validate(p, r, y)

    def test_no_bundle_4i_subset_or_changed_protocol(self):
        p, (r, y, t) = _protocol('perturbation_sciplex'), example('perturbation_sciplex')
        for change in (dict(fold='ood:101'), dict(fold=False), dict(protocol_id='T2_cellot_ethz_609681_v1'),
                       dict(unit_allowlist=p['unit_allowlist'][:-1]), dict(unit_allowlist=['4i/x'] * 9)):
            with self.assertRaises(ValueError):
                self.api.validate({**p, **change}, r, y)
        wrong = deepcopy(p)
        wrong['cellot']['experiments']['4i'] = {}
        with self.assertRaises(ValueError):
            self.api.validate(wrong, r, y)
        for doc in (r, y, t):
            doc['units'].pop(p['unit_allowlist'][0])
        with self.assertRaises(ValueError):
            self.api.score(p, r, y, t)
        self.p['metrics']['mmd_rbf']['gammas'][2] = .7
        with self.assertRaises(ValueError):
            self.api.validate(self.p, self.r, self.y)


def _population(entry):
    _, _, family, _, source, targets, _ = _CASES[entry]
    if family == 'sciplex3':
        return [value for value in [source, *targets] for _ in range(2017)], None
    cohort = _SUBSET if family == 'gbm' else ['101', *[f'fixture{i}' for i in range(7)]]
    cells = 600 if family == 'gbm' else 21
    return (([source] * cells + targets * cells) * len(cohort),
            [p for p in cohort for _ in range(2 * cells)])


def _axes(base, entry, *, mixed=False):
    import h5py
    import numpy as np
    protocol = _protocol(entry)
    family = _CASES[entry][2]
    spec = protocol['cellot']['experiments'][family]
    conditions, patients = _population(entry)
    product = base / 'prepared' / 'zplatform_v1' / spec['path']
    product.parent.mkdir(parents=True, exist_ok=True)
    if family == 'sciplex3':
        (product.parent / 'drugs.txt').write_text('\n'.join(_CASES[entry][5]), encoding='utf-8')
    ids = [f'b{i % 20}' for i in range(len(conditions))]
    dt = h5py.string_dtype()
    with h5py.File(product if mixed else product.with_suffix('.axes.h5ad'), 'w') as h:
        obs = h.create_group('obs')
        obs.attrs['_index'] = 'barcode'
        obs.create_dataset('barcode', data=ids, dtype=dt)
        group = obs.create_group(spec['condition'])
        cats, codes = np.unique(conditions, return_inverse=True)
        group.create_dataset('categories', data=cats.tolist(), dtype=dt)
        group['codes'] = codes
        if patients is not None:
            cats, codes = np.unique(patients, return_inverse=True)
            obs.create_dataset('__categories/' + spec['patient_key'], data=cats.tolist(), dtype=dt)
            obs[spec['patient_key']] = codes
        h.create_dataset('var/_index', data=_FEATURES, dtype=dt)
        if mixed:
            h['X'] = _values([f'{family}:{i}:{v}' for i, v in enumerate(ids)])
    return product


def _values(ids):
    import numpy as np
    rows = np.asarray([int(key.split(':')[1]) for key in ids])
    return ((rows[:, None] * 3 + np.arange(3)) % 13 - 4).astype(np.float32)


def _view(product, fold, split, condition, item, *, sparse=False):
    import h5py
    from scipy.sparse import csr_matrix
    file = product.with_suffix('.views') / fold.replace(':', '_') / split / (condition + '.h5ad')
    file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(file, 'w') as h:
        h.create_dataset('obs/_index', data=item['sample_ids'], dtype=h5py.string_dtype())
        h.create_dataset('var/_index', data=item['feature_names'], dtype=h5py.string_dtype())
        x = _values(item['sample_ids'])
        if sparse:
            a = csr_matrix(x)
            g = h.create_group('X')
            g.attrs['shape'] = a.shape
            g.attrs['encoding-type'] = 'csr_matrix'
            g['indices'], g['indptr'], g['data'] = a.indices, a.indptr, a.data
        else:
            h['X'] = x
    return file


@unittest.skipUnless(all(find_spec(k) for k in ['numpy', 'h5py', 'scipy']), 'optional distribution dependencies')
class DistributionReader(unittest.TestCase):
    def setUp(self):
        from data_pipeline.readers import perturb
        self.api = perturb
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def fixture(self, entry):
        p = _protocol(entry)
        product = _axes(self.root, entry)
        return self.api.make_reader(p['dataset_id'], self.root, p), product

    def test_only_authorized_files_and_source_expression(self):
        import numpy as np
        p = _protocol('perturbation_kang')
        reader = self.api.make_reader(p['dataset_id'], self.root, p)
        _axes(self.root, 'perturbation_kang', mixed=True)
        with self.assertRaisesRegex(ValueError, 'isolated'):
            reader.load('test')
        product = _axes(self.root, 'perturbation_kang')
        meta = reader.load('test', load_expression=False)
        unit = 'kang/stim'
        item = meta['inputs'][unit]
        self.assertIsNone(item['expression'])
        self.assertIsNone(meta['targets'])
        with self.assertRaises(ValueError):
            reader.load('test')
        source = _view(product, meta['fold'], 'test', 'ctrl', item)
        with patch.object(self.api, 'regular', wraps=self.api.regular) as opened:
            result = reader.load('test')
        self.assertEqual([c.args[0] for c in opened.call_args_list], [product.with_suffix('.axes.h5ad'), source])
        self.assertIsNone(result['targets'])
        self.assertFalse(result['paired'])
        self.assertNotIn('target_sample_ids', reader.get_split()['units'][unit]['test'])
        np.testing.assert_array_equal(result['inputs'][unit]['expression'], _values(item['sample_ids']))
        self.assertNotIn(str(self.root), repr(result))

    def test_patient_holdout_and_boundaries(self):
        for entry in ('perturbation_kang', 'perturbation_gbm'):
            reader, _ = self.fixture(entry)
            _, _, family, fold, _, targets, _ = _CASES[entry]
            unit = family + '/' + targets[0]
            patient = fold.split(':')[1]
            ood = reader.get_split()['units'][unit]
            iid = reader.get_split(f'iid:{patient}')['units'][unit]
            self.assertEqual(ood['test'], iid['test'])
            self.assertEqual(reader.get_split({'mode': 'ood', 'holdout': patient})['fold'], fold)
            train = reader.load(load_expression=False)
            for role in ('inputs', 'targets'):
                self.assertNotIn(patient, train[role][unit]['patient_ids'])
            ids = [row for part in ood.values() for row in part['source_sample_ids']]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(set(ood['ignored']['source_sample_ids']) <= set(iid['train']['source_sample_ids']))
            if entry == 'perturbation_gbm':
                self.assertEqual(len(ood['train']['source_sample_ids']), 400)
                self.assertEqual(len(ood['validation']['source_sample_ids']), 2000)
            for bad in ('ood:unknown', 'iid', 1, '../bad', 'ood:PW036'):
                with self.assertRaises(ValueError):
                    reader.get_split(bad)
            with self.assertRaises(ValueError):
                reader.load('all')

    def test_dense_csr_separate_supervision_and_mismatch(self):
        import h5py
        import numpy as np
        reader, product = self.fixture('perturbation_gbm')
        unit = 'gbm/panobinostat'
        meta = reader.load('val', load_expression=False)
        for role, condition in [('inputs', 'control'), ('targets', 'panobinostat')]:
            file = _view(product, meta['fold'], 'validation', condition, meta[role][unit], sparse=role == 'targets')
        result = reader.load('valid', unit_id=unit)
        for role in ('inputs', 'targets'):
            item = result[role][unit]
            self.assertEqual(item['expression'].dtype, np.float32)
            np.testing.assert_array_equal(item['expression'], _values(item['sample_ids']))
        with h5py.File(file, 'r+') as h:
            h['X/indices'][0] = 99
        with self.assertRaisesRegex(ValueError, 'CSR'):
            reader.load('val')
        with h5py.File(file, 'r+') as h:
            h['obs/_index'][0] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'frozen rows'):
            reader.load('validation')

    def test_csr_crosses_2048_row_boundaries(self):
        import numpy as np
        ids = [f'kang:{i}:fixture' for i in range(4103)]
        item = dict(sample_ids=ids, feature_names=list(_FEATURES))
        file = _view(self.root / 'fixture.h5ad', 'ood:101', 'train', 'ctrl', item, sparse=True)
        np.testing.assert_array_equal(self.api._matrix(file, ids, _FEATURES), _values(ids))

    def test_nonfinite_dense_and_mixed_axes(self):
        import h5py
        reader, product = self.fixture('perturbation_kang')
        meta = reader.load('test', load_expression=False)
        file = _view(product, meta['fold'], 'test', 'ctrl', meta['inputs']['kang/stim'])
        with h5py.File(file, 'r+') as h:
            h['X'][0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            reader.load('test')
        with h5py.File(product.with_suffix('.axes.h5ad'), 'r+') as h:
            h['X'] = [[0]]
        with self.assertRaisesRegex(ValueError, 'axes-only'):
            reader.get_split()

    def test_fixed_nine_and_double_shuffle(self):
        reader, product = self.fixture('perturbation_sciplex')
        self.assertEqual(len(reader.list_units()), 9)
        parts = reader.get_split(0)['units']
        self.assertEqual(len(parts), 9)
        for unit, split in parts.items():
            for name, count in [('train', 17), ('validation', 1000), ('test', 1000)]:
                self.assertEqual(split[name]['target_count'], count)
                self.assertEqual(len(split[name]['source_sample_ids']), count)
            self.assertEqual(split['test']['source_sample_ids'], next(iter(parts.values()))['test']['source_sample_ids'])
        unit = next(iter(parts))
        self.assertEqual(set(reader.load('test', unit_id=unit, load_expression=False)['inputs']), {unit})
        with self.assertRaises(ValueError):
            reader.load('test', unit_id='4i/test')
        with self.assertRaises(ValueError):
            reader.get_split('ood:101')
        (product.parent / 'drugs.txt').write_text('other', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'drug'):
            reader.list_units()

    def test_path_links_and_budgets(self):
        import h5py
        p = _protocol('perturbation_kang')
        p['cellot']['experiments']['kang']['path'] = '../unexpected.h5ad'
        with self.assertRaises(ValueError):
            self.api.make_reader(p['dataset_id'], self.root, p)
        reader, product = self.fixture('perturbation_kang')
        with patch.object(reader, '_plan', return_value=reader._plan(None)):
            for limit in ('_MATRIX_LIMIT', '_TOTAL_LIMIT'):
                with patch.object(self.api, limit, 100), self.assertRaisesRegex(ValueError, 'budget'):
                    reader.load('train')
        with h5py.File(product.with_suffix('.axes.h5ad'), 'r+') as h:
            h['obs'].attrs['_index'] = 'alias'
            h['obs/alias'] = h5py.ExternalLink('not-an-allowed-file.h5ad', '/column')
        with self.assertRaisesRegex(ValueError, 'linked'):
            reader.list_units()
