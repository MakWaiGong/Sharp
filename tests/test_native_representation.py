"""Purely synthetic representation fixtures and independent formula checks."""
from copy import deepcopy
import gzip
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_pipeline.readers.representation_contract import (
    ADT_BATCHES, ADT_SCALE, INTEGRATION_UNIT, WMC, _DATASETS,
)


_SCIENCE = all(find_spec(dep) for dep in ('numpy', 'scipy'))
_READ = _SCIENCE and find_spec('h5py') is not None
if _SCIENCE:
    import numpy as np
    from evaluation import representation as scorer
if _READ:
    import h5py
    from scipy import sparse
    from scipy.io import savemat
    from data_pipeline.readers import representation as reader
    from data_pipeline.readers import representation_matrix as matrix


def protocol(entry, fold=None):
    dataset = _DATASETS[entry]
    task = 'T5' if dataset.startswith('uce_') else 'T4'
    task_key = {'batch_integration_lung': 'batch_integration', 'rna_to_adt_citeseq': 'rna_to_protein_prediction',
                'frozen_embedding_wmc': 'frozen_cell_embedding'}.get(entry)
    mode = {'input_single_cell_platforms': 'unavailable_RNA_only_not_paired_MULTIVI', 'rna_to_adt_citeseq': 'Z_leave_source_batch_out_RNA_to_ADT'}
    split = dict(uses_train_val_test=False, applicable=entry == 'rna_to_adt_citeseq')
    if entry == 'rna_to_adt_citeseq':
        split.update(n_folds=2, default_fold=0, split_unit='source_batch',
                     fold_0=dict(train=['SLN208'], validation=[], test=['SLN111']),
                     fold_1=dict(train=['SLN111'], validation=[], test=['SLN208']))
    return dict(entry_id=entry, task_key=task_key, dataset_id=dataset, task_id=task,
                protocol_id=f'{task}_{dataset}_zplatform_v1', split=split, fold=fold,
                evaluation_mode=mode.get(entry, 'frozen_zero_shot_embedding' if task == 'T5'
                                         else 'transductive_integration'))


def example(entry_id):
    """Fresh ordinary JSON objects. ADT uses fold 0; input-only entries have no evaluator."""
    if entry_id == 'rna_to_adt_citeseq':
        unit = 'SLN111'
        ids = [unit + ':' + name for name in ('a', 'b', 'c', 'd')]
        ref = dict(sample_ids=ids, feature_names=['ADT_p', 'ADT_q'])
        counts = [[1, 1], [2, 3], [4, 2], [4, 0]]
        pred = dict(**deepcopy(ref), values=[[math.log1p(y) + .25 for y in r] for r in counts], scale=ADT_SCALE)
        answer = dict(**deepcopy(ref), raw_counts=counts)
        return tuple({'units': {unit: data}} for data in (ref, pred, answer))
    if entry_id not in ('batch_integration_lung', 'frozen_embedding_wmc'):
        raise ValueError('input-only resource has no scoring fixture')
    wmc = entry_id == 'frozen_embedding_wmc'
    units = ('GSM0000001_AB01', 'GSM0000002_AB02') if wmc else (INTEGRATION_UNIT,)
    roster, predictions, truth = {}, {}, {}
    for i, uid in enumerate(units):
        ids = [uid + '::' + key for key in 'abcdefghi']
        roster[uid] = dict(sample_ids=ids, species=None, reference_namespace=WMC if wmc else None)
        predictions[uid] = dict(sample_ids=ids.copy(), embedding=[[j + .25 * i, j % 3] for j in range(9)])
        truth[uid] = dict(sample_ids=ids.copy(), cell_type=['A'] * 5 + ['B'] * 3 + [None],
                          batch_ids=['X', 'Y', 'Y', None, 'X', 'X', 'X', 'Y', 'X'])
    return tuple({'units': data} for data in (roster, predictions, truth))


def direct_silhouette(x, labels):
    # A separate scalar formula (no SciPy, NumPy or shared aggregation implementation).
    means = []
    for i, point in enumerate(x):
        by_label = {}
        for j, other in enumerate(x):
            if i != j:
                by_label.setdefault(labels[j], []).append(math.dist(point, other))
        own = by_label.pop(labels[i], [])
        a = sum(own) / len(own) if own else 0
        b = min(sum(z) / len(z) for z in by_label.values())
        means.append((b - a) / max(a, b) if own and max(a, b) else 0.)
    return means


@unittest.skipUnless(_SCIENCE, 'requires NumPy and SciPy')
class RepresentationEvaluation(unittest.TestCase):
    def test_two_global_components_permutations_missing_labels_and_no_mutation(self):
        for entry in ('batch_integration_lung', 'frozen_embedding_wmc'):
            r, p, t = example(entry)
            samples = []
            for uid, unit in p['units'].items():
                ref = t['units'][uid]
                samples.extend(zip(unit['embedding'], ref['cell_type'], ref['batch_ids']))
                for values in unit.values():
                    values.reverse()
            labeled = [row for row in samples if row[1] is not None]
            expected = direct_silhouette([x for x, _, _ in labeled], [a for _, a, _ in labeled])
            batch_means = []
            for label in ('A', 'B'):
                selected = [(x, b) for x, a, b in labeled if a == label and b is not None]
                batch = direct_silhouette([x for x, _ in selected], [b for _, b in selected])
                batch_means.append(sum(1 - abs(v) for v in batch) / len(batch))
            before = deepcopy((r, p, t))
            result = scorer.score(protocol(entry), r, p, t)
            self.assertEqual(before, (r, p, t))
            self.assertTrue(result['complete'])
            self.assertFalse(result['paper_reproduction'])
            self.assertEqual(result['frozen_model_required'], entry == 'frozen_embedding_wmc')
            self.assertFalse(result['pretraining_exclusion_verified'])
            self.assertEqual(set(result['metrics']), {'cell_type_asw', 'batch_asw_within_cell_type'})
            self.assertAlmostEqual(result['metrics']['cell_type_asw'], (sum(expected) / len(expected) + 1) / 2)
            self.assertAlmostEqual(result['metrics']['batch_asw_within_cell_type'], sum(batch_means) / 2)
            self.assertEqual(result['counts']['labeled_cells_in_cap'], len(labeled))
            self.assertNotIn('::', json.dumps(result, allow_nan=False))

    def test_cap_sorted_before_filter_and_block_memory(self):
        n = 2003
        r, p, t = example('batch_integration_lung')
        ids = [INTEGRATION_UNIT + '::' + str(j) for j in range(n)]
        r['units'][INTEGRATION_UNIT]['sample_ids'] = ids
        p['units'][INTEGRATION_UNIT] = dict(sample_ids=ids[::-1], embedding=[[j] for j in reversed(range(n))])
        chosen = [sorted(ids)[i] for i in np.linspace(0, n - 1, 2000, dtype=int)]
        missing = {chosen[1], chosen[100], *(set(ids) - set(chosen))}
        t['units'][INTEGRATION_UNIT] = dict(sample_ids=ids, batch_ids=['W', 'X', 'Y'] * 667 + ['W', 'Y'],
                                           cell_type=[None if v in missing else str(j % 4) for j, v in enumerate(ids)])
        with patch.object(scorer, 'cdist', wraps=scorer.cdist) as calls:
            result = scorer.score(protocol('batch_integration_lung'), r, p, t)
        self.assertEqual(result['counts']['evaluated_cells_cap'], 2000)
        self.assertEqual(result['counts']['labeled_cells_in_cap'], 1998)
        self.assertGreater(len(calls.call_args_list), 1)
        self.assertLessEqual(max(len(c.args[0]) for c in calls.call_args_list), 128)

    def test_singletons_coincident_points_and_undefined_components(self):
        x = [[0], [0], [0], [1], [2]]
        labels = list('AABBC')
        np.testing.assert_allclose(scorer._silhouette(np.array(x), labels), direct_silhouette(x, labels))
        np.testing.assert_array_equal(scorer._silhouette(np.zeros((5, 1)), labels), np.zeros(5))
        r, p, t = example('batch_integration_lung')
        answer = t['units'][INTEGRATION_UNIT]
        answer['batch_ids'] = ['one'] * 9
        result = scorer.score(protocol('batch_integration_lung'), r, p, t)
        self.assertFalse(result['complete'])
        self.assertEqual(result['evaluation_status'], 'partial')
        self.assertEqual(list(result['metrics']), ['cell_type_asw'])
        answer['cell_type'] = [None, 'nA', ' NAN ', 'None', ''] + [None] * 4
        unsupported = scorer.score(protocol('batch_integration_lung'), r, p, t)
        self.assertEqual(unsupported['metrics'], {})
        self.assertEqual(unsupported['evaluation_status'], 'unsupported')
        self.assertFalse(unsupported['complete'])

    def test_strict_scope_coverage_dimensions_budget_and_bad_labels(self):
        for entry in ('batch_integration_lung', 'frozen_embedding_wmc'):
            spec = protocol(entry)
            for bad in ('unit', 'outside', 'missing', 'duplicate', 'empty', 'fields', 'nan', 'bool', 'string',
                        'ragged', 'species', 'namespace', 'wrong_prefix', 'label_gap', 'extra_truth'):
                r, p, t = example(entry)
                uid = next(iter(p['units']))
                ref, pred, actual = (part['units'][uid] for part in (r, p, t))
                if bad == 'unit': p['units'].pop(uid)
                if bad == 'outside': pred['sample_ids'][0] = 'other::1'
                if bad == 'missing': pred['sample_ids'].pop(); pred['embedding'].pop()
                if bad == 'duplicate': pred['sample_ids'][0] = pred['sample_ids'][1]
                if bad == 'empty': pred['embedding'] = []
                if bad == 'fields': pred['labels'] = []
                if bad == 'nan': pred['embedding'][0][0] = float('nan')
                if bad == 'bool': pred['embedding'][0][0] = True
                if bad == 'string': pred['embedding'][0][0] = '1'
                if bad == 'ragged': pred['embedding'][-1].pop()
                if bad == 'species': ref['species'] = 'mouse'
                if bad == 'namespace': ref['reference_namespace'] = 'human_10x'
                if bad == 'wrong_prefix': ref['sample_ids'][0] = pred['sample_ids'][0] = 'other::A'
                if bad == 'label_gap': actual['cell_type'].pop()
                if bad == 'extra_truth': actual['sample_ids'][0] = 'extra'
                with self.subTest(entry=entry, mutation=bad), self.assertRaises(ValueError):
                    scorer.score(spec, r, p, t)
            r, p, t = example(entry)
            with patch.object(scorer, '_EMBEDDING_BYTES', 100), self.assertRaises(ValueError):
                scorer.validate(spec, r, p)
            with self.assertRaises(ValueError):
                scorer.validate(dict(spec, fold=0), r, p)
        r, p, t = example('frozen_embedding_wmc')
        for row in list(p['units'].values())[-1]['embedding']:
            row.append(0)
        with self.assertRaises(ValueError):
            scorer.validate(protocol('frozen_embedding_wmc'), r, p)

    def test_adt_both_folds_and_axis_reordering(self):
        for fold, uid in enumerate(ADT_BATCHES):
            r, p, t = example('rna_to_adt_citeseq')
            for doc in (r, p, t):
                unit = doc['units'][uid] = doc['units'].pop('SLN111')
                unit['sample_ids'] = [s.replace('SLN111', uid) for s in unit['sample_ids']]
            for key in ('sample_ids', 'values'):
                p['units'][uid][key].reverse()
            t['units'][uid]['feature_names'].reverse()
            for row in t['units'][uid]['raw_counts']:
                row.reverse()
            result = scorer.score(protocol('rna_to_adt_citeseq', fold), r, p, t)
            self.assertEqual(result['fold'], fold)
            self.assertTrue(result['complete'])
            self.assertEqual(result['donor_isolation'], 'unverified')
            self.assertAlmostEqual(result['metrics']['mae'], .25)
            for metric in ('pearson_macro_feature', 'spearman_macro_feature'):
                self.assertAlmostEqual(result['metrics'][metric], 1.)
            with self.assertRaises(ValueError):
                scorer.validate(protocol('rna_to_adt_citeseq', 1 - fold), r, p)

    def test_adt_ties_and_undefined_features(self):
        r, p, t = example('rna_to_adt_citeseq')
        unit = p['units']['SLN111']
        unit['values'] = [[1, 0], [2, 0], [3, 0], [4, 0]]
        result = scorer.score(protocol('rna_to_adt_citeseq'), r, p, t)
        self.assertFalse(result['complete'])
        self.assertEqual(result['counts']['defined_correlation_features'], 1)
        self.assertAlmostEqual(result['metrics']['spearman_macro_feature'], math.sqrt(.9))
        for row in t['units']['SLN111']['raw_counts']:
            row[0] = 1
        result = scorer.score(protocol('rna_to_adt_citeseq'), r, p, t)
        self.assertEqual(result['counts']['undefined_correlation_features'], 2)
        self.assertIsNone(result['metrics']['pearson_macro_feature'])
        self.assertIsNone(result['metrics']['spearman_macro_feature'])
        json.dumps(result, allow_nan=False)

    def test_adt_rejects_invalid_folds_scales_cells_features_and_counts(self):
        for fold in (-1, 2, True, 1.0, '0'):
            with self.assertRaises(ValueError):
                scorer.score(protocol('rna_to_adt_citeseq', fold), *example('rna_to_adt_citeseq'))
        spec = protocol('rna_to_adt_citeseq')
        spec['split']['fold_1']['test'] = ['SLN111']
        with self.assertRaises(ValueError):
            scorer.score(spec, *example('rna_to_adt_citeseq'))
        for bad in ('scale', 'feature', 'duplicate', 'id', 'shape', 'nan', 'negative', 'non_count', 'truth_id'):
            r, p, t = example('rna_to_adt_citeseq')
            pred = p['units']['SLN111']
            if bad == 'scale': pred['scale'] = 'raw'
            if bad == 'feature': pred['feature_names'][0] = 'HTO_1'
            if bad == 'duplicate': pred['feature_names'][0] = pred['feature_names'][1]
            if bad == 'id': pred['sample_ids'].pop()
            if bad == 'shape': pred['values'][-1].pop()
            if bad == 'nan': pred['values'][0][0] = float('nan')
            if bad == 'negative': pred['values'][0][0] = -1
            if bad == 'non_count': t['units']['SLN111']['raw_counts'][0][0] = 1.5
            if bad == 'truth_id': t['units']['SLN111']['sample_ids'][0] = 'wrong'
            with self.subTest(mutation=bad), self.assertRaises(ValueError):
                scorer.score(protocol('rna_to_adt_citeseq'), r, p, t)

    def test_no_input_resource_can_be_scored(self):
        for entry in set(_DATASETS) - {'batch_integration_lung', 'rna_to_adt_citeseq', 'frozen_embedding_wmc'}:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                scorer.score(protocol(entry), *example('batch_integration_lung'))


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def compressed(path, text):
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        f.write(text)


def csr(group, x):
    group.attrs['shape'] = x.shape
    for key in ('data', 'indices', 'indptr'):
        group[key] = getattr(x, key)


@unittest.skipUnless(_READ, 'requires NumPy, SciPy and h5py')
class RepresentationReads(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='rep_inputs_')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.files = self.root / 'files'
        self.files.mkdir()
        self.prepared = self.root / 'prepared' / 'zplatform_v1'
        (self.prepared / 'inputs').mkdir(parents=True)
        self.index = self.prepared / 'integration_inputs.json'
        self.x = np.asarray([[1, 0], [0, 2], [3, 4]], dtype=np.float32)

    def open(self, entry, **kwargs):
        return reader.make_reader(_DATASETS[entry], self.root, dict(protocol(entry), **kwargs))

    def project(self, entry, uid, fmt='table', *, species=None, namespace=None, genes=None, delimiter=','):
        row = dict(unit_id=uid, shape=[3, 2], format=fmt, species=species, reference_namespace=namespace,
                   observation_kind='spatial_spot' if 'spatial_RNAseq' in uid else 'cell_or_nucleus')
        if fmt == 'table':
            row['delimiter'] = delimiter
        meta = dict(cell_ids=[f'{uid}::{v}' for v in 'abc'], source_cell_ids=list('abc'),
                    gene_names=genes or ['g1', 'g2'], batch_ids=[None, 'b', 'b'])
        dump(self.index, dict(schema=1, dataset_id=_DATASETS[entry], units=[row]))
        dump(self.prepared / 'inputs' / f'{uid}.json', meta)
        return row, meta

    def assert_matrix(self, rec, uid):
        loaded = rec.load(unit_id=uid)
        self.assertIsNone(loaded['targets'])
        self.assertIsNone(loaded['fold'])
        item = loaded['inputs'][uid]
        self.assertEqual(set(item), {'cell_ids', 'source_cell_ids', 'sample_ids', 'batch_ids', 'gene_names',
                                     'expression', 'species', 'reference_namespace', 'observation_kind', 'shape'})
        self.assertEqual(item['sample_ids'], [uid + '::' + v for v in 'abc'])
        backed = item['expression']
        self.assertFalse(hasattr(backed, 'descriptor'))
        selected = backed[[2, 0], [1, 0]]
        self.assertTrue(sparse.isspmatrix_csr(selected))
        np.testing.assert_array_equal(selected.toarray(), [[4, 3], [0, 1]])
        np.testing.assert_array_equal(backed.read_rows(slice(None)).toarray(), self.x)

    def test_transductive_read_only_projection_and_selection_limits(self):
        uid = INTEGRATION_UNIT
        self.project('batch_integration_lung', uid, genes=['same', 'same'])
        rec = self.open('batch_integration_lung')
        self.assertEqual(rec.get_split()['all'], [uid])
        self.assertIsNone(rec.load('all', load_expression=False)['inputs'][uid]['expression'])
        for split in ('train', 'val', 'test'):
            with self.assertRaises(ValueError):
                rec.load(split)
        with self.assertRaises(ValueError):
            rec.get_split(0)
        for header in (',a,b,c', 'a,b,c'):
            compressed(self.files / f'{uid}.csv.gz', header + '\nsame,1,0,3\nsame,0,2,4\n')
            self.assert_matrix(rec, uid)
        x = rec.load()['inputs'][uid]['expression']
        self.assertEqual(x[[], :].shape, (0, 2))
        np.testing.assert_array_equal(x[[True, False, True], -1].toarray(), [[0], [4]])
        with self.assertRaises(ValueError):
            np.asarray(x)
        for bad in ([3], [True], [1., 2.], [0, 0], [0, -3]):
            with self.subTest(index=bad), self.assertRaises(ValueError):
                x[bad, :]
        with patch.object(matrix, '_MAX_ELEMENTS', 5), self.assertRaises(ValueError):
            x[:, :]
        compressed(self.files / f'{uid}.csv.gz', ',c,b,a\nsame,1,0,3\nsame,0,2,4\n')
        with self.assertRaises(ValueError):
            x[:, :]

    def test_wmc_projected_view_is_not_the_mixed_archive(self):
        uid = 'GSM0000001_AB01'
        row, meta = self.project('frozen_embedding_wmc', uid, namespace=WMC, delimiter='\t')
        compressed(self.files / f'{uid}.txt.gz', 'a\tb\tc\ng1\t1\t0\t3\ng2\t0\t2\t4\n')
        rec = self.open('frozen_embedding_wmc')
        self.assert_matrix(rec, uid)
        self.assertEqual(rec.list_units()[0]['reference_namespace'], WMC)
        self.assertIsNone(rec.list_units()[0]['species'])
        with self.assertRaises(ValueError):
            rec.load(unit_id='GSE193321_matrix')
        with self.assertRaises(ValueError):
            rec.load('test')
        dump(self.prepared / 'inputs' / f'{uid}.json', dict(meta, cell_type=['a'] * 3))
        with self.assertRaises(ValueError):
            rec.load(load_expression=False)
        for change in (dict(species='mouse'), dict(reference_namespace=None), dict(unit_id='GSE193321_matrix'),
                       dict(unit_id='GSM0000001_Sample1'),
                       dict(unit_id='../outside'), dict(format='mtx'), dict(path='bad'), dict(shape=[1, -1])):
            dump(self.index, dict(schema=1, dataset_id=_DATASETS['frozen_embedding_wmc'], units=[dict(row, **change)]))
            with self.subTest(change=change), self.assertRaises(ValueError):
                rec.list_units()

    def test_no_legacy_metadata_fallback_or_unsafe_paths(self):
        dump(self.prepared / 'integration_index.json', {'metadata_path': 'must_not_open'})
        with patch.object(reader, 'read', wraps=reader.read) as reads, self.assertRaises(ValueError) as error:
            self.open('batch_integration_lung').load()
        self.assertEqual([c.args[0] for c in reads.call_args_list], [self.index])
        self.assertNotIn(str(self.root), str(error.exception))
        with self.assertRaises(ValueError):
            reader.make_reader(_DATASETS['batch_integration_lung'], self.root, protocol('input_pancreas_atlas'))
        with self.assertRaises(ValueError):
            reader.make_reader(_DATASETS['batch_integration_lung'], Path('.'), protocol('batch_integration_lung'))
        row, meta = self.project('input_pancreas_atlas', 'safe')
        for bad in (dict(meta, cell_ids=['wrong'] * 3), dict(meta, batch_ids=[]), dict(meta, gene_names=['g'])):
            dump(self.prepared / 'inputs/safe.json', bad)
            with self.assertRaises(ValueError):
                self.open('input_pancreas_atlas').load()
        dump(self.index, dict(schema=1, dataset_id=_DATASETS['input_pancreas_atlas'], units=[row, row]))
        with self.assertRaises(ValueError):
            self.open('input_pancreas_atlas').list_units()

    def test_input_only_tables_observation_kind_and_species(self):
        for entry in ('input_pancreas_atlas', 'input_islet_diabetes', 'input_bone_marrow', 'input_mouse_hematopoiesis', 'input_healthy_pbmc', 'input_blood_dendritic',
                      'input_monkey_lung', 'input_rodent_spleen', 'input_chick_retina', 'input_chick_heart'):
            uid = {'input_rodent_spleen': 'source_nmr', 'input_chick_heart': 'demo_chicken_spatial_RNAseq'}.get(entry, 'source')
            species = {'input_rodent_spleen': 'nmr', 'input_chick_retina': 'chicken', 'input_chick_heart': 'chicken'}.get(entry)
            self.project(entry, uid, species=species)
            compressed(self.files / f'{uid}.csv.gz', ',a,b,c\ng1,1,0,3\ng2,0,2,4\n')
            with self.subTest(entry=entry):
                rec = self.open(entry)
                self.assert_matrix(rec, uid)
                expected = 'spatial_spot' if entry == 'input_chick_heart' else 'cell_or_nucleus'
                self.assertEqual(rec.list_units()[0]['observation_kind'], expected)
                self.assertFalse(rec.get_split()['applicable'])
        self.project('input_rodent_spleen', 'source_mouse', species='nmr')
        with self.assertRaises(ValueError):
            self.open('input_rodent_spleen').list_units()

    def test_market_filters_non_rna_and_validates_axes_and_length(self):
        self.project('input_bone_marrow', 'demo', 'mtx')
        rec = self.open('input_bone_marrow')
        compressed(self.files / 'demo.barcodes.tsv.gz', 'a\nb\nc\n')
        compressed(self.files / 'demo.features.tsv.gz', 'f1\tg1\tGene Expression\np\tpeak\tPeaks\nf3\tg2\tGene Expression\n')
        content = ('%%MatrixMarket matrix coordinate integer general\n% fixture\n3 3 5\n1 1 1\n2 1 9\n'
                   '3 2 2\n1 3 3\n3 3 4\n')
        compressed(self.files / 'demo.mtx.gz', content)
        self.assert_matrix(rec, 'demo')
        x = rec.load()['inputs']['demo']['expression']
        compressed(self.files / 'demo.mtx.gz', content.replace('3 3 5', '3 3 6'))
        with self.assertRaises(ValueError):
            x[:, :]
        compressed(self.files / 'demo.barcodes.tsv.gz', 'a\nc\nb\n')
        with self.assertRaises(ValueError):
            x[:, :]

    def test_tenx_and_dense_csr_csc_h5ad(self):
        raw = np.insert(self.x, 1, [8, 9, 7], axis=1)
        self.project('input_mouse_hematopoiesis', 'demo', '10x_h5')
        with h5py.File(self.files / 'demo.h5', 'w') as h:
            g = h.create_group('matrix')
            csr(g, sparse.csr_matrix(raw))
            g['barcodes'] = list('abc')
            g['shape'] = raw.shape[::-1]
            features = g.create_group('features')
            features['name'] = ['g1', 'antibody', 'g2']
            features['feature_type'] = ['Gene Expression', 'Antibody Capture', 'Gene Expression']
        rec = self.open('input_mouse_hematopoiesis')
        self.assert_matrix(rec, 'demo')
        self.project('input_mouse_hematopoiesis', 'demo', 'h5ad')
        for encoding in ('dense', 'csr_matrix', 'csc_matrix'):
            with h5py.File(self.files / 'demo.h5ad', 'w') as h:
                h.create_group('obs')['_index'] = list('abc')
                h.create_group('var')['_index'] = ['g1', 'g2']
                if encoding == 'dense':
                    h['X'] = self.x
                else:
                    x = h.create_group('X')
                    x.attrs['encoding-type'] = encoding
                    csr(x, getattr(sparse, encoding)(self.x))
            self.assert_matrix(rec, 'demo')

    def test_backed_mat_checks_original_dimensions_and_excluded_source(self):
        self.project('input_neural_atlas', 'demo', 'mat_csc')
        path = self.files / 'demo.mat'
        info = dict(barcodes=np.array(list('abc')), genes=np.array(['g1', 'g2']))
        savemat(path, dict(info, DGE=sparse.csc_matrix(self.x)), do_compression=False)
        rec = self.open('input_neural_atlas')
        self.assert_matrix(rec, 'demo')
        savemat(path, dict(info, DGE=sparse.csc_matrix(self.x[:2])), do_compression=False)
        with self.assertRaises(ValueError):
            rec.load()['inputs']['demo']['expression'][:, :]
        self.project('input_neural_atlas', 'GSM3017260_100_CNS_nuclei', 'mat_csc')
        with self.assertRaises(ValueError):
            rec.get_split()

    def counts_fixture(self, entry):
        paired = entry == 'rna_to_adt_citeseq'
        for uid in (ADT_BATCHES if paired else ('cortex_mm10', 'mixture_hg19_mm10', 'pbmc_hg38')):
            barcodes = ['a.1', 'a.2', 'b.3']
            ids = [uid + ':' + s for s in barcodes]
            meta = dict(schema_version='1.0', dataset_id=_DATASETS[entry], unit_id=uid, paired=paired,
                        cell_ids=ids, barcodes=barcodes, batch_ids=[uid] * 3 if paired else ['a', 'a', 'b'],
                        input_scale='raw_counts', target_scale=ADT_SCALE, feature_names=['g1', 'g2'],
                        protein_feature_names=['ADT_p', 'ADT_q'] if paired else [],
                        protein_feature_symbols=['CD3', 'CD4'] if paired else [], source_files=['not_public'])
            dump(self.prepared / f'{uid}.json', meta)
            with h5py.File(self.prepared / f'{uid}.rna.h5', 'w') as h:
                csr(h, sparse.csr_matrix(self.x))
        return meta

    def test_multivi_is_rna_only_without_paired_holdout(self):
        self.counts_fixture('input_single_cell_platforms')
        rec = self.open('input_single_cell_platforms')
        self.assertFalse(rec.get_split()['applicable'])
        self.assertEqual(len(rec.list_units()), 3)
        result = rec.load(unit_id='pbmc_hg38')
        self.assertIsNone(result['targets'])
        unit = result['inputs']['pbmc_hg38']
        self.assertEqual(unit['target_feature_names'], [])
        self.assertFalse(unit['paired_available'])
        self.assertEqual(unit['batch_ids'], ['a', 'a', 'b'])
        np.testing.assert_array_equal(unit['expression'].toarray(), self.x)
        for split in ('train', 'test', 'validation', 'all'):
            with self.assertRaises(ValueError):
                rec.load(split)

    def test_holdout_never_opens_test_protein_and_training_requires_a_projection(self):
        self.counts_fixture('rna_to_adt_citeseq')
        rec = self.open('rna_to_adt_citeseq')
        for i, test in enumerate(ADT_BATCHES):
            train = ADT_BATCHES[1 - i]
            split = rec.get_split(i)
            self.assertEqual(split['test_units'], [test])
            self.assertEqual(split['train_units'], [train])
            self.assertEqual(split['validation'], [])
            self.assertTrue(set(split['train']).isdisjoint(split['test']))
            with patch.object(reader, 'counts_csr', wraps=reader.counts_csr) as spy:
                for key in ('test', 'all', None):
                    payload = rec.load(key, fold=i)
                    self.assertIsNone(payload['targets'])
                    item = payload['inputs'][test]
                    self.assertNotIn('source_files', item)
                    self.assertEqual(list(item['modalities']), ['rna'])
                self.assertIsNone(rec.load('train', fold=i, load_expression=False)['targets'])
                self.assertEqual(rec.load('validation', fold=i)['inputs'], {})
                self.assertTrue(all(call.args[0].name.endswith('.rna.h5') for call in spy.call_args_list))
            with self.assertRaises(ValueError):
                rec.load('train', fold=i, unit_id=test)
            with self.assertRaises(ValueError):
                rec.load('train', fold=i)
            folder = self.prepared / 'training' / f'fold_{i}'
            folder.mkdir(parents=True)
            with h5py.File(folder / f'{train}.protein.h5', 'w') as h:
                csr(h, sparse.csr_matrix(self.x))
                h['sample_ids'] = split['train']
                h['feature_names'] = ['ADT_p', 'ADT_q']
            target = rec.load('train', fold=i)['targets'][train]
            np.testing.assert_array_equal(target['raw_counts'].toarray(), self.x)
            np.testing.assert_allclose(target['values'].toarray(), np.log1p(self.x))
            self.assertEqual(target['scale'], ADT_SCALE)
            with h5py.File(folder / f'{train}.protein.h5', 'r+') as h:
                h['sample_ids'][0] = 'wrong'
            with self.assertRaises(ValueError):
                rec.load('train', fold=i)
        bound = self.open('rna_to_adt_citeseq', fold=1, load_max_cells=2)
        with self.assertRaises(ValueError):
            bound.load('train', fold=0)
        truncated = bound.load('test')['inputs']['SLN208']
        self.assertTrue(truncated['load_truncated'])
        self.assertEqual(truncated['modalities']['rna']['expression'].shape, (2, 2))
        self.assertEqual(len(bound.get_split()['test']), 3)

    def test_invalid_csr_external_data_and_antibody_controls(self):
        meta = self.counts_fixture('rna_to_adt_citeseq')
        rec = self.open('rna_to_adt_citeseq')
        uid = meta['unit_id']
        for bad in (dict(protein_feature_symbols=['CD3', 'bad_ISOtype']),
                    dict(protein_feature_names=['ADT_p', 'HTO_q']), dict(feature_names=['ADT_p', 'g2']),
                    dict(batch_ids=['wrong'] * 3), dict(barcodes=['a.1', 'a.1', 'b.3'])):
            dump(self.prepared / f'{uid}.json', dict(meta, **bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rec.get_split()
        dump(self.prepared / f'{uid}.json', meta)
        path = self.prepared / f'{uid}.rna.h5'
        for bad in ('offset', 'index', 'count', 'duplicate', 'external'):
            with h5py.File(path, 'w') as h:
                csr(h, sparse.csr_matrix(self.x))
                if bad == 'offset': h['indptr'][-1] = 10
                if bad == 'index': h['indices'][0] = -1
                if bad == 'count': h['data'][0] = -.5
                if bad == 'duplicate': h['indices'][-1] = 0
                if bad == 'external':
                    del h['data']
                    h['data'] = h5py.ExternalLink('never_open.h5', 'data')
            with self.subTest(mutation=bad), self.assertRaises(ValueError):
                rec.load('test', fold=1)
