"""Generated spatial fixtures only. No real data, configurations or evaluator files."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_pipeline.local import regular
from data_pipeline.readers.spatial import make_reader
from evaluation.spatial import _partition_scores, diagnose_synthetic, score, validate


_UNITS = {
    'spatial_domain_dlpfc': ['151507', '151508', '151509', '151510', '151669', '151670', '151671', '151672',
               '151673', '151674', '151675', '151676'],
    'spatial_domain_osmfish': ['SScortex'],
    'spatial_domain_starmap': ['STARmap_20180505_BY3_1k'],
}
_NAMES = {'spatial_domain_dlpfc': 'dlpfc_humanpilot', 'spatial_domain_osmfish': 'osmfish_mouse_cortex',
          'spatial_domain_starmap': 'starmap_mouse_visual_cortex'}
_LABELS = {
    'spatial_domain_dlpfc': ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'WM'],
    'spatial_domain_osmfish': ['Layer 4', 'Layer 6', 'Layer 5', 'White matter', 'Pia Layer 1', 'Ventricle',
               'Hippocampus', 'Layer 2-3 medial', 'Layer 2-3 lateral', 'Layer 3-4',
               'Internal Capsule Caudoputamen'],
    'spatial_domain_starmap': ['L4', 'L6', 'L1', 'L2/3', 'L5', 'CC', 'HPC'],
}


def _protocol(entry):
    dlpfc = entry == 'spatial_domain_dlpfc'
    name = 'dlpfc' if dlpfc else _NAMES[entry]
    p = dict(entry_id=entry, dataset_id=_NAMES[entry], protocol_id=f'T1a_spatial_domain_{name}_v0.1',
             task_key='spatial_domain_identification', task_id='T1a_spatial_domain' if dlpfc else 'T1a',
             evaluation_mode='transductive_per_slice_unsupervised' if dlpfc
             else 'unsupervised_transductive_spatial_domain', fold=None,
             labels=dict(role='evaluation_only', used_as_model_input=False, oracle_k=dlpfc),
             split=dict(uses_train_val_test=False, applicable=False,
                        split_unit='not_applicable' if dlpfc else 'specimen'),
             metrics=dict(primary='adjusted_rand_index' if dlpfc else 'ari',
                          secondary='normalized_mutual_info_score' if dlpfc else ['nmi']))
    if dlpfc:
        p['data'] = dict(n_slices=12, slices=list(map(int, _UNITS[entry])))
    else:
        p['split']['units'] = _UNITS[entry].copy()
    return p


def _fixture(entry, *, full=False):
    roster, predictions, truth = {}, {}, {}
    for i, uid in enumerate(_UNITS[entry]):
        # The split of the synthetic totals across slices is arbitrary, not real membership.
        total = {'spatial_domain_dlpfc': 3973 + (i < 5), 'spatial_domain_osmfish': 4839, 'spatial_domain_starmap': 1207}[entry] if full else 5
        unlabelled = (29 + (i < 4) if full else 1) if entry == 'spatial_domain_dlpfc' else 0
        classes = _LABELS[entry][2:] if entry == 'spatial_domain_dlpfc' and 4 <= i < 8 else _LABELS[entry]
        ids = [f'syn{j}' for j in range(total)]  # local barcodes may recur in different slices
        groups = [j % len(classes) if full else (j // 2) % 2 for j in range(total)]
        labels = [classes[j] for j in groups[:total - unlabelled]] + [None] * unlabelled
        roster[uid] = dict(sample_ids=ids)
        predictions[uid] = dict(sample_ids=ids[::-1], labels=groups[::-1])
        truth[uid] = dict(sample_ids=ids[1:] + ids[:1], labels=labels[1:] + labels[:1])
    return dict(units=roster), dict(units=predictions), dict(units=truth)


def example(entry_id):
    """Fresh JSON-safe inputs at the public aggregate denominators, not source identities."""
    if entry_id not in _UNITS:
        raise ValueError('unknown spatial example')
    return _fixture(entry_id, full=True)


class SpatialEvaluation(unittest.TestCase):
    def test_full_synthetic_denominators_and_independent_orders(self):
        for entry, total, labelled in [('spatial_domain_dlpfc', 47681, 47329), ('spatial_domain_osmfish', 4839, 4839),
                                       ('spatial_domain_starmap', 1207, 1207)]:
            with self.subTest(entry=entry):
                p = _protocol(entry)
                args = example(entry)
                snapshot = deepcopy((p, args))
                with patch('builtins.open', side_effect=AssertionError('unexpected file access')):
                    result = score(p, *args)
                self.assertEqual(snapshot, (p, args))
                self.assertTrue(result['complete'])
                self.assertEqual(result['oracle_k'], entry == 'spatial_domain_dlpfc')
                self.assertEqual(result['counts']['n_slices_valid'], len(_UNITS[entry]))
                self.assertEqual(result['counts']['n_input_barcodes'], total)
                self.assertEqual(result['counts']['n_spots_evaluated'], labelled)
                self.assertEqual(result['counts']['n_unlabeled_input_ignored_for_metric'], total - labelled)
                self.assertEqual(set(result['metrics']), {'mean_ari', 'mean_nmi', 'median_ari', 'median_nmi'})
                for metric in result['metrics'].values():
                    self.assertAlmostEqual(metric, 1., places=12)
                self.assertNotIn('syn0', json.dumps(result, allow_nan=False))

    def test_ari_nmi_edges_and_unequal_unit_weighting(self):
        for left, right, expected in [([1], [2], (1., 1.)), ([1, 1], [2, 2], (1., 1.)),
                                      ([1, 1], [2, 3], (0., 0.)), ([1, 2], [2, 3], (1., 1.)),
                                      ([0, 0, 1, 1], [0, 1, 0, 1], (-0.5, 0.))]:
            for value, exact in zip(_partition_scores(left, right), expected, strict=True):
                self.assertAlmostEqual(value, exact, places=12)
        for args in [([], []), ([1], [1, 2])]:
            with self.assertRaises(ValueError):
                _partition_scores(*args)
        r, pred, truth = _fixture('spatial_domain_dlpfc')
        u = '151507'
        pred['units'][u]['labels'] = ['unused', 1, 0, 1, 0]
        # Twice as many points in this slice must not double its weight in the mean.
        for obj in (r, pred, truth):
            record = obj['units'][u]
            record['sample_ids'] += [s + 'x' for s in record['sample_ids']]
            if 'labels' in record:
                record['labels'] *= 2
        res = score(_protocol('spatial_domain_dlpfc'), r, pred, truth)
        self.assertAlmostEqual(res['per_unit'][u]['ari'], -1/6)
        self.assertAlmostEqual(res['metrics']['mean_ari'], (11 - 1/6) / 12)
        self.assertAlmostEqual(res['metrics']['mean_nmi'], 11/12)
        self.assertAlmostEqual(res['metrics']['median_ari'], 1.)
        self.assertAlmostEqual(res['metrics']['median_nmi'], 1.)

    def test_preflight_rejects_before_truth_and_reports_failure_semantics(self):
        p = _protocol('spatial_domain_dlpfc')
        u = '151507'
        for reason, mutate in [
            ('missing_slice', lambda units: units.pop(u)),
            ('missing_barcode', lambda units: [v.pop(0) for v in units[u].values()]),
            ('duplicate_barcode', lambda units: [v.append(v[0]) for v in units[u].values()]),
            ('extra_barcode', lambda units: (units[u]['sample_ids'].append('extra'), units[u]['labels'].append(0))),
            ('invalid_label', lambda units: units[u]['labels'].__setitem__(0, None)),
        ]:
            with self.subTest(reason=reason):
                r, pred, truth = _fixture('spatial_domain_dlpfc')
                mutate(pred['units'])  # first predicted barcode here is an unlabelled input
                with self.assertRaisesRegex(ValueError, reason):
                    validate(p, r, pred)
                with patch('evaluation.spatial._report', side_effect=AssertionError('truth touched')):
                    with self.assertRaisesRegex(ValueError, reason):
                        score(p, r, pred, truth)
                res = diagnose_synthetic(p, r, pred, truth)
                self.assertFalse(res['complete'])
                self.assertTrue(res['diagnostic_only'])
                self.assertEqual(res['evaluation_status'], 'partial_failed_slices')
                self.assertEqual(res['per_unit'][u]['failure_reason'], reason)
                self.assertIsNone(res['per_unit'][u]['ari'])
                self.assertEqual(res['counts']['n_spots_evaluated'], 44)
                self.assertEqual(res['counts']['n_slices_failed'], 1)
                self.assertAlmostEqual(res['metrics']['mean_ari'], 1.)
        all_failed = diagnose_synthetic(p, r, {'units': {}}, truth)
        self.assertEqual(all_failed['evaluation_status'], 'failed_all_slices')
        self.assertEqual(set(all_failed['metrics'].values()), {None})
        self.assertEqual(all_failed['counts']['n_spots_evaluated'], 0)

    def test_prediction_label_domain_and_no_oracle_cluster_count_constraint(self):
        for entry, units in _UNITS.items():
            r, pred, truth = _fixture(entry)
            labels = pred['units'][units[0]]['labels']
            for bad in (None, '', ' ', ' NaN ', 'none', 'NULL', 'Inf', '+Infinity', '-inf',
                        float('nan'), float('inf'), [], {}, True):
                labels[0] = bad
                with self.assertRaisesRegex(ValueError, 'invalid_label'):
                    validate(_protocol(entry), r, pred)
            labels[:] = [0.5] * len(labels)
            res = score(_protocol(entry), r, pred, truth)
            self.assertTrue(res['complete'])
            self.assertEqual(res['per_unit'][units[0]]['nmi'], 0.)

    def test_reject_wrong_roster_shape_injected_fields_and_truth_substitution(self):
        for entry, units in _UNITS.items():
            p, uid = _protocol(entry), units[0]
            for index in range(3):
                for what in ('unknown', 'missing', 'duplicate', 'empty_id', 'injected'):
                    args = _fixture(entry)
                    target = args[index]['units']
                    if what == 'unknown':
                        target['outside'] = target[uid]
                    elif what == 'missing':
                        del target[uid]
                    elif what == 'duplicate':
                        target[uid]['sample_ids'][1] = target[uid]['sample_ids'][0]
                    elif what == 'empty_id':
                        target[uid]['sample_ids'][0] = ''
                    else:
                        target[uid]['Region'] = 'L1'
                    with self.subTest(entry=entry, obj=index, case=what), self.assertRaises(ValueError):
                        score(p, *args)
            r, pred, truth = _fixture(entry)
            truth['units'][uid]['labels'][0] = 'Astrocyte'
            with self.assertRaisesRegex(ValueError, 'anatomical'):
                score(p, r, pred, truth)
            truth['units'][uid]['labels'] = [None] * 5
            if entry == 'spatial_domain_dlpfc':
                res = score(p, r, pred, truth)
                self.assertFalse(res['complete'])
                self.assertEqual(res['per_unit'][uid]['failure_reason'], 'no_reference_labels_in_input')
            else:
                with self.assertRaises(ValueError):
                    score(p, r, pred, truth)

    def test_protocol_units_and_split_are_not_configurable_by_the_method(self):
        for entry in _UNITS:
            p = _protocol(entry)
            reader = make_reader(_NAMES[entry], Path.cwd(), p)
            self.assertEqual([u['unit_id'] for u in reader.list_units()], _UNITS[entry])
            self.assertEqual(reader.get_split()['all'], _UNITS[entry])
            for key in ('train', 'validation', 'test', 'fold'):
                self.assertIsNone(reader.get_split()[key])
            with self.assertRaises(ValueError):
                reader.get_split(fold=0)
            for options in [dict(split='train'), dict(split='test'), dict(split='val'), dict(fold='1'),
                            dict(unit_id='../other'), dict(load_expression=0)]:
                with self.assertRaises(ValueError), patch('data_pipeline.readers.spatial.regular',
                                                          side_effect=AssertionError('early file access')):
                    reader.load(**options)
            r, pred, _ = _fixture(entry)
            for patch_value in [dict(fold=1), dict(task_key='other'), dict(dataset_id='wrong'),
                                dict(protocol_id='other'), dict(labels=dict(p['labels'], used_as_model_input=True)),
                                dict(labels=dict(p['labels'], oracle_k=entry != 'spatial_domain_dlpfc')),
                                dict(split=dict(p['split'], applicable=True)), dict(metrics={'primary': 'ari'})]:
                with self.assertRaises(ValueError):
                    validate(dict(p, **patch_value), r, pred)
            if entry == 'spatial_domain_dlpfc':
                with self.assertRaisesRegex(ValueError, 'unit_id'):
                    reader.load()
                self.assertEqual([u['oracle_k'] for u in reader.list_units()], [7] * 4 + [5] * 4 + [7] * 4)
                p['data']['slices'].pop()
            else:
                p['split']['units'][0] = 'wrong'
            with self.assertRaises(ValueError):
                make_reader(_NAMES[entry], Path.cwd(), p)


@unittest.skipUnless(find_spec('h5py') and find_spec('numpy'), 'optional spatial HDF5 dependencies')
class SpatialInput(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import h5py
        self.np, self.h5 = np, h5py
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def reader(self, entry):
        return make_reader(_NAMES[entry], self.root, _protocol(entry))

    def dlpfc(self, uid='151507'):
        h5 = self.root / 'files' / 'h5' / f'{uid}_filtered_feature_bc_matrix.h5'
        positions = self.root / 'files' / '10x' / uid / 'tissue_positions_list.txt'
        for path in (h5, positions):
            path.parent.mkdir(parents=True, exist_ok=True)
        positions.write_text('c,1,40,80,8,4\na,1,10,50,5,1\nother,0,30,70,7,3\nb,1,20,60,6,2\n',
                             encoding='utf-8')
        with self.h5.File(h5, 'w') as h:
            h['matrix/barcodes'] = [b'a', b'b', b'c']
            h['matrix/features/id'] = [b'g1', b'g2']
            h['matrix/features/name'] = [b'G', b'G']  # symbols need not be unique
            h['matrix/shape'] = [2, 3]
            h['matrix/data'] = [1., 4., 2., 3., 6.]
            h['matrix/indices'] = [0, 1, 0, 0, 1]
            h['matrix/indptr'] = [0, 2, 3, 5]
        return h5, positions

    def specimen(self, entry):
        path = self.root / 'prepared' / 'spatial_inputs_v1' / (_UNITS[entry][0] + '.h5')
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.h5.File(path, 'w') as h:
            if entry == 'spatial_domain_osmfish':
                h['col_attrs/CellID'] = [b'a', b'b', b'excluded', b'c']
                h['col_attrs/Valid'] = [1, 1, 0, 1]
                h['col_attrs/X'] = [1., 2., 3., 4.]
                h['col_attrs/Y'] = [5., 6., 7., 8.]
                h['row_attrs/Gene'] = [b'g1', b'g2']
                h['matrix'] = [[1., 2., 99., 3.], [4., 5., 99., 6.]]
            else:
                h['obs/_index'] = [b'a', b'b', b'c']
                h['var/_index'] = [b'g1', b'g2']
                h['obsm/spatial'] = [[1., 5.], [2., 6.], [4., 8.]]
                h['X'] = [[1., 4.], [2., 0.], [3., 6.]]
        return path

    def test_projected_input_exact_axes_and_original_scale(self):
        for entry in _UNITS:
            uid = _UNITS[entry][0]
            paths = self.dlpfc() if entry == 'spatial_domain_dlpfc' else (self.specimen(entry),)
            reader = self.reader(entry)
            with patch('data_pipeline.readers.spatial.regular', wraps=regular) as opened:
                out = reader.load(unit_id=uid, load_expression=False)
            self.assertEqual([c.args[0] for c in opened.call_args_list], list(paths))
            self.assertIsNone(out['targets'])
            self.assertEqual((out['split'], out['fold']), ('all', None))
            item = out['inputs'][uid]
            self.assertIsNone(item['expression'])
            self.assertEqual(item['shape'], [3, 2])
            self.assertEqual(item['sample_ids'], ['a', 'b', 'c'])
            self.assertEqual(item['feature_names'], ['g1', 'g2'])
            self.np.testing.assert_array_equal(item['coordinates'], [[1., 5.], [2., 6.], [4., 8.]])
            self.assertFalse(item['reference_labels_included'])
            self.assertFalse(set(item) & {'labels', 'label', 'source', 'path', 'Region', 'ClusterID'})
            self.assertNotIn(str(self.root), repr(item))
            if entry == 'spatial_domain_dlpfc':
                self.assertEqual(item['oracle_k'], 7)
                self.assertEqual(item['coordinate_columns'], ['pixel_col', 'pixel_row'])
                self.assertEqual(item['gene_symbols'], ['G', 'G'])
            else:
                self.assertNotIn('oracle_k', item)
                expr = reader.load()['inputs'][uid]['expression']
                self.np.testing.assert_array_equal(expr, [[1, 4], [2, 5 if entry == 'spatial_domain_osmfish' else 0], [3, 6]])

    @unittest.skipUnless(find_spec('scipy'), '10x expression requires scipy')
    def test_dlpfc_sparse_orientation_and_bad_indices(self):
        uid = '151669'
        reader = self.reader('spatial_domain_dlpfc')
        self.dlpfc(uid)
        x = reader.load('all', unit_id=uid)['inputs'][uid]
        self.assertEqual(x['oracle_k'], 5)
        self.assertEqual(x['expression'].format, 'csr')
        self.np.testing.assert_array_equal(x['expression'].toarray(), [[1, 4], [2, 0], [3, 6]])
        for field, pos, value in [('shape', 0, 5), ('indptr', 2, 0), ('indices', 0, 2),
                                  ('indices', 1, 0), ('data', 0, self.np.nan), ('data', 0, -1),
                                  ('barcodes', 0, b'b'), ('features/id', 0, b'g2')]:
            file, _ = self.dlpfc(uid)
            with self.h5.File(file, 'r+') as h:
                h['matrix/' + field][pos] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                reader.load(unit_id=uid)

    def test_positions_by_key_not_by_row(self):
        _, positions = self.dlpfc()
        reader = self.reader('spatial_domain_dlpfc')
        for text in ['a,1,1,2,3,4\n', 'a,1,1,2,3,4\na,1,1,2,3,4\n', 'a,1,1,2,nan,4\n']:
            positions.write_text(text, encoding='utf-8')
            with self.assertRaises(ValueError):
                reader.load(unit_id='151507', load_expression=False)

    def test_no_mixed_source_fallback_and_projection_whitelist(self):
        for entry, field in [('spatial_domain_osmfish', 'col_attrs/Region'), ('spatial_domain_starmap', 'obs/label')]:
            reader = self.reader(entry)
            with patch('data_pipeline.readers.spatial.regular', wraps=regular) as opened:
                with self.assertRaises(ValueError) as error:
                    reader.load()
                self.assertNotIn(str(self.root), str(error.exception))
                self.assertEqual(opened.call_count, 1)
                self.assertEqual(opened.call_args.args[0].parent, self.root / 'prepared/spatial_inputs_v1')
            path = self.specimen(entry)
            with self.h5.File(path, 'r+') as h:
                h[field] = [1, 2, 3]
            with self.assertRaisesRegex(ValueError, 'input-only'):
                reader.load(load_expression=False)

    def test_no_indirect_storage_or_aliases(self):
        for link in (self.h5.ExternalLink('private.h5', 'X'), self.h5.SoftLink('/obsm/spatial')):
            path = self.specimen('spatial_domain_starmap')
            with self.h5.File(path, 'r+') as h:
                del h['X']
                h['X'] = link
            with self.assertRaisesRegex(ValueError, 'linked'):
                self.reader('spatial_domain_starmap').load()
        path = self.specimen('spatial_domain_starmap')
        (self.root / 'alias.h5').hardlink_to(path)
        with self.assertRaisesRegex(ValueError, 'standalone'):
            self.reader('spatial_domain_starmap').load()

    def test_invalid_specimen_values_and_no_eager_expression_read(self):
        for entry, field, index, value in [('spatial_domain_osmfish', 'col_attrs/Valid', 0, 2),
                                           ('spatial_domain_osmfish', 'col_attrs/CellID', 0, b'b'),
                                           ('spatial_domain_osmfish', 'col_attrs/X', 1, self.np.nan),
                                           ('spatial_domain_starmap', 'obsm/spatial', (0, 0), self.np.inf),
                                           ('spatial_domain_starmap', 'obs/_index', 1, b'a'),
                                           ('spatial_domain_starmap', 'X', (0, 0), self.np.nan)]:
            path = self.specimen(entry)
            with self.h5.File(path, 'r+') as h:
                h[field][index] = value
            if field == 'X':
                self.assertIsNone(self.reader(entry).load(load_expression=False)['targets'])
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.reader(entry).load()
