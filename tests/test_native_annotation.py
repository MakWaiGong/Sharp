"""Synthetic annotation contracts; no source package, real files or model execution."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_pipeline.local import read
from data_pipeline.readers.annotation import make_reader
from evaluation.annotation import score, validate


_ENTRIES = {
    'cell_type_baron': ('baron_GSE84133', 'baron_v0.2'),
    'cell_type_xin': ('xin_GSE81608', 'xin_v1'),
    'cell_type_segerstolpe': ('segerstolpe_E-MTAB-5061', 'segerstolpe_v1'),
}
_SIZES = {'human1': 1937, 'human2': 1724, 'human3': 3605, 'human4': 1303}
_ROLES = ['train', 'validation', 'test']
_FIXED = {
    'cell_type_xin': (['Non T2D ' + str(i) for i in range(1, 9)] + ['T2D 1', 'T2D 2', 'T2D 3', 'T2D 4'],
               ['Non T2D 9', 'Non T2D 10', 'T2D 5'], ['Non T2D 11', 'Non T2D 12', 'T2D 6']),
    'cell_type_segerstolpe': (['H1', 'H2', 'H3', 'H4', 'T2D1', 'T2D2'], ['H5', 'T2D3'], ['H6', 'T2D4']),
}


def _protocol(entry):
    dataset, suffix = _ENTRIES[entry]
    baron = entry == 'cell_type_baron'
    split = dict(uses_train_val_test=True, applicable=True, split_unit='donor', n_folds=4 if baron else 1)
    labels = dict(role='evaluation_only', oracle_k=False, used_as_model_input=False,
                  train_labels=dict(available=True, allowed_for_training=True),
                  validation_labels=dict(available=True, allowed_for_model_selection=True))
    if baron:
        data = dict(donors=list(_SIZES), cells_per_donor=_SIZES.copy(), n_cells_total=8569)
        allowed = ['gene_expression', 'cell_id', 'donor_id']
        split['folds'] = [dict(fold=i, train_donors=[f'human{a}', f'human{b}'],
                               validation_donors=[f'human{v}'], test_donors=[f'human{i}'])
                          for i, (a, b, v) in enumerate([(3, 4, 2), (1, 4, 3), (1, 2, 4), (2, 3, 1)], 1)]
    else:
        data = dict(source_scale='RPKM', stored_dtype='float32')
        allowed = ['expression', 'gene_names', 'cell_ids', 'unit_id']
        labels['test_labels'] = dict(allowed_for_training=False)
        split.update(default_fold=1, **{r + '_donors': list(ds) for r, ds in zip(_ROLES, _FIXED[entry])})
    return dict(dataset_id=dataset, protocol_id='T1e_cell_type_annotation_' + suffix,
                entry_id=entry, task_key='cell_type_annotation', task_id='T1e_cell_type_annotation',
                fold=None, split=split, labels=labels, data=data, model_input={'allowed': allowed},
                metrics=dict(primary='accuracy', secondary='macro_f1'))


def _counts(entry):
    if entry == 'cell_type_baron':
        return _SIZES.copy()
    donors = sorted(sum(_FIXED[entry], []))
    if entry == 'cell_type_xin':
        return {d: 89 if i < 16 else 88 for i, d in enumerate(donors)}
    return {d: 3 if d == 'T2D4' else 2 for d in donors}


def _cells(entry, donor):
    counts = _counts(entry)
    start = sum(counts[d] for d in counts if d < donor)
    return [f'Sample_{i + 1}' for i in range(start, start + counts[donor])]


def example(entry_id):
    """Fresh test-only payloads for the complete scope (protocol fold=None)."""
    if entry_id not in _ENTRIES:
        raise ValueError('unknown annotation example')
    donors = list(_SIZES) if entry_id == 'cell_type_baron' else _FIXED[entry_id][2]
    roster, predictions, truth = {}, {}, {}
    for i, donor in enumerate(donors):
        fold = i + 1 if entry_id == 'cell_type_baron' else 1
        ids = _cells(entry_id, donor)
        actual = ['alpha' if j % 2 == 0 else 'beta' for j in range(len(ids))]
        guessed = ['unseen' if j == i else v for j, v in enumerate(actual)]
        roster[donor] = dict(sample_ids=ids, fold=fold)
        predictions[donor] = dict(sample_ids=ids[::-1], fold=fold, labels=guessed[::-1])
        truth[donor] = dict(sample_ids=ids.copy(), fold=fold, labels=actual)
    return {'units': roster}, {'units': predictions}, {'units': truth}


def _dump(path, obj):
    raw = json.dumps(obj, allow_nan=False).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _export(root, protocol, role, fold=1, *, matrices=True):
    """Create only the permitted role. Test references do not exist in this fixture."""
    entry = protocol['entry_id']
    counts = _counts(entry)
    split = protocol['split']['folds'][fold - 1] if entry == 'cell_type_baron' else protocol['split']
    folder = root / 'prepared' / 'annotation_v1' / role
    folder.mkdir(parents=True, exist_ok=True)
    genes = (['g' + str(i) for i in range(20125)] if entry == 'cell_type_baron' else
             ['202', '11'] if entry == 'cell_type_xin' else ['Z', 'A'])
    view = dict(schema=1, dataset_id=protocol['dataset_id'], protocol_id=protocol['protocol_id'],
                fold=fold, split=role, source_scale='raw_umi_counts' if entry == 'cell_type_baron' else 'RPKM',
                n_genes=len(genes), genes_sha256=_dump(folder / 'genes.json', genes),
                cell_counts=counts, units={})
    for donor in split[role + '_donors']:
        stem = 'unit_%02d' % sorted(counts).index(donor)
        ids = _cells(entry, donor)
        pins = dict(inputs_sha256=_dump(folder / (stem + '.inputs.json'), {'cell_ids': ids}),
                    matrix_sha256='0' * 64)
        if role != 'test':
            labels = {c: 'alpha' if j % 2 else 'beta' for j, c in enumerate(ids)}
            pins['targets_sha256'] = _dump(folder / (stem + '.targets.json'),
                                           dict(reversed(list(labels.items()))))
        if matrices:
            from scipy import sparse
            path = folder / (stem + '.npz')
            x = sparse.csr_matrix(([2 if entry == 'cell_type_baron' else 2.5, 3], ([0, 1], [1, 0])),
                                  shape=(len(ids), len(genes)), dtype='float32')
            sparse.save_npz(path, x)
            pins['matrix_sha256'] = sha256(path.read_bytes()).hexdigest()
        view['units'][donor] = pins
    _dump(folder / 'view.json', view)
    return folder, view


class AnnotationScoring(unittest.TestCase):
    def test_all_entries_keyed_fresh_and_json_safe(self):
        for entry in _ENTRIES:
            protocol = _protocol(entry)
            r, p, t = example(entry)
            before = deepcopy((protocol, r, p, t))
            with patch('builtins.open', side_effect=AssertionError('scoring must not open files')):
                validate(protocol, r, p)
                result = score(protocol, r, p, t)
            self.assertEqual(before, (protocol, r, p, t))
            self.assertTrue(result['complete'])
            self.assertEqual(result['counts']['n_donors_valid'], len(r['units']))
            self.assertEqual(set(result['metrics']), {'mean_accuracy', 'mean_macro_f1',
                                                      'median_accuracy', 'median_macro_f1'})
            text = json.dumps(result, allow_nan=False)
            self.assertNotIn('Sample_', text)
            self.assertNotIn('alpha', text)
            for donor, unit in t['units'].items():
                self.assertNotIn(donor, text)
                unit['sample_ids'].reverse()
                unit['labels'].reverse()
            self.assertEqual(result, score(protocol, r, p, t))
            self.assertEqual(before[1:], example(entry))

    def test_accuracy_and_union_macro_f1_aggregate_by_donor_not_cell(self):
        spec = _protocol('cell_type_segerstolpe')
        r, p, t = example('cell_type_segerstolpe')
        t['units']['H6']['labels'] = ['alpha', 'alpha']
        p['units']['H6']['labels'] = ['novel', 'alpha']
        p['units']['T2D4'] = deepcopy(t['units']['T2D4'])
        result = score(spec, r, p, t)
        self.assertEqual(result['counts']['n_cells_evaluated'], 5)
        for aggregate in ('mean_', 'median_'):
            self.assertEqual(result['metrics'][aggregate + 'accuracy'], 0.75)
            self.assertAlmostEqual(result['metrics'][aggregate + 'macro_f1'], 2 / 3)
        p['units']['H6']['labels'][0] = 2
        self.assertEqual(result, score(spec, r, p, t))

    def test_baron_oof_and_single_fold_with_explicit_unlabelled(self):
        spec = _protocol('cell_type_baron')
        r, p, t = example('cell_type_baron')
        self.assertEqual(score(spec, r, p, t)['counts']['n_cells_evaluated'], 8569)
        for fold, (donor, size) in enumerate(_SIZES.items(), 1):
            spec['fold'] = fold
            with self.assertRaises(ValueError):
                validate(spec, r, p)
            payloads = [{'units': {donor: x['units'][donor]}} for x in (r, p, t)]
            payloads[2]['units'][donor]['labels'][fold - 1] = None
            result = score(spec, *payloads)
            self.assertFalse(result['complete'])
            self.assertTrue(result['fold_complete'])
            self.assertEqual(result['completion_scope'], 'fold_only')
            self.assertEqual(result['counts']['n_cells_evaluated'], size - 1)
            self.assertEqual(result['counts']['n_unlabelled_input_ignored_for_metric'], 1)
            self.assertEqual(result['metrics']['mean_macro_f1'], 1)
            payloads[2]['units'][donor]['labels'] = [None] * size
            with self.assertRaises(ValueError):
                score(spec, *payloads)
            for obj in payloads:
                obj['units'][donor]['sample_ids'].pop()
                if 'labels' in obj['units'][donor]:
                    obj['units'][donor]['labels'].pop()
            with self.assertRaises(ValueError):
                validate(spec, *payloads[:2])

    def test_reject_bad_coverage_fields_and_folds_on_each_side(self):
        spec = _protocol('cell_type_segerstolpe')
        for side in range(3):
            for damage in ('missing', 'unknown', 'wrong_fold', 'bool_fold', 'blank', 'duplicate',
                           'foreign_cell', 'extra', 'missing_cell', 'extra_field', 'malformed', 'top'):
                with self.subTest(side=side, damage=damage):
                    payloads = example('cell_type_segerstolpe')
                    obj = payloads[side]
                    units = obj['units']
                    unit = units['H6']
                    ids = unit['sample_ids']
                    if damage == 'missing':
                        del units['H6']
                    elif damage == 'unknown':
                        units['H1'] = unit
                    elif damage in ('wrong_fold', 'bool_fold'):
                        unit['fold'] = 2 if damage == 'wrong_fold' else True
                    elif damage == 'blank':
                        ids[0] = ' '
                    elif damage == 'duplicate':
                        ids[0] = ids[1]
                    elif damage == 'foreign_cell':
                        ids[0] = units['T2D4']['sample_ids'][0]
                    elif damage == 'extra':
                        ids.append('extra')
                    elif damage == 'missing_cell':
                        ids.pop()
                    elif damage == 'extra_field':
                        unit['truth'] = []
                    elif damage == 'malformed':
                        units['H6'] = []
                    else:
                        obj['score'] = 1
                    with self.assertRaises(ValueError):
                        score(spec, *payloads)

    def test_no_truth_access_on_invalid_submission_and_no_invalid_labels(self):
        class Unavailable(dict):
            def keys(self):
                raise AssertionError('opened truth before preflight')

        for bad in [None, True, '', '  ', 'InF', '-Infinity', ' NULL ', 'None', 'NaN', {}, [],
                    float('-inf'), float('nan'), float('inf')]:
            r, p, t = example('cell_type_segerstolpe')
            p['units']['H6']['labels'][0] = bad
            with self.assertRaises(ValueError):
                score(_protocol('cell_type_segerstolpe'), r, p, Unavailable())
        for bad in [None, 1, 'not applicable', 'NaN', ' ', True]:
            r, p, t = example('cell_type_segerstolpe')
            t['units']['H6']['labels'][0] = bad
            with self.assertRaises(ValueError):
                score(_protocol('cell_type_segerstolpe'), r, p, t)
        for side in (1, 2):
            payloads = example('cell_type_segerstolpe')
            payloads[side]['units']['H6']['labels'].pop()
            with self.assertRaises(ValueError):
                score(_protocol('cell_type_segerstolpe'), *payloads)

    def test_fixed_split_and_budget_cannot_be_redefined(self):
        for damage in ('version', 'role', 'fold', 'metric', 'oracle', 'feature', 'inactive_fold', 'swap'):
            spec = _protocol('cell_type_baron')
            spec['fold'] = 1
            if damage == 'version':
                spec['protocol_id'] = 'T1e_cell_type_annotation_baron_v0.1'
            elif damage == 'role':
                spec['labels']['train_labels']['allowed_for_training'] = False
            elif damage == 'fold':
                spec['split']['folds'][1]['fold'] = 1
            elif damage == 'metric':
                spec['metrics']['primary'] = 'micro_f1'
            elif damage == 'oracle':
                spec['labels']['oracle_k'] = True
            elif damage == 'feature':
                spec['model_input']['allowed'].append('assigned_cluster')
            elif damage == 'inactive_fold':
                spec['split']['folds'][3]['train_donors'][0] = 'human4'
            else:
                row = spec['split']['folds'][3]
                row['validation_donors'], row['test_donors'] = row['test_donors'], row['validation_donors']
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                make_reader(spec['dataset_id'], Path.cwd(), spec)
        spec = _protocol('cell_type_xin')
        spec['split']['test_donors'][0] = spec['split']['validation_donors'][0]
        with self.assertRaises(ValueError):
            validate(spec, *example('cell_type_xin')[:2])


class AnnotationReader(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def reader(self, spec):
        return make_reader(spec['dataset_id'], self.root, spec)

    def test_discovery_and_selection_never_fall_back_to_mixed_material(self):
        for entry in _ENTRIES:
            spec = _protocol(entry)
            reader = self.reader(spec)
            split = reader.get_split(1)
            spec['split'].clear()
            self.assertEqual(len(reader.list_units()), len(_counts(entry)))
            split['train'].clear()
            self.assertTrue(reader.get_split(1)['train'])
            for bad in (0, 5, '1', 1.0, True, None if entry == 'cell_type_baron' else 2):
                with self.assertRaises(ValueError):
                    reader.get_split(bad)
            with patch('data_pipeline.readers.annotation.read', wraps=read) as opened:
                for kwargs in [dict(split='all'), dict(split=''), dict(split='test', load_expression=1),
                               dict(split='train', unit_id=split['test'][0])]:
                    with self.assertRaises(ValueError):
                        reader.load(fold=1, **kwargs)
                if entry == 'cell_type_baron':
                    with self.assertRaises(ValueError):
                        reader.load(fold=1)
                opened.assert_not_called()
                with self.assertRaisesRegex(ValueError, 're-export'):
                    reader.load('test', fold=1)
                opened.assert_called_once_with(self.root / 'prepared' / 'annotation_v1' / 'test' / 'view.json')

    def test_metadata_only_and_train_validation_supervision(self):
        for entry in _ENTRIES:
            spec = _protocol(entry)
            reader = self.reader(spec)
            for role in _ROLES:
                _export(self.root, spec, role, matrices=False)
                donor = reader.get_split(1)[role][0]
                with patch('data_pipeline.readers.annotation.read', wraps=read) as opened:
                    result = reader.load('val' if role == 'validation' else role,
                                         fold=1, unit_id=donor, load_expression=False)
                self.assertEqual(result['split'], role)
                self.assertEqual(set(result['inputs']), {donor})
                unit = result['inputs'][donor]
                self.assertEqual(set(unit), {'unit_id', 'cell_ids', 'expression', 'gene_names',
                                             'reference_labels_included', 'source_scale'})
                self.assertIsNone(unit['expression'])
                self.assertIs(unit['reference_labels_included'], False)
                names = [c.args[0].name for c in opened.call_args_list]
                self.assertFalse(any(name.endswith('.npz') for name in names))
                if role == 'test':
                    self.assertIsNone(result['targets'])
                    self.assertFalse(any('targets' in name for name in names))
                else:
                    self.assertEqual(list(result['targets'][donor]), unit['cell_ids'])
                    self.assertEqual(result['targets'][donor][unit['cell_ids'][0]], 'beta')

    def test_bound_fold_and_export_identity_precede_label_reads(self):
        spec = _protocol('cell_type_baron')
        _export(self.root, spec, 'train', fold=1, matrices=False)
        with patch('data_pipeline.readers.annotation.read', wraps=read) as opened:
            with self.assertRaises(ValueError):
                self.reader(spec).load('train', fold=2, load_expression=False)
            self.assertEqual([c.args[0].name for c in opened.call_args_list], ['view.json'])
        spec['fold'] = 1
        with self.assertRaises(ValueError):
            self.reader(spec).get_split(2)

    def test_xin_identity_duplicate_inputs_and_test_label_metadata_rejected(self):
        spec = _protocol('cell_type_xin')
        reader = self.reader(spec)
        for damage in ('population', 'symbol', 'cell_reuse', 'repeated_field', 'test_pin'):
            folder, view = _export(self.root, spec, 'test', matrices=False)
            donor, other, _ = view['units']
            pins = view['units'][donor]
            name = 'unit_%02d.inputs.json' % sorted(view['cell_counts']).index(donor)
            if damage == 'population':
                view['cell_counts']['Non T2D 1'] -= 1
            elif damage == 'symbol':
                view['genes_sha256'] = _dump(folder / 'genes.json', ['202', 'INS'])
            elif damage == 'cell_reuse':
                ids = _cells('cell_type_xin', donor)
                ids[0] = _cells('cell_type_xin', other)[0]
                pins['inputs_sha256'] = _dump(folder / name, {'cell_ids': ids})
            elif damage == 'repeated_field':
                ids = json.dumps(_cells('cell_type_xin', donor))
                raw = ('{"cell_ids":[],"cell_ids":' + ids + '}').encode()
                (folder / name).write_bytes(raw)
                pins['inputs_sha256'] = sha256(raw).hexdigest()
            else:
                pins['targets_sha256'] = '0' * 64
            _dump(folder / 'view.json', view)
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                reader.load(load_expression=False)

    def test_bad_exports_hashes_and_coverage_fail_closed(self):
        spec = _protocol('cell_type_segerstolpe')
        reader = self.reader(spec)
        for damage in ('dataset', 'protocol', 'fold', 'split', 'scale', 'donors', 'extra', 'size',
                       'path', 'digest', 'genes', 'controls', 'inputs', 'duplicate', 'label', 'coverage'):
            with self.subTest(damage=damage):
                folder, view = _export(self.root, spec, 'validation', matrices=False)
                pins = view['units']['H5']
                if damage in ('dataset', 'protocol'):
                    view[damage + '_id'] = 'wrong'
                elif damage in ('fold', 'split'):
                    view[damage] = True if damage == 'fold' else 'test'
                elif damage == 'scale':
                    view['source_scale'] = 'counts'
                elif damage == 'donors':
                    del view['units']['T2D3']
                elif damage == 'extra':
                    view['label_counts'] = {}
                elif damage == 'size':
                    view['cell_counts']['H5'] += 1
                elif damage == 'path':
                    pins['inputs'] = '../test/answers.json'
                elif damage == 'digest':
                    pins['inputs_sha256'] = '1' * 64
                elif damage in ('genes', 'controls'):
                    genes = ['A', 'A'] if damage == 'genes' else ['ERCC-1', 'eGFP']
                    view['genes_sha256'] = _dump(folder / 'genes.json', genes)
                elif damage in ('inputs', 'duplicate'):
                    obj = {'cell_ids': ['k', 'k']} if damage == 'duplicate' else {'cell_ids': ['a', 'b'], 'label': []}
                    pins['inputs_sha256'] = _dump(folder / 'unit_04.inputs.json', obj)
                else:
                    labels = dict.fromkeys(_cells('cell_type_segerstolpe', 'H5'), 'not applicable') if damage == 'label' else {}
                    pins['targets_sha256'] = _dump(folder / 'unit_04.targets.json', labels)
                _dump(folder / 'view.json', view)
                with self.assertRaises(ValueError):
                    reader.load('validation', load_expression=False)

    @unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'requires NumPy and SciPy')
    def test_float32_csr_source_order_and_frozen_sizes(self):
        for entry in _ENTRIES:
            spec = _protocol(entry)
            reader = self.reader(spec)
            _export(self.root, spec, 'test')
            result = reader.load('test', fold=1) if entry == 'cell_type_baron' else reader.load()
            self.assertIsNone(result['targets'])
            for donor, unit in result['inputs'].items():
                x = unit['expression']
                self.assertEqual(x.shape, (_counts(entry)[donor], 20125 if entry == 'cell_type_baron' else 2))
                self.assertEqual((x.format, str(x.dtype)), ('csr', 'float32'))
                self.assertEqual(x[0, 1], 2 if entry == 'cell_type_baron' else 2.5)
                self.assertEqual(unit['gene_names'][:2], {'cell_type_baron': ['g0', 'g1'], 'cell_type_xin': ['202', '11'],
                                                         'cell_type_segerstolpe': ['Z', 'A']}[entry])

    @unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'requires NumPy and SciPy')
    def test_nonfinite_wrong_axis_invalid_umi_and_wrong_storage_rejected(self):
        from scipy import sparse
        for entry, shape, value, dtype, fmt in [
            ('cell_type_segerstolpe', (2, 2), float('nan'), 'float32', 'csr'), ('cell_type_segerstolpe', (2, 2), -1, 'float32', 'csr'),
            ('cell_type_segerstolpe', (2, 1), 1, 'float32', 'csr'), ('cell_type_segerstolpe', (2, 2), 1, 'float64', 'csr'),
            ('cell_type_segerstolpe', (2, 2), 1, 'float32', 'csc'), ('cell_type_baron', (1937, 20125), 1.5, 'float32', 'csr'),
        ]:
            spec = _protocol(entry)
            folder, view = _export(self.root, spec, 'test', matrices=False)
            donor = next(iter(view['units']))
            path = folder / ('unit_%02d.npz' % sorted(view['cell_counts']).index(donor))
            x = sparse.csr_matrix(([value], ([0], [0])), shape=shape, dtype=dtype)
            sparse.save_npz(path, x.asformat(fmt))
            view['units'][donor]['matrix_sha256'] = sha256(path.read_bytes()).hexdigest()
            _dump(folder / 'view.json', view)
            with self.subTest(entry=entry, shape=shape, value=value, dtype=dtype, fmt=fmt), self.assertRaises(ValueError):
                self.reader(spec).load('test', fold=1, unit_id=donor)

    @unittest.skipUnless(find_spec('numpy') and find_spec('scipy'), 'requires NumPy and SciPy')
    def test_malformed_csr_must_not_be_silently_repaired(self):
        import numpy as np
        spec = _protocol('cell_type_segerstolpe')
        folder, view = _export(self.root, spec, 'test', matrices=False)
        for change in [dict(indptr=[0, 1, 1]), dict(indices=[0, 2]), dict(indices=[0.0, 1.0]),
                       dict(indptr=[0, 2, 2], indices=[1, 1]), dict(indptr=[0, 3, 2]), dict(labels=['A'])]:
            arrays = dict(format=b'csr', shape=[2, 2], indices=[0, 1], indptr=[0, 1, 2],
                          data=np.array([1, 2], dtype=np.float32))
            arrays.update(change)
            path = folder / 'unit_05.npz'
            np.savez(path, **arrays)
            view['units']['H6']['matrix_sha256'] = sha256(path.read_bytes()).hexdigest()
            _dump(folder / 'view.json', view)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.reader(spec).load(unit_id='H6')
