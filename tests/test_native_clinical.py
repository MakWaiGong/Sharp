"""Synthetic clinical contracts only; no catalog, runtime config or private data."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from itertools import product
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_pipeline.readers import clinical
from evaluation import clinical as scoring


DRUGS = dict(ALKi_Alectinib=8, ALKi_Crizotinib=6, PARPi=13, Trastuzumab_1=64,
             Trastuzumab_2=85, Bintrafusp_cesc=16, Bintrafusp_hnsc=33, Bintrafusp_lung=9)
DATA = {'drfs_breast_neoadjuvant': 'breast_neoadjuvant_GSE25065', 'input_tonic_imaging': 'tnbc_tonic_imaging',
        'response_nsclc_immunotherapy': 'nsclc_anti_pd1_GSE126044', 'input_nsclc_geomx': 'nsclc_dsp_GSE221733',
        'pfs_nsclc_immunotherapy': 'nsclc_rna_GSE135222', 'input_nsclc_spatial': 'nsclc_spatial_GSE271689',
        'response_melanoma_prcr': 'melanoma_GSE91061', 'response_melanoma_pre': 'melanoma_icb_GSE115821',
        'response_melanoma_tcells': 'melanoma_tcells_GSE120575', 'response_melanoma_hugo': 'hugo_GSE78220',
        'response_urothelial_compass': 'compass_GSE176307', 'response_deeppt': 'enlight_deeppt_zenodo'}
ASSETS = ('input_tonic_imaging', 'input_nsclc_geomx', 'input_nsclc_spatial')
SCORED = tuple(e for e in DATA if e not in ASSETS)
POLICY = 'exclude_all_duplicate_occurrences_and_full_date_like_labels_v1'


def _protocol(entry):
    dataset = DATA[entry]
    external = entry in ('response_melanoma_pre', 'response_deeppt')
    suffix = 'input_access_v1' if entry in ('input_tonic_imaging', 'input_nsclc_spatial') else 'zplatform_v1'
    pid = {'drfs_breast_neoadjuvant': 'T3_breast_neoadjuvant_GSE25065_z_holdout_v1',
           'response_melanoma_tcells': 'T3_melanoma_tcells_cellbags_response_v1',
           'response_deeppt': 'T3_enlight_deeppt_predicted_expression_response_v1'}.get(entry, f'T3_{dataset}_{suffix}')
    task = {'drfs_breast_neoadjuvant': 'drfs_risk_prediction', 'pfs_nsclc_immunotherapy': 'pfs_risk_prediction'}.get(entry, 'treatment_response_prediction')
    mode = 'external_evaluation' if external else 'patient_holdout'
    p = dict(entry_id=entry, dataset_id=dataset, protocol_id=pid, task_key=task, fold=None,
             evaluation_mode=mode, model_input=dict(feature_selection_policy=POLICY),
             split=dict(seed=None if external else 42, split_unit='patient_id', uses_train_val_test=not external))
    if entry == 'drfs_breast_neoadjuvant':
        p['clinical_manifest'] = 'clinical_manifest_z_holdout.json'
    if entry == 'response_melanoma_pre':
        p['clinical_evaluation_view'] = 'all_pre_patient_mean'
    if entry == 'response_melanoma_tcells':
        p['model_input'].update(post_reference=False, patient_mean_shape=[19, 2], cell_matrix_shape=[5928, 2])
    if entry == 'response_deeppt':
        p.update(clinical_manifest='clinical_manifest_predicted_response.json', allow_continuous_scores=True,
                 default_load_split='test')
        p['model_input'].update(stage='author_predicted_expression', units=list(DRUGS))
    return p


def example(entry_id):
    """Fresh example documents. Only scored entries accept the result for evaluation."""
    if entry_id not in DATA:
        raise ValueError('unknown clinical example')
    roster, predictions, truth = {}, {}, {}
    if entry_id in ASSETS:
        return {'units': {}}, {'units': {}}, {'units': {}}
    name = 'z_holdout' if entry_id == 'drfs_breast_neoadjuvant' else 'cohort'
    sizes = DRUGS if entry_id == 'response_deeppt' else {name: 7 if entry_id == 'response_melanoma_pre' else 4}
    for unit, count in sizes.items():
        ids = [f'demo{i}' for i in range(count)]
        if entry_id == 'response_melanoma_tcells':
            ids = [f'Pre_P{9000+i}' for i in range(count)]
        roster[unit] = {'sample_ids': ids}
        if entry_id in ('drfs_breast_neoadjuvant', 'pfs_nsclc_immunotherapy'):
            predictions[unit] = dict(sample_ids=ids[::-1], risk=[-3, 1, 1, 3])
            truth[unit] = dict(sample_ids=ids.copy(), event=[1, 1, 0, 1], time=[1, 2, 3, 3])
        else:
            labels = [int(i < 2) if entry_id == 'response_melanoma_pre' else i % 2 for i in range(count)]
            if entry_id in ('response_melanoma_pre', 'response_deeppt'):
                predictions[unit] = dict(sample_ids=ids[::-1], scores=[3 * v - 1 for v in labels[::-1]])
            else:
                predictions[unit] = dict(sample_ids=ids[::-1], probabilities=[0.9, 0.5, 0.5, 0.1])
            if entry_id == 'response_melanoma_pre':
                groups = {p: [p + '_a', p + '_b'] if i < 4 else [p + '_a'] for i, p in enumerate(ids)}
                roster[unit]['source_sample_ids'] = groups
                specimens = [k for p in ids for k in groups[p]]
                values = [y for p, y in zip(ids, labels) for _ in groups[p]]
                truth[unit] = dict(sample_ids=specimens[::-1], label=values[::-1])
            else:
                truth[unit] = dict(sample_ids=ids.copy(), label=labels)
    return {'units': roster}, {'units': predictions}, {'units': truth}


class ClinicalEvaluation(unittest.TestCase):
    def test_all_entries_alignment_immutability_and_no_file_io(self):
        for entry in SCORED:
            args = (_protocol(entry), *example(entry))
            original = deepcopy(args)
            with self.subTest(entry=entry), patch('builtins.open', side_effect=AssertionError), \
                    patch.object(Path, 'open', side_effect=AssertionError):
                self.assertIsNone(scoring.validate(*args[:3]))
                report = scoring.score(*args)
                self.assertEqual(original, args)
                self.assertTrue(report['complete'])
                self.assertNotIn('demo', json.dumps(report, allow_nan=False))
                self.assertNotIn('Pre_P', json.dumps(report))
                for unit in args[-1]['units'].values():
                    for values in unit.values():
                        values.reverse()
                self.assertEqual(scoring.score(*args), report)
        for entry in ASSETS:
            with self.assertRaises(ValueError):
                scoring.score(_protocol(entry), *example(entry))

    def test_threshold_ties_and_exhaustive_independent_rank_oracle(self):
        p = _protocol('response_nsclc_immunotherapy')
        r, pred, truth = example('response_nsclc_immunotherapy')
        row = pred['units']['cohort']
        # Independent patient-pair AUC and precision at each positive's own threshold.
        for labels in product((0, 1), repeat=4):
            truth['units']['cohort']['label'] = list(labels)
            for values in product((0.1, 0.5, 0.8), repeat=4):
                row['probabilities'] = list(reversed(values))
                result = scoring.score(p, r, pred, truth)
                metrics = result['metrics']
                self.assertEqual(metrics['accuracy'], sum((v >= .5) == y for v, y in zip(values, labels)) / 4)
                pos = [v for v, y in zip(values, labels) if y]
                neg = [v for v, y in zip(values, labels) if not y]
                if not pos or not neg:
                    self.assertFalse(result['complete'])
                    self.assertIsNone(metrics['roc_auc'])
                    self.assertIsNone(metrics['average_precision'])
                    continue
                auc = sum((v > u) + .5 * (v == u) for v in pos for u in neg) / (len(pos) * len(neg))
                ap = sum(sum(u >= v for u in pos) / sum(u >= v for u in values) for v in pos) / len(pos)
                self.assertAlmostEqual(metrics['roc_auc'], auc, places=14)
                self.assertAlmostEqual(metrics['average_precision'], ap, places=14)

    def test_survival_censoring_ties_and_denominator(self):
        for entry in ('drfs_breast_neoadjuvant', 'pfs_nsclc_immunotherapy'):
            p, (r, pred, truth) = _protocol(entry), example(entry)
            name = next(iter(r['units']))
            report = scoring.score(p, r, pred, truth)
            self.assertEqual(report['metrics'], {'c_index': 4.5 / 5})
            self.assertEqual(report['per_unit'][name]['comparable_pairs'], 5)
            y = truth['units'][name]
            y['event'] = [0, 0, 1, 1]
            report = scoring.score(p, r, pred, truth)
            self.assertFalse(report['complete'])
            self.assertEqual(report['metrics'], {'c_index': None})
            self.assertEqual(report['per_unit'][name]['comparable_pairs'], 0)
            for field, value in (('event', True), ('event', 2), ('time', -1), ('time', float('nan'))):
                bad = deepcopy(truth)
                bad['units'][name][field][0] = value
                with self.assertRaises(ValueError):
                    scoring.score(p, r, pred, bad)

    def test_external_pre_requires_all_samples_and_consistent_labels(self):
        p = _protocol('response_melanoma_pre')
        r, pred, truth = example('response_melanoma_pre')
        self.assertEqual(scoring.score(p, r, pred, truth)['metrics'], {'roc_auc': 1, 'average_precision': 1})
        row = pred['units']['cohort']
        row['probabilities'] = [0.5] * 7
        with self.assertRaises(ValueError):
            scoring.validate(p, r, pred)
        del row['scores']
        self.assertAlmostEqual(scoring.score(p, r, pred, truth)['metrics']['accuracy'], 2 / 7)
        truth['units']['cohort']['label'][-1] = 0
        with self.assertRaisesRegex(ValueError, 'majority'):
            scoring.score(p, r, pred, truth)
        r['units']['cohort']['source_sample_ids']['demo0'] = ['demo1_a', 'demo1_b']
        with self.assertRaises(ValueError):
            scoring.validate(p, r, pred)

    def test_all_drugs_independent_no_implicit_pooling(self):
        p = _protocol('response_deeppt')
        r, pred, truth = example('response_deeppt')
        scores = pred['units']['PARPi']['scores']
        scores[:] = [-v for v in scores]
        report = scoring.score(p, r, pred, truth)
        self.assertEqual(report['counts'], {'samples': 234, 'units': 8})
        self.assertEqual(len(report['metrics']), 16)
        self.assertTrue(all('/' in k and 'accuracy' not in k for k in report['metrics']))
        self.assertEqual(report['metrics']['PARPi/roc_auc'], 0.)
        self.assertEqual(report['metrics']['Trastuzumab_2/roc_auc'], 1.)
        for obj in (r, pred, truth):
            obj['units'].pop('PARPi')
        with self.assertRaises(ValueError):
            scoring.score(p, r, pred, truth)

    def test_bad_predictions_fail_before_truth(self):
        p = _protocol('response_nsclc_immunotherapy')
        r, pred, _ = example('response_nsclc_immunotherapy')
        for bad in ([True] * 4, ['0'] * 4, [[0]] * 4, [float('inf')] * 4, [0.1, 0.2], [2] * 4, [-1] * 4):
            pred['units']['cohort']['probabilities'] = bad
            with self.assertRaisesRegex(ValueError, 'vector|probabilities'):
                scoring.score(p, r, pred, None)
        for key in ('scores', 'label', 'risk', 'reason'):
            bad = example('response_nsclc_immunotherapy')[1]
            bad['units']['cohort'][key] = [1] * 4
            with self.assertRaises(ValueError):
                scoring.validate(p, r, bad)
        for document in range(3):
            for ids in (['a'] * 4, ['unknown'], ['demo0', 'demo1', 'demo2', 'wrong'], [1, 2, 3, 4]):
                args = example('response_nsclc_immunotherapy')
                args[document]['units']['cohort']['sample_ids'] = ids
                with self.assertRaises(ValueError):
                    scoring.score(p, *args)
        for change in (dict(fold=True), dict(fold=1), dict(fold='00'), dict(task_key='pfs_risk_prediction'),
                       dict(protocol_id='working_split'), dict(entry_id='input_nsclc_geomx')):
            with self.assertRaises(ValueError):
                scoring.score({**p, **change}, *example('response_nsclc_immunotherapy'))

    def test_synchronized_wrong_scopes_and_ambiguous_truth_are_still_rejected(self):
        for entry, name in (('response_melanoma_tcells', 'cohort'), ('response_deeppt', 'PARPi')):
            args = example(entry)
            for doc in args:
                rec = doc['units'][name]
                if entry == 'response_melanoma_tcells':
                    rec['sample_ids'][:] = [f'cell{i}' for i in range(4)]
                else:
                    for vector in rec.values():
                        vector.pop()
            with self.assertRaises(ValueError):
                scoring.validate(_protocol(entry), *args[:2])
        for field, value in (('label', [1, 2, 0, 1]), ('label', [0, .5, 1, 0]), ('time', [1] * 4)):
            r, pred, truth = example('response_nsclc_immunotherapy')
            truth['units']['cohort'][field] = value
            with self.assertRaises(ValueError):
                scoring.score(_protocol('response_nsclc_immunotherapy'), r, pred, truth)
        r['units']['cohort']['label'] = [0] * 4
        with self.assertRaises(ValueError):
            scoring.validate(_protocol('response_nsclc_immunotherapy'), r, pred)


def _dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return _hash(path)


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _roles(entry, count=0):
    if entry == 'response_melanoma_pre':
        mapping = example(entry)[0]['units']['cohort']['source_sample_ids']
        return [(s, p, 'PRE Immune Checkpoint Blockade Therapy', 'train') for p, ids in mapping.items() for s in ids]
    if entry == 'response_melanoma_tcells':
        roles = ['train'] * 11 + ['validation'] * 4 + ['test'] * 4
        return [(f'Pre_P{i}', f'P{i}', 'Pre', split) for i, split in enumerate(roles, 8985)]
    if entry == 'response_deeppt':
        return [(f'demo{i}', f'demo{i}', 'author', 'test') for i in range(count)]
    if entry == 'input_nsclc_geomx':
        return [('a', 'group', 'unknown', 'all'), ('b', 'group', 'unknown', 'all')]
    return [('a', 'same', 'Pre', 'train'), ('b', 'same', 'Pre', 'train'), ('c', 'other', 'Pre', 'validation'),
            *[(f'demo{i}', f'held{i}', 'Pre', 'test') for i in range(4)]]


def _write_cohort(root, entry):
    import numpy as np

    p = _protocol(entry)
    folder = root / 'prepared/zplatform_v1'
    folder.mkdir(parents=True)
    manifest = dict(dataset_id=DATA[entry], evaluation_scope='synthetic', units={})
    if entry == 'response_deeppt':
        manifest['variant'] = 'predicted_expression_response'
    names = ['0001', 'Probe_A'] if entry == 'response_melanoma_tcells' else ['dup', '0001', '1-Mar', 'Probe_A', 'dup', ' ']
    units = DRUGS if entry == 'response_deeppt' else {'z_holdout' if entry == 'drfs_breast_neoadjuvant' else 'cohort': 0}
    views = {}
    for unit, n in units.items():
        rows = _roles(entry, n)
        kind = 'survival' if entry in ('drfs_breast_neoadjuvant', 'pfs_nsclc_immunotherapy') else 'binary'
        spec = dict(target_kind=None if entry == 'input_nsclc_geomx' else kind, observations=unit + '_observations.csv',
                    features=unit + '_features.json', feature_identity_selection=unit + '_selection.json',
                    expression=unit + '_expression.npy', expression_scale='deposited (synthetic)',
                    training_targets='never_read_training.csv', evaluation_targets='never_read_evaluation.csv',
                    author_baseline_predictions='never_read_ems.csv', split_available=entry != 'input_nsclc_geomx')
        manifest['units'][unit] = spec
        (folder / spec['observations']).write_text('sample_id,patient_id,timepoint,split\n' + ''.join(
            ','.join(row) + '\n' for row in rows), encoding='utf-8')
        digest = _dump(folder / spec['features'], names)
        _dump(folder / spec['feature_identity_selection'], dict(policy=POLICY, source_features_sha256=digest,
                                                               selected_indices=[0, 1] if entry == 'response_melanoma_tcells' else [1, 3]))
        x = np.arange(len(rows) * len(names), dtype=float).reshape(len(rows), len(names))
        np.save(folder / spec['expression'], x)
        namespace = {'drfs_breast_neoadjuvant': 'affymetrix_u133a_probe_id', 'input_nsclc_geomx': 'geomx_probe_target_id',
                     'pfs_nsclc_immunotherapy': 'ensembl_gene_id_with_version', 'response_melanoma_prcr': 'ncbi_entrez_gene_id',
                     'response_deeppt': 'author_submitted_gene_label'}.get(entry, 'submitted_gene_label')
        views[unit] = dict(shape=[7 if entry == 'response_melanoma_pre' else len(rows), 2], source_feature_count=len(names),
                           excluded_feature_count=len(names) - 2, feature_identifier_namespace=namespace)
        if entry in ('response_melanoma_pre', 'response_deeppt', 'input_nsclc_geomx'):
            continue
        directory = root / 'prepared/clinical_supervision_v1' / entry / unit
        directory.mkdir(parents=True)
        for role in ('train', 'validation'):
            suffix = 'time,event' if kind == 'survival' else 'label'
            ids = [r[0] for r in rows if r[-1] == role]
            text = [f'sample_id,{suffix}']
            for i in reversed(range(len(ids))):
                value = f'{i + 0.5},{i % 2}' if kind == 'survival' else str(i % 2)
                text.append(f'{ids[i]},{value}')
            (directory / (role + '.csv')).write_text('\n'.join(text) + '\n', encoding='utf-8')
        if entry == 'response_melanoma_tcells':
            cells = root / 'prepared/cellbags_v1'
            genes = _dump(cells / 'gene_names.json', names)
            source = {spec[k]: _hash(folder / spec[k]) for k in ('observations', 'features', 'expression',
                                                                  'feature_identity_selection')}
            bags = dict(dataset_id=DATA[entry], patients={}, feature_selection_policy=POLICY,
                        clinical_source_sha256=source, gene_names='gene_names.json', n_genes=2,
                        post_reference=False, n_cells=5928, artifact_sha256={'gene_names.json': genes})
            for i, (_, patient, _, role) in enumerate(rows):
                ids, array = patient + '_cell_ids.json', patient + '.npy'
                bags['artifact_sha256'][ids] = _dump(cells / ids, [f'cell{i}_{j}' for j in range(312)])
                np.save(cells / array, np.asfortranarray(np.tile(x[i], (312, 1))))
                bags['artifact_sha256'][array] = _hash(cells / array)
                bags['patients'][patient] = dict(split=role, timepoint='PRE', shape=[312, 2],
                                                 expression=array, cell_ids=ids)
            _dump(cells / 'cellbags_manifest.json', bags)
    if entry != 'response_melanoma_tcells':
        p['model_input']['feature_identity_views'] = views
    _dump(folder / p.get('clinical_manifest', 'clinical_manifest.json'), manifest)
    return p


@unittest.skipUnless(find_spec('numpy'), 'clinical matrices require numpy')
class ClinicalReaders(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def open(self, p):
        return clinical.make_reader(p['dataset_id'], self.root, p)

    def test_unusable_supervision_does_not_block_independent_input_access(self):
        p = _write_cohort(self.root, 'response_nsclc_immunotherapy')
        reader = self.open(p)
        target = self.root / 'prepared/clinical_supervision_v1/response_nsclc_immunotherapy/cohort/train.csv'
        original = clinical.table

        def restricted(path, columns):
            if path == target:
                raise FileNotFoundError(str(target))
            self.assertNotIn('never_read', str(path))
            return original(path, columns)

        with patch.object(clinical, 'table', side_effect=restricted):
            with self.assertRaisesRegex(ValueError, 'separate train') as exc:
                reader.load()
            self.assertNotIn(str(self.root), str(exc.exception))
            self.assertEqual(reader.load('validation')['targets']['cohort']['sample_ids'], ['c'])
            self.assertIsNone(reader.load('test')['targets'])
            self.assertIsNone(reader.load('all')['targets'])
        self.assertEqual(clinical._selection(['Mar-01', '1/Mar', 'dup', 'dup', '2000-02-03',
                                              'MARCH1', '100', 'ENSG1.2', '1053_at']), [5, 6, 7, 8])

    def test_all_clinical_matrices_match_by_id_no_mixed_truth(self):
        import numpy as np

        for entry in ('drfs_breast_neoadjuvant', 'response_nsclc_immunotherapy', 'pfs_nsclc_immunotherapy', 'response_melanoma_prcr', 'response_melanoma_hugo', 'response_urothelial_compass'):
            with self.subTest(entry=entry):
                folder = self.root / entry
                p = _write_cohort(folder, entry)
                reader = clinical.make_reader(DATA[entry], folder, p)
                unit = 'z_holdout' if entry == 'drfs_breast_neoadjuvant' else 'cohort'
                self.assertEqual(reader.list_units(), [{'unit_id': unit}])
                splits = reader.get_split(fold='0')['units'][unit]
                self.assertEqual(splits['train'], ['a', 'b'])
                loaded = reader.load()
                self.assertEqual(loaded['split'], 'train')
                self.assertEqual(loaded['fold'], 0)
                x = loaded['inputs'][unit]
                self.assertEqual(x['feature_names'], ['0001', 'Probe_A'])
                np.testing.assert_array_equal(x['expression'], [[1., 3.], [7., 9.]])
                self.assertNotIsInstance(x['expression'], np.memmap)
                y = loaded['targets'][unit]
                self.assertEqual(y['sample_ids'], ['a', 'b'])
                if entry in ('drfs_breast_neoadjuvant', 'pfs_nsclc_immunotherapy'):
                    np.testing.assert_array_equal(y['time'], [.5, 1.5])
                    np.testing.assert_array_equal(y['event'], [0, 1])
                else:
                    np.testing.assert_array_equal(y['label'], [0, 1])
                self.assertEqual(reader.load('val')['targets'][unit]['sample_ids'], ['c'])
                for role in ('test', 'all'):
                    out = reader.load(role, load_expression=False)
                    self.assertIsNone(out['targets'])
                    self.assertIsNone(out['inputs'][unit]['expression'])
                    self.assertNotIn('never_read_', repr(out))
                    self.assertNotIn(str(self.root), repr(out))
                self.assertEqual(reader.load('test')['inputs'][unit]['sample_ids'], splits['test'])
                self.assertEqual(reader.load('all')['inputs'][unit]['shape'], [7, 2])

    def test_strict_patient_grouping_pre_and_isolated_supervision(self):
        p = _write_cohort(self.root, 'response_melanoma_hugo')
        path = self.root / 'prepared/zplatform_v1/cohort_observations.csv'
        original = path.read_text()
        for text in (original.replace('b,same,Pre,train', 'b,same,Pre,test'), original.replace('Pre', 'On'),
                     original.replace('timepoint,split', 'timepoint,split,label'), original.replace('b,same', 'a,same')):
            path.write_text(text)
            with self.assertRaises(ValueError):
                self.open(p)
        path.write_text(original)
        reader = self.open(p)
        labels = self.root / 'prepared/clinical_supervision_v1/response_melanoma_hugo/cohort/train.csv'
        labels.write_text('sample_id,label\na,1\nb,0\nc,1\n')
        with self.assertRaises(ValueError):
            reader.load('train')
        self.assertIsNone(reader.load('all')['targets'])
        self.assertIsNone(reader.load('test')['targets'])
        for kwargs in (dict(split='holdout'), dict(fold=True), dict(unit_id='absent'), dict(load_expression='true')):
            with self.assertRaises(ValueError):
                reader.load(**kwargs)

    def test_pre_only_per_patient_mean_and_empty_external_roles(self):
        import numpy as np

        p = _write_cohort(self.root, 'response_melanoma_pre')
        reader = self.open(p)
        self.assertIsNone(reader.get_split()['seed'])
        out = reader.load()
        self.assertTrue(out['split'] == 'test' and out['targets'] is None)
        x = out['inputs']['cohort']
        self.assertEqual(x['source_sample_ids'], example('response_melanoma_pre')[0]['units']['cohort']['source_sample_ids'])
        self.assertEqual(x['shape'], [7, 2])
        np.testing.assert_array_equal(x['expression'][0], [4., 6.])
        for split in ('train', 'validation'):
            batch = reader.load(split)
            self.assertIsNone(batch['targets'])
            self.assertEqual(batch['inputs']['cohort']['expression'].shape, (0, 2))
        path = self.root / 'prepared/zplatform_v1/cohort_observations.csv'
        path.write_text(path.read_text().replace('PRE Immune', 'POST Immune', 1))
        with self.assertRaises(ValueError):
            self.open(p)

    def test_drug_inputs_preserve_all_eight_external_units_no_authors_or_targets(self):
        p = _write_cohort(self.root, 'response_deeppt')
        reader = self.open(p)
        self.assertEqual(reader.list_units(), [{'unit_id': k} for k in DRUGS])
        loaded = reader.load()
        self.assertIsNone(loaded['targets'])
        self.assertEqual(loaded['split'], 'test')
        for name, n in DRUGS.items():
            self.assertEqual(loaded['inputs'][name]['shape'], [n, 2])
            self.assertEqual(reader.get_split()['units'][name]['validation'], [])
            self.assertNotIn('scores', loaded['inputs'][name])
        self.assertEqual(set(reader.load('all', unit_id='PARPi')['inputs']), {'PARPi'})
        self.assertIsNone(reader.load('train')['targets'])
        self.assertEqual(reader.load('train')['inputs']['PARPi']['shape'], [0, 2])
        path = self.root / 'prepared/zplatform_v1/PARPi_observations.csv'
        path.write_text(path.read_text().replace('test', 'train', 1))
        with self.assertRaises(ValueError):
            self.open(p)

    def test_pre_cell_bags_full_identity_and_readonly_mapping(self):
        import numpy as np

        p = _write_cohort(self.root, 'response_melanoma_tcells')
        reader = self.open(p)
        split = reader.get_split()['units']['cohort']
        self.assertEqual([len(split[k]) for k in ('train', 'validation', 'test')], [11, 4, 4])
        seen = set()
        for role in ('train', 'validation', 'test'):
            x = reader.load(role)['inputs']['cohort']
            self.assertEqual(x['sample_ids'], split[role])
            for i, patient in enumerate(x['patient_ids']):
                bag = x['cell_bags'][patient]
                values = bag['expression']
                try:
                    self.assertIsInstance(values, np.memmap)
                    self.assertIsNone(values.filename)
                    self.assertFalse(values.flags.writeable)
                    self.assertEqual(values.dtype, np.dtype('float64'))
                    self.assertFalse(seen.intersection(bag['cell_ids']))
                    seen.update(bag['cell_ids'])
                    np.testing.assert_array_equal(values.mean(axis=0), x['expression'][i])
                finally:
                    values._mmap.close()
        self.assertEqual(len(seen), 5928)
        all_inputs = reader.load('all', load_expression=False)
        self.assertIsNone(all_inputs['targets'])
        self.assertTrue(all(b['expression'] is None for b in all_inputs['inputs']['cohort']['cell_bags'].values()))
        folder = self.root / 'prepared/cellbags_v1'
        path = folder / 'cellbags_manifest.json'
        manifest = json.loads(path.read_text())
        spec = manifest['patients']['P9000']
        spec['timepoint'] = 'POST'
        _dump(path, manifest)
        with self.assertRaises(ValueError):
            self.open(p)
        spec['timepoint'] = 'PRE'
        replacement = json.loads((folder / 'P9001_cell_ids.json').read_text())
        manifest['artifact_sha256'][spec['cell_ids']] = _dump(folder / spec['cell_ids'], replacement)
        _dump(path, manifest)
        with self.assertRaises(ValueError):
            self.open(p)

    def test_input_only_roi_and_path_guards(self):
        p = _write_cohort(self.root, 'input_nsclc_geomx')
        reader = self.open(p)
        self.assertFalse(reader.get_split()['applicable'])
        self.assertIsNone(reader.load()['targets'])
        self.assertEqual(reader.load()['inputs']['cohort']['patient_ids'], ['group', 'group'])
        with self.assertRaises(ValueError):
            reader.load('train')
        path = self.root / 'prepared/zplatform_v1/clinical_manifest.json'
        doc = json.loads(path.read_text())
        for key, value in (('features', '../other.json'), ('features', 'c:/outside.json'),
                           ('observations', 'never_read_evaluation.csv'), ('expression', '../../other.npy')):
            bad = deepcopy(doc)
            bad['units']['cohort'][key] = value
            _dump(path, bad)
            with self.assertRaises(ValueError):
                self.open(p).load()
        _dump(path, doc)
        _dump(path.parent / 'cohort_features.json', ['A', 'B'])
        with self.assertRaises(ValueError):
            self.open(p)


def _write_assets(root, entry):
    p = _protocol(entry)
    folder = root / 'prepared/input_access_v1'
    folder.mkdir(parents=True)
    doc = dict(dataset_id=DATA[entry], capabilities=dict(load=True, split=False, evaluate=False), units={},
               source={'sha256_before': '0' * 64}, evaluation_scope='synthetic input-only')
    if entry == 'input_nsclc_spatial':
        doc.update(modality='geomx_probe_counts', feature_identifier_namespace='GeoMx.RTS_probe_id',
                   value_scale='deposited nonnegative integer DCC Code_Summary counts')
        for i, counts in enumerate(('A,1\nB,1\n', 'B,45\nC,30\nD,0\n')):
            text = f'<Scan_Attributes>\nID,seg{i}\n</Scan_Attributes>\n<Code_Summary>\n{counts}</Code_Summary>\n'
            path = folder / f'unit{i}.dcc.gz'
            path.write_bytes(gzip.compress(text.encode()))
            doc['units'][f'unit{i}'] = dict(artifact=path.name, metadata=dict(ID=f'seg{i}'),
                                            sha256=_hash(path), sample_id=f'geo{i}', shape=[1, i + 2])
    else:
        import h5py
        import numpy as np

        doc.update(modality='derived_spatial_features', feature_identifier_namespace='TONIC.feature_name_unique',
                   value_scale='deposited raw_value', feature_metadata='feature_metadata.csv')
        feature_path = folder / 'feature_metadata.csv'
        feature_path.write_text('feature_name_unique,feature_type,unreleased\nx,ratio,omit\ny,area,omit\n')
        doc['source_members'] = {'TONIC_Cohort/analysis_files/feature_metadata.csv': {'sha256': _hash(feature_path)}}
        meta = {'Patient_ID': 'synthetic', 'Timepoint': 'baseline', 'unreleased': 'omit'}
        path = folder / 'fov.npz'
        np.savez_compressed(path, expression=np.array([[np.nan, 4.]]), feature_ids=np.array(['y', 'x']))
        doc['units']['F'] = dict(artifact=path.name, sha256=_hash(path), sample_id='F', shape=[1, 2], metadata=meta)
        path = folder / 'adata_processed.h5ad'
        with h5py.File(path, 'w') as data:
            data['X'] = [[0.0, 1.0], [2.0, 3.0]]
            data['var/_index'] = [b'M', b'M+']
            data['obs/_index'] = [b'c0', b'c1']
            data['obs/label'] = [101, 103]
            data['obs/fov/categories'] = [b'F', b'G']
            data['obs/fov/codes'] = [0, 0]
            data['obs/compartment'] = [b's', b't']
            for field in ('cell_cluster', 'cell_cluster_broad', 'cell_meta_cluster'):
                data[f'obs/{field}/categories'] = [b'cluster']
                data[f'obs/{field}/codes'] = [0, -1]
            data['obsm/spatial'] = [[1.0, 2.0], [0.0, 3.0]]
        digest = _hash(path)
        doc['units']['cells::F'] = dict(artifact=path.name, format='h5ad_fov', shape=[2, 2], sha256=digest,
                                         fov='F', row_start=0, row_stop=2, metadata=meta)
        doc['cell_view'] = dict(unit_count=1, total_cells=2, shape=[2, 2], feature_ids=['M', 'M+'],
                                sha256=digest, bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns,
                                value_scale='deposited processed X', feature_identifier_namespace='TONIC.h5ad.var_index',
                                modality='cell_marker_and_derived_positivity_features')
    _dump(folder / 'manifest.json', doc)
    return p, doc


@unittest.skipUnless(find_spec('numpy'), 'clinical assets require numpy')
class ClinicalAssets(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / 'prepared/input_access_v1'

    def open(self, p):
        return clinical.make_reader(p['dataset_id'], self.root, p)

    def test_dcc_per_segment_order_low_count_no_padding_or_imagined_patient(self):
        import numpy as np

        p, _ = _write_assets(self.root, 'input_nsclc_spatial')
        reader = self.open(p)
        self.assertFalse(reader.get_split()['applicable'])
        self.assertEqual([u['shape'] for u in reader.list_units()], [[1, 2], [1, 3]])
        self.assertIsNone(reader.load(load_expression=False)['inputs']['unit0']['expression'])
        for kwargs in ({}, dict(fold=0, unit_id='unit0'), dict(split='test'), dict(unit_id='missing')):
            with self.assertRaises(ValueError):
                reader.load(**kwargs)
        for i, (ids, values) in enumerate(((['A', 'B'], [1, 1]), (['B', 'C', 'D'], [45, 30, 0]))):
            unit = f'unit{i}'
            result = reader.load('all', unit_id=unit)
            self.assertIsNone(result['targets'])
            out = result['inputs'][unit]
            self.assertNotIn('patient_ids', out)
            self.assertEqual(out['feature_ids'], ids)
            self.assertEqual(out['expression'].dtype, np.dtype('int64'))
            np.testing.assert_array_equal(out['expression'], [values])

    def test_dcc_integrity_negatives_duplicate_or_wrong_segment(self):
        p, doc = _write_assets(self.root, 'input_nsclc_spatial')
        path = self.folder / 'unit0.dcc.gz'
        text = gzip.decompress(path.read_bytes()).decode()
        reader = self.open(p)
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            reader.load(unit_id='unit0')
        for body in ('A,1', 'B,-1', 'B,2.3', 'B,2\n</Code_Summary>\n<Code_Summary>\nC,1'):
            path.write_bytes(gzip.compress(text.replace('B,1', body).encode()))
            doc['units']['unit0']['sha256'] = _hash(path)
            _dump(self.folder / 'manifest.json', doc)
            with self.assertRaises(ValueError):
                self.open(p).load(unit_id='unit0')
        path.write_bytes(gzip.compress(text.replace('seg0', 'seg1').encode()))
        doc['units']['unit0']['sha256'] = _hash(path)
        _dump(self.folder / 'manifest.json', doc)
        with self.assertRaises(ValueError):
            self.open(p).load(unit_id='unit0')

    @unittest.skipUnless(find_spec('h5py') and find_spec('pandas'), 'TONIC requires h5py and pandas')
    def test_tonic_metadata_filtered_and_h5ad_bounded_with_original_axes(self):
        import numpy as np

        p, doc = _write_assets(self.root, 'input_tonic_imaging')
        reader = self.open(p)
        with self.assertRaises(ValueError):
            reader.load()
        out = reader.load(unit_id='F')['inputs']['F']
        self.assertEqual(out['feature_metadata']['feature_name_unique'].tolist(), ['y', 'x'])
        self.assertEqual(out['feature_metadata']['feature_type'].tolist(), ['area', 'ratio'])
        self.assertNotIn('unreleased', out['feature_metadata'])
        self.assertNotIn('metadata', out)
        np.testing.assert_array_equal(out['expression'], [[np.nan, 4.]])
        cells = reader.load(unit_id='cells::F')['inputs']['cells::F']
        self.assertEqual(cells['sample_ids'], ['F::c0', 'F::c1'])
        self.assertEqual(cells['patient_ids'], ['synthetic', 'synthetic'])
        self.assertEqual(cells['coordinate_units'], 'unknown_as_deposited')
        self.assertEqual(cells['obs']['cell_cluster'].tolist(), ['cluster', None])
        np.testing.assert_array_equal(cells['expression'], [[0., 1.], [2., 3.]])
        np.testing.assert_array_equal(cells['coordinates'], [[1., 2.], [0., 3.]])
        self.assertIsNone(reader.load(load_expression=False)['inputs']['cells::F']['expression'])
        doc['units']['cells::F'].update(row_stop=20001, shape=[20001, 2])
        _dump(self.folder / 'manifest.json', doc)
        with self.assertRaises(ValueError):
            self.open(p)

    @unittest.skipUnless(find_spec('h5py') and find_spec('pandas'), 'TONIC requires h5py and pandas')
    def test_tonic_reject_changed_signature_axis_and_external_storage(self):
        import h5py

        p, doc = _write_assets(self.root, 'input_tonic_imaging')
        path = self.folder / 'adata_processed.h5ad'
        reader = self.open(p)
        with h5py.File(path, 'r+') as data:
            data['obs/fov/codes'][1] = 1
            data['new'] = 1
        with self.assertRaises(ValueError):
            reader.load(unit_id='cells::F')
        for external in (False, True):
            if external:
                with h5py.File(path, 'r+') as data:
                    data['obs/fov/codes'][1] = 0
                    del data['X']
                    data['X'] = h5py.ExternalLink('unapproved.h5', '/X')
            digest = _hash(path)
            doc['cell_view'].update(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns, sha256=digest)
            doc['units']['cells::F']['sha256'] = digest
            _dump(self.folder / 'manifest.json', doc)
            with self.assertRaises(ValueError):
                self.open(p).load(unit_id='cells::F')


if __name__ == '__main__':
    unittest.main()
