"""Synthetic integration/security tests for independent evaluation only."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from bc_model import virtual_data, virtual_predict, virtual_training, virtual_evaluate
from bc_model.feature_registry import FeatureRegistry
from bc_model.virtual_pipeline import VirtualBCModel


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


class VirtualEvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix='bc-evaluate-synthetic-'))
        cls.registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B', 'RNA:C', 'RNA:D'], 'synthetic-ref')
        cls.registry_path = cls.root / 'registry.json'
        cls.registry.save(cls.registry_path)
        config = {'n_features': 4, 'feature_registry_sha256': cls.registry.sha256,
                  'n_cell_types': 2, 'n_phenotypes': 2, 'd_model': 8, 'n_regions': 2,
                  'n_layers_base': 1, 'n_layers_transition': 1, 'n_conditions': 2,
                  'n_programs': 2, 'n_spatial_stats': 2, 'n_distribution_points': 4,
                  'u_dim': 2, 'k_neighbors': 1, 'dropout': 0.0}
        cls.config = cls.root / 'config.json'
        write_json(cls.config, config)

        def base(name, features=('RNA:A', 'RNA:B', 'RNA:C'), values=None, mask=None):
            x = np.array(values if values is not None else [[1., 2., 3.], [2., 3., 4.], [3., 4., 5.]], np.float32)
            m = np.array(mask if mask is not None else np.ones(x.shape, bool), dtype=bool)
            np.savez(cls.root / name, x=x, feature_keys=np.array(features), feature_mask=m)

        def post(name, features=('RNA:C', 'RNA:A', 'RNA:B'), values=None, mask=None, typed=True):
            x = np.array(values if values is not None else [[5., 2., 4.], [6., 3., 5.]], np.float32)
            m = np.array(mask if mask is not None else np.ones(x.shape, bool), dtype=bool)
            payload = {'x': x, 'feature_keys': np.array(features), 'feature_mask': m}
            if typed:
                payload.update(cell_type_ids=np.array([0, 1], dtype=np.int64), cell_type_valid=np.array([True, False]))
            np.savez(cls.root / name, **payload)

        base('train-base.npz')
        post('train-post.npz')
        base('test-a1.npz', mask=[[True, True, False], [True, True, True], [True, True, True]])
        base('test-a2.npz')
        base('test-b.npz')
        base('test-c.npz')
        base('test-d.npz', features=('RNA:A', 'RNA:B'), values=[[1., 2.], [2., 3.], [3., 4.]])
        base('val-base.npz')
        post('test-post-a1.npz', features=('RNA:B', 'RNA:C'), values=[[10., 20.], [12., 25.]],
             mask=[[True, False], [True, True]])
        post('test-post-a2.npz')
        post('test-post-b.npz')
        post('test-post-c.npz')
        post('test-post-d.npz', features=('RNA:C', 'RNA:D'), values=[[5., 6.], [6., 7.]])
        post('val-post.npz')

        def row(patient, sample, split, base_path, post_path=None, response=None, condition=0, survival=None):
            record = {'patient_id': patient, 'sample_id': sample, 'split': split, 'endpoint_id': 0,
                      'condition_id': condition, 'transition_mode': 'drug', 'response': response,
                      'baseline': {'path': base_path, 'input_phase': 'baseline', 'unit': 'cell'}}
            if post_path is not None:
                record['post'] = {'path': post_path, 'input_phase': 'post', 'unit': 'cell', 'sample_id': sample + '-post'}
            if survival is not None:
                record['survival'] = survival
            return record

        event = {'endpoint': 'PFS', 'time': .5, 'event': 1}
        censored = {'endpoint': 'PFS', 'time': 2., 'event': 0}
        cls.document = {'cell_type_names': ['T', 'B'], 'condition_names': ['drug_A', 'drug_B'],
                        'response_endpoint_names': ['response_A', 'response_B'], 'records': [
            row('train-p', 'train-s', 'train', 'train-base.npz', 'train-post.npz', 1, survival={'endpoint': 'PFS', 'time': 1.5, 'event': 1}),
            row('test-a', 'test-a1', 'test', 'test-a1.npz', 'test-post-a1.npz', 1, survival=event),
            row('test-a', 'test-a2', 'test', 'test-a2.npz', 'test-post-a2.npz', 1, survival=event),
            row('test-b', 'test-b', 'test', 'test-b.npz', 'test-post-b.npz', 0, survival=censored),
            row('test-c', 'test-c', 'test', 'test-c.npz', 'test-post-c.npz', None, condition=1),
            row('test-d', 'test-d', 'test', 'test-d.npz', 'test-post-d.npz', None),
            row('test-e', 'test-e', 'test', 'test-b.npz', None, None),
            row('val-p', 'val-s', 'validation', 'val-base.npz', 'val-post.npz', 1)]}
        cls.manifest = cls.root / 'manifest.json'
        write_json(cls.manifest, cls.document)
        cls.checkpoint_dir = cls.root / 'trained'
        opened = []
        original = virtual_data._npz
        def spy(path, *args, **kwargs):
            opened.append(Path(path).name)
            return original(path, *args, **kwargs)
        with mock.patch.object(virtual_data, '_npz', spy):
            virtual_training.run_fit(cls.manifest, cls.registry_path, cls.config, cls.checkpoint_dir,
                                     epochs=1, survival_edges=[0, 1, 3], device='cpu')
        cls.training_opened = list(opened)
        cls.checkpoint = cls.checkpoint_dir / 'checkpoint.pt'
        cls.checkpoint_hash = digest(cls.checkpoint)
        cls.prediction = cls.root / 'predicted'
        opened.clear()
        with mock.patch.object(virtual_data, '_npz', spy):
            virtual_predict.run_predict(cls.checkpoint, cls.manifest, cls.registry_path,
                                        cls.prediction, split='test', trust_checkpoint=True)
        cls.predict_opened = list(opened)

    def setUp(self):
        self.case = Path(tempfile.mkdtemp(prefix='bc-eval-case-'))

    def evaluate(self, pred=None, manifest=None, output=None, split='test', registry=None,
                 response_thresholds=None):
        return virtual_evaluate.run_evaluate(pred or self.prediction, manifest or self.manifest,
                     registry or self.registry_path, output or self.case / 'out', split=split,
                     response_thresholds=response_thresholds)

    def copy_prediction(self):
        return Path(shutil.copytree(self.prediction, self.case / 'prediction'))

    def rewrite_npz(self, path, modify):
        with np.load(path, allow_pickle=False) as source:
            arrays = {key: source[key] for key in source.files}
        modify(arrays)
        with path.open('wb') as handle:
            np.savez_compressed(handle, **arrays)

    def test_experiment_aggregate_evaluate_end_to_end(self):
        document = copy.deepcopy(self.document)
        for row in document['records']:
            if row['split'] == 'test':
                row['dataset_id'] = 'A' if row['patient_id'] in ('test-a', 'test-b') else 'B'
        for row in document['records']:
            for kind in ('baseline', 'post'):
                if kind in row:
                    row[kind]['path'] = str(self.root / row[kind]['path'])
        manifest = self.case / 'manifest.json'
        write_json(manifest, document)
        prediction = self.case / 'prediction'
        virtual_predict.run_predict(self.checkpoint, manifest, self.registry_path, prediction,
                                    split='test', trust_checkpoint=True)
        config = {'calibration_edges': [0, .5, 1], 'km_rules': [
            {'dataset_id': 'A', 'endpoint': {'type': 'string', 'value': 'PFS'},
             'rule': {'threshold': .5, 'source': 'frozen protocol', 'bin_index': 0,
                      'time_edges': [0, 1, 3], 'terminal_definition': 'observed PFS event or censor'}}]}
        config_path = self.case / 'curves.json'
        write_json(config_path, config)
        report = virtual_evaluate.run_evaluate(prediction, manifest, self.registry_path, self.case / 'curves-out',
                                              split='test', curve_config_path=config_path)
        agg = report['experiment_aggregates']
        self.assertEqual(agg['binding']['config_sha256'], digest(config_path))
        self.assertEqual(agg['binding']['manifest_sha256'], digest(manifest))
        self.assertEqual(agg['binding']['prediction_artifacts_sha256']['overview.json'], digest(prediction / 'overview.json'))
        self.assertEqual(agg['config'], config)
        self.assertEqual(agg['by_dataset']['A']['patients_total'], 2)
        self.assertEqual(agg['by_dataset']['B']['patients_total'], 3)
        response = agg['by_dataset']['A']['response_by_endpoint']['0']
        self.assertEqual((response['n'], response['positive'], response['negative']), (2, 1, 1))
        self.assertEqual(sum(b['n'] for b in response['calibration']['bins']), 2)
        self.assertIn('unavailable', agg['by_dataset']['B']['response_status'])
        km = agg['by_dataset']['A']['survival_by_endpoint_bin']
        self.assertTrue(any(x['bin_index'] == 0 and x['rule'] == config['km_rules'][0]['rule'] for x in km))
        self.assertTrue(any(x['bin_index'] == 1 and 'unavailable' in x['status'] for x in km))
        comparison = agg['by_dataset']['A']['matched_no_change']['prediction_vs_followup']
        samples = [x for x in report['samples'] if x['dataset_id'] == 'A' and x['prediction_vs_followup']['status'] == 'available']
        self.assertEqual(comparison['samples_evaluable'], len(samples))
        self.assertEqual(comparison['patients_evaluable'], len({x['patient_id'] for x in samples}))
        self.assertTrue(all(x['no_change_vs_followup']['mask_basis'] == 'same as prediction' for x in samples))
        name = 'mean_absolute_mean_error'
        self.assertIsNone(comparison['metrics'][name]['no_change'])
        self.assertGreater(agg['moment_comparisons_by_dataset']['A']['mean']['patients_evaluable'], 0)
        self.assertNotIn('test-a', json.dumps(agg))
        disk = read_json(self.case / 'curves-out' / 'evaluation.json')
        self.assertEqual(disk['experiment_aggregates'], agg)
        config['km_rules'][0]['rule']['source'] = ''
        write_json(config_path, config)
        with self.assertRaises(ValueError):
            virtual_evaluate.run_evaluate(prediction, manifest, self.registry_path, self.case / 'bad-config',
                                           split='test', curve_config_path=config_path)
        self.assertFalse((self.case / 'bad-config').exists())
        self.assertNotEqual(agg['binding']['config_sha256'], digest(config_path))
        overview = prediction / 'overview.json'
        original_hash = agg['binding']['prediction_artifacts_sha256']['overview.json']
        overview.write_bytes(overview.read_bytes() + b' ')
        self.assertNotEqual(original_hash, digest(overview))

    def test_dataset_report_end_to_end_and_legacy_artifacts(self):
        document = copy.deepcopy(self.document)
        for row in document['records']:
            if row['split'] == 'test':
                row['dataset_id'] = 'A' if row['patient_id'] in ('test-a', 'test-b') else 'B'
        manifest = self.root / 'dataset-report-manifest.json'
        write_json(manifest, document)
        pred = self.case / 'dataset-prediction'
        overview = virtual_predict.run_predict(self.checkpoint, manifest, self.registry_path, pred,
                                                split='test', trust_checkpoint=True)
        patient = read_json(pred / overview['patient_reports'][0])
        self.assertIn(patient['dataset_id'], ('A', 'B'))
        sample = read_json(pred / patient['sample_reports'][0])
        self.assertEqual(sample['dataset_id'], patient['dataset_id'])
        report = self.evaluate(pred=pred, manifest=manifest)
        self.assertEqual(report['by_dataset']['A']['counts'], {'patients': 2, 'samples': 3})
        self.assertEqual(report['by_dataset']['B']['counts'], {'patients': 3, 'samples': 3})
        self.assertEqual(report['by_dataset']['A']['response']['n_patients'], 2)
        self.assertIn('unavailable', report['by_dataset']['B']['response']['status'])
        self.assertIn('no followup', str(report['by_dataset']['B']['tasks']['prediction_vs_followup']['unavailable_sample_reasons']))
        self.assertEqual(read_json(self.case / 'out' / 'evaluation.json')['by_dataset']['A']['counts']['patients'], 2)
        for name in overview['patient_reports']:
            patient = read_json(pred / name)
            patient.pop('dataset_id')
            for sample_name in patient['sample_reports']:
                sample = read_json(pred / sample_name)
                sample.pop('dataset_id')
                write_json(pred / sample_name, sample)
            write_json(pred / name, patient)
        legacy = self.evaluate(pred=pred, manifest=manifest, output=self.case / 'legacy-evaluation')
        self.assertEqual(legacy['by_dataset']['A']['counts']['patients'], 2)

    def test_cross_dataset_patient_rejected_before_forward_and_evaluation(self):
        document = copy.deepcopy(self.document)
        for row in document['records']:
            if row['sample_id'] == 'test-a1':
                row['dataset_id'] = 'A'
            if row['sample_id'] == 'test-a2':
                row['dataset_id'] = 'B'
        manifest = self.root / 'dataset-conflict-manifest.json'
        write_json(manifest, document)
        with mock.patch.object(VirtualBCModel, 'forward_patient', side_effect=AssertionError('forward called')):
            with self.assertRaisesRegex(ValueError, 'audit global patient identity'):
                virtual_predict.run_predict(self.checkpoint, manifest, self.registry_path, self.case / 'conflict',
                                            split='test', trust_checkpoint=True)
        original = virtual_data.load_virtual_manifest
        def conflicting(*args, **kwargs):
            records = original(*args, **kwargs)
            for record in records:
                if record.sample_id == 'test-a2':
                    record.dataset_id = 'different'
            return records
        with mock.patch.object(virtual_data, 'load_virtual_manifest', side_effect=conflicting):
            with self.assertRaisesRegex(ValueError, 'audit global patient identity'):
                self.evaluate()

    def test_evaluate_cli_writes_full_report_without_loading_checkpoint(self):
        project = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(project / 'src'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2')
        output = self.case / 'cli-evaluation'
        command = [sys.executable, '-m', 'bc_model.virtual_cli', 'evaluate',
                   '--prediction-dir', str(self.prediction), '--manifest', str(self.manifest),
                   '--registry', str(self.registry_path), '--split', 'test', '--output', str(output)]
        result = subprocess.run(command, cwd=project, env=env, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('NOT CLINICAL', result.stdout)
        self.assertTrue((output / 'evaluation.json').is_file())
        self.assertEqual(read_json(output / 'evaluation.json')['split'], 'test')

    def test_real_training_prediction_and_independent_eval(self):
        self.assertEqual(set(self.training_opened), {'train-base.npz', 'train-post.npz'})
        self.assertTrue(self.predict_opened)
        self.assertFalse(any('post' in name for name in self.predict_opened))
        self.assertFalse(any(name.startswith('val-') for name in self.predict_opened))
        opened = []
        original = virtual_data._npz
        def spy(path, *args, **kwargs):
            opened.append(Path(path).name)
            return original(path, *args, **kwargs)
        with mock.patch.object(virtual_data, '_npz', spy), \
             mock.patch.object(VirtualBCModel, 'forward_patient', side_effect=AssertionError('must not run model')):
            report = self.evaluate()
        self.assertEqual(set(opened), {'test-a1.npz', 'test-a2.npz', 'test-b.npz', 'test-c.npz',
                                       'test-d.npz', 'test-post-a1.npz', 'test-post-a2.npz',
                                       'test-post-b.npz', 'test-post-c.npz', 'test-post-d.npz'})
        self.assertNotIn('val-post.npz', opened)
        self.assertEqual(digest(self.checkpoint), self.checkpoint_hash)
        self.assertEqual(report['counts']['patients'], 5)
        self.assertEqual(report['counts']['samples'], 6)
        self.assertEqual(report['counts']['followup_samples'], 5)
        self.assertEqual(report['response']['n'], 2)
        self.assertEqual(report['response']['n_patients'], 2)
        self.assertEqual(report['response']['by_endpoint'][0]['n'], 2)
        self.assertEqual(report['survival']['by_endpoint_bin'][0]['comparable_pairs'], 1)
        self.assertIn('not time-dependent', report['survival']['method'])
        self.assertIn('NOT CLINICAL', report['notice'])
        self.assertIn('NOT CAUSAL', report['notice'])
        self.assertIn('not authenticity', report['notice'])
        from_disk = read_json(self.case / 'out' / 'evaluation.json')
        self.assertEqual(from_disk['source_hashes']['manifest_sha256'], digest(self.manifest))
        self.assertEqual(from_disk['source_hashes']['registry_file_sha256'], digest(self.registry_path))
        self.assertEqual(from_disk['source_hashes']['prediction_artifacts_sha256']['overview.json'], digest(self.prediction / 'overview.json'))

    def test_panels_masks_missing_and_composition(self):
        report = self.evaluate()
        samples = {row['sample_id']: row for row in report['samples']}
        a = samples['test-a1']
        self.assertEqual((a['n_baseline_units'], a['n_followup_units']), (3, 2))
        pred, no_change = a['prediction_vs_followup'], a['no_change_vs_followup']
        self.assertIn('unavailable', pred['status'])
        self.assertNotIn('moment_comparisons', a)
        self.assertGreater(report['experiment_aggregates']['moment_comparisons_by_dataset']['__legacy__']['mean']['samples_evaluable'], 0)
        self.assertEqual(no_change['mask_basis'], 'baseline; prediction unavailable')
        if a['type_composition']['status'] == 'available':
            self.assertEqual(a['type_composition']['n_followup_valid_type_units'], 1)
            self.assertIn('not per-cell classification', a['type_composition']['notice'])
        self.assertIn('unavailable', samples['test-c']['prediction_vs_followup']['status'])
        self.assertIn('unavailable', samples['test-d']['prediction_vs_followup']['status'])
        self.assertIn('unavailable', samples['test-d']['prediction_vs_followup']['status'])
        self.assertIn('no followup', samples['test-e']['prediction_vs_followup']['status'])
        self.assertIsNone(samples['test-e']['prediction_vs_followup']['metrics'])

    def test_ecm_followup_uses_common_channels_and_prediction_mask(self):
        from bc_model.schemas import ModelConfig
        config = ModelConfig(**read_json(self.prediction / 'overview.json')['model_config'])
        record = virtual_data.load_virtual_manifest(self.manifest, self.registry, config, split='test')[0]
        record.ecm = {'values': torch.tensor([[1., 9.], [3., float('nan')]]),
                      'mask': torch.tensor([[True, True], [True, False]]),
                      'channel_names': ['ECM:A', 'ECM:B'], 'registration_declared': True}
        record.ecm_followup = {'values': torch.tensor([[4., 11.], [6., 13.]]),
                               'mask': torch.ones(2, 2, dtype=torch.bool),
                               'channel_names': ['ECM:A', 'ECM:B'], 'registration_declared': True}
        baseline = record.baseline
        mask = baseline.expanded_feature_mask.numpy()
        values = np.where(mask, baseline.x.numpy(), 0.)
        arrays = {'feature_ids': baseline.feature_ids.numpy(),
                  'feature_keys': np.asarray([self.registry.keys[int(i)] for i in baseline.feature_ids], dtype=str),
                  'feature_mask': mask, 'baseline_expression': values,
                  'unit_mask': np.ones(baseline.n_obs, dtype=bool),
                  'input_phase': np.asarray('baseline'), 'spatial_unit': np.asarray('cell'),
                  'predicted_ecm': np.array([[2., 0.], [4., 0.]], dtype=np.float32),
                  'ecm_mask': np.array([[True, False], [True, False]]),
                  'ecm_channel_names': np.array(['ECM:A', 'ECM:B'])}
        detail = {'input_phase': 'baseline (caller declared)', 'spatial_unit': 'cell',
                  'availability': {'predicted_expression': False, 'predicted_cell_type': False,
                                   'predicted_ecm': True}}
        report = virtual_evaluate._sample_metrics(arrays, record, self.registry, detail)
        self.assertEqual(report['ecm_vs_followup']['n_features'], 1)
        self.assertEqual(report['ecm_vs_followup']['features'][0]['feature_id'], 'ECM:A')
        self.assertAlmostEqual(report['ecm_vs_followup']['features'][0]['mean_error'], -2.)
        self.assertAlmostEqual(report['ecm_no_change_vs_followup']['features'][0]['mean_error'], -3.)
        self.assertEqual(report['ecm_no_change_vs_followup']['mask_basis'], 'same as ECM prediction')

    def test_validation_opens_only_its_own_followup(self):
        pred = self.case / 'validation-pred'
        opened = []
        original = virtual_data._npz
        def spy(path, *args, **kwargs):
            opened.append(Path(path).name)
            return original(path, *args, **kwargs)
        with mock.patch.object(virtual_data, '_npz', spy):
            virtual_predict.run_predict(self.checkpoint, self.manifest, self.registry_path, pred,
                                        split='validation', trust_checkpoint=True)
        self.assertEqual(opened, ['val-base.npz'])
        opened.clear()
        with mock.patch.object(virtual_data, '_npz', spy):
            result = self.evaluate(pred=pred, split='validation')
        self.assertEqual(opened, ['val-base.npz', 'val-post.npz'])
        self.assertEqual(result['counts']['patients'], 1)
        self.assertEqual(digest(self.checkpoint), self.checkpoint_hash)

    def test_train_is_explicitly_not_independent(self):
        pred = self.case / 'train-pred'
        virtual_predict.run_predict(self.checkpoint, self.manifest, self.registry_path, pred,
                                    split='train', trust_checkpoint=True)
        result = self.evaluate(pred=pred, split='train')
        self.assertIn('NOT INDEPENDENT', result['validation_status'])
        self.assertEqual(result['counts']['patients'], 1)

    def test_single_class_and_all_censored(self):
        pred = self.copy_prediction()
        patient = pred / 'patient_0001.json'
        obj = read_json(patient)
        self.assertEqual(obj['patient_id'], 'test-b')
        obj['response']['status'] = 'unavailable: synthetic test'
        obj['response']['probability'] = None
        write_json(patient, obj)
        doc = copy.deepcopy(self.document)
        for row in doc['records']:
            if row['split'] == 'test' and row.get('survival'):
                row['survival']['event'] = 0
        manifest = self.root / (self.case.name + '-all-censored.json')
        write_json(manifest, doc)
        new_digest = digest(manifest)
        ov = read_json(pred / 'overview.json')
        ov['hashes']['manifest_sha256'] = new_digest
        write_json(pred / 'overview.json', ov)
        for name in ov['patient_reports']:
            path = pred / name
            patient_obj = read_json(path)
            patient_obj['hashes']['manifest_sha256'] = new_digest
            write_json(path, patient_obj)
        result = self.evaluate(pred=pred, manifest=manifest)
        self.assertEqual(result['response']['n'], 1)
        self.assertIsNone(result['response']['by_endpoint'][0]['auroc'])
        self.assertIsNone(result['response']['by_endpoint'][0]['auprc'])
        self.assertIsNotNone(result['response']['by_endpoint'][0]['brier'])
        for row in result['survival']['by_endpoint_bin']:
            self.assertEqual(row['comparable_pairs'], 0)
            self.assertIsNone(row['c_index'])
        thresholded = self.evaluate(pred=pred, manifest=manifest, output=self.case / 'single-threshold',
                                    response_thresholds={0: .5})
        self.assertEqual(thresholded['response']['by_endpoint'], result['response']['by_endpoint'])
        self.assertEqual(thresholded['survival'], result['survival'])
        score = thresholded['response']['threshold_metrics'][0]
        self.assertIn(score['sensitivity'], (0., 1.))
        self.assertIsNone(score['specificity'])
        self.assertIsNone(score['balanced_accuracy'])

    def test_report_paths_hashes_split_and_corruption_rejected(self):
        cases = ('split', 'manifest_hash', 'registry_hash', 'registry_file_hash', 'traversal',
                 'patient_duplicate', 'sample_duplicate', 'mask', 'symlink', 'npz_object', 'wrong_sample')
        for i, case in enumerate(cases):
            with self.subTest(case=case):
                case_dir = self.case / str(i)
                case_dir.mkdir()
                pred = Path(shutil.copytree(self.prediction, case_dir / 'pred'))
                overview_path = pred / 'overview.json'
                overview = read_json(overview_path)
                if case == 'split':
                    overview['split'] = 'validation'
                elif case in ('manifest_hash', 'registry_hash', 'registry_file_hash'):
                    key = {'manifest_hash': 'manifest_sha256', 'registry_hash': 'registry_sha256',
                           'registry_file_hash': 'registry_file_sha256'}[case]
                    overview['hashes'][key] = '0' * 64
                elif case == 'traversal':
                    overview['patient_reports'][0] = '../patient_0000.json'
                elif case == 'patient_duplicate':
                    overview['patient_reports'][1] = overview['patient_reports'][0]
                elif case == 'sample_duplicate':
                    p = pred / 'patient_0000.json'
                    patient = read_json(p)
                    patient['sample_reports'][1] = patient['sample_reports'][0]
                    write_json(p, patient)
                elif case == 'mask':
                    self.rewrite_npz(pred / 'sample_0000.npz', lambda a: a['feature_mask'].__setitem__((0, 0), False))
                elif case == 'symlink':
                    (pred / 'evil').symlink_to(self.registry_path)
                elif case == 'npz_object':
                    self.rewrite_npz(pred / 'sample_0000.npz', lambda a: a.update(evil=np.array([{'x': 1}], dtype=object)))
                elif case == 'wrong_sample':
                    p = pred / 'sample_0000.json'
                    sample = read_json(p)
                    sample['sample_id'] = 'wrong-sample'
                    write_json(p, sample)
                write_json(overview_path, overview)
                with self.assertRaises((ValueError, OSError)):
                    self.evaluate(pred=pred, output=case_dir / 'out')
                self.assertFalse((case_dir / 'out').exists())

    def test_no_overwrite_and_missing_prediction(self):
        out = self.case / 'out'
        out.mkdir()
        sentinel = out / 'evaluation.json'
        sentinel.write_text('unchanged', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.evaluate(output=out)
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'unchanged')
        pred = self.copy_prediction()
        path = pred / 'sample_0000.json'
        sample = read_json(path)
        sample['availability']['predicted_expression'] = False
        write_json(path, sample)
        self.rewrite_npz(pred / 'sample_0000.npz', lambda a: (a.pop('predicted_moment_mean'), a.pop('predicted_moment_variance'), a.pop('predicted_moment_mask')))
        sample['availability']['predicted_moment_mean'] = False
        sample['availability']['predicted_moment_variance'] = False
        write_json(path, sample)
        result = self.evaluate(pred=pred, output=self.case / 'another')
        first = {s['sample_id']: s for s in result['samples']}['test-a1']
        self.assertIn('unavailable', first['prediction_vs_followup']['status'])
        self.assertIsNone(first['prediction_vs_followup']['metrics'])
        self.assertEqual(first['no_change_vs_followup']['mask_basis'], 'baseline; prediction unavailable')

    def test_input_size_limits_and_output_inside_prediction(self):
        for index, (filename, limit) in enumerate((('overview.json', virtual_evaluate.MAX_JSON_BYTES),
                                                    ('sample_0000.npz', virtual_evaluate.MAX_NPZ_BYTES))):
            case_dir = self.case / str(index)
            case_dir.mkdir()
            pred = Path(shutil.copytree(self.prediction, case_dir / 'pred'))
            with (pred / filename).open('wb') as handle:
                handle.truncate(limit + 1)
            with self.assertRaisesRegex(ValueError, 'bounded|limit'):
                self.evaluate(pred=pred, output=case_dir / 'out')
            self.assertFalse((case_dir / 'out').exists())
        pred = self.copy_prediction()
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.evaluate(pred=pred, output=pred / 'new-output')
        self.assertFalse((pred / 'new-output').exists())

    def test_survival_time_grids_are_never_mixed(self):
        pred = self.copy_prediction()
        path = pred / 'patient_0001.json'
        patient = read_json(path)
        patient['time_edges'] = [0., 1., 4.]
        write_json(path, patient)
        result = self.evaluate(pred=pred)
        self.assertEqual({tuple(row['time_edges']) for row in result['survival']['by_endpoint_bin']},
                         {(0., 1., 3.), (0., 1., 4.)})
        self.assertTrue(all(row['n_patients'] == 1 for row in result['survival']['by_endpoint_bin']))
        self.assertTrue(all(row['c_index'] is None for row in result['survival']['by_endpoint_bin']))

    def test_unsupervised_risk_is_not_treated_as_zero(self):
        pred = self.copy_prediction()
        for filename in ('patient_0000.json', 'patient_0001.json'):
            path = pred / filename
            patient = read_json(path)
            survival = patient['survival'][0]
            survival['supervised_bin_indices'] = [0]
            survival['risk'][1] = None
            survival['status'] = 'partially available: later time bins lacked supervision'
            write_json(path, patient)
        report = self.evaluate(pred=pred)
        self.assertTrue(all(row['bin_index'] == 0 for row in report['survival']['by_endpoint_bin']))
        # Explicitly forged non-null risk for an unsupervised bin is rejected.
        path = pred / 'patient_0000.json'
        obj = read_json(path)
        obj['survival'][0]['risk'][1] = 0.2
        write_json(path, obj)
        with self.assertRaisesRegex(ValueError, 'unsupervised'):
            self.evaluate(pred=pred, output=self.case / 'bad')

    def test_explicit_thresholds_are_patient_level_and_preserve_other_metrics(self):
        pred = self.copy_prediction()
        for index, patient_id in enumerate(('test-a', 'test-b')):
            path = pred / f'patient_{index:04d}.json'
            patient = read_json(path)
            self.assertEqual(patient['patient_id'], patient_id)
            patient['response']['probability'] = .5
            write_json(path, patient)
        with mock.patch.object(VirtualBCModel, 'forward_patient', side_effect=AssertionError('must not run model')):
            original = self.evaluate(pred=pred, output=self.case / 'without-threshold')
            report = self.evaluate(pred=pred, output=self.case / 'with-threshold',
                                   response_thresholds={0: .5, 1: .7})
        self.assertNotIn('threshold_metrics', original['response'])
        self.assertNotIn('threshold_notice', original['response'])
        self.assertEqual(report['response']['n'], 2)
        self.assertEqual(report['response']['n_patients'], 2)
        self.assertEqual(report['counts']['samples'], 6)  # two samples for test-a, not two labels
        self.assertEqual(report['response']['by_endpoint'], original['response']['by_endpoint'])
        self.assertEqual(report['survival'], original['survival'])
        self.assertEqual(report['samples'], original['samples'])
        score = report['response']['threshold_metrics'][0]
        self.assertEqual([score[k] for k in ('true_positive', 'false_positive',
                                            'true_negative', 'false_negative')], [1, 1, 0, 0])
        self.assertEqual(score['sensitivity'], 1.)
        self.assertEqual(score['specificity'], 0.)
        self.assertEqual(score['positive_predictive_value'], .5)
        self.assertIsNone(score['negative_predictive_value'])
        self.assertEqual(score['balanced_accuracy'], .5)
        self.assertEqual(report['response']['threshold_metrics'][1]['n'], 0)
        self.assertIn('unavailable', report['response']['threshold_metrics'][1]['status'])
        disk = read_json(self.case / 'with-threshold' / 'evaluation.json')
        self.assertEqual(disk['response']['threshold_metrics']['0']['threshold'], .5)
        self.assertEqual(disk['response']['threshold_metrics']['0']['true_positive'], 1)
        self.assertIsNone(disk['response']['threshold_metrics']['1']['sensitivity'])
        self.assertEqual(digest(self.checkpoint), self.checkpoint_hash)
        self.assertIn('independence is not verified', report['validation_status'])

    def test_thresholds_with_no_matching_patient_response(self):
        pred = self.copy_prediction()
        for index in (0, 1):
            path = pred / f'patient_{index:04d}.json'
            patient = read_json(path)
            patient['response']['status'] = 'unavailable: synthetic test'
            patient['response']['probability'] = None
            write_json(path, patient)
        result = self.evaluate(pred=pred, response_thresholds={0: .5})
        self.assertEqual(result['response']['n'], 0)
        self.assertEqual(result['response']['by_endpoint'], {})
        self.assertIn('unavailable', result['response']['status'])
        score = result['response']['threshold_metrics'][0]
        self.assertEqual(score['n'], 0)
        self.assertIn('unavailable', score['status'])
        self.assertIsNone(score['sensitivity'])
        self.assertIsNone(score['specificity'])
        self.assertEqual(result['survival']['by_endpoint_bin'][0]['comparable_pairs'], 1)

    def test_threshold_validation_precedes_manifest_loader_and_output(self):
        for index, thresholds in enumerate(({0: float('nan')}, {0: True}, {}, {2: .5})):
            with self.subTest(thresholds=thresholds):
                output = self.case / f'invalid-{index}'
                with mock.patch.object(virtual_data, 'load_virtual_manifest',
                                       side_effect=AssertionError('must not call the manifest loader')):
                    with self.assertRaises(ValueError):
                        self.evaluate(output=output, response_thresholds=thresholds)
                self.assertFalse(output.exists())

    def test_evaluate_cli_explicit_thresholds_and_invalid_parameters(self):
        project = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(project / 'src'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2')
        common = [sys.executable, '-m', 'bc_model.virtual_cli', 'evaluate',
                  '--prediction-dir', str(self.prediction), '--manifest', str(self.manifest),
                  '--registry', str(self.registry_path), '--split', 'test']
        output = self.case / 'threshold-cli'
        command = common + ['--output', str(output), '--response-threshold', '0=0.5',
                            '--response-threshold', '1=0.7']
        completed = subprocess.run(command, cwd=project, env=env, text=True, capture_output=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        disk = read_json(output / 'evaluation.json')
        self.assertEqual(disk['response']['threshold_metrics']['0']['threshold'], .5)
        self.assertEqual(disk['response']['threshold_metrics']['0']['n'], 2)
        self.assertEqual(disk['response']['threshold_metrics']['1']['n'], 0)
        for index, args in enumerate((['--response-threshold', '0=nan'],
                                      ['--response-threshold', '0=.5', '--response-threshold', '0=.6'],
                                      ['--response-threshold', '2=.5'],
                                      ['--response-threshold', '0.5'])):
            with self.subTest(args=args):
                invalid_output = self.case / f'invalid-cli-{index}'
                completed = subprocess.run(common + ['--output', str(invalid_output)] + args,
                                           cwd=project, env=env, text=True, capture_output=True, timeout=120)
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertIn('response threshold', completed.stderr)
                self.assertFalse(invalid_output.exists())


    def test_legacy_per_cell_predictions_still_allow_w1(self):
        from bc_model.schemas import ModelConfig
        config=ModelConfig(**read_json(self.prediction / 'overview.json')['model_config'])
        record=virtual_data.load_virtual_manifest(self.manifest,self.registry,config,split='test')[0]
        block=record.baseline; mask=block.expanded_feature_mask.numpy()
        baseline=np.where(mask,block.x.numpy(),0.)
        arrays={'feature_ids':block.feature_ids.numpy(),
                'feature_keys':np.asarray([self.registry.keys[int(i)] for i in block.feature_ids],dtype=str),
                'feature_mask':mask,'baseline_expression':baseline,
                'unit_mask':np.ones(block.n_obs,dtype=bool),'input_phase':np.asarray('baseline'),
                'spatial_unit':np.asarray('cell'),'predicted_expression':baseline.copy(),
                'predicted_expression_mask':mask.copy()}
        detail={'input_phase':'baseline (caller declared)','spatial_unit':'cell',
                'availability':{'predicted_expression':True,'predicted_cell_type':False,'predicted_ecm':False}}
        result=virtual_evaluate._sample_metrics(arrays,record,self.registry,detail)
        self.assertEqual(result['prediction_vs_followup']['status'],'available')
        self.assertIsNotNone(result['prediction_vs_followup']['mean_wasserstein_1'])
        self.assertIn('unavailable',result['moment_comparisons']['mean']['status'])

    def test_moment_single_task_gating_and_shared_masks(self):
        baseline=np.array([[1.,2.],[3.,4.]])
        base_mask=np.ones_like(baseline,dtype=bool)
        post={'unit':'cell','x':np.array([[2.,7.],[4.,9.]]),
              'feature_ids':np.array([0,1]),'feature_mask':np.ones((2,2),dtype=bool)}
        for moment in ('mean','variance'):
            arrays={'predicted_moment_mask':np.array([True,False]),
                    'predicted_moment_'+moment:np.array([3.,0.])}
            detail={'availability':{'predicted_moment_'+moment:True}}
            r=virtual_evaluate._moment_results(arrays,detail,baseline,base_mask,np.array([0,1]),post,'cell')
            other='variance' if moment=='mean' else 'mean'
            self.assertEqual(r[moment]['status'],'available')
            self.assertEqual(r[moment]['n_features'],1)
            self.assertIn('not supervised',r[other]['status'])
            self.assertNotIn('wasserstein',json.dumps(r).lower())
        post['physical_group_correspondence_declared']=True
        self.assertIn('group-level',virtual_evaluate._moment_results(arrays,detail,baseline,base_mask,np.array([0,1]),post,'cell')[moment]['status'])

    def test_moment_patient_equal_and_zero_baseline(self):
        def row(patient, model, base):
            entry={'status':'available','n_features':1,'model_mae':model,'model_mse':model,
                   'no_change_mae':base,'no_change_mse':base}
            return {'patient_id':patient,'dataset_id':'X','moment_comparisons':{'mean':entry,
                     'variance':{'status':'unavailable: not supervised'}}}
        rows=[row('p1',1.,0.),row('p1',3.,0.),row('p2',8.,0.)]
        result=virtual_evaluate._aggregate_moments(rows)['X']['mean']
        self.assertEqual(result['patients_evaluable'],2);self.assertEqual(result['samples_evaluable'],3)
        self.assertEqual(result['metrics']['mae']['model'],5.)
        self.assertIsNone(result['metrics']['mae']['ratio'])
        self.assertEqual(result['metrics']['mae']['ratio_unavailable_reason'],'zero no-change baseline')
        self.assertNotIn('wasserstein',json.dumps(result).lower())

    def test_legacy_predictions_without_moments_are_unavailable(self):
        a={'availability':{}}
        result=virtual_evaluate._moment_results({},a,np.array([[1.]]),np.array([[True]]),np.array([0]),None,'cell')
        self.assertIn('unavailable',result['mean']['status'])
        self.assertIn('unavailable',result['variance']['status'])


if __name__ == '__main__':
    unittest.main()
