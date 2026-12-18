"""Integration/security tests: synthetic data, research predictions only."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from bc_model import virtual_data, virtual_predict as predict, virtual_training as training
from bc_model.feature_registry import FeatureRegistry
from bc_model.virtual_pipeline import VirtualBCModel


class VirtualPredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Never delete test outputs; this is deliberately outside the repository.
        cls.root = Path(tempfile.mkdtemp(prefix='bc-predict-test-'))
        cls.registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B', 'RNA:C'], 'synthetic-reference-v1')
        cls.registry_path = cls.root / 'registry.json'
        cls.registry.save(cls.registry_path)
        config = {'n_features': 3, 'feature_registry_sha256': cls.registry.sha256,
                  'n_cell_types': 2, 'n_phenotypes': 2, 'd_model': 8, 'n_regions': 2,
                  'n_layers_base': 1, 'n_layers_transition': 1, 'n_conditions': 2,
                  'n_programs': 2, 'n_spatial_stats': 2, 'n_distribution_points': 4,
                  'u_dim': 2, 'k_neighbors': 1, 'dropout': 0.0}
        cls.config_path = cls.root / 'config.json'
        cls.config_path.write_text(json.dumps(config), encoding='utf-8')
        cls.make_baseline('train_base.npz')
        cls.make_baseline('test_cell.npz')
        cls.make_baseline('test_spot.npz')
        cls.make_baseline('validation.npz')
        pos = np.array([[0., 0.], [1., 0.], [0., 1.]], np.float32)
        ids = np.array(['u0', 'u1', 'u2'])
        np.savez(cls.root / 'train_post.npz',
                 x=np.array([[11., 12., 13.], [12., 13., 14.], [13., 14., 15.]], np.float32),
                 feature_keys=np.array(['RNA:C', 'RNA:A', 'RNA:B']), feature_mask=np.ones((3, 3), bool),
                 pos=pos + np.float32(.2), group_ids=np.array([0, 0, 0]), unit_ids=ids,
                 cell_type_ids=np.array([0, 1, 1]))
        cls.make_ecm('train_ecm.npz')
        cls.make_ecm('test_ecm.npz')
        np.savez(cls.root / 'train_post_ecm.npz', values=np.array([[2.], [3.], [4.]], np.float32),
                 mask=np.ones((3, 1), bool), channel_names=np.array(['COL1']), group_ids=np.array([0, 0, 0]))
        tr = cls.record('train', 'train-patient', 'train-sample', 'train_base.npz', 'cell')
        tr.update(response=1, survival={'endpoint': 'PFS', 'time': 1.5, 'event': 1},
                  post={'path': 'train_post.npz', 'input_phase': 'post', 'unit': 'cell', 'sample_id': 'post-train',
                        'same_physical_roi_declared': True, 'coordinates_registered_declared': True,
                        'physical_group_correspondence_declared': True, 'paired_unit_correspondence_declared': True},
                  ecm=cls.ecm('train_ecm.npz', 'train-patient', 'train-sample'),
                  post_ecm=cls.post_ecm('train_post_ecm.npz', 'train-patient'))
        test1 = cls.record('test', 'test-patient', 'test-cell', 'test_cell.npz', 'cell')
        test1.update(response=0, survival={'endpoint': 'PFS', 'time': .2, 'event': 0},
                     post={'path': 'MISSING_POST.npz', 'input_phase': 'post', 'unit': 'cell', 'sample_id': 'test-post'},
                     ecm=cls.ecm('test_ecm.npz', 'test-patient', 'test-cell'),
                     post_ecm=cls.post_ecm('MISSING_POST_ECM.npz', 'test-patient'))
        test2 = cls.record('test', 'test-patient', 'test-spot', 'test_spot.npz', 'spot')
        test2.update(response=0, survival={'endpoint': 'PFS', 'time': .2, 'event': 0})
        val = cls.record('validation', 'validation-patient', 'validation-spot', 'validation.npz', 'spot')
        val.pop('condition_id')
        val['transition_mode'] = 'disabled'
        cls.doc = {'cell_type_names': ['T', 'B'], 'condition_names': ['drug_A', 'drug_B'],
                   'response_endpoint_names': ['response_A', 'response_B'], 'records': [tr, test1, test2, val]}
        cls.manifest = cls.root / 'manifest.json'
        cls.manifest.write_text(json.dumps(cls.doc), encoding='utf-8')
        cls.training_out = cls.root / 'trained'
        cls.previous_threads = torch.get_num_threads()
        previous_rng, python_rng = torch.random.get_rng_state(), random.getstate()
        previous_deterministic = torch.are_deterministic_algorithms_enabled()
        previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            training.run_fit(cls.manifest, cls.registry_path, cls.config_path, cls.training_out,
                             epochs=1, survival_edges=[0, 1, 3], n_ecm_features=1, allow_cell_geometry=True, device='cpu')
        finally:
            torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn)
            torch.random.set_rng_state(previous_rng)
            random.setstate(python_rng)
        cls.checkpoint = cls.training_out / 'checkpoint.pt'
        cls.saved = torch.load(cls.checkpoint, map_location='cpu', weights_only=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    @classmethod
    def make_baseline(cls, filename):
        x = np.array([[10., 11., np.nan], [11., 12., 13.], [12., 13., 14.]], np.float32)
        np.savez(cls.root / filename, x=x, feature_keys=np.array(['RNA:C', 'RNA:A', 'RNA:B']),
                 feature_mask=np.array([[True, True, False], [True, True, True], [True, True, True]]),
                 pos=np.array([[0., 0.], [1., 0.], [0., 1.]], np.float32),
                 group_ids=np.array([0, 0, 0]), unit_ids=np.array(['u0', 'u1', 'u2']))

    @classmethod
    def make_ecm(cls, filename):
        np.savez(cls.root / filename, values=np.array([[1.], [2.], [3.]], np.float32),
                 mask=np.array([[True], [False], [True]]),
                 positions=np.array([[0., 0.], [1., 0.], [0., 1.]], np.float32),
                 group_ids=np.array([0, 0, 0]), anchor_indices=np.array([0, 1, 2]),
                 channel_names=np.array(['COL1']))

    @staticmethod
    def record(split, patient, sample, path, unit):
        return {'split': split, 'patient_id': patient, 'sample_id': sample, 'endpoint_id': 0,
                'condition_id': 0, 'transition_mode': 'drug',
                'baseline': {'path': path, 'input_phase': 'baseline', 'unit': unit},
                'provenance': {'source': 'synthetic caller declaration'}}

    @staticmethod
    def ecm(path, patient, sample):
        return {'path': path, 'input_phase': 'baseline', 'patient_id': patient,
                'anchor_sample_id': sample, 'source_sample_id': 'ecm-source',
                'channel_names': ['COL1'], 'registration_declared': True}

    @staticmethod
    def post_ecm(path, patient):
        return {'path': path, 'input_phase': 'post', 'patient_id': patient,
                'source_sample_id': 'post-ecm-source', 'channel_names': ['COL1'],
                'registration_declared': True, 'provenance': {'source': 'synthetic'}}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='bc-predict-case-'))

    def run_prediction(self, *, checkpoint=None, manifest=None, registry=None, split='test', spec=None, output=None):
        return predict.run_predict(checkpoint or self.checkpoint, manifest or self.manifest,
                                   registry or self.registry_path, output or self.tmp / 'output',
                                   split=split, trust_checkpoint=True, analysis_spec=spec)

    def checkpoint_variant(self, change):
        obj = copy.deepcopy(self.saved)
        change(obj)
        path = self.tmp / 'changed.pt'
        with path.open('xb') as f:
            torch.save(obj, f)
        return path

    def test_predict_cli_requires_explicit_trust(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root / 'src'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2')
        output = self.tmp / 'cli-predict'
        command = [sys.executable, '-m', 'bc_model.virtual_cli', 'predict',
                   '--checkpoint', str(self.checkpoint), '--manifest', str(self.manifest),
                   '--registry', str(self.registry_path), '--split', 'validation', '--output', str(output)]
        denied = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True, timeout=120)
        self.assertEqual(denied.returncode, 2)
        self.assertIn('trust', denied.stderr.lower())
        self.assertFalse(output.exists())
        result = subprocess.run(command + ['--trust-checkpoint'], cwd=root, env=env,
                                text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((output / 'overview.json').is_file())
        self.assertIn('NOT CLINICAL', result.stdout)

    def test_no_trust_never_calls_torch_load_and_nonzip_rejected(self):
        bogus = self.tmp / 'bogus.pt'
        bogus.write_bytes(b'not a zip checkpoint')
        with mock.patch.object(torch, 'load', side_effect=AssertionError('must not deserialize')):
            for value in (False, None, 1, 'true'):
                with self.subTest(value=value), self.assertRaises(PermissionError):
                    predict.run_predict(bogus, self.manifest, self.registry_path, self.tmp / 'out', split='test', trust_checkpoint=value)
            with self.assertRaisesRegex(ValueError, 'zip'):
                self.run_prediction(checkpoint=bogus)
        self.assertFalse((self.tmp / 'output').exists())

    def test_real_checkpoint_prediction_baseline_only_and_artifacts(self):
        spec = self.tmp / 'analysis.json'
        spec.write_text(json.dumps({'gene_sets': {'known': ['RNA:A', 'RNA:B'], 'missing': ['RNA:MISSING']},
                                    'ligand_receptor_pairs': [['RNA:A', 'RNA:B'], ['RNA:MISSING', 'RNA:A']],
                                    'ecm_receptor_pairs': [['COL1', 'RNA:A'], ['COL1', 'RNA:MISSING']],
                                    'interaction_scale': 2., 'selected_features': ['RNA:A', 'RNA:MISSING']}), encoding='utf-8')
        opened = []
        original = virtual_data._npz
        forward = VirtualBCModel.forward_patient
        def spy_npz(path, *args, **kwargs):
            opened.append(Path(path).name)
            return original(path, *args, **kwargs)
        def spy_forward(model, blocks, *, ecms=None):
            blocks = list(blocks)
            self.assertEqual(len(blocks), 2)
            self.assertTrue(all(b.metadata['input_phase'] == 'baseline' and not b.targets and not b.target_masks for b in blocks))
            self.assertTrue(all('response' not in b.metadata and 'survival' not in b.metadata for b in blocks))
            return forward(model, blocks, ecms=ecms)
        with mock.patch.object(virtual_data, '_npz', spy_npz), mock.patch.object(VirtualBCModel, 'forward_patient', spy_forward):
            result = self.run_prediction(spec=spec)
        self.assertEqual(set(opened), {'test_cell.npz', 'test_spot.npz', 'test_ecm.npz'})
        self.assertEqual((result['patient_count'], result['sample_count']), (1, 2))
        self.assertIn('RESEARCH PREDICTION', result['notice'])
        out = self.tmp / 'output'
        patient = json.loads((out / 'patient_0000.json').read_text(encoding='utf-8'))
        self.assertEqual(patient['patient_id'], 'test-patient')
        self.assertEqual(patient['time_edges'], [0., 1., 3.])
        self.assertEqual(patient['response']['status'], 'available')
        self.assertEqual(patient['survival'][0]['endpoint'], {'type': 'string', 'value': 'PFS'})
        self.assertEqual(patient['survival'][0]['status'], 'available')
        self.assertEqual(patient['hashes']['registry_sha256'], self.registry.sha256)
        cell = json.loads((out / 'sample_0000.json').read_text(encoding='utf-8'))
        spot = json.loads((out / 'sample_0001.json').read_text(encoding='utf-8'))
        self.assertEqual((cell['spatial_unit'], spot['spatial_unit']), ('cell', 'spot'))
        self.assertEqual(cell['selected_features'], ['RNA:A', 'RNA:MISSING'])
        self.assertTrue(cell['availability']['predicted_expression'])
        self.assertTrue(cell['availability']['predicted_cell_type'])
        self.assertTrue(cell['availability']['predicted_geometry'])
        self.assertTrue(cell['availability']['expected_count'])
        self.assertFalse(spot['availability']['expected_count'])
        proposal = cell['expected_count']['groups'][0]
        self.assertEqual(proposal['model_upper_bound'], 2 * proposal['input_unit_count'])
        self.assertGreaterEqual(proposal['soft_expected_count'], 0)
        self.assertLessEqual(proposal['soft_expected_count'], proposal['model_upper_bound'])
        self.assertIn('non-identifiable', cell['geometry_limit'])
        self.assertIn('not a measured or tracked cell', cell['coordinate_status'])
        self.assertTrue(cell['availability']['predicted_ecm'])
        self.assertFalse(spot['availability']['predicted_geometry'])
        self.assertFalse(spot['availability']['predicted_cell_type'])
        self.assertIsNone(cell['analysis']['pathways']['missing']['delta'])
        ecm_scores = cell['analysis']['ecm_receptor']
        self.assertIn('anchor', ecm_scores['status'])
        self.assertEqual(ecm_scores['before']['pairs'][0]['status'], 'available')
        self.assertIsNone(ecm_scores['before']['pairs'][1]['mean_candidate_score'])
        self.assertIn('unavailable', spot['analysis']['ecm_receptor']['status'])
        self.assertIn('fixed baseline coordinates; not predicted geometry', spot['plot']['coordinate_basis_after'])
        self.assertIn('fixed baseline coordinates; not predicted geometry', spot['analysis']['ligand_receptor']['after']['coordinate_basis'])
        self.assertEqual(spot['analysis']['ligand_receptor']['after']['pairs'][0]['status'], 'available')
        spot_fig = json.loads((out / 'sample_0001_plots' / 'manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(any(f['stage'] == 'after' and f['metric'] == 'feature RNA:A' for f in spot_fig['files']))
        with np.load(out / 'sample_0001.npz', allow_pickle=False) as spot_arrays:
            self.assertNotIn('predicted_coordinates', spot_arrays.files)
            self.assertIn('baseline_region_soft_assignments', spot_arrays.files)
            self.assertIn('conditional_region_soft_assignments', spot_arrays.files)
        self.assertIn('not validated biological regions', spot['region_latent_notice'])
        spatial = cell['analysis']['spatial_heterogeneity']
        self.assertIn('not measured treatment effects', spatial['status'])
        self.assertEqual(len(spatial['before']['groups']), 1)
        self.assertIsNotNone(spatial['after']['groups'][0]['type_summary'])
        self.assertIn('not aligned', spatial['notice'])
        self.assertEqual(cell['plot']['unavailable_selected_features'], ['RNA:MISSING'])
        with np.load(out / 'sample_0000.npz', allow_pickle=False) as arrays:
            self.assertEqual(arrays['feature_ids'].tolist(), [2, 0, 1])
            self.assertEqual(arrays['feature_keys'].tolist(), ['RNA:C', 'RNA:A', 'RNA:B'])
            self.assertFalse(arrays['feature_mask'][0, 2])
            self.assertEqual(arrays['input_phase'].item(), 'baseline')
            self.assertIn('NOT CLINICAL', arrays['notice'].item())
            self.assertIn('ecm_mask', arrays.files)
            self.assertIn('predicted_coordinates', arrays.files)
            for absent in ('presence_logit', 'birth_logit', 'birth_displacement', 'expected_count'):
                self.assertNotIn(absent, arrays.files)
            self.assertTrue(all(arrays[k].dtype.kind != 'O' for k in arrays.files))
        fig = json.loads((out / 'sample_0000_plots' / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(fig['unit_kind'], 'cell')
        self.assertIn('NOT H&E', fig['purpose'])
        self.assertTrue((out / 'sample_0000_plots' / fig['files'][0]['path']).is_file())
        self.assertTrue((out / 'overview.json').is_file())

    def test_unseen_treatment_and_mismatched_vocab_are_not_silently_accepted(self):
        doc = copy.deepcopy(self.doc)
        for record in doc['records']:
            if record['split'] == 'test':
                record['condition_id'] = 1
        path = self.root / (self.tmp.name + '-unseen-condition.json')
        path.write_text(json.dumps(doc), encoding='utf-8')
        self.run_prediction(manifest=path)
        output = self.tmp / 'output'
        patient = json.loads((output / 'patient_0000.json').read_text())
        self.assertEqual(patient['treatment_condition']['condition_name'], 'drug_B')
        self.assertIsNone(patient['response']['probability'])
        self.assertIsNone(patient['survival'][0]['risk'])
        sample = json.loads((output / 'sample_0000.json').read_text())
        self.assertFalse(sample['availability']['predicted_expression'])
        self.assertFalse(sample['availability']['predicted_geometry'])
        self.assertFalse(sample['availability']['conditional_region_latent'])
        mismatched = copy.deepcopy(self.doc)
        mismatched['condition_names'] = ['drug_B', 'drug_A']
        bad = self.root / (self.tmp.name + '-mismatched-vocab.json')
        bad.write_text(json.dumps(mismatched), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'condition_names'):
            self.run_prediction(manifest=bad, output=self.tmp / 'bad-output')

    def test_treatment_mode_and_response_endpoint_are_scoped_separately(self):
        doc = copy.deepcopy(self.doc)
        for record in doc['records']:
            if record['split'] == 'test':
                record['transition_mode'] = 'cohort'
        path = self.root / (self.tmp.name + '-cohort.json')
        path.write_text(json.dumps(doc), encoding='utf-8')
        self.run_prediction(manifest=path)
        patient = json.loads((self.tmp / 'output' / 'patient_0000.json').read_text())
        self.assertIsNone(patient['response']['probability'])
        self.assertIsNone(patient['survival'][0]['risk'])
        doc = copy.deepcopy(self.doc)
        for record in doc['records']:
            if record['split'] == 'test':
                record['endpoint_id'] = 1
        path = self.root / (self.tmp.name + '-endpoint.json')
        path.write_text(json.dumps(doc), encoding='utf-8')
        self.run_prediction(manifest=path, output=self.tmp / 'other-endpoint')
        patient = json.loads((self.tmp / 'other-endpoint' / 'patient_0000.json').read_text())
        self.assertEqual(patient['response']['endpoint_name'], 'response_B')
        self.assertIsNone(patient['response']['probability'])
        self.assertEqual(patient['survival'][0]['status'], 'available')

    def test_partially_supervised_survival_bins_are_masked(self):
        def narrow(obj):
            rows = obj['metadata']['trained_survival_bins_by_context']
            for row in rows:
                row['bin_indices'] = [0]
        checkpoint = self.checkpoint_variant(narrow)
        self.run_prediction(checkpoint=checkpoint)
        patient = json.loads((self.tmp / 'output' / 'patient_0000.json').read_text())
        survival = patient['survival'][0]
        self.assertIn('partially available', survival['status'])
        self.assertEqual(survival['supervised_bin_indices'], [0])
        self.assertIsNotNone(survival['hazards'][0])
        self.assertIsNone(survival['hazards'][1])
        self.assertIsNone(survival['survival_probability'][1])
        self.assertIsNone(survival['risk'][1])

    def test_untrained_heads_and_untrained_stage_are_unavailable(self):
        # Original checkpoint trains conditional heads only; validation is baseline-only.
        self.run_prediction(split='validation')
        out = self.tmp / 'output'
        patient = json.loads((out / 'patient_0000.json').read_text())
        self.assertIsNone(patient['response']['probability'])
        self.assertIsNone(patient['survival'][0]['risk'])
        with np.load(out / 'sample_0000.npz', allow_pickle=False) as arrays:
            self.assertNotIn('predicted_expression', arrays.files)
            self.assertNotIn('predicted_coordinates', arrays.files)
        cp = self.checkpoint_variant(lambda x: x['metadata'].update(trained_tasks=[]))
        self.run_prediction(checkpoint=cp, output=self.tmp / 'unsupervised')
        sample = json.loads((self.tmp / 'unsupervised' / 'sample_0000.json').read_text())
        for key in ('predicted_expression', 'predicted_expression_std', 'predicted_cell_type',
                    'predicted_geometry', 'expected_count', 'predicted_ecm'):
            self.assertFalse(sample['availability'][key])
        self.assertTrue(sample['availability']['baseline_region_latent'])
        with np.load(self.tmp / 'unsupervised' / 'sample_0000.npz', allow_pickle=False) as arrays:
            self.assertNotIn('predicted_expression', arrays.files)
            self.assertNotIn('predicted_ecm', arrays.files)
            self.assertNotIn('predicted_type_probabilities', arrays.files)
            self.assertIn('baseline_coordinates', arrays.files)

    def test_fixed_baseline_coordinates_with_supervised_count(self):
        def disable_geometry_losses(obj):
            obj['metadata']['trained_tasks'] = [t for t in obj['metadata']['trained_tasks']
                                                if t not in ('block:geometry_mean', 'block:geometry_variance')]
        cp = self.checkpoint_variant(disable_geometry_losses)
        spec = self.tmp / 'fixed-spec.json'
        spec.write_text(json.dumps({'ligand_receptor_pairs': [['RNA:A', 'RNA:B']],
                                    'ecm_receptor_pairs': [['COL1', 'RNA:A']],
                                    'interaction_scale': 2., 'selected_features': ['RNA:A']}), encoding='utf-8')
        self.run_prediction(checkpoint=cp, spec=spec)
        out = self.tmp / 'output'
        cell = json.loads((out / 'sample_0000.json').read_text())
        self.assertFalse(cell['availability']['predicted_geometry'])
        self.assertTrue(cell['availability']['expected_count'])
        self.assertEqual(cell['expected_count']['groups'][0]['model_upper_bound'], 6)
        self.assertIn('not predicted geometry', cell['plot']['coordinate_basis_after'])
        self.assertEqual(cell['analysis']['ligand_receptor']['after']['pairs'][0]['status'], 'available')
        self.assertIn('not predicted geometry', cell['analysis']['ecm_receptor']['after']['coordinate_basis'])
        self.assertEqual(cell['analysis']['ecm_receptor']['after']['pairs'][0]['status'], 'available')
        figure = json.loads((out / 'sample_0000_plots' / 'manifest.json').read_text())
        self.assertTrue(any(f['stage'] == 'after' and f['metric'] == 'feature RNA:A' for f in figure['files']))
        with np.load(out / 'sample_0000.npz', allow_pickle=False) as arrays:
            self.assertNotIn('predicted_coordinates', arrays.files)
            self.assertNotIn('presence_logit', arrays.files)
            self.assertNotIn('birth_logit', arrays.files)
            self.assertNotIn('expected_count', arrays.files)
            self.assertIn('unit_mask', arrays.files)

    def test_partial_supervision_masks_predictions_and_analyses(self):
        def narrow(obj):
            obj['metadata']['trained_expression_feature_ids'] = [0]
            obj['metadata']['trained_uncertainty_feature_ids'] = []
            obj['metadata']['trained_ecm_channel_names'] = []
        cp = self.checkpoint_variant(narrow)
        spec = self.tmp / 'narrow-spec.json'
        spec.write_text(json.dumps({'gene_sets': {'untrained': ['RNA:B']},
                                    'ligand_receptor_pairs': [['RNA:B', 'RNA:A']],
                                    'interaction_scale': 2.}), encoding='utf-8')
        self.run_prediction(checkpoint=cp, spec=spec)
        out = self.tmp / 'output'
        with np.load(out / 'sample_0000.npz', allow_pickle=False) as arrays:
            self.assertTrue((arrays['predicted_expression_mask'][:, 1]).all())
            self.assertFalse(arrays['predicted_expression_mask'][:, [0, 2]].any())
            self.assertFalse(arrays['predicted_expression'][:, [0, 2]].any())
            self.assertNotIn('predicted_expression_std', arrays.files)
            self.assertNotIn('predicted_ecm', arrays.files)
        sample = json.loads((out / 'sample_0000.json').read_text())
        self.assertIsNone(sample['analysis']['pathways']['untrained']['delta'])
        pair = sample['analysis']['ligand_receptor']['after']['pairs'][0]
        self.assertIsNone(pair['mean_candidate_score'])
        self.assertIn('unavailable', pair['status'])

    def test_registry_config_and_semantic_mismatch_fail_closed(self):
        wrong = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B', 'RNA:D'], 'synthetic-reference-v1')
        wrong_path = self.tmp / 'wrong-registry.json'
        wrong.save(wrong_path)
        with self.assertRaisesRegex(ValueError, 'registry'):
            self.run_prediction(registry=wrong_path)
        def rename_survival(obj):
            obj['metadata']['survival_endpoints'] = [{'type': 'string', 'value': 'OS'}]
            obj['metadata']['trained_survival_endpoints_by_stage']['conditional'] = [{'type': 'string', 'value': 'OS'}]
        cases = [lambda x: x['metadata']['config'].__setitem__('n_features', 99),
                 lambda x: x['metadata'].__setitem__('cell_type_names', ['B', 'T']),
                 lambda x: x['metadata'].__setitem__('ecm_channel_names', ['OTHER']),
                 lambda x: x['metadata'].__setitem__('time_edges', [0., 2., 3.]),
                 rename_survival,
                 lambda x: x['metadata'].pop('trained_expression_feature_ids'),
                 lambda x: x['metadata'].pop('trained_response_endpoints_by_stage')]
        for i, change in enumerate(cases):
            path = self.tmp / f'wrong-{i}.pt'
            obj = copy.deepcopy(self.saved)
            change(obj)
            torch.save(obj, path)
            with self.subTest(i=i), self.assertRaises((ValueError, RuntimeError)):
                self.run_prediction(checkpoint=path)
        self.assertFalse((self.tmp / 'output').exists())

    def test_reject_non_baseline_phase(self):
        doc = copy.deepcopy(self.doc)
        doc['records'][1]['baseline']['input_phase'] = 'post'
        invalid = self.tmp / 'invalid-phase.json'
        invalid.write_text(json.dumps(doc), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.run_prediction(manifest=invalid)
        self.assertFalse((self.tmp / 'output').exists())

    def test_reject_existing_output_invalid_split_and_bad_analysis(self):
        out = self.tmp / 'existing'
        out.mkdir()
        marker = out / 'preserve'
        marker.write_text('intact')
        with self.assertRaises(FileExistsError):
            self.run_prediction(output=out)
        self.assertEqual(marker.read_text(), 'intact')
        for split in ('all', '', None, True):
            with self.subTest(split=split), self.assertRaises(ValueError):
                self.run_prediction(split=split)
        spec = self.tmp / 'bad-spec.json'
        spec.write_text('{"interaction_scale": 0}')
        with self.assertRaisesRegex(ValueError, 'interaction_scale'):
            self.run_prediction(spec=spec)
        invalid_keys = self.tmp / 'bad-keys.json'
        invalid_keys.write_text(json.dumps({'gene_sets': {'bad': ['not-canonical']}}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'namespace'):
            self.run_prediction(spec=invalid_keys)

    def test_lr_candidates_are_group_safe_and_missing_is_unavailable(self):
        x = torch.tensor([[1., 2.], [2., 3.], [7., 8.]])
        mask = torch.ones_like(x, dtype=torch.bool)
        coords = torch.tensor([[0., 0.], [1., 0.], [0.1, 0.]])
        groups = torch.tensor([0, 0, 1], dtype=torch.long)
        spec = {'interaction_scale': 1., 'ligand_receptor_pairs': [['RNA:A', 'RNA:B'], ['RNA:MISSING', 'RNA:B']]}
        cfg = type('Config', (), {'k_neighbors': 1, 'max_distance': None})()
        result = predict._lr_stage(x, mask, coords, groups, ['RNA:A', 'RNA:B'], spec, cfg)
        self.assertEqual(result['edges'], 2)
        self.assertEqual(result['pairs'][0]['available_edges'], 2)
        self.assertGreater(result['pairs'][0]['mean_candidate_score'], 0)
        self.assertIsNone(result['pairs'][1]['mean_candidate_score'])
        self.assertIn('unavailable', result['pairs'][1]['status'])

    def test_negative_expression_does_not_fake_lr(self):
        x = torch.tensor([[-1., 2.], [3., 4.]])
        mask = torch.ones_like(x, dtype=torch.bool)
        coords = torch.tensor([[0., 0.], [1., 0.]])
        spec = {'interaction_scale': 1., 'ligand_receptor_pairs': [['RNA:A', 'RNA:B']]}
        result = predict._lr_stage(x, mask, coords, torch.zeros(2, dtype=torch.long), ['RNA:A', 'RNA:B'], spec,
                                   type('Config', (), {'k_neighbors': 1, 'max_distance': None})())
        self.assertIn('negative', result['status'])
        self.assertIsNone(result['pairs'])

    def test_opt_in_remodeling_report_is_baseline_aligned_and_spot_safe(self):
        spec = self.tmp / 'remodeling-spec.json'
        settings = {
            'gene_sets': {'cytotoxicity': ['RNA:A'], 'exhaustion': ['RNA:B'],
                          'missing': ['RNA:MISSING']},
            'remodeling': {
                'coordinate_unit': 'um', 'radius_um': 1.5, 'min_gene_coverage': 1.0,
                'cytotoxic_threshold': 11.5, 'exhaustion_threshold': 14.0,
                'annotations': [{
                    'patient_id': 'test-patient', 'sample_id': 'test-cell',
                    'input_phase': 'baseline', 'annotation_source': 'synthetic hard labels',
                    'unit_ids': ['u0', 'u1', 'u2'], 'group_ids': [0, 0, 0],
                    'tumor_definition': 'synthetic tumor', 'cd8_definition': 'synthetic CD8',
                    'tumor_mask': [1, 0, 0], 'cd8_mask': [0, 1, 0],
                    'effector_mask': [0, 1, 0], 'immune_mask': [0, 1, 0],
                    'groups': [{'group_id': 0, 'tumor_polygons': [
                        [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]}]
                }]
            }
        }
        spec.write_text(json.dumps(settings), encoding='utf-8')
        self.run_prediction(spec=spec)
        out = self.tmp / 'output'
        cell = json.loads((out / 'sample_0000.json').read_text(encoding='utf-8'))['analysis']['remodeling']
        before = cell['spatial']['before']
        self.assertEqual(before['annotation_source'], 'synthetic hard labels')
        group = before['groups'][0]
        self.assertAlmostEqual(group['neighborhood_enrichment']['value'], 1.5)
        self.assertAlmostEqual(group['tumor_nest_proximity_um']['value'], .5)
        self.assertEqual(group['tumor_nest_proximity_um']['aggregation'], 'median')
        self.assertEqual(group['sibi']['status'], 'unavailable')
        self.assertEqual(cell['spatial']['after']['status'], 'unavailable')
        before_function = cell['functional']['before']
        self.assertEqual(before_function['gene_sets']['missing']['status'], 'unavailable')
        self.assertEqual(before_function['gene_sets']['exhaustion']['n_available_units'], 2)
        self.assertEqual(before_function['active_nonexhausted']['status'], 'unavailable')
        self.assertIsNone(before_function['active_nonexhausted']['n_positive'])
        self.assertIn('external baseline annotation', before_function['active_nonexhausted']['reason'])
        self.assertIn('predicted', cell['functional']['after']['source'])
        spot = json.loads((out / 'sample_0001.json').read_text(encoding='utf-8'))['analysis']['remodeling']
        self.assertEqual(spot['spatial']['before']['status'], 'unavailable')
        self.assertEqual(spot['functional']['before']['unit_kind'], 'spot')
        self.assertEqual(spot['functional']['before']['active_nonexhausted']['status'], 'unavailable')

    def test_remodeling_never_uses_untrained_expression_or_misaligned_annotations(self):
        spec = self.tmp / 'remodeling-untrained.json'
        settings = {'gene_sets': {'cytotoxicity': ['RNA:A']},
                    'remodeling': {'coordinate_unit': 'um', 'radius_um': 2, 'min_gene_coverage': 1,
                        'annotations': [{'patient_id': 'test-patient', 'sample_id': 'test-cell',
                            'input_phase': 'baseline', 'annotation_source': 'synthetic',
                            'unit_ids': ['u2', 'u1', 'u0'], 'group_ids': [0, 0, 0], 'tumor_definition': 'synthetic tumor',
                            'cd8_definition': 'synthetic CD8', 'tumor_mask': [1, 0, 0], 'cd8_mask': [0, 1, 0]}]}}
        spec.write_text(json.dumps(settings), encoding='utf-8')
        cp = self.checkpoint_variant(lambda x: x['metadata'].update(trained_tasks=[]))
        self.run_prediction(checkpoint=cp, spec=spec)
        report = json.loads((self.tmp / 'output' / 'sample_0000.json').read_text())['analysis']['remodeling']
        self.assertEqual(report['functional']['after']['status'], 'unavailable')
        self.assertIn('unit_ids', report['spatial']['before']['reason'])
        self.assertEqual(report['spatial']['before']['status'], 'unavailable')

    def test_remodeling_variance_only_does_not_report_predicted_means(self):
        spec = self.tmp / 'variance-only-remodeling.json'
        spec.write_text(json.dumps({'gene_sets': {'cytotoxicity': ['RNA:A']},
            'remodeling': {'coordinate_unit': 'um', 'radius_um': 2, 'min_gene_coverage': 1}}), encoding='utf-8')
        cp = self.checkpoint_variant(lambda x: x['metadata'].update(trained_tasks=['block:expression_variance']))
        self.run_prediction(checkpoint=cp, spec=spec)
        report = json.loads((self.tmp / 'output' / 'sample_0000.json').read_text())['analysis']['remodeling']
        self.assertEqual(report['functional']['after']['status'], 'unavailable')
        self.assertEqual(report['functional']['after']['gene_sets'], {})

    def test_remodeling_configuration_is_opt_in_and_baseline_only(self):
        default, _ = predict._analysis(None)
        self.assertIsNone(default.get('remodeling'))
        spec = self.tmp / 'bad-remodeling.json'
        bad = {'remodeling': {'coordinate_unit': 'pixel', 'radius_um': 50, 'min_gene_coverage': 1}}
        spec.write_text(json.dumps(bad), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'micrometres'):
            predict._analysis(spec)
        bad['remodeling']['coordinate_unit'] = 'um'
        bad['remodeling']['annotations'] = [{'patient_id': 'p', 'sample_id': 's', 'input_phase': 'post',
            'annotation_source': 'synthetic', 'unit_ids': ['u'], 'group_ids': [0]}]
        spec.write_text(json.dumps(bad), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'baseline'):
            predict._analysis(spec)


if __name__ == '__main__':
    unittest.main()
