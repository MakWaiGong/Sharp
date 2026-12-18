"""Synthetic-only integration and fail-closed checks."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from staig.model import STAIGNet
from bc_model.drug_encoding import V1_VERSION, V1_SHA256, V1_NAMES
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig
from bc_model.staig_context import STAIGContext
from bc_model.staig_virtual_bridge import STAIGVirtualBCModel
from bc_model.staig_regimen_experiment import run_staig_regimen_experiment


torch.set_num_threads(2)


class RestrictedExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B', 'RNA:C'], 'synthetic-v1')
        self.config = ModelConfig(n_features=3, feature_registry_sha256=self.registry.sha256,
            n_cell_types=2, n_phenotypes=2, d_model=8, n_regions=2, n_layers_base=1,
            n_layers_transition=1, n_programs=2, n_spatial_stats=2, n_distribution_points=4,
            n_comm=2, u_dim=0, n_response_endpoints=2, dropout=0,
            drug_vocabulary_version=V1_VERSION, drug_vocabulary_sha256=V1_SHA256,
            drug_vocabulary_names=list(V1_NAMES))
        self.doc = {'response_endpoint_names': ['response-A', 'response-B'], 'records': []}
        for split in ('train', 'validation'):
            p = self.root / (split + '.npz')
            np.savez(p, x=np.array([[1., 2., 3.], [2., 1., 4.], [1.5, 3., 2.]], dtype=np.float32),
                feature_keys=np.array(['RNA:A', 'RNA:B', 'RNA:C']), feature_mask=np.array([True, True, True]),
                pos=np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32),
                unit_ids=np.array(['u1', 'u2', 'u3']))
            regimen = {'scope': 'post_baseline_target', 'status': 'treated', 'stages': [[0]],
                'complete': True, 'order_confirmed': True, 'reviewed': True, 'reviewed_by': 'synthetic',
                'evidence': 'synthetic', 'non_drug_interventions': []}
            self.doc['records'].append({'patient_id': 'p-' + split, 'sample_id': 's-' + split,
                'split': split, 'transition_mode': 'regimen', 'regimen': regimen, 'endpoint_id': 0, 'response': 1,
                'training_authorization': {'authorized': True, 'authorized_by': 'synthetic', 'evidence': 'synthetic',
                                           'source_policy': 'independent_nonrestricted_manifest'},
                'baseline': {'path': p.name, 'input_phase': 'baseline', 'unit': 'cell', 'provenance':
                    {'input_layer': 'synthetic', 'audited_by': 'synthetic', 'evidence': 'synthetic',
                     'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest()}}})
        self.manifest = self.root / 'manifest.json'
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.doc), encoding='utf-8')

    def factory(self, pre):
        model = STAIGVirtualBCModel(self.config, registry=self.registry, survival_time_edges=[0., 1., 3.], allow_cell_geometry=True)
        adapter = STAIGContext(STAIGNet(2, hidden_dim=4, proj_dim=4), ['RNA:A', 'RNA:B'],
                               pre.preprocessing_id, self.config.d_model, n_neighbors=1)
        return model, adapter, torch.optim.SGD(list(model.parameters()) + list(adapter.parameters()), lr=0.05)

    def run_exp(self, name='out'):
        self.write_manifest()
        return run_staig_regimen_experiment(self.manifest, self.registry, self.config, self.factory,
            output_dir=self.root / name, seed=17, epochs=1, architecture_id='synthetic-v1',
            staig_feature_names=['RNA:A', 'RNA:B'], input_layer='synthetic')

    def test_synthetic_end_to_end(self):
        report = self.run_exp()
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(len(report['history'][0]['validation']), 1)
        self.assertTrue((self.root / 'out' / 'staig_checkpoint.pt').is_file())
        self.assertTrue((self.root / 'out' / 'preprocessor.json').is_file())
        self.assertIn('caller declarations', report['limitations'])
        with self.assertRaises(FileExistsError): self.run_exp()

    def test_declaration_rejections(self):
        import copy
        original = copy.deepcopy(self.doc)
        mutations = [
            lambda d: d['records'][0]['training_authorization'].update(authorized=False),
            lambda d: d['records'][1]['training_authorization'].update(authorized=False),
            lambda d: d['records'][1].update(patient_id='p-train'),
            lambda d: d['records'][1]['regimen'].update(stages=[[1]]),
            lambda d: d['records'][1].update(endpoint_id=1),
            lambda d: d['records'][0].update(response=None),
            lambda d: d['records'][0].update(survival={'endpoint': 'x', 'time': 1, 'event': 1}),
            lambda d: d['records'][1].update(horizon_known=True, horizon=1),
        ]
        for index, mutation in enumerate(mutations):
            self.doc = copy.deepcopy(original)
            mutation(self.doc)
            with self.subTest(index=index), self.assertRaises((ValueError, OSError)):
                self.run_exp('bad' + str(index))
            self.assertFalse((self.root / ('bad' + str(index)) / 'report.json').exists())

    def test_file_hash_mismatch(self):
        with (self.root / 'train.npz').open('ab') as f: f.write(b'changed')
        with self.assertRaises(ValueError): self.run_exp()
        self.assertFalse((self.root / 'out' / 'report.json').exists())

    def test_missing_feature_coverage(self):
        p = self.root / 'train.npz'
        with np.load(p) as data:
            arrays = {k: data[k] for k in data.files}
        arrays['feature_mask'][2] = False
        np.savez(p, **arrays)
        self.doc['records'][0]['baseline']['provenance']['source_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.run_exp()

    def test_no_coordinates_or_unit_ids(self):
        for field in ('pos', 'unit_ids'):
            with self.subTest(field=field):
                p = self.root / 'validation.npz'
                with np.load(p) as data:
                    arrays = {k: data[k] for k in data.files}
                saved = arrays.pop(field)
                np.savez(p, **arrays)
                self.doc['records'][1]['baseline']['provenance']['source_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
                with self.assertRaises(ValueError): self.run_exp('missing-' + field)
                arrays[field] = saved
                np.savez(p, **arrays)
                self.doc['records'][1]['baseline']['provenance']['source_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()

    def test_auxiliary_u_is_rejected(self):
        p = self.root / 'validation.npz'
        with np.load(p) as data:
            arrays = {k: data[k] for k in data.files}
        self.config.u_dim = 1
        arrays['u'] = np.ones((3, 1), dtype=np.float32)
        np.savez(p, **arrays)
        self.doc['records'][1]['baseline']['provenance']['source_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'unsupported optional input: u'): self.run_exp()

    def test_factory_mutates_aliased_configuration(self):
        factory = self.factory
        def change_tau(pre):
            result = factory(pre)
            self.config.tau = 2.0
            return result
        with patch.object(self, 'factory', side_effect=change_tau), patch('bc_model.staig_regimen_experiment.train_patient_step', side_effect=AssertionError('must not train')):
            with self.assertRaisesRegex(ValueError, 'configuration changed'): self.run_exp()
        self.assertFalse((self.root / 'out' / 'report.json').exists())

    def test_zero_learning_rate_fails_before_validation(self):
        factory = self.factory
        def no_update(pre):
            model, adapter, optimizer = factory(pre)
            for group in optimizer.param_groups: group['lr'] = 0
            return model, adapter, optimizer
        with patch.object(self, 'factory', side_effect=no_update), patch('bc_model.staig_regimen_experiment.validate_patient_step', side_effect=AssertionError('must not validate')):
            with self.assertRaisesRegex(ValueError, 'gradient update'): self.run_exp()
        self.assertFalse((self.root / 'out' / 'report.json').exists())

    def test_source_change_during_training_rejected(self):
        from bc_model.staig_training import train_patient_step as real
        def changed(*args, **kwargs):
            result = real(*args, **kwargs)
            with (self.root / 'train.npz').open('ab') as handle: handle.write(b'change')
            return result
        with patch('bc_model.staig_regimen_experiment.train_patient_step', side_effect=changed), patch('bc_model.staig_regimen_experiment.validate_patient_step', side_effect=AssertionError('must not validate')):
            with self.assertRaisesRegex(ValueError, 'source baseline changed'): self.run_exp()
        self.assertFalse((self.root / 'out' / 'report.json').exists())

    def test_validation_runs_without_gradients(self):
        from bc_model.staig_training import validate_patient_step as real
        def checked(*args, **kwargs):
            self.assertFalse(torch.is_grad_enabled())
            return real(*args, **kwargs)
        with patch('bc_model.staig_regimen_experiment.validate_patient_step', side_effect=checked):
            self.run_exp()


if __name__ == '__main__': unittest.main()
