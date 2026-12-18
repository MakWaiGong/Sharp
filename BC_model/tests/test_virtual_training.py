"""Safety and integration tests for virtual training (not clinical evidence)."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from bc_model.feature_registry import FeatureRegistry
from bc_model import virtual_data
from bc_model import virtual_training as training
from bc_model.virtual_pipeline import VirtualBCModel


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_sources(tmp_path, train_rows, *, include_test=True):
    registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B', 'RNA:C'], 'synthetic-test-ref')
    registry_path = tmp_path / 'registry.json'
    registry.save(registry_path)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'n_features': registry.n_features,
        'feature_registry_sha256': registry.sha256, 'n_cell_types': 2, 'n_phenotypes': 2,
        'd_model': 8, 'n_regions': 2, 'n_layers_base': 1, 'n_layers_transition': 1,
        'n_conditions': 2, 'n_programs': 2, 'n_spatial_stats': 2,
        'n_distribution_points': 4, 'u_dim': 2, 'k_neighbors': 1}), encoding='utf-8')
    for row in train_rows:
        path = tmp_path / (row['sample_id'] + '.npz')
        np.savez(path, x=np.array([[1., 2., 3.], [2., 3., 4.], [3., 4., 5.]], dtype=np.float32),
                 feature_keys=np.array(['RNA:A', 'RNA:B', 'RNA:C']),
                 feature_mask=np.array([True, True, True]),
                 pos=np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32))
        row.setdefault('baseline', {'path': path.name, 'input_phase': 'baseline', 'unit': 'spot'})
        row.setdefault('split', 'train')
        row.setdefault('endpoint_id', 0)
    rows = list(train_rows)
    if include_test:
        rows.append({'patient_id': 'heldout-patient', 'sample_id': 'heldout-baseline', 'split': 'test',
            'endpoint_id': 0, 'baseline': {'path': 'MUST_NOT_OPEN_TEST.npz', 'input_phase': 'baseline', 'unit': 'spot'},
            'post': {'path': 'MUST_NOT_OPEN_TEST_POST.npz', 'input_phase': 'post', 'unit': 'spot',
                     'sample_id': 'heldout-post'}})
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'condition_names': ['drug_A', 'drug_B'],
                                    'response_endpoint_names': ['response_A', 'response_B'],
                                    'records': rows}), encoding='utf-8')
    return manifest, registry_path, config_path, registry


class VirtualTrainingTests(unittest.TestCase):
    def setUp(self):
        # No test removes any path. Each run uses an exclusive fresh temp root.
        self.tmp_path = Path(tempfile.mkdtemp(prefix='bc-virtual-training-tests-'))

    def fit_args(self, rows, *, include_test=True):
        manifest, registry, config, obj = _make_sources(self.tmp_path, rows, include_test=include_test)
        return manifest, registry, config, self.tmp_path / 'result', obj

    def test_training_restores_caller_rng_threads_and_determinism_on_error(self):
        original_python = random.getstate()
        original_torch = torch.random.get_rng_state().clone()
        original_threads = torch.get_num_threads()
        original_deterministic = torch.are_deterministic_algorithms_enabled()
        original_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        @training._preserve_execution_state
        def failing():
            training._seed(7)
            random.random()
            torch.rand(4)
            raise ValueError('synthetic failure')
        with self.assertRaisesRegex(ValueError, 'synthetic failure'):
            failing()
        self.assertEqual(original_python, random.getstate())
        self.assertTrue(torch.equal(original_torch, torch.random.get_rng_state()))
        self.assertEqual(original_threads, torch.get_num_threads())
        self.assertEqual(original_deterministic, torch.are_deterministic_algorithms_enabled())
        self.assertEqual(original_warn, torch.is_deterministic_algorithms_warn_only_enabled())

    def test_demo_cli_end_to_end_and_backward(self):
        out = self.tmp_path / 'demo-result'
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
        root = Path(__file__).resolve().parents[1]
        env['PYTHONPATH'] = str(root / 'src')
        cmd = [sys.executable, '-m', 'bc_model.virtual_cli', 'demo', '--output', str(out), '--steps', '2']
        result = subprocess.run(cmd, env=env, cwd=root, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('SYNTHETIC', result.stdout)
        self.assertIn('NOT CLINICAL', result.stdout)
        for name in ('config_resolved.json', 'history.json', 'provenance.json', 'audit.json'):
            data = json.loads((out / name).read_text(encoding='utf-8'))
            self.assertEqual(data['mode'], 'synthetic')
            self.assertIn('SYNTHETIC', data['notice'])
            self.assertIn('NOT CLINICAL', data['notice'])
        history = json.loads((out / 'history.json').read_text(encoding='utf-8'))['rounds']
        self.assertEqual(len(history), 2)
        self.assertTrue(all(item['max_gradient_norm'] > 0 for item in history))
        self.assertTrue({'patient:response', 'patient:survival', 'block:expression_mean', 'block:ecm_mean'} <= set(history[-1]['active_tasks']))
        self.assertIn('block:geometry_mean', history[-1]['active_tasks'])
        svg = (out / 'virtual_prediction.svg').read_text(encoding='utf-8')
        self.assertIn('SYNTHETIC', svg)
        self.assertIn('NOT CLINICAL', svg)
        self.assertIn('not measurements', svg)
        self.assertGreater((out / 'checkpoint.pt').stat().st_size, 0)
        plot_files = list((out / 'spatial_plots').glob('*.png'))
        self.assertTrue(plot_files)
        before = {str(p.relative_to(out)): _file_hash(p) for p in out.rglob('*') if p.is_file()}
        repeated = subprocess.run(cmd, env=env, cwd=root, text=True, capture_output=True, timeout=120)
        self.assertNotEqual(repeated.returncode, 0)
        self.assertIn('existing output path', repeated.stderr)
        self.assertEqual({str(p.relative_to(out)): _file_hash(p) for p in out.rglob('*') if p.is_file()}, before)

    def test_refuse_unlabelled_and_do_not_create_output(self):
        manifest, registry, config, output, _ = self.fit_args([{'patient_id': 'p1', 'sample_id': 's1'}])
        with self.assertRaisesRegex(ValueError, 'no valid follow-up, response, or survival'):
            training.run_fit(manifest, registry, config, output, epochs=1, device='cpu')
        self.assertFalse(output.exists())

    def test_fit_only_train_once_per_patient_and_remove_targets(self):
        rows = [{'patient_id': 'p1', 'sample_id': 's1', 'response': 1},
                {'patient_id': 'p1', 'sample_id': 's2', 'response': 1},
                {'patient_id': 'p2', 'sample_id': 's3', 'response': 0}]
        manifest, registry, config, output, reg = self.fit_args(rows)
        splits, seen, outcome_calls = [], [], []
        loader, forward, patient_loss = (virtual_data.load_virtual_manifest,
                                        VirtualBCModel.forward_patient, training.compute_virtual_patient_losses)
        def load_spy(*args, **kwargs):
            splits.append(kwargs.get('split'))
            return loader(*args, **kwargs)
        def forward_spy(model, blocks, *, ecms=None):
            blocks = list(blocks)
            assert all(b.patient_id == blocks[0].patient_id for b in blocks)
            assert all(b.metadata['input_phase'] == 'baseline' and not b.targets and not b.target_masks for b in blocks)
            seen.append((blocks[0].patient_id, len(blocks)))
            return forward(model, blocks, ecms=ecms)
        def loss_spy(out, **kwargs):
            outcome_calls.append(out['patient_id'])
            return patient_loss(out, **kwargs)
        with mock.patch.object(virtual_data, 'load_virtual_manifest', load_spy), \
             mock.patch.object(VirtualBCModel, 'forward_patient', forward_spy), \
             mock.patch.object(training, 'compute_virtual_patient_losses', loss_spy):
            result = training.run_fit(manifest, registry, config, output, epochs=1, device='cpu')
        self.assertEqual(splits, ['train'])
        self.assertEqual((result['patients'], result['supervised_patients']), (2, 2))
        self.assertEqual(seen.count(('p1', 2)), 3)
        self.assertEqual(seen.count(('p2', 1)), 2)
        self.assertEqual(outcome_calls.count('p1'), 2)
        self.assertEqual(outcome_calls.count('p2'), 2)
        history = json.loads((output / 'history.json').read_text(encoding='utf-8'))['rounds']
        self.assertEqual(history[0]['optimizer_steps'], 2)
        provenance = json.loads((output / 'provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(provenance['registry_sha256'], reg.sha256)
        self.assertEqual(provenance['registry_n_features'], reg.n_features)
        self.assertIn('validation/test observation files not opened', provenance['holdout'])
        svg = (output / 'virtual_prediction.svg').read_text(encoding='utf-8')
        self.assertIn('unit: spot', svg)
        self.assertNotIn('cell', svg.lower())
        self.assertIn('No supervised expression prediction', svg)
        self.assertNotIn('<circle ', svg)
        self.assertIn('patient:response', provenance['trained_tasks'])
        self.assertNotIn('block:expression_mean', provenance['trained_tasks'])
        self.assertEqual(provenance['trained_response_endpoint_ids'], [0])
        self.assertIn('NOT CLINICAL', svg)
        self.assertIn('not measurements', svg)

    def test_survival_requires_explicit_edges_and_uses_actual_outcome(self):
        manifest, registry, config, output, _ = self.fit_args([
            {'patient_id': 'p1', 'sample_id': 's1', 'survival': {'endpoint': 'PFS', 'time': 1.5, 'event': True}}])
        with self.assertRaisesRegex(ValueError, 'explicit --survival-edges'):
            training.run_fit(manifest, registry, config, output, device='cpu')
        self.assertFalse(output.exists())
        result = training.run_fit(manifest, registry, config, output, survival_edges=[0, 1, 2], device='cpu')
        self.assertIn('patient:survival', result['active_tasks'])
        provenance = json.loads((output / 'provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(provenance['survival_endpoints'], [{'type': 'string', 'value': 'PFS'}])
        self.assertEqual(provenance['time_edges'], [0.0, 1.0, 2.0])

    def test_training_coverage_respects_group_masks_and_ecm_only_labels(self):
        block = SimpleNamespace(transition_mode='drug',
            expanded_feature_mask=torch.tensor([[True, False], [False, True]]),
            feature_ids=torch.tensor([1, 2]), group_ids=torch.tensor([0, 1]))
        post = {'x': torch.zeros(2, 2), 'feature_ids': torch.tensor([1, 2]),
                'feature_mask': torch.tensor([[False, False], [True, True]]),
                'group_ids': torch.tensor([0, 1]),
                'physical_group_correspondence_declared': True,
                'paired_unit_correspondence_declared': True}
        first = SimpleNamespace(baseline=block, followup=post, ecm=None, ecm_followup=None)
        base_ecm = {'values': torch.ones(1, 2), 'mask': torch.tensor([[True, False]]),
                    'channel_names': ['ECM:A', 'ECM:B'], 'registration_declared': True}
        post_ecm = {'values': torch.ones(2, 2), 'mask': torch.tensor([[True, True], [False, True]]),
                    'channel_names': ['ECM:A', 'ECM:B'], 'registration_declared': True}
        second = SimpleNamespace(baseline=block, followup=None, ecm=base_ecm, ecm_followup=post_ecm)
        coverage = training._coverage([[first], [second]])
        self.assertEqual(coverage['trained_expression_feature_ids'], [2])
        self.assertEqual(coverage['trained_uncertainty_feature_ids'], [2])
        self.assertEqual(coverage['trained_ecm_channel_names'], ['ECM:A'])

    def test_training_figure_does_not_borrow_expression_from_other_condition(self):
        rows = [{'patient_id': 'a-patient', 'sample_id': 'a-baseline', 'condition_id': 0,
                 'transition_mode': 'drug', 'response': 1},
                {'patient_id': 'b-patient', 'sample_id': 'b-baseline', 'condition_id': 1,
                 'transition_mode': 'drug',
                 'post': {'path': 'b-post.npz', 'input_phase': 'post', 'unit': 'spot', 'sample_id': 'b-post'}}]
        manifest, registry, config, output, _ = self.fit_args(rows)
        np.savez(self.tmp_path / 'b-post.npz', x=np.ones((3, 3), dtype=np.float32),
                 feature_keys=np.array(['RNA:A', 'RNA:B', 'RNA:C']),
                 feature_mask=np.ones((3, 3), dtype=bool))
        training.run_fit(manifest, registry, config, output, device='cpu')
        svg = (output / 'virtual_prediction.svg').read_text(encoding='utf-8')
        self.assertIn('No supervised expression prediction', svg)
        self.assertNotIn('<circle ', svg)
        meta = json.loads((output / 'provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(meta['trained_conditions_by_task']['block:expression_mean'],
                         [{'transition_mode': 'drug', 'condition_id': 1}])
        self.assertEqual(meta['trained_conditions_by_task']['patient:response'],
                         [{'transition_mode': 'drug', 'condition_id': 0}])

    def test_first_bin_censor_does_not_count_as_training_supervision(self):
        manifest, registry, config, output, _ = self.fit_args([
            {'patient_id': 'p1', 'sample_id': 's1',
             'survival': {'endpoint': 'PFS', 'time': 0.5, 'event': False}}])
        with self.assertRaisesRegex(ValueError, 'no valid follow-up, response, or survival'):
            training.run_fit(manifest, registry, config, output, survival_edges=[0., 1., 2.], device='cpu')
        self.assertFalse(output.exists())

    def test_multiple_survival_endpoints_and_stage_metadata(self):
        rows = [{'patient_id': 'p1', 'sample_id': 's1', 'condition_id': 0,
                 'transition_mode': 'drug', 'response': 1,
                 'survival': [{'endpoint': 'PFS', 'time': 1.5, 'event': True},
                              {'endpoint': 'OS', 'time': 1.9, 'event': False}]},
                {'patient_id': 'p2', 'sample_id': 's2', 'response': 0,
                 'survival': {'endpoint': 'OS', 'time': 1.2, 'event': True}}]
        manifest, registry, config, output, _ = self.fit_args(rows)
        training.run_fit(manifest, registry, config, output, survival_edges=[0, 1, 2], device='cpu')
        provenance = json.loads((output / 'provenance.json').read_text(encoding='utf-8'))
        self.assertEqual([x['value'] for x in provenance['survival_endpoints']], ['OS', 'PFS'])
        self.assertEqual(provenance['trained_response_endpoints_by_stage'],
                         {'baseline': [0], 'conditional': [0]})
        self.assertEqual(provenance['trained_survival_endpoints_by_stage']['baseline'],
                         [{'type': 'string', 'value': 'OS'}])
        self.assertEqual(provenance['trained_survival_endpoints_by_stage']['conditional'],
                         [{'type': 'string', 'value': 'OS'}, {'type': 'string', 'value': 'PFS'}])

    def test_followup_is_target_not_forward_input(self):
        row = {'patient_id': 'p1', 'sample_id': 's1', 'condition_id': 0, 'transition_mode': 'drug',
            'post': {'path': 'post.npz', 'input_phase': 'post', 'unit': 'spot', 'sample_id': 'post1'}}
        manifest, registry, config, output, _ = self.fit_args([row])
        np.savez(self.tmp_path / 'post.npz', x=np.full((4, 3), 5., dtype=np.float32),
                 feature_keys=np.array(['RNA:A', 'RNA:B', 'RNA:C']), feature_mask=np.array([True, True, True]))
        baseline_forward = VirtualBCModel.forward_patient
        def inspect(model, blocks, *, ecms=None):
            blocks = list(blocks)
            assert all(b.metadata['input_phase'] == 'baseline' and not b.targets for b in blocks)
            assert all(not (b.x == 5).all() for b in blocks)
            return baseline_forward(model, blocks, ecms=ecms)
        with mock.patch.object(VirtualBCModel, 'forward_patient', inspect):
            result = training.run_fit(manifest, registry, config, output, device='cpu')
        self.assertIn('block:expression_mean', result['active_tasks'])
        self.assertFalse(any(task.startswith('patient:') for task in result['active_tasks']))

    def test_reject_conflicting_patient_or_split_declarations(self):
        rows = [{'patient_id': 'p1', 'sample_id': 's1', 'response': 1},
                {'patient_id': 'p1', 'sample_id': 's2', 'response': 0}]
        manifest, registry, config, output, _ = self.fit_args(rows)
        with self.assertRaisesRegex(ValueError, 'patient records disagree'):
            training.run_fit(manifest, registry, config, output, device='cpu')
        self.assertFalse(output.exists())

    def test_output_refuses_files_directories_and_dangling_symlinks(self):
        existing = self.tmp_path / 'existing'
        existing.mkdir()
        marker = existing / 'preserve.txt'
        marker.write_text('preserve', encoding='utf-8')
        for path in (existing, marker):
            with self.assertRaises(FileExistsError):
                training.run_demo(path, steps=1)
        dangling = self.tmp_path / 'dangling'
        dangling.symlink_to(self.tmp_path / 'missing')
        with self.assertRaises(FileExistsError):
            training.run_demo(dangling, steps=1)
        self.assertEqual(marker.read_text(encoding='utf-8'), 'preserve')

    def test_strict_config_and_registry_binding(self):
        manifest, registry, config, output, _ = self.fit_args([{'patient_id': 'p1', 'sample_id': 's1', 'response': 1}])
        valid = json.loads(config.read_text(encoding='utf-8'))
        changes = ({'u_dim': True}, {'use_pi_branch': 1}, {'extra': 3},
                   {'n_features': 999}, {'feature_registry_sha256': '0' * 64})
        for index, change in enumerate(changes):
            bad_path = self.tmp_path / f'bad-config-{index}.json'
            bad_path.write_text(json.dumps(dict(valid, **change)), encoding='utf-8')
            with self.assertRaises(ValueError):
                training.run_fit(manifest, registry, bad_path, output, device='cpu')
            self.assertFalse(output.exists())
        duplicate = self.tmp_path / 'duplicate-config.json'
        duplicate.write_text('{"n_features": 3, "n_features": 3}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            training.run_fit(manifest, registry, duplicate, output, device='cpu')

    def test_fit_cli_with_real_manifest_and_survival_edges(self):
        rows = [{'patient_id': 'p1', 'sample_id': 's1', 'response': 1,
                 'survival': {'endpoint': 'PFS', 'time': 1.5, 'event': 1}}]
        manifest, registry, config, output, _ = self.fit_args(rows)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
        root = Path(__file__).resolve().parents[1]
        env['PYTHONPATH'] = str(root / 'src')
        cmd = [sys.executable, '-m', 'bc_model.virtual_cli', 'fit', '--manifest', str(manifest),
               '--registry', str(registry), '--config', str(config), '--output', str(output),
               '--epochs', '1', '--survival-edges', '0,1,2', '--device', 'cpu']
        result = subprocess.run(cmd, env=env, cwd=root, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('NOT CLINICAL', result.stdout)
        history = json.loads((output / 'history.json').read_text(encoding='utf-8'))
        self.assertIn('patient:survival', history['rounds'][-1]['active_tasks'])
        self.assertIn('patient:response', history['rounds'][-1]['active_tasks'])

    def test_fit_registered_ecm_binds_training_channels(self):
        row = {'patient_id': 'p1', 'sample_id': 's1', 'response': 1,
               'condition_id': 0, 'transition_mode': 'drug',
               'ecm': {'path': 'ecm.npz', 'registration_declared': True,
                       'input_phase': 'baseline', 'patient_id': 'p1', 'anchor_sample_id': 's1',
                       'source_sample_id': 'ecm-source-1', 'channel_names': ['a', 'b']}}
        manifest, registry, config, output, _ = self.fit_args([row])
        np.savez(self.tmp_path / 'ecm.npz', values=np.array([[1., 2.], [3., 4.]], dtype=np.float32),
                 mask=np.ones((2, 2), dtype=bool),
                 positions=np.array([[0., 0.], [1., 0.]], dtype=np.float32),
                 group_ids=np.array([0, 0], dtype=np.int64), anchor_indices=np.array([0, 1], dtype=np.int64),
                 channel_names=np.array(['a', 'b']))
        result = training.run_fit(manifest, registry, config, output, n_ecm_features=2, device='cpu')
        self.assertIn('patient:response', result['active_tasks'])
        provenance = json.loads((output / 'provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(provenance['ecm_channel_names'], ['a', 'b'])
        self.assertEqual(provenance['n_ecm_features'], 2)

    def test_pure_prediction_never_accesses_labels_or_followup(self):
        from bc_model.data.synthetic import make_synthetic
        from bc_model.schemas import ModelConfig
        block = make_synthetic(ModelConfig(n_features=4), seed=1, n_units=2,
                               n_post=2, patient_id='explicit-patient')
        class BaselineOnlyRecord:
            patient_id = 'explicit-patient'
            baseline = block
            ecm = None
            @property
            def followup(self):
                raise AssertionError('prediction accessed post-treatment measurement')
            @property
            def response(self):
                raise AssertionError('prediction accessed response')
            @property
            def survival(self):
                raise AssertionError('prediction accessed survival')
        class FakeModel:
            def forward_patient(self, blocks, *, ecms):
                assert all(not b.targets and not b.target_masks for b in blocks)
                return {'patient_id': 'explicit-patient', 'blocks': [{}]}
        output, _ = training._predict_patient(FakeModel(), [BaselineOnlyRecord()])
        self.assertEqual(output['patient_id'], 'explicit-patient')

    def test_unknown_treatment_is_not_relabelled_as_control(self):
        manifest, registry, config, output, _ = self.fit_args([{'patient_id': 'p1', 'sample_id': 's1', 'response': 1}])
        original = VirtualBCModel.forward_patient
        def check(model, blocks, *, ecms=None):
            blocks = list(blocks)
            assert all(b.condition_id == -1 and b.transition_mode == 'disabled' for b in blocks)
            return original(model, blocks, ecms=ecms)
        with mock.patch.object(VirtualBCModel, 'forward_patient', check):
            training.run_fit(manifest, registry, config, output, device='cpu')


if __name__ == '__main__':
    unittest.main()
