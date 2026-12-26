"""Synthetic tests for the non-training smoke runner; no source data are read."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('three_task_forward_smoke', ROOT / 'tools' / 'three_task_forward_smoke.py')
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


class ForwardSmokeTests(unittest.TestCase):
    def block(self, *, phase='baseline', pos=True, condition=None):
        return smoke.make_block(np.array([[0., 1., 2.], [1., 0., 3.], [2., 2., 0.], [0., 1., 0.]]),
            np.array(['RNA:fixture:A', 'RNA:fixture:B', 'RNA:fixture:C']),
            np.ones(3, dtype=bool), sample='fixture_sample', patient='fixture_patient',
            phase=phase, unit='spot' if pos else 'roi',
            pos=np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]) if pos else None,
            condition_name=condition)

    def test_spatial_forward_without_biological_priors_or_known_phase(self):
        torch.set_num_threads(1)
        block = self.block(phase='unknown')
        config = smoke.make_config(3)
        model = smoke.BCModel(config)
        result, guard = smoke.guarded_forward(model, lambda: model(block))
        self.assertEqual(result['region_probs'].shape, (4, 4))
        self.assertIsNone(result['baseline'].h)
        self.assertIsNone(result['conditional'])
        self.assertFalse(config.use_pi_branch)
        self.assertTrue(guard['state_unchanged'])
        self.assertEqual(guard['optimizer_steps'], 0)
        self.assertEqual(block.metadata['input_phase'], 'unknown')
        self.assertEqual(block.targets, {})
        self.assertIsNone(block.pi_prior)
        self.assertIsNone(block.lr_prior)

    def test_unknown_phase_cannot_be_used_for_patient_response(self):
        block = self.block(phase='unknown')
        model = smoke.BCModel(smoke.make_config(3))
        with self.assertRaisesRegex(ValueError, 'baseline'):
            smoke.guarded_forward(model, lambda: model.forward_patient([block]))

    def test_patient_response_is_one_scalar_and_no_treatment_is_invented(self):
        block = self.block()
        model = smoke.BCModel(smoke.make_config(3))
        result, guard = smoke.guarded_forward(model, lambda: model.forward_patient([block]))
        self.assertEqual(result['response_logit'].shape, torch.Size([]))
        self.assertIsNone(result['blocks'][0]['conditional'])
        self.assertEqual(block.condition_id, -1)
        self.assertTrue(guard['state_unchanged'])

    def test_nonspatial_conditional_virtual_forward_has_no_fake_geometry(self):
        block = self.block(pos=False, condition='fixture_condition_not_a_real_drug')
        model = smoke.VirtualBCModel(smoke.make_config(3), condition_names=['fixture_condition_not_a_real_drug'])
        result, guard = smoke.guarded_forward(model, lambda: model(block))
        self.assertEqual(result['virtual_tissue']['expression'].shape, (4, 3))
        self.assertIsNone(result['region_probs'])
        self.assertIsNone(result['post_spatial'])
        self.assertIsNone(result['communication_delta'])
        self.assertIsNone(result['virtual_tissue']['predicted_position'])
        self.assertTrue(guard['state_unchanged'])

    def test_phase_parser_uses_actual_source_prefixes(self):
        pre, post = smoke.parse_b_phases(np.array(['Pre-treatment, ROI 001', 'Tepotinib-treated, ROI 001']))
        self.assertEqual(pre.tolist(), [0])
        self.assertEqual(post.tolist(), [1])
        with self.assertRaises(ValueError):
            smoke.parse_b_phases(np.array(['Pre-treatment, ROI 001', 'Post-treatment, ROI 001']))

    def test_duplicate_feature_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            smoke.make_block(np.ones((2, 2)), ['RNA:A', 'RNA:A'], [True, True],
                             sample='fixture_sample', patient='fixture_patient', phase='baseline', unit='roi')

    def test_measured_zero_is_not_missing(self):
        block = smoke.make_block(np.zeros((2, 2)), ['RNA:A', 'RNA:B'], [True, True],
                                  sample='fixture_sample', patient='fixture_patient', phase='baseline', unit='roi')
        self.assertTrue(bool(block.feature_mask.all()))
        with self.assertRaises(ValueError):
            smoke.make_block(np.zeros((2, 2)), ['RNA:A', 'RNA:B'], [False, False],
                             sample='fixture_sample', patient='fixture_patient', phase='baseline', unit='roi')

    def test_guard_detects_parameter_mutation(self):
        model = torch.nn.Linear(2, 2)
        def mutate():
            model.weight.add_(1)
            return torch.zeros(1)
        with self.assertRaisesRegex(AssertionError, 'changed'):
            smoke.guarded_forward(model, mutate)

    def test_existing_output_is_rejected_before_real_sources_are_opened(self):
        path = Path(tempfile.mkdtemp(prefix='bc-forward-smoke-existing-'))
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'tools' / 'three_task_forward_smoke.py'),
                                 '--output', str(path)], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        self.assertIn('new directory', result.stderr)
        self.assertEqual(list(path.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
