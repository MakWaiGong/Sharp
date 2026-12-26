"""Synthetic-only tests: no clinical or biological validation."""
from dataclasses import replace
import copy
import json
import unittest
from unittest.mock import patch

import torch
from staig.model import STAIGNet
from bc_model.data.synthetic import make_synthetic
from bc_model.schemas import ModelConfig
from bc_model.staig_context import STAIGContext
from bc_model.staig_preprocessing import STAIGPreprocessor
from bc_model.staig_virtual_bridge import STAIGVirtualBCModel
from bc_model.staig_training import train_patient_step, validate_patient_step
from bc_model.virtual_training import _Record


torch.set_num_threads(2)


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        cfg = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3,
                          d_model=8, n_regions=3, n_layers_base=1,
                          n_layers_transition=1, n_programs=3, n_spatial_stats=2,
                          n_distribution_points=5, n_comm=2, u_dim=4, dropout=0.)
        block = make_synthetic(cfg, seed=3, n_units=9, patient_id='synthetic-patient')
        names = [f'RNA:G{i}' for i in range(12)]
        block = replace(block, feature_mask=torch.ones_like(block.feature_mask, dtype=torch.bool),
                        metadata={**block.metadata, 'input_phase': 'baseline',
                                  'spatial_unit': 'cell', 'selected_canonical_keys': names,
                                  'staig_input_layer': 'synthetic-layer',
                                  'unit_ids': [f'synthetic-cell-{i}' for i in range(block.n_obs)]})
        self.model = STAIGVirtualBCModel(cfg, survival_time_edges=[0., 1., 3.], allow_cell_geometry=True)
        unit_ids = block.metadata['unit_ids']
        ids = [json.dumps([block.patient_id, block.sample_id, u], ensure_ascii=False, separators=(',', ':')) for u in unit_ids]
        self.preprocessor = STAIGPreprocessor.fit_train(block.x[:, :3].numpy(), feature_names=names[:3],
                            sample_ids=ids, group_ids=[block.patient_id] * block.n_obs, layer='synthetic-layer')
        # Random initialization is deliberate here: only testing mechanics, not a fitted model.
        self.adapter = STAIGContext(STAIGNet(3, hidden_dim=4, proj_dim=4), names[:3],
                                    self.preprocessor.preprocessing_id, cfg.d_model, n_neighbors=1)
        self.record = _Record(block.patient_id, block.sample_id, block, response=1.)
        self.optimizer = torch.optim.SGD(list(self.model.parameters()) + list(self.adapter.parameters()), lr=.05)

    def test_joint_gradient_and_validation_immutable(self):
        before_model = copy.deepcopy(self.model.state_dict())
        before_adapter = copy.deepcopy(self.adapter.state_dict())
        result = train_patient_step(self.model, self.adapter, self.preprocessor, [self.record], self.optimizer)
        self.assertTrue(torch.isfinite(result['loss']))
        self.assertIn('patient:response', result['active_tasks'])
        self.assertTrue(any(not torch.equal(v, before_model[k]) for k, v in self.model.state_dict().items() if isinstance(v, torch.Tensor)))
        self.assertFalse(torch.equal(self.adapter.projection.weight, before_adapter['projection.weight']))
        self.assertFalse(torch.equal(self.adapter.net.encoder.layers[0].weight, before_adapter['net.encoder.layers.0.weight']))
        self.assertGreater(float(self.adapter.projection.weight.grad.abs().sum()), 0.)
        model_state, adapter_state = copy.deepcopy(self.model.state_dict()), copy.deepcopy(self.adapter.state_dict())
        optim_state = copy.deepcopy(self.optimizer.state_dict())
        self.model.train(); self.adapter.train()
        original_forward = self.model.forward_patient
        def eval_forward(*args, **kwargs):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(all(not m.training for m in self.model.modules()))
            self.assertTrue(all(not m.training for m in self.adapter.modules()))
            self.assertTrue(all(not b.targets and not b.target_masks for b in args[0]))
            return original_forward(*args, **kwargs)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            validate_patient_step(self.model, self.adapter, self.preprocessor, [self.record])
        dirty = replace(self.record.baseline, patient_id='held-out-patient', targets={'not_input': torch.tensor(42.)},
                        target_masks={'not_input': torch.tensor(True)})
        with patch.object(self.optimizer, 'step', side_effect=AssertionError('optimizer invoked')), \
             patch.object(self.model, 'forward_patient', side_effect=eval_forward):
            validation = validate_patient_step(self.model, self.adapter, self.preprocessor, [replace(self.record, patient_id='held-out-patient', baseline=dirty)])
        self.assertTrue(torch.isfinite(validation['loss']))
        self.assertFalse(validation['loss'].requires_grad)
        self.assertTrue(self.model.training and self.adapter.training)
        self.assertEqual(optim_state, self.optimizer.state_dict())
        for k, v in self.model.state_dict().items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, model_state[k], rtol=0, atol=0)
            else:
                self.assertEqual(v, model_state[k])
        for k, v in self.adapter.state_dict().items():
            torch.testing.assert_close(v, adapter_state[k], rtol=0, atol=0)

    def test_no_supervision_and_no_coordinates(self):
        absent = replace(self.record, response=None)
        with self.assertRaisesRegex(ValueError, 'no supervised'):
            train_patient_step(self.model, self.adapter, self.preprocessor, [absent], self.optimizer)
        block = replace(self.record.baseline, pos=None)
        record = replace(self.record, baseline=block)
        with patch.object(self.adapter, 'training_context', side_effect=AssertionError('graph called')):
            result = train_patient_step(self.model, self.adapter, self.preprocessor, [record], self.optimizer)
        self.assertIn('patient:response', result['active_tasks'])
        with patch.object(self.adapter, 'infer', side_effect=AssertionError('graph called')):
            result = validate_patient_step(self.model, self.adapter, self.preprocessor, [record])
        self.assertTrue(torch.isfinite(result['loss']))
        self.assertFalse(bool(self.adapter._trained))

    def test_identity_and_feature_contract(self):
        other = replace(self.record, patient_id='other')
        with self.assertRaisesRegex(ValueError, 'identities'):
            train_patient_step(self.model, self.adapter, self.preprocessor, [self.record, other], self.optimizer)
        block = replace(self.record.baseline, metadata={**self.record.baseline.metadata,
                                                       'staig_input_layer': 'wrong'})
        with self.assertRaisesRegex(ValueError, 'layer'):
            train_patient_step(self.model, self.adapter, self.preprocessor, [replace(self.record, baseline=block)], self.optimizer)
        for invalid in (None, ['cell'] * self.record.baseline.n_obs, ['only-one']):
            with self.subTest(unit_ids=invalid), self.assertRaisesRegex(ValueError, 'unit_ids'):
                metadata = {**self.record.baseline.metadata, 'unit_ids': invalid}
                bad = replace(self.record.baseline, metadata=metadata)
                train_patient_step(self.model, self.adapter, self.preprocessor, [replace(self.record, baseline=bad)], self.optimizer)
        with self.assertRaisesRegex(ValueError, 'optimizer'):
            train_patient_step(self.model, self.adapter, self.preprocessor, [self.record], torch.optim.SGD(self.model.parameters(), lr=.1))


if __name__ == '__main__':
    unittest.main()
