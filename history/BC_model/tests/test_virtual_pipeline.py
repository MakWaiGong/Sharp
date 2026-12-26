"""Integration boundaries for opt-in virtual tissue predictions.

All observations and targets below are artificial; these tests are not
biological, clinical, or causal validation.
"""
import unittest
from dataclasses import replace

import torch

from bc_model.data.synthetic import make_synthetic
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig
from bc_model.virtual_pipeline import VirtualBCModel


torch.set_num_threads(2)


class VirtualPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)
        self.config = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3,
                                  d_model=8, n_regions=3, n_layers_base=1,
                                  n_layers_transition=1, n_programs=3,
                                  n_spatial_stats=2, n_distribution_points=5,
                                  n_comm=2, u_dim=4, dropout=0.)
        self.block = make_synthetic(self.config, seed=3, n_units=9,
                                    patient_id='synthetic-patient')
        self.block = replace(self.block, metadata={**self.block.metadata,
                                                   'spatial_unit': 'cell'})
        self.model = VirtualBCModel(self.config, n_ecm_features=2,
                                    ecm_channel_names=['example_channel_1', 'example_channel_2'],
                                    survival_time_edges=[0., 1., 3.],
                                    n_survival_endpoints=2,
                                    allow_cell_geometry=True).eval()

    def make_ecm(self):
        pos = self.block.pos[:4].clone()
        values = torch.tensor([[1., 2.], [0., float('nan')],
                               [2., 3.], [1., 0.]], requires_grad=True)
        return {'values': values,
                'mask': torch.tensor([[True, True], [True, False],
                                      [True, True], [True, True]]),
                'positions': pos,
                'group_ids': torch.zeros(4, dtype=torch.long),
                'anchor_indices': torch.tensor([0, 1, 2, 3], dtype=torch.long),
                'channel_names': ['example_channel_1', 'example_channel_2'],
                'registration_declared': True,
                'input_phase': 'baseline',
                'patient_id': self.block.patient_id,
                'anchor_sample_id': self.block.sample_id,
                'source_sample_id': 'synthetic-ecm-source'}

    def test_conditional_cell_outputs_and_survival(self):
        result = self.model(self.block, ecm=self.make_ecm())
        vt = result['virtual_tissue']
        self.assertEqual(tuple(vt['expression'].shape), (9, 12))
        self.assertEqual(tuple(vt['expression_mask'].shape), (9, 12))
        self.assertEqual(tuple(vt['predicted_position'].shape), (9, 2))
        self.assertIsNotNone(result['ecm'])
        self.assertEqual(tuple(result['survival']['survival'].shape), (2, 2))
        self.assertTrue(torch.isfinite(vt['expression']).all())
        self.assertTrue(torch.isfinite(result['survival']['survival']).all())
        self.assertTrue((result['survival']['survival'][:, 1] <=
                         result['survival']['survival'][:, 0]).all())

    def test_spot_and_no_spatial_data_never_generate_cell_positions(self):
        spot = replace(self.block, metadata={**self.block.metadata, 'spatial_unit': 'spot'})
        out = self.model(spot)
        self.assertIsNone(out['virtual_tissue']['predicted_position'])
        self.assertIsNone(out['virtual_tissue']['presence_logit'])
        missing = replace(self.block, pos=None)
        out = self.model(missing)
        self.assertIsNone(out['virtual_tissue']['predicted_position'])
        self.assertIsNone(out['region_probs'])

    def test_disabled_condition_has_no_invented_future_state(self):
        block = replace(self.block, transition_mode='disabled', condition_id=-1)
        out = self.model(block)
        self.assertIsNone(out['conditional'])
        self.assertIsNone(out['virtual_tissue'])
        self.assertIsNone(out['ecm'])
        self.assertIsNotNone(out['survival'])

    def test_type_vocabulary_is_bound_to_inputs_and_checkpoints(self):
        names = ['synthetic_A', 'synthetic_B', 'synthetic_C']
        model = VirtualBCModel(self.config, cell_type_names=names).eval()
        with self.assertRaisesRegex(ValueError, 'cell_type_names'):
            model(self.block)
        block = replace(self.block, metadata={**self.block.metadata, 'cell_type_names': names})
        result = model(block)
        self.assertEqual(result['virtual_tissue']['cell_type_names'], tuple(names))
        wrong = VirtualBCModel(self.config, cell_type_names=list(reversed(names)))
        with self.assertRaisesRegex(RuntimeError, 'contract'):
            wrong.load_state_dict(model.state_dict())

    def test_mutating_model_config_after_construction_is_rejected(self):
        config = replace(self.config)
        model = VirtualBCModel(config)
        config.k_neighbors = 0
        with self.assertRaisesRegex(RuntimeError, 'configuration changed'):
            model(self.block)

    def test_condition_and_boolean_types_are_explicit(self):
        for name, value in [('horizon_known', '0'), ('density_enabled', 'False'),
                            ('condition_id', 1.0), ('endpoint_id', True),
                            ('assay_id', False), ('unit_id', 0.0)]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    self.model(replace(self.block, **{name: value}))

    def test_unknown_or_post_input_phase_is_refused(self):
        for phase in ('unknown', 'post', None):
            with self.subTest(phase=phase):
                block = replace(self.block, metadata={**self.block.metadata, 'input_phase': phase})
                with self.assertRaisesRegex(ValueError, 'baseline'):
                    self.model(block)

    def test_unregistered_ecm_is_completely_bypassed(self):
        empty = self.model(self.block)
        ignored = self.model(self.block, ecm={'registration_declared': False})
        self.assertIsNone(ignored['ecm'])
        torch.testing.assert_close(empty['baseline'].z, ignored['baseline'].z, rtol=0, atol=0)
        torch.testing.assert_close(empty['virtual_tissue']['expression'],
                                   ignored['virtual_tissue']['expression'], rtol=0, atol=0)

    def test_masked_ecm_nan_does_not_change_outputs(self):
        first = self.make_ecm()
        second = dict(first)
        second['values'] = first['values'].detach().clone()
        second['values'][1, 1] = 99999.
        a, b = self.model(self.block, ecm=first), self.model(self.block, ecm=second)
        torch.testing.assert_close(a['baseline'].z, b['baseline'].z, rtol=0, atol=0)
        torch.testing.assert_close(a['virtual_tissue']['expression'],
                                   b['virtual_tissue']['expression'], rtol=0, atol=0)
        self.assertEqual(a['ecm']['mask'][1, 1].item(), False)

    def test_ecm_anchor_crossing_groups_is_rejected(self):
        groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])
        block = replace(self.block, group_ids=groups)
        ecm = self.make_ecm()
        ecm['group_ids'] = torch.tensor([0, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, 'same physical group'):
            self.model(block, ecm=ecm)

    def test_ecm_embedding_has_valid_gradient_and_masked_input_zero_gradient(self):
        ecm = self.make_ecm()
        out = self.model(self.block, ecm=ecm)
        loss = out['virtual_tissue']['expression'].square().mean()
        loss = loss + out['baseline'].z.square().mean()
        loss.backward()
        grad = ecm['values'].grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(grad[1, 1].item(), 0.)
        self.assertIsNotNone(self.model.ecm_encoder[0].weight.grad)
        self.assertGreater(self.model.ecm_encoder[0].weight.grad.abs().sum().item(), 0.)

    def test_condition_changes_do_not_change_baseline(self):
        a = self.model(self.block, ecm=self.make_ecm())['baseline'].z
        other = replace(self.block, condition_id=1, horizon=2., horizon_known=True)
        b = self.model(other, ecm=self.make_ecm())['baseline'].z
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_targets_do_not_feed_predictions(self):
        a = self.model(self.block)
        targets = {key: value.clone() for key, value in self.block.targets.items()}
        targets['response'] = 1. - targets['response']
        targets['post_programs'] = targets['post_programs'] + 1000.
        altered = replace(self.block, targets=targets)
        b = self.model(altered)
        torch.testing.assert_close(a['virtual_tissue']['expression'],
                                   b['virtual_tissue']['expression'], rtol=0, atol=0)
        torch.testing.assert_close(a['survival']['hazard_logits'],
                                   b['survival']['hazard_logits'], rtol=0, atol=0)
        torch.testing.assert_close(a['response_logit'], b['response_logit'], rtol=0, atol=0)

    def test_ecm_phase_patient_and_channel_order_are_enforced(self):
        for field, value in [('input_phase', 'post'), ('patient_id', 'other'),
                             ('anchor_sample_id', 'wrong'), ('source_sample_id', 'unknown'),
                             ('channel_names', ['example_channel_2', 'example_channel_1'])]:
            with self.subTest(field=field):
                ecm = self.make_ecm()
                ecm[field] = value
                with self.assertRaises(ValueError):
                    self.model(self.block, ecm=ecm)
        with self.assertRaisesRegex(ValueError, 'ecm_channel_names'):
            VirtualBCModel(self.config, n_ecm_features=2)

    def test_mixed_precision_is_rejected_at_both_entrypoints(self):
        bad = replace(self.block, x=self.block.x.double())
        with self.assertRaisesRegex(ValueError, 'dtype'):
            self.model(bad)
        with self.assertRaisesRegex(ValueError, 'dtype'):
            self.model.forward_patient([bad])
        ecm = self.make_ecm()
        ecm['values'] = ecm['values'].double()
        with self.assertRaisesRegex(ValueError, 'dtype'):
            self.model(self.block, ecm=ecm)

    def test_checkpoint_rejects_different_ecm_order_and_survival_bins(self):
        state = self.model.state_dict()
        same = VirtualBCModel(self.config, n_ecm_features=2,
                              ecm_channel_names=['example_channel_1', 'example_channel_2'],
                              survival_time_edges=[0., 1., 3.], n_survival_endpoints=2,
                              allow_cell_geometry=True)
        same.load_state_dict(state, strict=True)
        reversed_channels = VirtualBCModel(self.config, n_ecm_features=2,
                              ecm_channel_names=['example_channel_2', 'example_channel_1'],
                              survival_time_edges=[0., 1., 3.], n_survival_endpoints=2,
                              allow_cell_geometry=True)
        with self.assertRaisesRegex(RuntimeError, 'contract'):
            reversed_channels.load_state_dict(state, strict=True)
        other_bins = VirtualBCModel(self.config, n_ecm_features=2,
                              ecm_channel_names=['example_channel_1', 'example_channel_2'],
                              survival_time_edges=[0., 2., 3.], n_survival_endpoints=2,
                              allow_cell_geometry=True)
        with self.assertRaisesRegex(RuntimeError, 'contract'):
            other_bins.load_state_dict(state, strict=True)
        other_config = VirtualBCModel(replace(self.config, k_neighbors=0), n_ecm_features=2,
                              ecm_channel_names=['example_channel_1', 'example_channel_2'],
                              survival_time_edges=[0., 1., 3.], n_survival_endpoints=2,
                              allow_cell_geometry=True)
        with self.assertRaisesRegex(RuntimeError, 'contract'):
            other_config.load_state_dict(state, strict=True)
        tampered = dict(state)
        tampered['survival_head._time_edges_bits'] = torch.tensor([0., 2., 10.], dtype=torch.float64).view(torch.int64)
        original = same.core.backbone.encoder.feature_embedding.weight.detach().clone()
        with self.assertRaisesRegex(RuntimeError, 'time edges'):
            same.load_state_dict(tampered, strict=True)
        torch.testing.assert_close(original, same.core.backbone.encoder.feature_embedding.weight)

    def test_survival_endpoint_names_are_part_of_checkpoint_contract(self):
        names = [{'type': 'string', 'value': 'OS'}, {'type': 'string', 'value': 'PFS'}]
        model = VirtualBCModel(self.config, survival_time_edges=[0., 1., 3.],
                               survival_endpoint_names=names)
        other = VirtualBCModel(self.config, survival_time_edges=[0., 1., 3.],
                               survival_endpoint_names=list(reversed(names)))
        with self.assertRaisesRegex(RuntimeError, 'contract'):
            other.load_state_dict(model.state_dict())

    def test_extreme_finite_inputs_do_not_return_nan_outputs(self):
        no_survival = VirtualBCModel(self.config)
        extreme = replace(self.block, x=torch.full_like(self.block.x, torch.finfo(torch.float32).max),
                          transition_mode='disabled', condition_id=-1)
        with self.assertRaises((ValueError, FloatingPointError)):
            no_survival(extreme)
        with self.assertRaises((ValueError, FloatingPointError)):
            no_survival.forward_patient([extreme])

    def test_registered_ecm_cpu_autocast_keeps_valid_context_dtype(self):
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            result = self.model(self.block, ecm=self.make_ecm())
        self.assertTrue(torch.isfinite(result['baseline'].z).all())
        self.assertTrue(torch.isfinite(result['virtual_tissue']['expression']).all())

    def test_single_region_ecm_still_affects_baseline_representation(self):
        config = replace(self.config, n_regions=1, u_dim=0)
        block = make_synthetic(config, seed=3, n_units=9, patient_id='synthetic-patient')
        block = replace(block, metadata={**block.metadata, 'spatial_unit': 'cell'})
        model = VirtualBCModel(config, n_ecm_features=2,
                               ecm_channel_names=['example_channel_1', 'example_channel_2']).eval()
        ecm = self.make_ecm()
        ecm['anchor_sample_id'] = block.sample_id
        ordinary = model(block)['baseline'].z
        conditioned = model(block, ecm=ecm)['baseline'].z
        self.assertGreater((ordinary - conditioned).abs().max().item(), 1e-7)
        self.assertTrue(torch.autograd.grad(conditioned.square().sum(), ecm['values'])[0].isfinite().all())

    def test_patient_aggregation_and_identity_checks(self):
        second = make_synthetic(self.config, seed=4, n_units=8,
                                patient_id='synthetic-patient')
        second = replace(second, metadata={**second.metadata, 'spatial_unit': 'cell'})
        with self.assertRaisesRegex(ValueError, 'registry'):
            self.model.forward_patient([self.block, second])
        keys = [f'RNA:SYNTHETIC_{i:02d}' for i in range(self.config.n_features)]
        registry = FeatureRegistry.from_training_keys(keys, reference_version='synthetic-only')
        cfg = replace(self.config, feature_registry_sha256=registry.sha256)
        def bound(block):
            return replace(block, metadata={**block.metadata, 'feature_index_scope': 'frozen_train_registry',
                'registry_sha256': registry.sha256, 'registry_n_features': registry.n_features,
                'selected_canonical_keys': keys})
        first, second = bound(self.block), bound(second)
        model = VirtualBCModel(cfg, registry, n_ecm_features=2,
                              ecm_channel_names=['example_channel_1', 'example_channel_2'],
                              survival_time_edges=[0., 1., 3.], allow_cell_geometry=True).eval()
        patient = model.forward_patient([first, second])
        self.assertEqual(len(patient['blocks']), 2)
        self.assertEqual(tuple(patient['response_logit'].shape), ())
        self.assertEqual(tuple(patient['survival']['survival'].shape), (2, 2))
        self.assertEqual(patient['aggregation'], 'equal_block_mean')
        with self.assertRaisesRegex(ValueError, 'patient'):
            model.forward_patient([first, replace(second, patient_id='other')])
        with self.assertRaisesRegex(ValueError, 'patient_id'):
            model.forward_patient([replace(first, patient_id='patient')])
        with self.assertRaisesRegex(ValueError, 'sample_id'):
            model.forward_patient([replace(first, sample_id=None)])
        with self.assertRaisesRegex(ValueError, 'sample_id'):
            model.forward_patient([first, first])
        with self.assertRaisesRegex(ValueError, 'one-to-one'):
            model.forward_patient([first, second], ecms=[None])


if __name__ == '__main__':
    unittest.main()
