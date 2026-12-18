"""Synthetic-only bridge contract tests; not biological or clinical validation."""
from dataclasses import replace

import unittest
import torch

from bc_model.data.synthetic import make_synthetic
from bc_model.schemas import ModelConfig
from bc_model.staig_virtual_bridge import STAIGVirtualBCModel
from bc_model.virtual_pipeline import VirtualBCModel


torch.set_num_threads(2)


def setup_model():
    torch.manual_seed(100)
    config = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3,
                         d_model=8, n_regions=3, n_layers_base=1,
                         n_layers_transition=1, n_programs=3, n_spatial_stats=2,
                         n_distribution_points=5, n_comm=2, u_dim=4, dropout=0.)
    block = make_synthetic(config, seed=3, n_units=9, patient_id='synthetic-patient')
    block = replace(block, metadata={**block.metadata, 'spatial_unit': 'cell'})
    kwargs = dict(n_ecm_features=2, ecm_channel_names=['a', 'b'],
                  survival_time_edges=[0., 1., 3.], allow_cell_geometry=True)
    parent = VirtualBCModel(config, **kwargs).eval()
    bridge = STAIGVirtualBCModel(config, **kwargs).eval()
    bridge.load_state_dict(parent.state_dict())
    ecm = {'values': torch.tensor([[1., 2.], [0., float('nan')], [2., 3.]]),
           'mask': torch.tensor([[True, True], [True, False], [True, True]]),
           'positions': block.pos[:3].clone(), 'group_ids': torch.zeros(3, dtype=torch.long),
           'anchor_indices': torch.arange(3), 'channel_names': ['a', 'b'],
           'registration_declared': True, 'input_phase': 'baseline',
           'patient_id': block.patient_id, 'anchor_sample_id': block.sample_id,
           'source_sample_id': 'synthetic-source'}
    return parent, bridge, block, ecm


def same(a, b):
    torch.testing.assert_close(a['baseline'].z, b['baseline'].z, rtol=0, atol=0)
    torch.testing.assert_close(a['virtual_tissue']['expression'], b['virtual_tissue']['expression'], rtol=0, atol=0)
    torch.testing.assert_close(a['survival']['hazard_logits'], b['survival']['hazard_logits'], rtol=0, atol=0)


def check_absent_and_zero_equivalent_preserving_ecm(setup_model):
    parent, bridge, block, ecm = setup_model
    zero = torch.zeros((block.x.shape[0], parent.config.d_model))
    for item in (None, ecm, {'registration_declared': False}):
        original = parent(block, ecm=item)
        for context in (None, zero):
            out = bridge(block, ecm=item, unit_context=context)
            same(original, out)
            assert (original['ecm'] is None) == (out['ecm'] is None)
            if out['ecm'] is not None:
                torch.testing.assert_close(original['ecm']['values'], out['ecm']['values'], equal_nan=True)
                assert out['ecm']['registration_source'] == 'caller_declared_not_independently_verified'


def check_context_is_summed_with_ecm_and_backpropagates(setup_model):
    _, bridge, block, ecm = setup_model
    context = torch.randn(block.x.shape[0], bridge.config.d_model, requires_grad=True)
    _, clean, ecm_context = VirtualBCModel._augment_ecm(bridge, block, ecm)
    captured = []
    def capture(module, args, kwargs):
        captured.append(kwargs['unit_context'])
    handle = bridge.core.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        result = bridge(block, ecm=ecm, unit_context=context)
    finally:
        handle.remove()
    torch.testing.assert_close(captured[0], ecm_context + context)
    assert clean is not None and result['ecm'] is not None
    result['baseline'].z.square().mean().backward()
    assert context.grad is not None and torch.isfinite(context.grad).all()
    assert context.grad.abs().sum() > 0


def check_patient_path_and_restrictions(setup_model):
    parent, bridge, block, ecm = setup_model
    zeros = torch.zeros((block.x.shape[0], bridge.config.d_model))
    original = parent.forward_patient([block], ecms=[ecm])
    output = bridge.forward_patient(iter([block]), ecms=iter([ecm]), unit_contexts=iter([zeros]))
    same({**original['blocks'][0], 'survival': original['survival']}, {**output['blocks'][0], 'survival': output['survival']})
    torch.testing.assert_close(original['survival']['hazard_logits'], output['survival']['hazard_logits'], rtol=0, atol=0)
    assert output['blocks'][0]['ecm'] is not None
    for blocks, contexts, match in [([block], [], 'one-to-one'),
                                    ([block, block], [zeros, zeros], 'sample_id'),
                                    ([replace(block, patient_id='patient')], [zeros], 'patient_id')]:
        with unittest.TestCase().assertRaisesRegex(ValueError, match):
            bridge.forward_patient(blocks, unit_contexts=contexts)
    other = replace(block, sample_id='another-synthetic-sample')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'registry'):
        bridge.forward_patient([block, other], unit_contexts=[zeros, zeros])


def check_no_coordinates_rejected_only_with_context(setup_model):
    parent, bridge, block, _ = setup_model
    block = replace(block, pos=None)
    context = torch.zeros(block.x.shape[0], bridge.config.d_model)
    same(parent(block), bridge(block))
    with unittest.TestCase().assertRaisesRegex(ValueError, 'positions'):
        bridge(block, unit_context=context)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'positions'):
        bridge.forward_patient([block], unit_contexts=[context])
    same(parent(block), bridge(block))  # context is cleared even after errors


def check_invalid_inputs_and_parent_checks(setup_model):
    _, bridge, block, ecm = setup_model
    n, d = block.x.shape[0], bridge.config.d_model
    for bad in (torch.zeros(n, d + 1), torch.zeros(n, d, dtype=torch.float64),
                torch.full((n, d), float('nan')), torch.zeros(n, d, dtype=torch.long), 'bad'):
        with unittest.TestCase().assertRaisesRegex(ValueError, 'STAIG'):
            bridge(block, unit_context=bad)
    context = torch.zeros(n, d)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'baseline'):
        bridge(replace(block, metadata={**block.metadata, 'input_phase': 'post'}), unit_context=context)
    invalid_ecm = {**ecm, 'input_phase': 'post'}
    with unittest.TestCase().assertRaisesRegex(ValueError, 'baseline'):
        bridge(block, ecm=invalid_ecm, unit_context=context)
    disabled = replace(block, transition_mode='disabled', condition_id=-1)
    output = bridge(disabled, unit_context=context)
    assert output['conditional'] is None and output['virtual_tissue'] is None
    assert output['ecm'] is None and output['survival'] is not None


class BridgeTests(unittest.TestCase):
    def test_absent_and_zero(self):
        check_absent_and_zero_equivalent_preserving_ecm(setup_model())

    def test_sum_and_gradient(self):
        check_context_is_summed_with_ecm_and_backpropagates(setup_model())

    def test_patient(self):
        check_patient_path_and_restrictions(setup_model())

    def test_no_coordinates(self):
        check_no_coordinates_rejected_only_with_context(setup_model())

    def test_invalid_inputs(self):
        check_invalid_inputs_and_parent_checks(setup_model())

    def test_registered_multiblock_patient(self):
        from bc_model.feature_registry import FeatureRegistry
        parent, _, block, _ = setup_model()
        keys = [f'RNA:SYNTHETIC_{i:02d}' for i in range(parent.config.n_features)]
        registry = FeatureRegistry.from_training_keys(keys, reference_version='synthetic-only')
        config = replace(parent.config, feature_registry_sha256=registry.sha256)
        def bound(item):
            return replace(item, metadata={**item.metadata,
                'feature_index_scope': 'frozen_train_registry',
                'registry_sha256': registry.sha256, 'registry_n_features': registry.n_features,
                'selected_canonical_keys': keys})
        first = bound(block)
        second = bound(replace(block, sample_id='synthetic-second'))
        kwargs = dict(survival_time_edges=[0., 1., 3.], allow_cell_geometry=True)
        base = VirtualBCModel(config, registry, **kwargs).eval()
        bridge = STAIGVirtualBCModel(config, registry, **kwargs).eval()
        bridge.load_state_dict(base.state_dict())
        zeros = torch.zeros(first.x.shape[0], config.d_model)
        original = base.forward_patient([first, second])
        output = bridge.forward_patient([first, second], unit_contexts=[zeros, zeros])
        self.assertEqual(output['aggregation'], 'equal_block_mean')
        self.assertEqual(len(output['blocks']), 2)
        torch.testing.assert_close(original['survival']['hazard_logits'], output['survival']['hazard_logits'], rtol=0, atol=0)
        for a, b in zip(original['blocks'], output['blocks']):
            torch.testing.assert_close(a['baseline'].z, b['baseline'].z, rtol=0, atol=0)
        changed = bridge.forward_patient([first, second], unit_contexts=[zeros, torch.randn_like(zeros)])
        torch.testing.assert_close(output['blocks'][0]['baseline'].z, changed['blocks'][0]['baseline'].z, rtol=0, atol=0)
        self.assertGreater((output['blocks'][1]['baseline'].z - changed['blocks'][1]['baseline'].z).abs().max().item(), 1e-7)

    def test_real_staig_context_ecm_regimen_training_and_inference(self):
        try:
            from staig.model import STAIGNet
            import anndata  # noqa: F401
            from staig.graph import spatial_neighbors  # noqa: F401
        except ImportError as exc:
            self.skipTest('optional real STAIG dependencies unavailable: ' + str(exc))
        from bc_model.staig_context import STAIGContext
        from bc_model.drug_encoding import V1_VERSION, V1_SHA256, V1_NAMES
        _, _, block, ecm = setup_model()
        cfg = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3,
                          d_model=8, n_regions=3, n_layers_base=1,
                          n_layers_transition=1, n_programs=3, n_spatial_stats=2,
                          n_distribution_points=5, n_comm=2, u_dim=4, dropout=0.,
                          drug_vocabulary_version=V1_VERSION, drug_vocabulary_sha256=V1_SHA256,
                          drug_vocabulary_names=list(V1_NAMES))
        regimen = {'scope': 'post_baseline_target', 'status': 'treated', 'stages': [[0]],
                   'complete': True, 'order_confirmed': True, 'reviewed': True,
                   'reviewed_by': 'synthetic-reviewer', 'evidence': 'synthetic-only',
                   'non_drug_interventions': []}
        block = replace(block, transition_mode='regimen', condition_id=-1, regimen=regimen)
        bridge = STAIGVirtualBCModel(cfg, n_ecm_features=2, ecm_channel_names=['a', 'b'],
                                     survival_time_edges=[0., 1., 3.]).eval()
        net = STAIGNet(in_dim=12, hidden_dim=6, proj_dim=6)
        adapter = STAIGContext(net, [f'synthetic-{i}' for i in range(12)], 'synthetic-transform',
                               d_model=8, n_neighbors=2)
        ids = [f'unit-{i}' for i in range(block.x.shape[0])]
        arguments = dict(x=block.x.detach().numpy(), coords=block.pos.detach().numpy(),
                         unit_ids=ids, expected_unit_ids=ids,
                         feature_names=adapter.feature_names,
                         preprocessing_id='synthetic-transform', batches=None)
        optimizer = torch.optim.SGD(adapter.parameters(), lr=0.01)
        context = adapter.training_context(**arguments)
        output = bridge(block, ecm=ecm, unit_context=context)
        self.assertIsNotNone(output['conditional'])
        self.assertIsNotNone(output['ecm'])
        self.assertIsNotNone(output['survival'])
        output['virtual_tissue']['expression'].square().mean().backward()
        self.assertIsNotNone(adapter.projection.weight.grad)
        self.assertGreater(adapter.projection.weight.grad.abs().sum().item(), 0.)
        self.assertIsNotNone(net.encoder.layers[0].weight.grad)
        self.assertTrue(torch.isfinite(net.encoder.layers[0].weight.grad).all())
        optimizer.step()
        adapter.mark_trained()  # Synthetic test attestation only, not a fitted scientific model.
        context = adapter.infer(**arguments)
        self.assertFalse(context.requires_grad)
        with torch.no_grad():
            result = bridge(block, ecm=ecm, unit_context=context)
            patient = bridge.forward_patient([block], ecms=[ecm], unit_contexts=[context])
        self.assertIsNotNone(result['ecm'])
        self.assertIsNotNone(patient['survival'])
        torch.testing.assert_close(result['baseline'].z, patient['blocks'][0]['baseline'].z)
