"""Hand-calculated regressions for the task-12 type-branch formulas.

These test actual message/summary tensors as well as the full forward path;
finite end-to-end outputs alone do not establish the specified equations.
"""
from dataclasses import replace
import math
import unittest

import torch
from torch import nn

from bc_model.backbone import HierarchicalBackbone, _HierarchyLayer
from bc_model.schemas import ModelConfig, ObservationBlock


torch.set_num_threads(2)


class TypeFormulaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(120)
        self.config = ModelConfig(d_model=3, n_cell_types=3, n_regions=3, dropout=0)
        self.layer = _HierarchyLayer(self.config).double().eval()
        self.h = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        self.pi = torch.tensor([[.2, .3, .5]], dtype=torch.float64)
        self.z = torch.tensor([[.2, -.1, .7]], dtype=torch.float64)
        with torch.no_grad():
            self.layer.type_q.weight.zero_()
            self.layer.type_k.weight.zero_()
            self.layer.type_v.weight.copy_(torch.eye(3))
            self.layer.type_out.weight.copy_(torch.eye(3))
            self.layer.type_to_unit.weight.copy_(torch.eye(3))
            self.layer.unit_type_query.weight.copy_(torch.eye(3))
            self.layer.unit_type_key.weight.copy_(torch.eye(3))
            self.layer.lr_logit_scale.fill_(1.)
            self.layer.lr_observed_logit_bias.zero_()

    def uniform_gate_reference(self, h, pi):
        result = torch.zeros_like(h)
        for row in range(h.shape[0]):
            for receiver in range(h.shape[1]):
                numerator = torch.zeros_like(h[row, receiver])
                denominator = h.new_tensor(self.layer.type_message_epsilon)
                for sender in range(h.shape[1]):
                    if sender != receiver:
                        numerator = numerator + pi[row, sender] * .5 * h[row, sender]
                        denominator = denominator + pi[row, sender]
                result[row, receiver] = numerator / denominator
        return result

    def test_sender_pi_weighted_nonself_formula_matches_hand_calculation(self):
        actual = self.layer._type_messages(self.h, self.pi)
        expected = self.uniform_gate_reference(self.h, self.pi)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        self.assertEqual(float(actual.diagonal(dim1=1, dim2=2).abs().sum()), 0.)

    def test_changing_sender_pi_with_fixed_h_changes_receiver_message(self):
        a = torch.tensor([[.1, .7, .2]], dtype=torch.float64)
        b = torch.tensor([[.6, .2, .2]], dtype=torch.float64)
        ma = self.layer._type_messages(self.h, a)
        mb = self.layer._type_messages(self.h, b)
        self.assertFalse(torch.allclose(ma[:, 2], mb[:, 2]))
        self.assertAlmostEqual(float(ma[0, 2, 0]), .5 * .1 / (.8 + 1e-8), places=12)
        self.assertAlmostEqual(float(mb[0, 2, 0]), .5 * .6 / (.8 + 1e-8), places=12)

    def test_zero_sender_has_zero_contribution_and_gradient_to_other_receivers(self):
        with torch.no_grad():
            self.layer.type_q.weight.copy_(torch.eye(3))
            self.layer.type_k.weight.copy_(torch.eye(3))
        pi = torch.tensor([[0., .4, .6]], dtype=torch.float64)
        h = self.h.clone().requires_grad_()
        changed = self.h.clone(); changed[0, 0] = torch.tensor([100., -20., 77.])
        original = self.layer._type_messages(h, pi)
        intervention = self.layer._type_messages(changed, pi)
        torch.testing.assert_close(original[:, 1:], intervention[:, 1:], atol=0, rtol=0)
        original[:, 1:].sum().backward()
        torch.testing.assert_close(h.grad[:, 0], torch.zeros_like(h.grad[:, 0]), atol=0, rtol=0)

    def test_self_state_does_not_create_diagonal_interaction(self):
        h = torch.zeros_like(self.h); h[0, 0, 0] = 3.
        message = self.layer._type_messages(h, self.pi)
        self.assertEqual(float(message[0, 0].abs().sum()), 0.)
        self.assertGreater(float(message[0, 1, 0]), 0.)
        self.assertGreater(float(message[0, 2, 0]), 0.)

    def test_denominator_is_other_sender_pi_mass_not_gate_weight(self):
        lr = torch.zeros(1, 3, 3, dtype=torch.float64)
        lr[0, 0, 1] = math.log(3.)  # sender 0 -> receiver 1, sigmoid=.75
        actual = self.layer._type_messages(self.h, self.pi, lr, torch.ones_like(lr))
        expected = (.2 * .75 * self.h[0, 0] + .5 * .5 * self.h[0, 2]) / (.2 + .5 + 1e-8)
        torch.testing.assert_close(actual[0, 1], expected, atol=1e-12, rtol=1e-12)
        self.assertLess(float(actual[0, 1].sum()), 1.)

    def test_lr_sender_receiver_axes_are_directed_not_reversed(self):
        lr = torch.zeros(1, 3, 3, dtype=torch.float64)
        observed = torch.ones_like(lr)
        baseline = self.layer._type_messages(self.h, self.pi, lr, observed)
        lr[0, 0, 1] = math.log(3.)
        actual = self.layer._type_messages(self.h, self.pi, lr, observed)
        delta = actual - baseline
        expected = torch.zeros_like(delta)
        expected[0, 1, 0] = .2 * (.75 - .5) / (.7 + 1e-8)
        torch.testing.assert_close(delta, expected, atol=1e-12, rtol=1e-12)

    def test_lr_diagonal_is_ignored_and_has_zero_gradient(self):
        lr = torch.zeros(1, 3, 3, dtype=torch.float64)
        lr[0].diagonal().fill_(1000.)
        lr.requires_grad_()
        actual = self.layer._type_messages(self.h, self.pi, lr, torch.ones_like(lr))
        expected = self.layer._type_messages(self.h, self.pi)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.sum().backward()
        self.assertEqual(float(lr.grad.diagonal(dim1=1, dim2=2).abs().sum()), 0.)
        self.assertGreater(float(lr.grad.abs().sum()), 0.)

    def test_lr_masked_nan_is_absent_not_measured_zero(self):
        with torch.no_grad():
            self.layer.lr_observed_logit_bias.fill_(math.log(3.))
        values = torch.full((1, 3, 3), float('nan'), dtype=torch.float64, requires_grad=True)
        missing = self.layer._type_messages(self.h, self.pi, values, torch.zeros_like(values))
        no_lr = self.layer._type_messages(self.h, self.pi)
        observed_zero = self.layer._type_messages(self.h, self.pi, torch.zeros_like(values), torch.ones_like(values))
        torch.testing.assert_close(missing, no_lr, atol=0, rtol=0)
        torch.testing.assert_close(observed_zero, no_lr * 1.5, atol=1e-12, rtol=1e-12)
        missing.sum().backward()
        self.assertEqual(float(values.grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(values.grad).all())

    def test_single_type_has_no_interaction_message(self):
        layer = _HierarchyLayer(replace(self.config, n_cell_types=1)).double()
        h = torch.randn(2, 1, 3, dtype=torch.float64, requires_grad=True)
        message = layer._type_messages(h, torch.ones(2, 1, dtype=torch.float64))
        torch.testing.assert_close(message, torch.zeros_like(message), atol=0, rtol=0)
        message.sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertEqual(float(h.grad.abs().sum()), 0.)

    def test_zero_other_sender_mass_and_all_zero_row_stay_finite(self):
        h = self.h.clone().expand(2, -1, -1).clone().requires_grad_()
        pi = torch.tensor([[1., 0., 0.], [0., 0., 0.]], dtype=torch.float64, requires_grad=True)
        message = self.layer._type_messages(h, pi)
        self.assertEqual(float(message[0, 0].abs().sum()), 0.)
        self.assertEqual(float(message[1].abs().sum()), 0.)
        torch.testing.assert_close(message[0, 1], .5 * h[0, 0] / (1 + 1e-8), atol=1e-12, rtol=1e-12)
        message.sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertTrue(torch.isfinite(pi.grad).all())

    def test_type_attention_is_pi_times_exp_of_unscaled_query_key(self):
        z = torch.tensor([[math.log(2.), 0., -math.log(2.)]], dtype=torch.float64)
        actual = self.layer._type_to_unit_summary(z, self.h, self.pi)
        weights = torch.tensor([[.4, .3, .25]], dtype=torch.float64)
        expected = weights / weights.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_type_attention_has_real_unit_z_gradient_with_fixed_h(self):
        z = self.z.clone().requires_grad_()
        summary = self.layer._type_to_unit_summary(z, self.h, self.pi)
        gradient = torch.autograd.grad(summary[0, 0], z)[0]
        self.assertGreater(float(gradient.norm()), 0.)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient[0, 0]), 0.)
        self.assertLess(float(gradient[0, 1]), 0.)

    def test_attention_excludes_zero_pi_even_if_its_logit_is_largest(self):
        pi = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
        z = torch.tensor([[0., 1e5, 1e5]], dtype=torch.float64, requires_grad=True)
        summary = self.layer._type_to_unit_summary(z, self.h, pi)
        torch.testing.assert_close(summary, self.h[:, 0], atol=0, rtol=0)
        summary.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_attention_log_space_handles_large_logits_without_overflow(self):
        z = torch.tensor([[1000., -1000., 1000.]], dtype=torch.float64, requires_grad=True)
        summary = self.layer._type_to_unit_summary(z, self.h, self.pi)
        expected = torch.tensor([[.2 / .7, 0., .5 / .7]], dtype=torch.float64)
        torch.testing.assert_close(summary, expected, atol=1e-12, rtol=1e-12)
        summary[0, 0].backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_all_zero_pi_attention_is_zero_not_uniform_and_backward_finite(self):
        z = self.z.clone().requires_grad_()
        h = self.h.clone().requires_grad_()
        pi = torch.zeros_like(self.pi).requires_grad_()
        summary = self.layer._type_to_unit_summary(z, h, pi)
        torch.testing.assert_close(summary, torch.zeros_like(summary), atol=0, rtol=0)
        summary.sum().backward()
        for value in (z, h, pi):
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertEqual(float(value.grad.abs().sum()), 0.)

    def test_forward_really_uses_formula_messages_and_query_summary(self):
        self.layer.type_norm = nn.Identity()
        expected_message = self.uniform_gate_reference(self.h, self.pi)
        updated_h = self.h + expected_message
        unnormalized = self.pi * torch.exp((self.z[:, None, :] * updated_h).sum(-1))
        expected_summary = (updated_h * (unnormalized / unnormalized.sum(-1, keepdim=True))[:, :, None]).sum(1)
        captured = {}
        def capture_message(module, args): captured['message'] = args[0].detach().clone()
        def capture_summary(module, args): captured['summary'] = args[0].detach().clone()
        message_hook = self.layer.type_out.register_forward_pre_hook(capture_message)
        summary_hook = self.layer.type_to_unit.register_forward_pre_hook(capture_summary)
        try:
            self.layer(self.z, self.h, torch.empty(2, 0, dtype=torch.long),
                       [torch.tensor([0])], False, None, self.pi,
                       torch.ones(1, dtype=torch.float64), None, None)
        finally:
            message_hook.remove(); summary_hook.remove()
        torch.testing.assert_close(captured['message'], expected_message, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(captured['summary'], expected_summary, atol=1e-12, rtol=1e-12)


class TypeFormulaIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(121)
        self.config = ModelConfig(n_features=6, n_cell_types=3, d_model=12,
                                  n_regions=3, u_dim=2, feature_chunk_size=2)
        n = 8
        valid = torch.tensor([True, True, False, True, True, True, True, True])
        pi = torch.softmax(torch.randn(n, 3), -1)
        pi[~valid] = float('nan')
        lr = torch.rand(n, 3, 3)
        lr_mask = torch.rand(n, 3, 3) > .25
        lr[~lr_mask] = float('nan')
        self.block = ObservationBlock(
            torch.randn(n, 6), torch.arange(6), torch.ones(6, dtype=torch.bool),
            pos=torch.randn(n, 2), group_ids=torch.tensor([0] * 4 + [1] * 4),
            pi_prior=pi, pi_valid=valid, lr_prior=lr, lr_valid=lr_mask,
            u=torch.randn(n, 2), condition_id=0, horizon=12., horizon_known=True,
            transition_mode='drug', pi_source='synthetic-regression', pi_kind='synthetic')
        self.block.validate(self.config)
        self.model = HierarchicalBackbone(self.config).eval()

    def test_query_key_parameters_receive_gradients_in_both_stacks(self):
        result = self.model(self.block)
        objective = sum((stage.z * torch.randn_like(stage.z)).sum()
                        + .3 * (stage.h * torch.randn_like(stage.h)).sum()
                        for stage in result.values())
        objective.backward()
        checked = 0
        for name, value in self.model.named_parameters():
            if 'unit_type_query.weight' in name or 'unit_type_key.weight' in name:
                self.assertIsNotNone(value.grad, name)
                self.assertTrue(torch.isfinite(value.grad).all(), name)
                self.assertGreater(float(value.grad.abs().sum()), 0., name)
                checked += 1
            if value.grad is not None:
                self.assertTrue(torch.isfinite(value.grad).all(), name)
        self.assertEqual(checked, 8)

    def test_invalid_pi_rows_and_masked_lr_keep_exact_zero_gradients(self):
        pi = self.block.pi_prior.clone().requires_grad_()
        lr = self.block.lr_prior.clone().requires_grad_()
        result = self.model(replace(self.block, pi_prior=pi, lr_prior=lr))
        objective = sum((stage.z * torch.randn_like(stage.z)).sum() for stage in result.values())
        objective.backward()
        for stage in result.values():
            self.assertEqual(float(stage.h[~self.block.pi_valid].abs().sum()), 0.)
        self.assertTrue(torch.isfinite(pi.grad).all())
        self.assertTrue(torch.isfinite(lr.grad).all())
        self.assertEqual(float(pi.grad[~self.block.pi_valid].abs().sum()), 0.)
        observed_lr = self.block.lr_valid & self.block.pi_valid[:, None, None]
        self.assertEqual(float(lr.grad[~observed_lr].abs().sum()), 0.)
        self.assertEqual(float(lr.grad.diagonal(dim1=1, dim2=2).abs().sum()), 0.)

    def test_all_invalid_pi_is_exact_no_pi_bypass(self):
        no_pi = replace(self.block, pi_prior=None, pi_valid=None, lr_prior=None, lr_valid=None)
        invalid = replace(self.block, pi_prior=torch.full_like(self.block.pi_prior, float('nan')),
                          pi_valid=torch.zeros_like(self.block.pi_valid),
                          lr_prior=torch.full_like(self.block.lr_prior, float('nan')))
        a, b = self.model(no_pi), self.model(invalid)
        for name in ('baseline', 'conditional'):
            self.assertIsNone(a[name].h)
            self.assertEqual(float(b[name].h.abs().sum()), 0.)
            torch.testing.assert_close(a[name].z, b[name].z, atol=0, rtol=0)
            torch.testing.assert_close(a[name].s, b[name].s, atol=0, rtol=0)

    def test_baseline_remains_condition_horizon_mode_independent(self):
        a = self.model(self.block)['baseline']
        changed = replace(self.block, condition_id=2, horizon=999., transition_mode='cohort')
        b = self.model(changed)['baseline']
        torch.testing.assert_close(a.z, b.z, atol=0, rtol=0)
        torch.testing.assert_close(a.h, b.h, atol=0, rtol=0)
        torch.testing.assert_close(a.s, b.s, atol=0, rtol=0)

    def test_type_changes_do_not_create_cross_group_jacobians(self):
        x = self.block.x.clone().requires_grad_()
        result = self.model(replace(self.block, x=x))
        target = (result['conditional'].z[:4] * torch.randn_like(result['conditional'].z[:4])).sum()
        gradient = torch.autograd.grad(target, x)[0]
        self.assertEqual(float(gradient[4:].abs().sum()), 0.)
        self.assertGreater(float(gradient[:4].abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
