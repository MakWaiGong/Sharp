"""Autograd and finite-difference checks for the public BC mathematical contract.

These tests do actual backward passes; requires_grad alone is not evidence.
They reuse only hand-built test fixtures, never production synthetic labels.
"""
from dataclasses import replace
import unittest

import torch

from bc_model.encoders import FeatureEncoder
from bc_model.backbone import HierarchicalBackbone
from bc_model.heads import TaskHeads
from bc_model.losses import compute_losses
from test_math_contract import (
    ContractCase, HEAD_KEYS, REGULARIZERS_OFF, all_targets,
    make_block, make_config, predict,
)


def weighted_scalar(value):
    """Avoid constant softmax sums and constant LayerNorm squared norms."""
    weights = torch.linspace(0.37, 1.91, value.numel(),
                             dtype=value.dtype, device=value.device).reshape_as(value)
    return (value * weights).sum()


class GradientContractTests(ContractCase):
    def assertNonzeroFinite(self, grad, name, threshold=1e-9):
        self.assertIsNotNone(grad, f"{name}: disconnected autograd path")
        self.assertFinite(grad, name)
        self.assertGreater(grad.abs().max().item(), threshold,
                           f"{name}: actual gradient is zero, not a working differentiable branch")

    def test_masked_nan_features_have_exact_zero_gradient_for_each_modality(self):
        encoder = FeatureEncoder(self.config).eval()
        for modality in ("rna", "protein", "image_embedding"):
            with self.subTest(modality=modality):
                x = self.block.x.clone()
                x[~self.block.feature_mask] = float("nan")
                x.requires_grad_(True)
                output = encoder(replace(self.block, x=x, modality=modality))
                gradient, = torch.autograd.grad(weighted_scalar(output), x)
                self.assertNonzeroFinite(gradient, f"{modality}.x")
                self.assertTrue(torch.equal(gradient[~self.block.feature_mask],
                                            torch.zeros_like(gradient[~self.block.feature_mask])),
                                "Unmeasured values received a gradient")
                self.assertGreater(gradient[self.block.feature_mask].abs().max().item(), 1e-8)

    def test_measured_feature_autograd_matches_central_finite_difference(self):
        encoder = FeatureEncoder(self.config).eval()
        x = self.block.x.clone().requires_grad_(True)
        output = encoder(replace(self.block, x=x))
        analytical, = torch.autograd.grad(weighted_scalar(output), x)
        flat_index = analytical.abs().argmax().item()
        row, col = divmod(flat_index, x.shape[1])
        self.assertTrue(self.block.feature_mask[row, col].item())
        step = 1e-3
        plus, minus = x.detach().clone(), x.detach().clone()
        plus[row, col] += step
        minus[row, col] -= step
        numerical = (weighted_scalar(encoder(replace(self.block, x=plus)))
                     - weighted_scalar(encoder(replace(self.block, x=minus)))) / (2 * step)
        self.assertNonzeroFinite(analytical[row, col], "measured value derivative")
        self.assertClose(analytical[row, col], numerical, atol=4e-4, rtol=0.025,
                         msg="Autograd derivative disagrees with independent finite differences")

    def test_each_message_layer_assignment_has_real_backflow_gradient(self):
        model = HierarchicalBackbone(self.config).eval()
        stages = model(self.block)
        for name, stage in stages.items():
            with self.subTest(stage=name):
                gradients = torch.autograd.grad(weighted_scalar(stage.z),
                                                stage.layer_assignments,
                                                retain_graph=True, allow_unused=True)
                self.assertEqual(len(gradients), len(stage.layer_assignments))
                for index, gradient in enumerate(gradients):
                    self.assertNonzeroFinite(gradient, f"{name}.layer_assignments[{index}]", 1e-10)

    def test_region_graph_derivative_matches_explicit_s_transpose_a_s(self):
        stage = HierarchicalBackbone(self.config).eval()(self.block)["baseline"]
        n = self.block.n_obs
        adjacency = stage.s.new_zeros(n, n)
        adjacency[stage.edge_index[0], stage.edge_index[1]] = 1.0
        explicit_graphs = []
        for group in stage.group_values:
            keep = self.block.group_ids == group
            s = stage.s[keep]
            explicit_graphs.append(s.T @ adjacency[keep][:, keep] @ s)
        explicit = torch.stack(explicit_graphs)
        actual_gradient, = torch.autograd.grad(weighted_scalar(stage.region_graph), stage.s,
                                              retain_graph=True, allow_unused=True)
        expected_gradient, = torch.autograd.grad(weighted_scalar(explicit), stage.s,
                                                retain_graph=True)
        self.assertNonzeroFinite(actual_gradient, "region_graph -> final S")
        self.assertClose(actual_gradient, expected_gradient,
                         msg="Region graph detached/hardened S or differentiated a different algebra")

    def test_region_mass_derivative_is_the_group_membership_sum(self):
        stage = HierarchicalBackbone(self.config).eval()(self.block)["baseline"]
        gradient, = torch.autograd.grad(weighted_scalar(stage.region_mass), stage.s,
                                       retain_graph=True, allow_unused=True)
        weights = torch.linspace(0.37, 1.91, stage.region_mass.numel()).reshape_as(stage.region_mass)
        expected = torch.empty_like(stage.s)
        for index, group in enumerate(stage.group_values):
            expected[self.block.group_ids == group] = weights[index]
        self.assertNonzeroFinite(gradient, "region_mass -> final S")
        self.assertClose(gradient, expected)

    def test_cross_group_jacobian_is_exact_zero_at_unit_and_region_levels(self):
        model = HierarchicalBackbone(self.config).eval()
        x = self.block.x.clone().requires_grad_(True)
        u = self.block.u.clone().requires_grad_(True)
        block = replace(self.block, x=x, u=u)
        stages = model(block)
        for stage_name, stage in stages.items():
            group_index = (stage.group_values == 10).nonzero().item()
            outputs = {"unit": stage.z[:4], "region": stage.region_tokens[group_index]}
            for level, output in outputs.items():
                with self.subTest(stage=stage_name, level=level):
                    gx, gu = torch.autograd.grad(weighted_scalar(output), (x, u),
                                                retain_graph=True, allow_unused=True)
                    self.assertNonzeroFinite(gx[:4] if gx is not None else None,
                                            f"{stage_name}.{level} same-group x")
                    self.assertNonzeroFinite(gu[:4] if gu is not None else None,
                                            f"{stage_name}.{level} same-group U", 1e-10)
                    self.assertTrue(torch.equal(gx[4:], torch.zeros_like(gx[4:])),
                                    f"{stage_name}.{level}: cross-group expression Jacobian is nonzero")
                    self.assertTrue(torch.equal(gu[4:], torch.zeros_like(gu[4:])),
                                    f"{stage_name}.{level}: cross-group spatial-feature Jacobian is nonzero")

    def test_valid_pi_has_gradient_invalid_pi_has_zero_gradient(self):
        model = HierarchicalBackbone(self.config).eval()
        valid = torch.tensor([True, False, True, False, True, False, True, False])
        pi = self.block.pi_prior.clone()
        pi[~valid] = float("nan")
        pi.requires_grad_(True)
        block = replace(self.block, pi_prior=pi, pi_valid=valid)
        stages = model(block)
        gradient, = torch.autograd.grad(weighted_scalar(stages["baseline"].z)
                                       + weighted_scalar(stages["conditional"].z), pi)
        self.assertNonzeroFinite(gradient[valid], "valid pi -> H -> unit")
        self.assertFinite(gradient, "pi gradient including unavailable rows")
        self.assertTrue(torch.equal(gradient[~valid], torch.zeros_like(gradient[~valid])),
                        "Invalid pi rows have an active gradient path")

    def test_missing_pi_keeps_the_unit_branch_trainable(self):
        model = HierarchicalBackbone(self.config).eval()
        block = make_block(self.config, with_pi=False)
        x = block.x.clone().requires_grad_(True)
        stages = model(replace(block, x=x))
        for name, stage in stages.items():
            self.assertIsNone(stage.h)
            gradient, = torch.autograd.grad(weighted_scalar(stage.z), x, retain_graph=True)
            self.assertNonzeroFinite(gradient, f"{name}: trainable Z without pi")

    def test_baseline_and_transition_have_separate_trainable_parameter_paths(self):
        model = HierarchicalBackbone(self.config).eval()
        stages = model(self.block)
        parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        tensors = [parameter for _, parameter in parameters]
        baseline_grad = torch.autograd.grad(weighted_scalar(stages["baseline"].z), tensors,
                                            retain_graph=True, allow_unused=True)
        transition_grad = torch.autograd.grad(weighted_scalar(stages["conditional"].z), tensors,
                                              retain_graph=True, allow_unused=True)
        only_transition, active_baseline = [], []
        for (name, _), base, conditional in zip(parameters, baseline_grad, transition_grad):
            if base is not None:
                self.assertFinite(base, f"baseline parameter {name}")
            if conditional is not None:
                self.assertFinite(conditional, f"conditional parameter {name}")
            base_active = base is not None and base.abs().max().item() > 1e-9
            conditional_active = conditional is not None and conditional.abs().max().item() > 1e-9
            if base_active:
                active_baseline.append(name)
            if not base_active and conditional_active:
                only_transition.append(name)
        self.assertTrue(active_baseline, "No baseline trainable parameters received gradients")
        self.assertTrue(only_transition,
                        "Conditional output has no distinct trainable parameter path from baseline")

    def test_each_enabled_head_backpropagates_to_the_backbone(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, self.block)
        parameters = list(backbone.parameters())
        for key in sorted(HEAD_KEYS):
            with self.subTest(head=key):
                self.assertIsNotNone(pred[key])
                gradients = torch.autograd.grad(weighted_scalar(pred[key]), parameters,
                                                retain_graph=True, allow_unused=True)
                active = [gradient for gradient in gradients if gradient is not None]
                self.assertTrue(active, f"{key}: disconnected from every backbone parameter")
                for gradient in active:
                    self.assertFinite(gradient, f"{key} gradient")
                self.assertTrue(any(gradient.abs().max().item() > 1e-9 for gradient in active),
                                f"{key}: all upstream gradients are zero")

    def test_each_spatial_regularizer_has_finite_actual_assignment_gradient(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, self.block)
        for regularizer in REGULARIZERS_OFF:
            with self.subTest(regularizer=regularizer):
                weights = {**REGULARIZERS_OFF, regularizer: 1.0}
                losses = compute_losses(pred, self.block, weights)
                self.assertIn(regularizer, losses["components"])
                gradient, = torch.autograd.grad(losses["total"], pred["baseline"].s,
                                               retain_graph=True, allow_unused=True)
                self.assertNonzeroFinite(gradient, regularizer, 1e-10)

    def test_masked_numeric_loss_dimensions_have_exact_zero_prediction_gradient(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, self.block)
        targets = all_targets(self.config, self.block)
        for key in ("post_density", "post_counts", "post_programs", "post_spatial", "communication_delta"):
            with self.subTest(target=key):
                leaf = pred[key].detach().clone().requires_grad_(True)
                target = targets[key].clone()
                mask = torch.ones_like(target, dtype=torch.bool)
                mask[0] = False
                target[0] = float("nan")
                block = replace(self.block, targets={key: target}, target_masks={key: mask})
                losses = compute_losses({**pred, key: leaf}, block, REGULARIZERS_OFF)
                gradient, = torch.autograd.grad(losses["total"], leaf)
                self.assertFinite(gradient, key)
                self.assertEqual(gradient[0].item(), 0.0, f"Masked {key} dimension received a loss gradient")
                self.assertNonzeroFinite(gradient[1:], f"Observed {key} loss dimensions")

    def test_endpoint_specific_heads_have_distinct_gradient_support(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        stages = backbone(self.block)
        params = list(heads.parameters())
        supports = []
        for endpoint in (0, 1):
            response = heads.response_from_pooled(stages["baseline"].pooled,
                                                  stages["conditional"].pooled,
                                                  replace(self.block, endpoint_id=endpoint))
            gradients = torch.autograd.grad(response, params, retain_graph=True, allow_unused=True)
            supports.append({index for index, grad in enumerate(gradients)
                             if grad is not None and grad.abs().max().item() > 1e-9})
        self.assertTrue(supports[0] - supports[1], "Endpoint 0 has no endpoint-specific trainable parameters")
        self.assertTrue(supports[1] - supports[0], "Endpoint 1 has no endpoint-specific trainable parameters")

    def test_no_enabled_losses_returns_connected_zero_and_backward_is_valid(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        block = make_block(self.config, with_pi=False, spatial=False, transition="disabled")
        pred = predict(backbone, heads, block)
        losses = compute_losses(pred, block, REGULARIZERS_OFF)
        self.assertEqual(losses["active_tasks"], [])
        self.assertEqual(losses["total"].item(), 0.0)
        self.assertTrue(losses["total"].requires_grad)
        losses["total"].backward()
        gradients = [p.grad for p in list(backbone.parameters()) + list(heads.parameters())
                     if p.grad is not None]
        self.assertTrue(gradients, "Differentiable zero is not connected to any actual model parameter")
        for gradient in gradients:
            self.assertFinite(gradient)
            self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))

    def test_all_available_supervised_losses_and_regularizers_backpropagate_finitely(self):
        for with_pi in (True, False):
            with self.subTest(with_pi=with_pi):
                backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
                block = make_block(self.config, with_pi=with_pi)
                x = block.x.clone()
                x[~block.feature_mask] = float("nan")
                x.requires_grad_(True)
                block = replace(block, x=x, targets=all_targets(self.config, block))
                pred = predict(backbone, heads, block)
                losses = compute_losses(pred, block)
                self.assertFinite(losses["total"])
                expected = set(block.targets)
                expected.remove("composition_base" if with_pi else "communication_delta")
                self.assertTrue(expected.issubset(set(losses["active_tasks"])),
                                f"Supervised tasks missing: {expected - set(losses['active_tasks'])}")
                losses["total"].backward()
                self.assertNonzeroFinite(x.grad, "full loss -> measured x")
                self.assertTrue(torch.equal(x.grad[~block.feature_mask],
                                            torch.zeros_like(x.grad[~block.feature_mask])))
                for module_name, module in (("backbone", backbone), ("heads", heads)):
                    active = []
                    for name, parameter in module.named_parameters():
                        if parameter.grad is not None:
                            self.assertFinite(parameter.grad, f"{module_name}.{name}")
                            active.append(parameter.grad)
                    self.assertTrue(any(gradient.abs().max().item() > 1e-9 for gradient in active),
                                    f"{module_name}: no actual nonzero parameter gradients")

    def test_extreme_soft_partition_temperature_backward_stays_finite(self):
        config = make_config(n_regions=17, tau=1e-5)
        model = HierarchicalBackbone(config).eval()
        block = make_block(config, with_pi=False)
        x = block.x.clone().requires_grad_(True)
        stages = model(replace(block, x=x))
        loss = sum(weighted_scalar(stage.z) + weighted_scalar(stage.s)
                   for stage in stages.values())
        loss.backward()
        self.assertNonzeroFinite(x.grad, "near-empty partition backwards")
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                self.assertFinite(parameter.grad, name)

    def test_each_region_message_layer_backpropagates_into_valid_type_nodes(self):
        stages = HierarchicalBackbone(self.config).eval()(self.block)
        for stage_name, stage in stages.items():
            self.assertIsNotNone(stage.h)
            gradients = torch.autograd.grad(weighted_scalar(stage.h), stage.layer_assignments,
                                            retain_graph=True, allow_unused=True)
            for index, gradient in enumerate(gradients):
                self.assertNonzeroFinite(gradient, f"{stage_name}.S[{index}] -> H backflow", 1e-10)

    def test_final_partition_readout_depends_on_final_z(self):
        stages = HierarchicalBackbone(self.config).eval()(self.block)
        for stage_name, stage in stages.items():
            gradient, = torch.autograd.grad(weighted_scalar(stage.s), stage.z,
                                           retain_graph=True, allow_unused=True)
            self.assertNonzeroFinite(gradient, f"{stage_name}: final Z -> final partition S", 1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
