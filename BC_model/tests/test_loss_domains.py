"""Loss-domain and numerical regressions owned by task-9.

Synthetic/hand-checkable tensor examples only; no biological efficacy claim.
"""
from dataclasses import replace
import math
import unittest

import torch

from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.losses import compute_losses, _distribution_loss

REG_OFF = {"region_smooth": 0, "region_entropy": 0, "region_occupancy": 0}
torch.set_num_threads(2)


class NumericTargetDomains(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(n_features=4, n_cell_types=3, n_phenotypes=3,
                                  n_regions=2, d_model=8, n_layers_base=1,
                                  n_layers_transition=1, n_programs=3, n_spatial_stats=3)
        self.block = ObservationBlock(
            x=torch.ones(3, 4), feature_ids=torch.arange(4),
            feature_mask=torch.ones(4, dtype=torch.bool),
            density_enabled=True, target_area=2.0, transition_mode="cohort")

    def evaluate(self, name, target, mask=True, block=None, output=None):
        if output is None:
            output = torch.full(target.shape, 1 / 3, dtype=torch.float32, requires_grad=True)
        block = replace(self.block if block is None else block,
                        targets={name: target}, target_masks={name: mask})
        return compute_losses({name: output}, block, REG_OFF), output

    def test_valid_complete_compositions_and_finite_backward(self):
        row = torch.tensor([0.2, 0.3, 0.5])
        for name in ("post_composition", "composition_base"):
            target = row if name == "post_composition" else row.repeat(3, 1)
            result, output = self.evaluate(name, target)
            self.assertEqual(result["active_tasks"], [name])
            self.assertTrue(torch.isfinite(result["total"]))
            result["total"].backward()
            self.assertTrue(torch.isfinite(output.grad).all())
            self.assertGreater(output.grad.abs().sum().item(), 0)

    def test_negative_values_have_no_tolerance_even_before_dtype_cast(self):
        # Nonnegativity is strict, unlike the approximate sum-one constraint.
        for name in ("post_composition", "composition_base", "post_density", "post_counts"):
            for negative in (-1.0, -1e-8, -1e-100):
                with self.subTest(name=name, negative=negative):
                    row = torch.tensor([negative, 0.5, 0.5], dtype=torch.float64)
                    target = row.repeat(3, 1) if name == "composition_base" else row
                    with self.assertRaisesRegex(ValueError, "nonnegative"):
                        self.evaluate(name, target)

    def test_zero_and_negative_zero_amounts_are_observed_not_missing(self):
        for name in ("post_density", "post_counts"):
            result, output = self.evaluate(name, torch.tensor([0.0, -0.0, 2.0]))
            self.assertEqual(result["active_tasks"], [name])
            result["total"].backward()
            self.assertNotEqual(output.grad[0].item(), 0)
            self.assertTrue(torch.isfinite(output.grad).all())

    def test_full_compositions_require_sum_one(self):
        for name in ("post_composition", "composition_base"):
            for row in ([0, 0, 0], [0.2, 0.2, 0.2], [0.5, 0.5, 0.5], [1.2, 0, 0]):
                with self.subTest(name=name, row=row):
                    target = torch.tensor(row, dtype=torch.float32)
                    if name == "composition_base":
                        target = target.repeat(3, 1)
                    with self.assertRaises(ValueError):
                        self.evaluate(name, target)

    def test_total_mass_tolerance_is_explicit_and_not_label_clipping(self):
        for total in (0.9999, 1.0001):
            row = torch.tensor([0.2, 0.3, total - 0.5], dtype=torch.float64)
            result, output = self.evaluate("post_composition", row)
            expected = (output - row.float()).square().mean()
            torch.testing.assert_close(result["total"], expected)
        for total in (0.9997, 1.0003):
            with self.subTest(total=total), self.assertRaises(ValueError):
                self.evaluate("post_composition", torch.tensor([0.2, 0.3, total - 0.5], dtype=torch.float64))
        partial = torch.tensor([1.0001, float("nan"), 0.0], dtype=torch.float64)
        self.assertIn("post_composition", self.evaluate("post_composition", partial, torch.isfinite(partial))[0]["active_tasks"])
        partial[0] = 1.0003
        with self.assertRaises(ValueError):
            self.evaluate("post_composition", partial, torch.isfinite(partial))

    def test_partial_compositions_allow_unknown_mass_but_not_mass_over_one(self):
        valid = torch.tensor([0.2, float("nan"), 0.3])
        result, output = self.evaluate("post_composition", valid, torch.isfinite(valid))
        result["total"].backward()
        self.assertEqual(output.grad[1].item(), 0)
        for row in ([1.2, float("nan"), 0.1], [0.8, float("nan"), 0.7]):
            for name in ("post_composition", "composition_base"):
                with self.subTest(name=name, row=row):
                    target = torch.tensor(row)
                    if name == "composition_base":
                        target = target.repeat(3, 1)
                    with self.assertRaisesRegex(ValueError, "mass cannot exceed one"):
                        self.evaluate(name, target, torch.isfinite(target))

    def test_partial_and_complete_rows_are_validated_individually(self):
        target = torch.tensor([[0.2, 0.3, 0.5], [0.2, float("nan"), 0.2],
                               [float("nan"), -900.0, float("inf")]])
        mask = torch.tensor([[True, True, True], [True, False, True], [False, False, False]])
        result, output = self.evaluate("composition_base", target, mask)
        result["total"].backward()
        self.assertTrue(torch.isfinite(output.grad).all())
        self.assertTrue(torch.equal(output.grad[~mask], torch.zeros_like(output.grad[~mask])))
        target[1, 0] = 0.9
        with self.assertRaises(ValueError):
            self.evaluate("composition_base", target, mask)

    def test_masked_negative_and_nonfinite_amounts_do_not_leak(self):
        mask = torch.tensor([True, False, True])
        for name in ("post_density", "post_counts"):
            for unavailable in (float("nan"), float("inf"), -1e-8, -123.0):
                with self.subTest(name=name, unavailable=unavailable):
                    target = torch.tensor([0.2, unavailable, 0.4])
                    result, output = self.evaluate(name, target, mask)
                    result["total"].backward()
                    self.assertTrue(torch.isfinite(output.grad).all())
                    self.assertEqual(output.grad[1].item(), 0)

    def test_unmasked_nan_inf_and_complex_numeric_targets_raise(self):
        for name in ("post_composition", "post_density", "post_counts", "post_programs"):
            for invalid in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, invalid=invalid), self.assertRaises(ValueError):
                    self.evaluate(name, torch.tensor([invalid, 0.5, 0.5]))
            with self.assertRaises(ValueError):
                self.evaluate(name, torch.tensor([0.0 + 1.0j, 0.5, 0.5]))

    def test_all_false_or_evidence_disabled_skips_domain_checks_with_grad_zero(self):
        invalid = torch.tensor([-1.0, float("nan"), float("inf")])
        for name in ("post_composition", "post_density", "post_counts"):
            result, output = self.evaluate(name, invalid, False)
            self.assertEqual(result["active_tasks"], [])
            self.assertEqual(result["total"].item(), 0.0)
            result["total"].backward()
            self.assertTrue(torch.equal(output.grad, torch.zeros_like(output)))
        self.assertEqual(self.evaluate("post_density", invalid, block=replace(self.block, density_enabled=False))[0]["active_tasks"], [])
        self.assertEqual(self.evaluate("post_counts", invalid, block=replace(self.block, target_area=None))[0]["active_tasks"], [])

    def test_anti_copy_precedes_target_domain_checks(self):
        prior = torch.full((3, 3), 1 / 3)
        valid = torch.tensor([True, False, True])
        prior[1] = float("nan")
        target = torch.tensor([[float("nan"), -10.0, 99.0], [0.2, 0.3, 0.5],
                               [float("inf"), float("nan"), -900.0]])
        block = replace(self.block, pi_prior=prior, pi_valid=valid)
        result, output = self.evaluate("composition_base", target, block=block)
        self.assertEqual(result["active_tasks"], ["composition_base"])
        result["total"].backward()
        self.assertTrue(torch.equal(output.grad[valid], torch.zeros_like(output.grad[valid])))
        self.assertTrue(torch.isfinite(output.grad).all())

    def test_disabled_pi_branch_retains_explicit_conservative_guard(self):
        from bc_model.backbone import HierarchicalBackbone
        from bc_model.heads import TaskHeads
        torch.manual_seed(13)
        config = replace(self.config, use_pi_branch=False)
        prior = torch.tensor([[0.2, 0.3, 0.5]]).repeat(3, 1)
        block = replace(self.block, pi_prior=prior, targets={"composition_base": prior.clone()})
        backbone, heads = HierarchicalBackbone(config), TaskHeads(config)
        stages = backbone(block.validate(config))
        self.assertIsNone(stages["baseline"].h)
        pred = heads(stages["baseline"], stages["conditional"], block)
        pred.update(stages)
        self.assertEqual(compute_losses(pred, block, REG_OFF)["active_tasks"], [])
        no_prior = replace(block, pi_prior=None)
        self.assertEqual(compute_losses(pred, no_prior, REG_OFF)["active_tasks"], ["composition_base"])

    def test_signed_program_and_spatial_targets_remain_legal(self):
        target = torch.tensor([-3.0, -0.2, 0.4])
        block = replace(self.block, pos=torch.zeros(3, 2))
        for name in ("post_programs", "post_spatial"):
            result, output = self.evaluate(name, target, block=block)
            self.assertEqual(result["active_tasks"], [name])
            torch.testing.assert_close(result["total"], (output - target).square().mean())


class StableDistributionLoss(unittest.TestCase):
    @staticmethod
    def oracle(x, y):
        def kernel(a, b):
            distances = (a[:, None, :] - b[None, :, :]).square().sum(-1) / a.shape[-1]
            return sum(torch.exp(-distances / scale).mean() for scale in (0.5, 2.0, 8.0)) / 3
        return (kernel(x, x) + kernel(y, y) - 2 * kernel(x, y)).clamp_min(0)

    def test_entire_finite_float32_scale_has_finite_backward(self):
        for scale in (1e20, torch.finfo(torch.float32).max):
            with self.subTest(scale=scale):
                x = torch.tensor([[scale], [0.0]], requires_grad=True)
                y = torch.tensor([[-scale], [0.0]])
                value = _distribution_loss(x, y, torch.ones_like(y, dtype=torch.bool))
                self.assertEqual(value.item(), 0.5)
                self.assertEqual(value.dtype, torch.float32)
                value.backward()
                self.assertTrue(torch.isfinite(x.grad).all())

    def test_common_offset_value_and_gradient_match_float64_reference(self):
        torch.manual_seed(611)
        x = (torch.randn(32, 3) + 10000).requires_grad_(True)
        y = torch.randn(37, 3) + 0.8 + 10000
        reference_x = x.detach().double().requires_grad_(True)
        reference = self.oracle(reference_x, y.double())
        value = _distribution_loss(x, y, torch.ones_like(y, dtype=torch.bool))
        torch.testing.assert_close(value.double(), reference, atol=1e-7, rtol=1e-6)
        grad, = torch.autograd.grad(value, x)
        ref_grad, = torch.autograd.grad(reference, reference_x)
        torch.testing.assert_close(grad.double(), ref_grad, atol=1e-8, rtol=1e-6)

    def test_double_target_is_not_rounded_to_model_dtype_before_kernel(self):
        x = torch.tensor([[10000.0]], requires_grad=True)
        y = torch.tensor([[10000.003]], dtype=torch.float64)
        reference = self.oracle(x.double(), y)
        value = _distribution_loss(x, y, torch.ones_like(y, dtype=torch.bool))
        torch.testing.assert_close(value.double(), reference, atol=1e-11, rtol=1e-6)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_masked_nan_outputs_and_targets_have_zero_gradient(self):
        x = torch.tensor([[0.1, float("nan")], [0.7, float("nan")]], requires_grad=True)
        y = torch.tensor([[0.2, float("nan")], [0.4, float("nan")], [float("nan"), float("nan")]])
        mask = torch.tensor([[True, False], [True, False], [False, False]])
        value = _distribution_loss(x, y, mask)
        self.assertTrue(torch.isfinite(value))
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad[:, 1], torch.zeros(2)))

    def test_mixed_observation_patterns_use_independent_subspaces(self):
        x = torch.tensor([[0.1, 0.3], [0.7, 0.5]], requires_grad=True)
        y = torch.tensor([[0.2, float("nan")], [float("nan"), 0.4], [0.5, 0.8]])
        mask = torch.isfinite(y)
        value = _distribution_loss(x, y, mask)
        reference = (self.oracle(x[:, :1].double(), y[:1, :1].double())
                     + self.oracle(x[:, 1:].double(), y[1:2, 1:].double())
                     + self.oracle(x.double(), y[2:].double())) / 3
        torch.testing.assert_close(value.double(), reference, atol=1e-8, rtol=1e-6)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_float64_unsafe_magnitude_is_explicitly_refused(self):
        for a, b in ((1e200, 0), (0, 1e200)):
            with self.subTest(a=a, b=b), self.assertRaisesRegex(ValueError, "safe float64"):
                _distribution_loss(torch.tensor([[a]], dtype=torch.float64, requires_grad=True),
                                   torch.tensor([[b]], dtype=torch.float64), torch.tensor([[True]]))
        x = torch.tensor([[-1e150], [1e150]], dtype=torch.float64, requires_grad=True)
        y = torch.zeros(1, 1, dtype=torch.float64)
        value = _distribution_loss(x, y, torch.ones_like(y, dtype=torch.bool))
        self.assertEqual(value.item(), 1.5)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_masked_unsafe_magnitude_is_not_part_of_distance(self):
        x = torch.tensor([[0.0, 1e300], [1.0, 1e300]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[0.3, 1e300]], dtype=torch.float64)
        value = _distribution_loss(x, y, torch.tensor([[True, False]]))
        self.assertTrue(torch.isfinite(value))
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[:, 1].abs().sum().item(), 0.0)

    def test_unmasked_nonfinite_or_complex_descriptors_raise(self):
        for invalid in (float("nan"), float("inf")):
            for side in ("output", "target"):
                with self.subTest(invalid=invalid, side=side), self.assertRaises(ValueError):
                    x = torch.tensor([[invalid if side == "output" else 0.0]], requires_grad=True)
                    y = torch.tensor([[invalid if side == "target" else 0.0]])
                    _distribution_loss(x, y, torch.tensor([[True]]))
        with self.assertRaises(ValueError):
            _distribution_loss(torch.tensor([[1j]]), torch.tensor([[1j]]), torch.tensor([[True]]))

    def test_all_masked_nan_distribution_stays_differentiable_zero(self):
        block = ObservationBlock(x=torch.ones(1, 1), feature_ids=torch.tensor([0]),
                                 feature_mask=torch.tensor([True]), targets={"post_distribution": torch.tensor([[float("nan")]])},
                                 target_masks={"post_distribution": False})
        output = torch.tensor([[float("nan")]], requires_grad=True)
        result = compute_losses({"post_distribution": output}, block, REG_OFF)
        self.assertEqual(result["active_tasks"], [])
        self.assertEqual(result["total"].item(), 0.0)
        result["total"].backward()
        self.assertEqual(output.grad.item(), 0.0)

    def test_double_precision_gradcheck(self):
        x = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[0.5, -1.0], [1.0, 0.4], [2.0, 2.0]], dtype=torch.float64)
        mask = torch.ones_like(y, dtype=torch.bool)
        self.assertTrue(torch.autograd.gradcheck(lambda value: _distribution_loss(value, y, mask),
                                                (x,), eps=1e-6, atol=1e-5, rtol=1e-4))

    def test_chunk_boundary_matches_explicit_reference(self):
        torch.manual_seed(73)
        x = torch.randn(257, 2, requires_grad=True)
        y = torch.randn(261, 2) + 0.3
        value = _distribution_loss(x, y, torch.ones_like(y, dtype=torch.bool))
        reference = self.oracle(x.detach().double(), y.double())
        torch.testing.assert_close(value.double(), reference, atol=1e-8, rtol=1e-6)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
