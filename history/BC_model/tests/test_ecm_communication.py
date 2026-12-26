"""Focused behavioral, numerical and resource tests for sparse ECM/LR scores."""
import math
import unittest

import torch

from bc_model.ecm_communication import (
    ECMHead,
    compare_communications,
    spatial_ecm_communication,
    spatial_lr_communication,
)


def lr(expression, mask=None, positions=None, edges=None, groups=None, pairs=None, **kwargs):
    n = expression.shape[0]
    if mask is None:
        mask = torch.ones_like(expression, dtype=torch.bool)
    if positions is None:
        positions = torch.zeros((n, 2), dtype=expression.dtype, device=expression.device)
    if edges is None:
        edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64, device=expression.device)
    if groups is None:
        groups = torch.zeros(n, dtype=torch.int64, device=expression.device)
    if pairs is None:
        pairs = [("L", "R")]
    return spatial_lr_communication(expression, ["L", "R"], mask, positions, edges, groups, pairs,
                                    interaction_scale=kwargs.pop("interaction_scale", 1.0), **kwargs)


def ecm(ecm_values, expression, ecm_mask=None, expression_mask=None, ecm_positions=None,
        cell_positions=None, ecm_groups=None, cell_groups=None, edges=None, pairs=None,
        registered=True, **kwargs):
    m, n = ecm_values.shape[0], expression.shape[0]
    if ecm_mask is None:
        ecm_mask = torch.ones_like(ecm_values, dtype=torch.bool)
    if expression_mask is None:
        expression_mask = torch.ones_like(expression, dtype=torch.bool)
    if ecm_positions is None:
        ecm_positions = torch.zeros((m, 2), dtype=ecm_values.dtype, device=ecm_values.device)
    if cell_positions is None:
        cell_positions = torch.zeros((n, 2), dtype=expression.dtype, device=expression.device)
    if ecm_groups is None:
        ecm_groups = torch.zeros(m, dtype=torch.int64, device=ecm_values.device)
    if cell_groups is None:
        cell_groups = torch.zeros(n, dtype=torch.int64, device=expression.device)
    if edges is None:
        edges = torch.tensor([[0], [0]], dtype=torch.int64, device=ecm_values.device)
    if pairs is None:
        pairs = [("matrix", "R")]
    return spatial_ecm_communication(ecm_values, ["matrix"], ecm_mask, ecm_positions, ecm_groups,
                                     expression, ["R"], expression_mask, cell_positions, cell_groups,
                                     edges, pairs, registered=registered,
                                     interaction_scale=kwargs.pop("interaction_scale", 1.0), **kwargs)


class ECMHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.head = ECMHead(3, 2)
        self.base = torch.tensor([[1.0, 2.0, 3.0], [0.5, -0.5, 1.0]])
        self.values = torch.tensor([[2.0, float("nan")], [0.0, 5.0]])
        self.mask = torch.tensor([[True, False], [True, True]])

    def test_unregistered_bypass_and_missing_inputs(self):
        self.assertIsNone(self.head(None, None, None, None))
        self.assertIsNone(self.head(self.base, None, self.values, self.mask, registered=True))
        self.assertIsNone(self.head(self.base, self.base, None, self.mask, registered=True))
        self.assertIsNone(self.head(self.base, self.base, self.values, None, registered=True))
        with self.assertRaises(TypeError):
            self.head(self.base, self.base, self.values, self.mask, registered=1)

    def test_no_observed_measurements_is_unavailable(self):
        missing = torch.full((2, 2), float("nan"))
        result = self.head(self.base, self.base, missing, torch.zeros_like(missing, dtype=torch.bool), registered=True)
        self.assertIsNone(result)

    def test_equal_latents_zero_change_and_masked_nan(self):
        out = self.head(self.base, self.base, self.values, self.mask, registered=True)
        self.assertTrue(torch.equal(out["mask"], self.mask))
        self.assertTrue(torch.equal(out["change"][self.mask], torch.zeros(3)))
        self.assertTrue(torch.equal(out["values"][self.mask], self.values[self.mask]))
        self.assertTrue(torch.isfinite(out["uncertainty"][self.mask]).all())
        self.assertTrue((out["uncertainty"][self.mask] >= 0).all())
        for key in ("values", "change", "uncertainty"):
            self.assertTrue(torch.isnan(out[key][~self.mask]).all())

    def test_gradients_ignore_masked_nan(self):
        base = self.base.clone().requires_grad_()
        conditional = (self.base + 0.2).requires_grad_()
        values = self.values.clone().requires_grad_()
        out = self.head(base, conditional, values, self.mask, registered=True)
        loss = (out["values"][self.mask].sum() + out["change"][self.mask].sum()
                + out["uncertainty"][self.mask].sum())
        loss.backward()
        for tensor in (base, conditional, values, *self.head.parameters()):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertEqual(values.grad[0, 1].item(), 0.0)
        self.assertGreater(conditional.grad.abs().sum().item(), 0.0)

    def test_shapes_dtypes_and_observed_invalid_values(self):
        with self.assertRaises(ValueError):
            self.head(self.base[:, :2], self.base, self.values, self.mask, registered=True)
        with self.assertRaises(ValueError):
            self.head(self.base, self.base, self.values, self.mask.float(), registered=True)
        with self.assertRaises(ValueError):
            self.head(self.base, self.base, self.values.double(), self.mask, registered=True)
        with self.assertRaises(ValueError):
            self.head(self.base, self.base, self.values, ~self.mask, registered=True)
        with self.assertRaises(ValueError):
            ECMHead(0, 2)
        with self.assertRaises(ValueError):
            ECMHead(100_000, 100_000)

    def test_double_precision_and_signed_measurement(self):
        h = self.head.double()
        v = torch.tensor([[-3.0, 4.0]], dtype=torch.float64)
        z = torch.zeros((1, 3), dtype=torch.float64)
        out = h(z, z, v, torch.ones_like(v, dtype=torch.bool), registered=True)
        torch.testing.assert_close(out["values"], v)


class LRTests(unittest.TestCase):
    def test_direction_self_cross_group_and_distance(self):
        x = torch.tensor([[2.0, 7.0], [3.0, 5.0], [9.0, 11.0]])
        positions = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        edges = torch.tensor([[0, 1, 0, 1, 2], [1, 0, 0, 2, 2]])
        groups = torch.tensor([4, 4, 9])
        out = lr(x, positions=positions, edges=edges, groups=groups)
        self.assertEqual(out["edge_valid"].tolist(), [True, True, False, False, False])
        self.assertEqual(out["edge_available"][:, 0].tolist(), [True, True, False, False, False])
        self.assertAlmostEqual(out["edge_scores"][0, 0].item(), 10.0 / math.e, places=6)
        self.assertAlmostEqual(out["edge_scores"][1, 0].item(), 21.0 / math.e, places=6)
        self.assertTrue(torch.isnan(out["edge_scores"][2:]).all())
        self.assertEqual(out["available_count"].item(), 2)
        self.assertEqual(out["active_count"].item(), 2)
        self.assertAlmostEqual(out["total_strength"].item(), 31.0 / math.e, places=6)

    def test_observed_zero_differs_from_missing_and_absent_pair(self):
        x = torch.tensor([[0.0, 2.0], [3.0, 4.0]])
        mask = torch.tensor([[True, True], [True, False]])
        edges = torch.tensor([[0, 1], [0, 0]])
        # First is a self-loop. Add a distinct available zero by reversing inputs.
        edges = torch.tensor([[0, 0, 1], [1, 1, 0]])
        out = lr(x, mask=mask, edges=edges, pairs=[("L", "R"), ("unknown", "R")])
        self.assertTrue(torch.isnan(out["edge_scores"][:2, 0]).all())
        self.assertEqual(out["available_count"].tolist(), [1, 0])
        self.assertEqual(out["edge_scores"][2, 0].item(), 6.0)
        self.assertTrue(torch.isnan(out["total_strength"][1]))
        # Once receptor is observed, a measured zero has a real zero score.
        mask[1, 1] = True
        out = lr(x, mask=mask, edges=edges)
        self.assertEqual(out["edge_scores"][0, 0].item(), 0.0)
        self.assertTrue(out["edge_available"][0, 0])
        self.assertEqual(out["available_count"].item(), 3)
        self.assertEqual(out["active_count"].item(), 1)
        self.assertAlmostEqual(out["mean_strength"].item(), 2.0)

    def test_masked_nan_and_gradients(self):
        x = torch.tensor([[2.0, float("nan")], [3.0, 5.0]], requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        positions = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
        out = lr(x, mask=mask, positions=positions)
        self.assertTrue(out["edge_available"][0, 0])
        self.assertFalse(out["edge_available"][1, 0])
        (out["edge_scores"][out["edge_available"]].sum() + out["mean_strength"].sum()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(positions.grad).all())
        self.assertEqual(x.grad[0, 1].item(), 0.0)
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertGreater(positions.grad.abs().sum().item(), 0)

    def test_far_edge_tiny_scale_has_finite_zero_gradient(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        positions = torch.tensor([[0.0, 0.0], [1.0, 0.0]], requires_grad=True)
        out = lr(x, positions=positions, interaction_scale=1.2e-38)
        self.assertTrue(torch.equal(out["edge_scores"], torch.zeros(2, 1)))
        out["edge_scores"].sum().backward()
        self.assertTrue(torch.isfinite(positions.grad).all())
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_empty_edges_and_pairs_have_defined_shapes(self):
        x = torch.ones((2, 2))
        out = lr(x, edges=torch.empty((2, 0), dtype=torch.int64))
        self.assertEqual(tuple(out["edge_scores"].shape), (0, 1))
        self.assertTrue(torch.isnan(out["mean_strength"]).all())
        empty = lr(x, pairs=[])
        self.assertEqual(tuple(empty["edge_scores"].shape), (2, 0))
        self.assertEqual(tuple(empty["total_strength"].shape), (0,))
        self.assertEqual(tuple(compare_communications(empty, empty)["summary_available"].shape), (0,))

    def test_empty_features_and_unknown_pair(self):
        expression = torch.empty((2, 0))
        out = spatial_lr_communication(expression, [], torch.empty((2, 0), dtype=torch.bool),
            torch.zeros((2, 2)), torch.tensor([[0], [1]]), torch.tensor([0, 0]), [("L", "R")], interaction_scale=1.0)
        self.assertFalse(out["edge_available"].any())
        self.assertTrue(torch.isnan(out["edge_scores"]).all())
        self.assertTrue(torch.isnan(out["total_strength"]).all())

    def test_invalid_shapes_values_ids_and_scale(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            lr(x, mask=torch.ones_like(x))
        with self.assertRaises(ValueError):
            lr(x, edges=torch.tensor([[0], [2]]))
        with self.assertRaises(ValueError):
            lr(x, edges=torch.tensor([[-1], [0]]))
        with self.assertRaises(ValueError):
            lr(x, edges=torch.tensor([[0.0], [1.0]]))
        with self.assertRaises(ValueError):
            lr(x, positions=torch.tensor([[0.0, float("nan")], [1.0, 0.0]]))
        with self.assertRaises(ValueError):
            lr(torch.tensor([[1.0, float("nan")], [3.0, 4.0]]))
        with self.assertRaises(ValueError):
            lr(torch.tensor([[-1.0, 2.0], [3.0, 4.0]]))
        for scale in (0.0, -1.0, float("inf"), float("nan"), 1e-45):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                lr(x, interaction_scale=scale)
        with self.assertRaises(TypeError):
            lr(x, interaction_scale=True)
        with self.assertRaises(ValueError):
            lr(x, pairs=[("L", "R"), ("L", "R")])
        with self.assertRaises(ValueError):
            spatial_lr_communication(x, ["L", "L"], torch.ones_like(x, dtype=torch.bool),
                torch.zeros(2, 2), torch.tensor([[0], [1]]), torch.tensor([0, 0]), [("L", "L")], interaction_scale=1.0)

    def test_resource_caps_and_numeric_overflow(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            lr(x, max_edges=1)
        with self.assertRaises(ValueError):
            lr(x, max_pair_edges=1)
        with self.assertRaises(ValueError):
            lr(x, max_edges=1_000_001)
        with self.assertRaises(ValueError):
            lr(x, max_pair_edges=5_000_001)
        with self.assertRaises(ValueError):
            lr(torch.tensor([[3e38, 1.0], [1.0, 3e38]]))
        # Individually finite scores can still have a non-finite total.
        with self.assertRaises(ValueError):
            lr(torch.tensor([[2e38, 1.0], [1.0, 1.0]]), edges=torch.tensor([[0, 0], [1, 1]]))

    def test_duplicate_edges_are_counted_as_supplied(self):
        x = torch.tensor([[2.0, 1.0], [1.0, 3.0]])
        out = lr(x, edges=torch.tensor([[0, 0], [1, 1]]))
        self.assertEqual(out["available_count"].item(), 2)
        self.assertEqual(out["total_strength"].item(), 12.0)

    def test_numpy_integer_feature_ids_and_pairs(self):
        import numpy as np
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = spatial_lr_communication(x, np.array([10, 20]), torch.ones_like(x, dtype=torch.bool),
            torch.zeros(2, 2), torch.tensor([[0], [1]]), torch.tensor([0, 0]),
            np.array([[10, 20]]), interaction_scale=1.0)
        self.assertEqual(out["pairs"], ((10, 20),))
        self.assertEqual(out["edge_scores"].item(), 4.0)


class ECMCommunicationTests(unittest.TestCase):
    def test_unregistered_bypasses_all_inputs(self):
        self.assertIsNone(spatial_ecm_communication(None, None, None, None, None,
            None, None, None, None, None, None, None, interaction_scale=1.0))
        with self.assertRaises(TypeError):
            spatial_ecm_communication(None, None, None, None, None, None, None, None,
                None, None, None, None, registered="yes", interaction_scale=1.0)

    def test_ecm_to_cell_direction_cross_group_and_same_index(self):
        matrix = torch.tensor([[2.0], [7.0]])
        cells = torch.tensor([[3.0], [11.0]])
        edges = torch.tensor([[0, 0, 1], [0, 1, 1]])
        out = ecm(matrix, cells, ecm_positions=torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
                  cell_positions=torch.tensor([[1.0, 0.0], [2.0, 0.0]]),
                  ecm_groups=torch.tensor([0, 1]), cell_groups=torch.tensor([0, 1]), edges=edges)
        self.assertEqual(out["edge_valid"].tolist(), [True, False, True])
        self.assertAlmostEqual(out["edge_scores"][0, 0].item(), 6 / math.e, places=6)
        self.assertAlmostEqual(out["edge_scores"][2, 0].item(), 77 / math.e, places=5)
        self.assertTrue(torch.isnan(out["edge_scores"][1, 0]))
        self.assertEqual(out["available_count"].item(), 2)

    def test_masked_nan_zero_and_ecm_gradients(self):
        matrix = torch.tensor([[0.0], [float("nan")]], requires_grad=True)
        cells = torch.tensor([[2.0], [3.0]], requires_grad=True)
        matrix_mask = torch.tensor([[True], [False]])
        edges = torch.tensor([[0, 1], [0, 1]])
        out = ecm(matrix, cells, ecm_mask=matrix_mask, edges=edges)
        self.assertTrue(out["edge_available"][0, 0])
        self.assertFalse(out["edge_available"][1, 0])
        self.assertEqual(out["edge_scores"][0, 0].item(), 0.0)
        self.assertTrue(torch.isnan(out["edge_scores"][1, 0]))
        out["total_strength"].sum().backward()
        self.assertTrue(torch.isfinite(matrix.grad).all())
        self.assertTrue(torch.isfinite(cells.grad).all())
        self.assertEqual(matrix.grad[0, 0].item(), 2.0)
        self.assertEqual(matrix.grad[1, 0].item(), 0.0)

    def test_invalid_ecm_input_is_rejected(self):
        with self.assertRaises(ValueError):
            ecm(torch.tensor([[1.0]]), torch.tensor([[2.0]]), edges=torch.tensor([[1], [0]]))
        with self.assertRaises(ValueError):
            ecm(torch.tensor([[float("nan")]]), torch.tensor([[2.0]]))
        with self.assertRaises(ValueError):
            ecm(torch.tensor([[-1.0]]), torch.tensor([[2.0]]))
        with self.assertRaises(ValueError):
            ecm(torch.tensor([[1.0]]), torch.tensor([[2.0]]), cell_positions=torch.zeros(1, 3))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.before = lr(torch.tensor([[1.0, 1.0], [0.0, 1.0]]))
        self.after = lr(torch.tensor([[2.0, 1.0], [1.0, 1.0]]))

    def test_overall_quantity_and_average_separate(self):
        out = compare_communications(self.before, self.after)
        self.assertFalse(out["edge_aligned"])
        self.assertIsNone(out["edge_delta"])
        self.assertTrue(out["summary_available"].item())
        self.assertEqual(out["delta"]["available_count"].item(), 0.0)
        self.assertEqual(out["delta"]["active_count"].item(), 1.0)
        self.assertEqual(out["delta"]["mean_strength"].item(), 1.0)
        self.assertEqual(out["delta"]["total_strength"].item(), 2.0)

    def test_edge_comparison_requires_explicit_and_exact_alignment(self):
        out = compare_communications(self.before, self.after, matched_nodes=True)
        self.assertTrue(out["edge_aligned"])
        torch.testing.assert_close(out["edge_delta"], torch.tensor([[1.0], [1.0]]))
        reordered = lr(torch.tensor([[2.0, 1.0], [1.0, 1.0]]), edges=torch.tensor([[1, 0], [0, 1]]))
        shifted = lr(torch.tensor([[2.0, 1.0], [1.0, 1.0]]), positions=torch.ones(2, 2))
        regrouped = lr(torch.tensor([[2.0, 1.0], [1.0, 1.0]]), groups=torch.tensor([1, 1]))
        for incompatible in (reordered, shifted, regrouped):
            with self.subTest(incompatible=incompatible):
                result = compare_communications(self.before, incompatible, matched_nodes=True)
                self.assertFalse(result["edge_aligned"])
                self.assertIsNone(result["edge_delta"])
                self.assertTrue(result["summary_available"].item())

    def test_pair_order_and_missing_evidence(self):
        x = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        before = lr(x, pairs=[("L", "R"), ("absent", "R")])
        after = lr(x, pairs=[("absent", "R"), ("L", "R")])
        result = compare_communications(before, after, matched_nodes=True)
        self.assertFalse(result["edge_aligned"])
        self.assertEqual(result["pairs"], (("L", "R"), ("absent", "R")))
        self.assertEqual(result["summary_available"].tolist(), [True, False])
        self.assertEqual(result["delta"]["active_count"][0].item(), 0)
        for key in ("available_count", "active_count", "total_strength", "mean_strength"):
            self.assertTrue(torch.isnan(result["delta"][key][1]))
        absent = lr(x, pairs=[("L", "R")])
        result = compare_communications(before, absent)
        self.assertTrue(torch.isnan(result["after"]["available_count"][1]))

    def test_matched_edges_need_evidence_in_both(self):
        x = torch.tensor([[1.0, 1.0], [2.0, 1.0]])
        mask = torch.tensor([[True, True], [True, False]])
        before = lr(x)
        after = lr(x, mask=mask)
        result = compare_communications(before, after, matched_nodes=True)
        self.assertTrue(result["edge_aligned"])
        self.assertEqual(result["edge_available"][:, 0].tolist(), [False, True])
        self.assertTrue(torch.isnan(result["edge_delta"][0, 0]))
        self.assertEqual(result["edge_delta"][1, 0].item(), 0.0)
        self.assertEqual(result["delta"]["available_count"].item(), -1.0)

    def test_compare_gradients_ignore_missing_values(self):
        before_x = torch.tensor([[1.0, float("nan")], [2.0, 3.0]], requires_grad=True)
        after_x = torch.tensor([[2.0, float("nan")], [3.0, 4.0]], requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        before, after = lr(before_x, mask=mask), lr(after_x, mask=mask)
        result = compare_communications(before, after, matched_nodes=True)
        loss = result["edge_delta"][result["edge_available"]].sum() + result["delta"]["mean_strength"].sum()
        loss.backward()
        self.assertTrue(torch.isfinite(before_x.grad).all())
        self.assertTrue(torch.isfinite(after_x.grad).all())
        self.assertEqual(before_x.grad[0, 1].item(), 0.0)

    def test_none_bad_inputs_and_kind_mismatch(self):
        self.assertIsNone(compare_communications(None, self.after))
        with self.assertRaises(TypeError):
            compare_communications(self.before, self.after, matched_nodes=1)
        with self.assertRaises(ValueError):
            compare_communications({}, self.after)
        with self.assertRaises(ValueError):
            compare_communications(self.before, ecm(torch.ones(1, 1), torch.ones(1, 1)))

    def test_inconsistent_counts_and_summaries_are_rejected(self):
        invalid = dict(self.before)
        invalid["available_count"] = torch.tensor([100])
        with self.assertRaises(ValueError):
            compare_communications(invalid, self.after)
        invalid = dict(self.before)
        invalid["mean_strength"] = torch.tensor([100.0])
        with self.assertRaises(ValueError):
            compare_communications(invalid, self.after)
        masked = lr(torch.ones(2, 2), mask=torch.tensor([[True, True], [True, False]]))
        invalid = dict(masked)
        invalid["edge_scores"] = masked["edge_scores"].clone()
        invalid["edge_scores"][0, 0] = 0.0
        with self.assertRaises(ValueError):
            compare_communications(invalid, self.after)

    def test_numerical_gradient_check(self):
        x = torch.tensor([[1.3, 2.1], [3.2, 4.6]], dtype=torch.float64, requires_grad=True)
        pos = torch.tensor([[0.2, 0.3], [1.4, 0.6]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: lr(a, positions=b)["total_strength"],
                                                (x, pos), eps=1e-6, atol=1e-5, rtol=1e-4))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_forward_backward(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda", requires_grad=True)
        pos = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device="cuda", requires_grad=True)
        result = lr(x, positions=pos)
        result["total_strength"].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(pos.grad).all())
        self.assertTrue(compare_communications(result, result, matched_nodes=True)["edge_aligned"])


if __name__ == "__main__":
    unittest.main()
