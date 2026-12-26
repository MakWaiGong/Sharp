"""Hand-checkable patient-level survival regressions; no clinical claims."""
import math
import unittest

import torch

from bc_model.survival import PatientSurvivalHead, discrete_time_survival_nll


torch.set_num_threads(2)


class PatientSurvivalHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.head = PatientSurvivalHead(4, [0, 1, 2, 4], n_endpoints=2)

    def test_single_batch_and_selected_endpoint_shapes(self):
        for base, expected in ((torch.randn(4), (2, 3)), (torch.randn(5, 4), (5, 2, 3))):
            conditional = torch.randn_like(base)
            for stage in ("baseline", "conditional"):
                output = self.head(base, conditional, stage=stage)
                self.assertEqual(set(output), {"hazard_logits", "hazards", "survival"})
                for key in output:
                    self.assertEqual(output[key].shape, expected)
                selected = self.head(base, conditional, stage=stage, endpoint_id=1)
                for key in output:
                    torch.testing.assert_close(selected[key], output[key][..., 1:2, :])

    def test_baseline_is_independent_of_conditional_and_outcome_inputs(self):
        base = torch.randn(4, requires_grad=True)
        conditional = torch.randn(4, requires_grad=True)
        baseline = self.head(base, stage="baseline")["hazard_logits"]
        with_conditional = self.head(base, conditional, stage="baseline")["hazard_logits"]
        torch.testing.assert_close(baseline, with_conditional)
        with_conditional.sum().backward()
        self.assertIsNone(conditional.grad)
        self.assertTrue(all(p.grad is None for p in self.head.conditional_head.parameters()))
        with self.assertRaises(TypeError):
            self.head(base, stage="baseline", events=torch.ones(2))
        with self.assertRaises(TypeError):
            self.head(base, stage="baseline", times=torch.ones(2))

    def test_survival_is_product_of_one_minus_hazard_and_monotone(self):
        for stage in ("baseline", "conditional"):
            base = torch.randn(6, 4)
            output = self.head(base, torch.randn_like(base), stage=stage)
            hazards, survival = output["hazards"], output["survival"]
            self.assertTrue(((0 <= hazards) & (hazards <= 1)).all())
            self.assertTrue(((0 <= survival) & (survival <= 1)).all())
            self.assertTrue((survival[..., 1:] <= survival[..., :-1]).all())
            torch.testing.assert_close(survival, (1 - hazards).cumprod(dim=-1))

    def test_conditional_gradient_and_separate_head(self):
        base = torch.randn(2, 4, requires_grad=True)
        conditional = torch.randn(2, 4, requires_grad=True)
        logits = self.head(base, conditional, stage="conditional")["hazard_logits"]
        loss = discrete_time_survival_nll(logits, [[0.5, 1.0], [4.0, 1.5]],
                                          [[1, 0], [1, 0]], self.head.time_edges)
        loss.backward()
        self.assertTrue(torch.isfinite(base.grad).all())
        self.assertTrue(torch.isfinite(conditional.grad).all())
        self.assertGreater(base.grad.abs().sum().item(), 0)
        self.assertGreater(conditional.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.head.baseline_head.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.head.conditional_head.parameters()))

    def test_precise_edge_storage_survives_dtype_conversion_and_state_dict(self):
        edges = [0.0, 0.10000000001, 0.10000000002]
        model = PatientSurvivalHead(2, edges)
        expected = torch.tensor(edges, dtype=torch.float64)
        torch.testing.assert_close(model.time_edges, expected, rtol=0, atol=0)
        model.float().half().double()
        torch.testing.assert_close(model.time_edges, expected, rtol=0, atol=0)
        restored = PatientSurvivalHead(2, [0, 1, 2]).double()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored.time_edges, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_head_loss_and_backward(self):
        edges = [0.0, 0.10000000001, 0.10000000002]
        model = PatientSurvivalHead(4, edges).cuda()
        self.assertEqual(model.time_edges.device.type, "cuda")
        torch.testing.assert_close(model.time_edges.cpu(), torch.tensor(edges, dtype=torch.float64),
                                   rtol=0, atol=0)
        base = torch.randn(2, 4, device="cuda", requires_grad=True)
        conditional = torch.randn(2, 4, device="cuda", requires_grad=True)
        logits = model(base, conditional, stage="conditional")["hazard_logits"]
        loss = discrete_time_survival_nll(logits, [[0.0, 0.10000000001], [0.1, 0.1]],
                                          [[1, 1], [0, 0]], model.time_edges,
                                          [[True, True], [False, True]])
        self.assertEqual(loss.device.type, "cuda")
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(base.grad).all())
        self.assertTrue(torch.isfinite(conditional.grad).all())

    def test_invalid_model_configuration_and_forward_inputs(self):
        invalid_configs = [
            (0, [0, 1], 1), (True, [0, 1], 1), (2.0, [0, 1], 1),
            (2, [0, 1], 0), (2, [0, 1], -1), (2, [0, 1], True), (2, [0, 1], 1.0),
        ]
        for args in invalid_configs:
            with self.subTest(args=args), self.assertRaises(ValueError):
                PatientSurvivalHead(*args)
        invalid_edges = [[], [0], [1, 2], [0, -1], [0, 1, 1], [0, 2, 1],
                         [0, float("nan")], [0, float("inf")], [[0, 1]],
                         [False, True], [0j, 1j]]
        for edges in invalid_edges:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                PatientSurvivalHead(2, edges)
        base = torch.randn(4)
        with self.assertRaises(TypeError):
            self.head(base)
        for stage in ("", "control", None):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                self.head(base, stage=stage)
        for endpoint in (-1, 2, True, 0.0, "0"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                self.head(base, stage="baseline", endpoint_id=endpoint)
        for invalid in (torch.randn(3), torch.randn(1, 1, 4), torch.ones(4, dtype=torch.int64),
                        torch.tensor([0.0, float("nan"), 0.0, 0.0])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.head(invalid, stage="baseline")
        for invalid in (None, torch.randn(5), torch.randn(1, 4), torch.ones(4, dtype=torch.int64),
                        torch.tensor([0.0, float("inf"), 0.0, 0.0]), torch.randn(4, dtype=torch.float64)):
            with self.subTest(conditional=invalid), self.assertRaises(ValueError):
                self.head(base, invalid, stage="conditional")


class DiscreteSurvivalLossTests(unittest.TestCase):
    def setUp(self):
        self.edges = [0.0, 1.0, 2.0, 3.0]
        self.probs = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
        self.row = torch.logit(self.probs)

    def test_hand_calculated_event_boundaries(self):
        times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.999, 3.0]
        probabilities = [0.2, 0.2, 0.8 * 0.3, 0.8 * 0.3,
                         0.8 * 0.7 * 0.4, 0.8 * 0.7 * 0.4, 0.8 * 0.7 * 0.4]
        logits = self.row.repeat(len(times), 1)
        losses = discrete_time_survival_nll(logits, times, [1] * len(times), self.edges,
                                             reduction="none")
        expected = torch.tensor([-math.log(x) for x in probabilities], dtype=torch.float64)
        torch.testing.assert_close(losses, expected)
        torch.testing.assert_close(discrete_time_survival_nll(logits, times, [1] * len(times),
                                                             self.edges, reduction="sum"), expected.sum())
        torch.testing.assert_close(discrete_time_survival_nll(logits, times, [1] * len(times),
                                                             self.edges), expected.mean())

    def test_hand_calculated_censor_boundaries(self):
        times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        probabilities = [1.0, 1.0, 0.8, 0.8, 0.8 * 0.7, 0.8 * 0.7, 0.8 * 0.7 * 0.6]
        logits = self.row.repeat(len(times), 1)
        losses = discrete_time_survival_nll(logits, times, [0] * len(times), self.edges,
                                             reduction="none")
        expected = torch.tensor([-math.log(x) for x in probabilities], dtype=torch.float64)
        torch.testing.assert_close(losses, expected)

    def test_single_bin_first_last_and_boolean_events(self):
        logits = torch.logit(torch.tensor([[0.25], [0.25], [0.25]], dtype=torch.float64))
        result = discrete_time_survival_nll(logits, [0, 5, 5], [True, True, False],
                                           [0, 5], reduction="none")
        expected = torch.tensor([-math.log(0.25), -math.log(0.25), -math.log(0.75)],
                                dtype=torch.float64)
        torch.testing.assert_close(result, expected)

    def test_batched_mask_ignores_nonfinite_and_invalid_labels_and_logits(self):
        logits = self.row.repeat(2, 2, 1).requires_grad_()
        with torch.no_grad():
            logits[0, 1] = float("nan")
            logits[1, 0] = float("nan")
        times = [[1.0, float("nan")], [999, 2.0]]
        events = [[1, float("nan")], [-7, 0]]
        mask = [[True, False], [False, True]]
        losses = discrete_time_survival_nll(logits, times, events, self.edges, mask, reduction="none")
        expected = torch.tensor([[-math.log(0.8 * 0.3), 0.0],
                                 [0.0, -math.log(0.8 * 0.7)]], dtype=torch.float64)
        torch.testing.assert_close(losses, expected)
        mean = discrete_time_survival_nll(logits, times, events, self.edges, mask)
        torch.testing.assert_close(mean, expected.sum() / 2)
        mean.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0, 1].abs().sum().item(), 0)
        self.assertEqual(logits.grad[1, 0].abs().sum().item(), 0)
        self.assertGreater(logits.grad[0, 0].abs().sum().item(), 0)
        self.assertGreater(logits.grad[1, 1].abs().sum().item(), 0)

    def test_all_masked_zero_is_prediction_connected_for_all_reductions(self):
        for reduction in ("mean", "sum", "none"):
            with self.subTest(reduction=reduction):
                logits = torch.full((2, 3), float("nan"), requires_grad=True)
                result = discrete_time_survival_nll(logits, [float("nan")] * 2,
                                                    [float("nan")] * 2, self.edges,
                                                    [False, False], reduction=reduction)
                self.assertEqual(tuple(result.shape), (2,) if reduction == "none" else ())
                self.assertTrue(torch.equal(result, torch.zeros_like(result)))
                result.sum().backward()
                self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_float64_edges_times_and_events_are_not_first_rounded_to_float32(self):
        edges = [0, 0.10000000001, 0.10000000002]
        logits = torch.logit(torch.tensor([[0.2, 0.9]], dtype=torch.float64))
        right_boundary = discrete_time_survival_nll(logits, [0.10000000001], [1], edges)
        self.assertAlmostEqual(right_boundary.item(), -math.log(0.8 * 0.9), places=12)
        before_boundary = discrete_time_survival_nll(logits, [0.100000000005], [1], edges)
        self.assertAlmostEqual(before_boundary.item(), -math.log(0.2), places=12)
        with self.assertRaises(ValueError):
            discrete_time_survival_nll(logits, [0], [1.00000000001], edges)
        with self.assertRaises(ValueError):
            discrete_time_survival_nll(logits, [-1e-100], [1], edges)
        with self.assertRaises(ValueError):
            discrete_time_survival_nll(logits, [0.10000000003], [1], edges)
        # Values outside float32's finite range remain valid float64 boundaries.
        extreme_edges = [0.0, 1e-300, 1e100]
        head = PatientSurvivalHead(1, extreme_edges)
        torch.testing.assert_close(head.time_edges, torch.tensor(extreme_edges, dtype=torch.float64),
                                   rtol=0, atol=0)
        extreme_boundary = discrete_time_survival_nll(logits, [1e-300], [1], extreme_edges)
        self.assertAlmostEqual(extreme_boundary.item(), -math.log(0.8 * 0.9), places=12)

    def test_extreme_logits_are_stable_and_have_gradients(self):
        logits = torch.tensor([[-1000.0, 1000.0, -1000.0], [1000.0, -1000.0, 1000.0]],
                              dtype=torch.float64, requires_grad=True)
        loss = discrete_time_survival_nll(logits, [3, 2], [1, 0], self.edges)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_gradcheck_for_event_and_censor(self):
        logits = torch.tensor([[0.2, -0.3, 0.8], [-0.4, 0.1, 0.9]],
                              dtype=torch.float64, requires_grad=True)
        def objective(value):
            return discrete_time_survival_nll(value, [1.0, 2.5], [1, 0], self.edges)
        self.assertTrue(torch.autograd.gradcheck(objective, (logits,)))

    def test_invalid_loss_shapes_types_labels_and_reduction(self):
        logits = self.row.repeat(2, 1)
        valid = dict(hazard_logits=logits, times=[0.5, 1.0], events=[1, 0], time_edges=self.edges)
        invalid = [
            {"hazard_logits": torch.ones(3)},
            {"hazard_logits": torch.ones(2, 3, dtype=torch.int64)},
            {"hazard_logits": torch.ones(2, 3, 1, 1)},
            {"times": [0.0]}, {"events": [[1, 0]]},
            {"time_edges": [0, 1, 2]}, {"time_edges": [0, 1, 1, 3]},
            {"mask": [1, 0]}, {"mask": [1.0, 0.0]}, {"mask": True},
            {"mask": [[True, False]]}, {"reduction": "invalid"},
            {"times": [float("nan"), 1.0]}, {"times": [float("inf"), 1.0]},
            {"times": [-0.1, 1.0]}, {"times": [3.1, 1.0]},
            {"events": [2, 0]}, {"events": [-1, 0]}, {"events": [0.5, 0]},
            {"events": [float("nan"), 0]}, {"events": [float("inf"), 0]},
            {"events": [0j, 1j]},
            {"hazard_logits": torch.tensor([[float("nan"), 0, 0], [0, 0, 0]])},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                discrete_time_survival_nll(**(valid | changes))


if __name__ == "__main__":
    unittest.main()
