"""Synthetic-only checks of the TME-JEPA adapters, independent of data and scoring."""
import math
import unittest

import torch

from bc_model.tme_future import (
    ConditionalSetDecoder, DensityResidualHead, Protein38Head, ResponseHead, weighted_mmd2,
)


class FutureHeadsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(43)
        self.z0, self.z1, self.c = (torch.randn(2, 6, requires_grad=True) for _ in range(3))

    def assert_gradient(self, tensor):
        self.assertIsNotNone(tensor.grad)
        self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertGreater(tensor.grad.abs().max().item(), 0)

    def test_density_no_change_and_negative_prediction_are_preserved(self):
        head = DensityResidualHead(6)
        baseline = torch.tensor([0., 1.5])
        with torch.no_grad():
            head.residual.weight.zero_()
            head.residual.bias.zero_()
            absolute, change = head(self.z0, self.z1, self.c, baseline)
            torch.testing.assert_close(absolute, baseline)
            torch.testing.assert_close(change, torch.zeros(2))
            head.residual.bias.fill_(-1.)
        absolute, change = head(self.z0, self.z1, self.c, baseline)
        torch.testing.assert_close(absolute, torch.tensor([-1., .5]))
        torch.testing.assert_close(change, absolute - baseline)
        for bad in (baseline[:, None], torch.tensor([-1., 0.]), torch.tensor([0., math.nan])):
            with self.assertRaises(ValueError):
                head(self.z0, self.z1, self.c, bad)

    def test_density_and_protein_have_separate_differentiable_readouts(self):
        absolute, _ = DensityResidualHead(6)(self.z0, self.z1, self.c, torch.ones(2))
        absolute.sum().backward()
        for tensor in (self.z0, self.z1, self.c):
            self.assert_gradient(tensor)
            tensor.grad = None
        means = Protein38Head(6)(self.z0, self.z1)
        self.assertEqual(means.shape, (2, 38))
        means.sum().backward()
        self.assert_gradient(self.z0)
        self.assert_gradient(self.z1)
        self.assertIsNone(self.c.grad)

    def test_static_and_aux_use_baseline_only_and_separate_endpoints(self):
        for mode in ("static", "aux"):
            head = ResponseHead(6, ["A", "B"], mode)
            logits = head(self.z0, self.c, endpoint="A")
            self.assertEqual(logits.shape, (2,))
            logits.sum().backward()
            self.assert_gradient(head.heads["A"].weight)
            self.assertIsNone(head.heads["B"].weight.grad)
            for kwargs in ({"z1_pred": self.z1}, {"oof_density": torch.ones(2)}):
                with self.assertRaises(ValueError):
                    head(self.z0, self.c, endpoint="A", **kwargs)
            with self.assertRaises(ValueError):
                head(self.z0, self.c, endpoint="C")
        with self.assertRaises(ValueError):
            ResponseHead(6, ["A", "A"])

    def test_latent_requires_prediction_and_propagates_clinical_gradients(self):
        head = ResponseHead(6, ["A"], "latent")
        with self.assertRaises(ValueError):
            head(self.z0, self.c, endpoint="A")
        head(self.z0, self.c, endpoint="A", z1_pred=self.z1).sum().backward()
        for tensor in (self.z0, self.z1, self.c):
            self.assert_gradient(tensor)

    def test_explicit_requires_per_row_attestation_and_freezes_shared_routes(self):
        head = ResponseHead(6, ["A"], "explicit")
        density = torch.tensor([-1., 2.], requires_grad=True)
        valid = torch.ones(2, dtype=torch.bool)
        for bad in (None, True, torch.ones(2), valid[:, None], torch.tensor([True, False])):
            with self.assertRaises(ValueError):
                head(self.z0, self.c, endpoint="A", oof_density=density, oof_valid=bad)
        for bad in (None, density[:, None], torch.tensor([0., math.inf])):
            with self.assertRaises(ValueError):
                head(self.z0, self.c, endpoint="A", oof_density=bad, oof_valid=valid)
        with torch.no_grad():
            head.heads["A"].weight.fill_(1.)
            head.heads["A"].bias.zero_()
        logits = head(self.z0, self.c, endpoint="A", oof_density=density, oof_valid=valid)
        torch.testing.assert_close(logits, self.z0.sum(-1) + self.c.sum(-1) + density)
        logits.sum().backward()
        self.assert_gradient(head.heads["A"].weight)
        for tensor in (density, self.z0, self.c):
            self.assertIsNone(tensor.grad)

    def test_decoder_fixed_budget_and_input_slot_permutation_invariance(self):
        decoder = ConditionalSetDecoder(6, k=4)
        base, future = torch.randn(2, 3, 6), torch.randn(2, 7, 6)
        result = decoder(base, future, self.c)
        self.assertEqual([x.shape for x in result], [(2, 4, 50), (2, 4, 2), (2, 4)])
        self.assertTrue((result[2] >= 0).all())
        torch.testing.assert_close(result[2].sum(1), torch.ones(2))
        permuted = decoder(base.flip(1), future.roll(2, 1), self.c)
        for before, after in zip(result, permuted):
            torch.testing.assert_close(before, after)
        with self.assertRaises(TypeError):
            decoder(base, future, self.c, target_count=17)
        with self.assertRaises(ValueError):
            decoder(base, future[:, :0], self.c)
        with self.assertRaises(ValueError):
            ConditionalSetDecoder(6, k=0)

    def test_registered_synthetic_set_loss_backpropagates_through_queries_and_mass(self):
        decoder = ConditionalSetDecoder(6, k=3, expression_dim=2)
        expression, xy, mass = decoder(self.z0, self.z1, self.c)
        for tensor in (expression, xy, mass):
            tensor.retain_grad()
        points = torch.cat((expression, xy), dim=-1)
        loss = weighted_mmd2(points, torch.randn(2, 5, 4), mass, bandwidth=2.)
        loss.backward()
        for tensor in (expression, xy, mass, decoder.queries, self.z0, self.z1, self.c):
            self.assert_gradient(tensor)


class WeightedMMDTests(unittest.TestCase):
    def test_weighted_two_atom_formula_and_permutation(self):
        x = torch.tensor([[[0.], [2.]]])
        y = torch.tensor([[[2.], [0.], [11.]]])
        a, b = torch.tensor([[1., 3.]]), torch.tensor([[2., 2., 0.]])
        loss = weighted_mmd2(x, y, a, b, bandwidth=2.)
        self.assertAlmostEqual(loss.item(), 2 * .25**2 * (1 - math.exp(-.5)))
        torch.testing.assert_close(loss, weighted_mmd2(y.flip(1), x, b.flip(1), a, bandwidth=2.))
        self.assertAlmostEqual(weighted_mmd2(x, y, None, b).item(), 0.)

    def test_batch_is_not_pooled_across_examples(self):
        x = torch.tensor([[[0.]], [[2.]]])
        loss = weighted_mmd2(x, x.flip(0))
        self.assertAlmostEqual(loss.item(), 2 * (1 - math.exp(-2)), places=6)

    def test_invalid_evidence_is_not_treated_as_zero_loss(self):
        x = torch.ones(2, 2, 1)
        for bad in (torch.zeros(2, 2), torch.tensor([[1., 1.], [2., -1.]]),
                    torch.full((2, 2), math.nan), torch.ones(2, 1)):
            with self.assertRaises(ValueError):
                weighted_mmd2(x, x, target_weights=bad)
        for target in (x[:, :0], x[:1], x.expand(2, 2, 3), x * math.inf):
            with self.assertRaises(ValueError):
                weighted_mmd2(x, target)
        for bad in (0., math.nan, math.inf):
            with self.assertRaises(ValueError):
                weighted_mmd2(x, x, bandwidth=bad)
