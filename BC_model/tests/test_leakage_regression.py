"""Formula/clinical-leakage regressions for the task-8 independent audit.

The patient API was frozen by lead on 2026-12-04: forward_patient only accepts
one identified patient, consistent condition/endpoint/time, and explicitly
baseline input_phase metadata. Phase declarations are not provenance proof.
No production code is edited or monkey-patched on disk by these tests.
"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

import bc_model.backbone as backbone_module
from bc_model.backbone import HierarchicalBackbone
from bc_model.heads import TaskHeads
from bc_model.losses import compute_losses
from test_math_contract import (
    ContractCase, HEAD_KEYS, REGULARIZERS_OFF, all_targets,
    make_block, predict, select_rows,
)


def declared_baseline(block):
    return replace(block, metadata={**block.metadata, "input_phase": "baseline"})


class ClinicalLeakageLowLevelTests(ContractCase):
    def test_prediction_does_not_read_targets_or_target_masks(self):
        class Unreadable(dict):
            def _forbidden(self, *args, **kwargs):
                raise AssertionError("Predictor attempted to read observed clinical targets/masks")
            __getitem__ = _forbidden
            __iter__ = _forbidden
            items = _forbidden
            keys = _forbidden
            values = _forbidden
            get = _forbidden

        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        reference = predict(backbone, heads, self.block)
        poisoned = replace(self.block, targets=Unreadable(post_programs=torch.ones(4)),
                           target_masks=Unreadable(post_programs=True))
        actual = predict(backbone, heads, poisoned)
        for name in ("baseline", "conditional"):
            self.assertSameLocalState(reference[name], actual[name])
        for key in HEAD_KEYS:
            self.assertClose(reference[key], actual[key], msg=key)

    def test_observed_post_and_response_targets_have_no_prediction_gradient_path(self):
        post = torch.randn(self.config.n_programs, requires_grad=True)
        observed_response = torch.tensor(1., requires_grad=True)
        block = replace(self.block, targets={"post_programs": post, "response": observed_response})
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, block)
        value = pred["response_logit"] + pred["post_programs"].square().sum()
        gradients = torch.autograd.grad(value, (post, observed_response), allow_unused=True)
        self.assertEqual(gradients, (None, None), "Observed outcomes leaked into predicted representations")

    def test_no_observed_targets_means_no_supervised_clinical_loss(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, self.block)
        losses = compute_losses(pred, self.block)
        self.assertTrue(set(losses["active_tasks"]).issubset(REGULARIZERS_OFF),
                        "Unlabelled observations acquired pseudo clinical/post-treatment labels")

    def test_per_unit_clinical_response_labels_are_rejected(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, self.block)
        illegal = replace(self.block, targets={"response": torch.ones(self.block.n_obs)})
        with self.assertRaisesRegex(ValueError, "scalar|patient|per unit"):
            compute_losses(pred, illegal, REGULARIZERS_OFF)

    def test_internal_region_propagation_ignores_diagonal_even_when_raw_graph_has_one(self):
        model = HierarchicalBackbone(self.config).eval()
        reference = model(self.block)
        original_pool = backbone_module._pool_regions

        def add_diagonal(*args, **kwargs):
            tokens, mass, graph = original_pool(*args, **kwargs)
            diagonal = 1000. * torch.eye(graph.shape[-1], dtype=graph.dtype, device=graph.device)
            return tokens, mass, graph + diagonal.unsqueeze(0)

        # Only a runtime interception of the graph result; no implementation edits.
        with patch.object(backbone_module, "_pool_regions", new=add_diagonal):
            changed = model(self.block)
        for name in reference:
            self.assertClose(reference[name].z, changed[name].z,
                             msg=f"{name}: region self edges incorrectly participated in propagation")
            self.assertClose(reference[name].h, changed[name].h)
            self.assertClose(reference[name].s, changed[name].s)
            self.assertTrue((reference[name].region_graph.diagonal(dim1=-2, dim2=-1) > 0).any())

    def test_arbitrary_region_labels_can_be_renamed_independently_in_each_group(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        pred = predict(backbone, heads, self.block)
        labels = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
        renamed = torch.tensor([7, 7, 18, 18, 901, 901, 77, 77])
        a = compute_losses(pred, replace(self.block, targets={"region_labels": labels}), REGULARIZERS_OFF)
        b = compute_losses(pred, replace(self.block, targets={"region_labels": renamed}), REGULARIZERS_OFF)
        self.assertClose(a["total"], b["total"],
                         msg="Region supervision coupled arbitrary labels across independent FOVs")


class PatientAggregationLeakageTests(ContractCase):
    def setUp(self):
        super().setUp()
        # An unfinished integration is an explicit import ERROR, never a skip.
        from bc_model.model import BCModel
        self.model = BCModel(self.config).eval()
        self.first = declared_baseline(self.block)
        second = select_rows(self.block, torch.tensor([0, 1, 4, 5, 6]))
        self.second = declared_baseline(replace(second, sample_id="second-baseline-sample",
                                               x=second.x * 1.7 + 0.3))

    def patient(self, first=None, second=None):
        return self.model.forward_patient([
            self.first if first is None else first,
            self.second if second is None else second,
        ])

    def assertPatientPredictionSame(self, first, second):
        self.assertClose(first["response_logit"], second["response_logit"])
        self.assertEqual(first["patient_id"], second["patient_id"])
        self.assertEqual(first["endpoint_id"], second["endpoint_id"])
        for a, b in zip(first["blocks"], second["blocks"]):
            for stage in ("baseline", "conditional"):
                if a[stage] is None:
                    self.assertIsNone(b[stage])
                else:
                    self.assertSameLocalState(a[stage], b[stage])
            for key in HEAD_KEYS:
                if a[key] is None:
                    self.assertIsNone(b[key])
                else:
                    self.assertClose(a[key], b[key], msg=key)

    def test_patient_api_returns_one_response_and_explicit_patient_identity(self):
        output = self.patient()
        self.assertEqual(set(output), {"blocks", "response_logit", "patient_id", "endpoint_id", "aggregation"})
        self.assertEqual(len(output["blocks"]), 2)
        self.assertEqual(output["response_logit"].shape, torch.Size([]))
        self.assertFinite(output["response_logit"])
        self.assertEqual(output["patient_id"], self.first.patient_id)
        self.assertEqual(output["endpoint_id"], self.first.endpoint_id)
        self.assertEqual(output["aggregation"], "equal_block_mean")

    def test_aggregate_response_uses_equal_block_mean_not_spot_repetition(self):
        original = TaskHeads.response_from_pooled
        calls = []

        def spy(instance, base, conditional, block):
            result = original(instance, base, conditional, block)
            calls.append((base, conditional, result))
            return result

        with patch.object(TaskHeads, "response_from_pooled", new=spy):
            output = self.patient()
        self.assertTrue(calls)
        base = torch.stack([item["baseline"].pooled for item in output["blocks"]]).mean(0)
        conditional = torch.stack([item["conditional"].pooled for item in output["blocks"]]).mean(0)
        self.assertClose(calls[-1][0], base)
        self.assertClose(calls[-1][1], conditional)
        self.assertClose(calls[-1][2], output["response_logit"])

    def test_rejects_mixed_patient_even_when_sample_and_group_ids_match(self):
        changed = replace(self.second, patient_id="different-real-patient", sample_id=self.first.sample_id)
        with self.assertRaisesRegex(ValueError, "patient"):
            self.patient(second=changed)

    def test_rejects_empty_or_whitespace_patient_identity(self):
        for identity in ("", "   "):
            with self.subTest(identity=repr(identity)):
                with self.assertRaisesRegex(ValueError, "patient"):
                    self.patient(first=replace(self.first, patient_id=identity),
                                 second=replace(self.second, patient_id=identity))

    def test_rejects_endpoint_mismatch(self):
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.patient(second=replace(self.second, endpoint_id=1))

    def test_rejects_condition_mismatch(self):
        with self.assertRaisesRegex(ValueError, "condition"):
            self.patient(second=replace(self.second, condition_id=2))

    def test_rejects_transition_mode_mismatch(self):
        with self.assertRaisesRegex(ValueError, "mode|transition"):
            self.patient(second=replace(self.second, transition_mode="cohort"))

    def test_rejects_horizon_availability_mismatch(self):
        with self.assertRaisesRegex(ValueError, "horizon|time"):
            self.patient(second=replace(self.second, horizon_known=False))

    def test_rejects_inconsistent_known_followup_horizon(self):
        with self.assertRaisesRegex(ValueError, "horizon|time"):
            self.patient(second=replace(self.second, horizon=14.))

    def test_unavailable_horizon_numeric_payload_is_not_a_clinical_input(self):
        first = replace(self.first, horizon_known=False, horizon=0.)
        second = replace(self.second, horizon_known=False, horizon=300.)
        reference = self.patient(first=first, second=replace(second, horizon=0.))
        changed = self.patient(first=first, second=second)
        self.assertPatientPredictionSame(reference, changed)

    def test_rejects_explicit_post_on_unknown_and_absent_input_phase(self):
        for phase in ("post", "on", "unknown", "", None):
            with self.subTest(phase=phase):
                metadata = {**self.second.metadata}
                if phase is None:
                    metadata.pop("input_phase", None)
                else:
                    metadata["input_phase"] = phase
                with self.assertRaisesRegex(ValueError, "baseline|phase"):
                    self.patient(second=replace(self.second, metadata=metadata))

    def test_empty_patient_block_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.forward_patient([])

    def test_post_target_intervention_does_not_change_any_patient_prediction(self):
        reference = self.patient()
        target_first = all_targets(self.config, self.first)
        target_second = {
            "response": torch.tensor(0.),
            "post_programs": torch.full((self.config.n_programs,), 1e6),
            "post_distribution": torch.full((13, self.config.n_programs), -1e6),
            "post_composition": torch.tensor([0.1, 0.7, 0.2]),
        }
        # Conflicting observed responses cannot influence forward (loss API is separate).
        changed = self.patient(first=replace(self.first, targets=target_first),
                               second=replace(self.second, targets=target_second))
        self.assertPatientPredictionSame(reference, changed)

    def test_patient_response_has_no_autograd_path_to_observed_outcomes(self):
        response = torch.tensor(1., requires_grad=True)
        post = torch.ones(self.config.n_programs, requires_grad=True)
        block = replace(self.first, targets={"response": response, "post_programs": post})
        output = self.patient(first=block)
        gradients = torch.autograd.grad(output["response_logit"], (response, post), allow_unused=True)
        self.assertEqual(gradients, (None, None))

    def test_post_roi_area_and_density_availability_do_not_enter_clinical_response(self):
        first = self.patient()
        second = self.patient(first=replace(self.first, target_area=100000., density_enabled=False),
                              second=replace(self.second, target_area=None, density_enabled=False))
        self.assertClose(first["response_logit"], second["response_logit"],
                         msg="Followup ROI area availability leaked into clinical response features")
        for a, b in zip(first["blocks"], second["blocks"]):
            self.assertSameLocalState(a["baseline"], b["baseline"])
            self.assertSameLocalState(a["conditional"], b["conditional"])

    def test_baseline_only_patient_uses_explicit_nonconditional_response(self):
        first = replace(self.first, condition_id=-1, transition_mode="disabled")
        second = replace(self.second, condition_id=-1, transition_mode="disabled")
        result = self.patient(first=first, second=second)
        self.assertFinite(result["response_logit"])
        self.assertEqual(result["response_logit"].shape, torch.Size([]))
        for output in result["blocks"]:
            self.assertIsNone(output["conditional"])
            self.assertIsNone(output["post_programs"])

    def test_unknown_phase_remains_usable_only_for_ordinary_exploratory_forward(self):
        unknown = replace(self.block, metadata={"input_phase": "unknown"})
        result = self.model(unknown)
        self.assertStageFinite(result["baseline"])
        with self.assertRaisesRegex(ValueError, "baseline|phase"):
            self.model.forward_patient([unknown])

    def test_patient_inference_does_not_mutate_or_synthesize_target_labels(self):
        first_targets, second_targets = self.first.targets, self.second.targets
        self.patient()
        self.assertIs(self.first.targets, first_targets)
        self.assertIs(self.second.targets, second_targets)
        self.assertEqual(self.first.targets, {})
        self.assertEqual(self.second.targets, {})

    def test_rejects_duplicate_or_empty_sample_ids_in_patient_pool(self):
        for sample_id in (self.first.sample_id, "", "   "):
            with self.subTest(sample_id=repr(sample_id)):
                with self.assertRaisesRegex(ValueError, "sample"):
                    self.patient(second=replace(self.second, sample_id=sample_id))

    def test_rejects_placeholder_unknown_patient_ids(self):
        for patient_id in ("unknown", "None", "NaN", "NA"):
            with self.subTest(patient_id=patient_id):
                with self.assertRaisesRegex(ValueError, "[Pp]atient"):
                    self.patient(first=replace(self.first, patient_id=patient_id),
                                 second=replace(self.second, patient_id=patient_id))

    def test_patient_response_loss_is_exactly_one_bce_and_has_analytic_gradient(self):
        from bc_model.model import compute_patient_response_loss
        original = self.patient()
        for label in (0., 1.):
            with self.subTest(label=label):
                logit = original["response_logit"].detach().clone().requires_grad_(True)
                output = {**original, "response_logit": logit}
                target = torch.tensor(label)
                loss = compute_patient_response_loss(output, target)
                expected = torch.nn.functional.binary_cross_entropy_with_logits(logit, target)
                self.assertEqual(loss.shape, torch.Size([]))
                self.assertClose(loss, expected)
                gradient, = torch.autograd.grad(loss, logit)
                self.assertClose(gradient, logit.sigmoid().detach() - target,
                                 msg="Response was multiplied by block/spot count or detached")

    def test_patient_response_loss_does_not_sum_or_read_per_block_labels(self):
        from bc_model.model import compute_patient_response_loss
        original = self.patient()
        target = torch.tensor(1.)
        reference = compute_patient_response_loss(original, target)
        forged_block_labels = {**original, "blocks": [
            {"response_logit": torch.tensor(float("nan")), "observed_response": -999}
            for _ in range(31)
        ]}
        actual = compute_patient_response_loss(forged_block_labels, target)
        self.assertClose(actual, reference,
                         msg="Patient loss inspected or replicated per-block clinical responses")

    def test_patient_response_loss_mask_false_ignores_invalid_targets_with_connected_zero(self):
        from bc_model.model import compute_patient_response_loss
        original = self.patient()
        logit = original["response_logit"].detach().clone().requires_grad_(True)
        output = {**original, "response_logit": logit}
        loss = compute_patient_response_loss(output, torch.full((17,), float("nan")), mask=False)
        self.assertFinite(loss)
        self.assertEqual(loss.item(), 0.)
        gradient, = torch.autograd.grad(loss, logit)
        self.assertEqual(gradient.item(), 0.)

    def test_patient_response_loss_missing_target_is_connected_zero(self):
        from bc_model.model import compute_patient_response_loss
        output = self.patient()
        loss = compute_patient_response_loss(output, None)
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(loss.requires_grad)
        gradient, = torch.autograd.grad(loss, output["response_logit"])
        self.assertEqual(gradient.item(), 0.)

    def test_patient_response_loss_rejects_nonbinary_nonfinite_and_spot_labels(self):
        from bc_model.model import compute_patient_response_loss
        output = self.patient()
        for target in (torch.tensor(-1.), torch.tensor(0.3), torch.tensor(2.),
                       torch.tensor(float("nan")), torch.tensor(float("inf")),
                       torch.tensor([0., 1.]), torch.zeros(self.first.n_obs)):
            with self.subTest(target=str(target)):
                with self.assertRaisesRegex(ValueError, "binary|scalar"):
                    compute_patient_response_loss(output, target)

    def test_patient_response_loss_backpropagates_to_each_baseline_block(self):
        from bc_model.model import compute_patient_response_loss
        x_first = self.first.x.clone().requires_grad_(True)
        x_second = self.second.x.clone().requires_grad_(True)
        output = self.patient(first=replace(self.first, x=x_first),
                              second=replace(self.second, x=x_second))
        loss = compute_patient_response_loss(output, torch.tensor(1.))
        gradients = torch.autograd.grad(loss, (x_first, x_second))
        for block, gradient in zip((self.first, self.second), gradients):
            self.assertFinite(gradient)
            self.assertGreater(gradient.abs().max().item(), 1e-10,
                               "An eligible baseline block had no actual patient-response gradient")
            self.assertTrue(torch.equal(gradient[~block.feature_mask],
                                        torch.zeros_like(gradient[~block.feature_mask])))


class NumericalLossBoundaryRegressionTests(ContractCase):
    @staticmethod
    def explicit_mmd(x, y):
        def kernel(a, b):
            distance = (a[:, None, :] - b[None, :, :]).square().sum(-1) / a.shape[1]
            return (torch.exp(-distance / 0.5) + torch.exp(-distance / 2.0)
                    + torch.exp(-distance / 8.0)).mean() / 3.0
        return (kernel(x, x) + kernel(y, y) - 2 * kernel(x, y)).clamp_min(0)

    def test_mmd_common_offset_matches_independent_float64_value_and_gradient(self):
        torch.manual_seed(611)
        x = (torch.randn(32, 3) + 10000.).requires_grad_(True)
        y = torch.randn(37, 3) + 0.8 + 10000.
        reference_x = x.detach().double().requires_grad_(True)
        reference = self.explicit_mmd(reference_x, y.double())
        block = replace(self.block, targets={"post_distribution": y})
        result = compute_losses({"post_distribution": x}, block, REGULARIZERS_OFF)
        actual = result["components"]["post_distribution"]
        self.assertFinite(actual)
        self.assertClose(actual.double(), reference, atol=1e-6, rtol=2e-5,
                         msg="MMD lost common-offset invariance through cancellation in distances")
        actual_gradient, = torch.autograd.grad(actual, x)
        expected_gradient, = torch.autograd.grad(reference, reference_x)
        self.assertFinite(actual_gradient)
        self.assertClose(actual_gradient.double(), expected_gradient, atol=2e-6, rtol=1e-3)

    def test_mmd_extreme_but_finite_program_values_have_finite_backward(self):
        x = torch.tensor([[1e20, 1e20], [2e20, 2e20]], requires_grad=True)
        y = torch.tensor([[1e20, 1e20], [3e20, 3e20]])
        block = replace(self.block, targets={"post_distribution": y})
        result = compute_losses({"post_distribution": x}, block, REGULARIZERS_OFF)
        actual = result["components"]["post_distribution"]
        self.assertFinite(actual)
        reference = self.explicit_mmd(x.detach().double(), y.double())
        self.assertClose(actual.double(), reference, atol=1e-7, rtol=1e-6)
        actual.backward()
        self.assertFinite(x.grad, "MMD finite-valued input backward")


class BiologicalTargetDomainRegressionTests(ContractCase):
    def test_measured_negative_density_and_counts_are_rejected(self):
        for key in ("post_density", "post_counts"):
            with self.subTest(target=key):
                block = replace(self.block, targets={key: torch.tensor([0.2, -0.1, 0.4])})
                with self.assertRaises(ValueError):
                    compute_losses({key: torch.ones(3, requires_grad=True)}, block, REGULARIZERS_OFF)

    def test_complete_measured_compositions_must_be_probabilities_summing_to_one(self):
        absent_pi = make_block(self.config, with_pi=False)
        for key in ("post_composition", "composition_base"):
            for row in (torch.tensor([-0.1, 0.5, 0.6]), torch.tensor([0.1, 1.1, -0.2]),
                        torch.tensor([0.2, 0.2, 0.2]), torch.tensor([0.5, 0.5, 0.5])):
                with self.subTest(target=key, row=str(row)):
                    target = row if key == "post_composition" else row.repeat(absent_pi.n_obs, 1)
                    pred = torch.full_like(target, 1 / 3, requires_grad=True)
                    block = replace(absent_pi, targets={key: target})
                    with self.assertRaises(ValueError):
                        compute_losses({key: pred}, block, REGULARIZERS_OFF)

    def test_partial_composition_observations_do_not_require_observed_mass_one(self):
        target = torch.tensor([0.2, float("nan"), 0.3])
        mask = torch.tensor([True, False, True])
        pred = torch.tensor([0.3, 0.3, 0.4], requires_grad=True)
        block = replace(self.block, targets={"post_composition": target},
                        target_masks={"post_composition": mask})
        result = compute_losses({"post_composition": pred}, block, REGULARIZERS_OFF)
        self.assertIn("post_composition", result["active_tasks"])
        self.assertFinite(result["total"])
        gradient, = torch.autograd.grad(result["total"], pred)
        self.assertEqual(gradient[1].item(), 0.)

    def test_unmeasured_negative_or_nan_amounts_remain_ignored(self):
        mask = torch.tensor([True, False, True])
        for key in ("post_density", "post_counts"):
            for sentinel in (-999., float("nan")):
                with self.subTest(target=key, sentinel=sentinel):
                    target = torch.tensor([0.3, sentinel, 0.7])
                    pred = torch.ones(3, requires_grad=True)
                    block = replace(self.block, targets={key: target}, target_masks={key: mask})
                    result = compute_losses({key: pred}, block, REGULARIZERS_OFF)
                    self.assertIn(key, result["active_tasks"])
                    self.assertFinite(result["total"])
                    gradient, = torch.autograd.grad(result["total"], pred)
                    self.assertEqual(gradient[1].item(), 0.)

    def test_anticopy_guard_applies_before_composition_domain_validation(self):
        valid_pi = torch.tensor([True, False, True, False, True, False, True, False])
        target = self.block.pi_prior.clone()
        target[valid_pi] = float("nan")
        pred = torch.full_like(target, 1 / 3, requires_grad=True)
        block = replace(self.block, pi_valid=valid_pi, targets={"composition_base": target})
        result = compute_losses({"composition_base": pred}, block, REGULARIZERS_OFF)
        self.assertIn("composition_base", result["active_tasks"])
        self.assertFinite(result["total"])
        gradient, = torch.autograd.grad(result["total"], pred)
        self.assertTrue(torch.equal(gradient[valid_pi], torch.zeros_like(gradient[valid_pi])))

    def test_partial_composition_observed_mass_cannot_exceed_one(self):
        absent_pi = make_block(self.config, with_pi=False)
        for key in ("post_composition", "composition_base"):
            for row in (torch.tensor([1.2, float("nan"), 0.1]),
                        torch.tensor([0.8, float("nan"), 0.7])):
                with self.subTest(target=key, row=str(row)):
                    target = row if key == "post_composition" else row.repeat(absent_pi.n_obs, 1)
                    mask = torch.isfinite(target)
                    pred = torch.full_like(target, 1 / 3, requires_grad=True)
                    block = replace(absent_pi, targets={key: target}, target_masks={key: mask})
                    with self.assertRaises(ValueError):
                        compute_losses({key: pred}, block, REGULARIZERS_OFF)

    def test_signed_program_descriptors_are_not_misclassified_as_negative_counts(self):
        target = torch.tensor([-3., -0.2, 0.4, 1.])
        pred = torch.zeros(4, requires_grad=True)
        block = replace(self.block, targets={"post_programs": target})
        result = compute_losses({"post_programs": pred}, block, REGULARIZERS_OFF)
        self.assertIn("post_programs", result["active_tasks"])
        self.assertFinite(result["total"])
        self.assertClose(result["total"], target.square().mean())


if __name__ == "__main__":
    unittest.main(verbosity=2)
