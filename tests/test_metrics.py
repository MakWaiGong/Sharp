"""Hand-checkable synthetic evaluation contracts; no clinical data required."""
import json
import math
import unittest

import numpy as np

from bc_model.metrics import (
    composition_jsd, distribution_mmd, masked_mae, patient_response_metrics,
    post_equals_pre_baseline, region_metrics,
)


class RegionMetricsTest(unittest.TestCase):
    def test_arbitrary_ids_and_label_permutations(self):
        report = region_metrics([41, 41, 7, 7], ["a", "a", "z", "z"])
        self.assertEqual(report, {"n": 4, "ari": 1.0, "nmi": 1.0})
        self.assertEqual(report, region_metrics([700, 700, 3, 3], [1, 1, 9, 9]))
        large = 2 ** 60
        self.assertEqual(region_metrics([large, large, large + 1], ["a", "a", "b"])["ari"], 1.0)

    def test_crossing_partition_hand_result(self):
        # Four contingency cells of one: ARI = (0 - 2/3)/(2 - 2/3) = -1/2.
        report = region_metrics([0, 0, 1, 1], [4, 5, 4, 5])
        self.assertAlmostEqual(report["ari"], -0.5)
        self.assertAlmostEqual(report["nmi"], 0.0)

    def test_degenerate_partition_conventions(self):
        self.assertEqual(region_metrics([3], [99]), {"n": 1, "ari": 1.0, "nmi": 1.0})
        self.assertEqual(region_metrics([1, 2, 3], [99, 10, 0])["ari"], 1.0)
        report = region_metrics([0, 0, 0, 0], [1, 1, 2, 2])
        self.assertEqual(report["ari"], 0.0)
        self.assertEqual(report["nmi"], 0.0)

    def test_missing_sentinel_and_masked_nan(self):
        report = region_metrics([3, 3, 7, -1, float("nan")],
                                ["a", "a", "b", "ignored", None],
                                mask=[True, True, True, True, False])
        self.assertEqual(report, {"n": 3, "ari": 1.0, "nmi": 1.0})
        self.assertEqual(region_metrics([-1, -1, 3], [7, 7, 9], missing_label=None)["n"], 3)
        self.assertEqual(region_metrics([1.0, 1.0, 2.0], [7, 7, 9])["ari"], 1.0)

    def test_empty_all_missing_and_unavailable(self):
        expected = {"n": 0, "ari": None, "nmi": None}
        self.assertEqual(region_metrics([], []), expected)
        self.assertEqual(region_metrics([-1], [4]), expected)
        self.assertEqual(region_metrics([float("nan")], [None], mask=False), expected)
        self.assertEqual(region_metrics(None, [1]), expected)

    def test_soft_labels_invalid_labels_and_probabilities_rejected(self):
        for label in (0.25, float("nan"), float("inf"), None, "", True, 1j):
            with self.subTest(label=label), self.assertRaises(ValueError):
                region_metrics([label], [1])
        with self.assertRaises(ValueError):
            region_metrics([0, 1], [[0.2, 0.8], [0.7, 0.3]])
        with self.assertRaises(ValueError):
            region_metrics([0, 1], [1])

    def test_no_sklearn_or_scipy_import_dependency(self):
        import builtins
        import runpy
        from unittest import mock
        import bc_model.metrics as metrics_module
        original_import = builtins.__import__

        def without_optional_dependencies(name, *args, **kwargs):
            if name.split(".")[0] in ("sklearn", "scipy"):
                raise ImportError("optional dependency intentionally disabled")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=without_optional_dependencies):
            namespace = runpy.run_path(metrics_module.__file__)
            self.assertAlmostEqual(namespace["region_metrics"]([0, 0, 1, 1], [4, 5, 4, 5])["ari"], -0.5, places=14)
            report = namespace["patient_response_metrics"](
                [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8],
                patient_ids=[0, 1, 2, 3], endpoint_ids=[0, 0, 0, 0])
            self.assertEqual(report["by_endpoint"][0]["auroc"], 0.75)
            self.assertAlmostEqual(report["by_endpoint"][0]["auprc"], 5 / 6)

    def test_optional_sklearn_agrees_with_numpy_fallback(self):
        try:
            from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        except ImportError:
            self.skipTest("sklearn not installed; the pure NumPy implementation is independent")
        rng = np.random.default_rng(13)
        for size in (1, 2, 7, 31, 127):
            for _ in range(4):
                a, b = rng.integers(0, 5, size), rng.integers(0, 4, size)
                report = region_metrics(a, b)
                self.assertAlmostEqual(report["ari"], adjusted_rand_score(a, b), places=12)
                self.assertAlmostEqual(report["nmi"], normalized_mutual_info_score(a, b), places=12)


class NumericMetricsTest(unittest.TestCase):
    def test_mae_hand_result_scalar_and_empty(self):
        self.assertEqual(masked_mae([1, 2, 3], [0, 4, 3]), 1.0)
        self.assertEqual(masked_mae([1, 2, 3], [0, 4, 3], [True, True, False]), 1.5)
        self.assertEqual(masked_mae(10, 4), 6.0)
        self.assertIsNone(masked_mae(10, 4, False))
        self.assertIsNone(masked_mae([], []))
        self.assertIsNone(masked_mae(None, [1]))

    def test_mae_partial_row_and_column_masks_select_before_arithmetic(self):
        nan = float("nan")
        self.assertEqual(masked_mae([[1, nan], [nan, 3]], [[4, nan], [nan, 1]],
                                    [[True, False], [False, True]]), 2.5)
        self.assertEqual(masked_mae([[1, 2], [nan, nan]], [[3, 2], [nan, nan]], [True, False]), 1.0)
        self.assertEqual(masked_mae([[1, nan], [3, nan]], [[3, nan], [3, nan]], [[True, False]]), 1.0)
        self.assertIsNone(masked_mae([nan], [nan], False))

    def test_mae_rejects_unmasked_nan_shape_and_numeric_masks(self):
        with self.assertRaises(ValueError):
            masked_mae([1, float("nan")], [1, 2])
        with self.assertRaises(ValueError):
            masked_mae([1], [float("inf")])
        with self.assertRaises(ValueError):
            masked_mae([1, 2], [[1, 2]])
        with self.assertRaises(ValueError):
            masked_mae([1, 2], [1, 2], [1, 0])

    def test_jsd_base_two_divergence_not_distance(self):
        self.assertEqual(composition_jsd([1, 0], [1, 0]), 0.0)
        self.assertEqual(composition_jsd([1, 0], [0, 1]), 1.0)
        # 1/2 log2(4/3) + 1/4 log2(2/3) + 1/4 = 0.311278..., not sqrt.
        expected = 0.5 * math.log2(4 / 3) + 0.25 * math.log2(2 / 3) + 0.25
        self.assertAlmostEqual(composition_jsd([1, 0], [0.5, 0.5]), expected, places=14)

    def test_jsd_rows_masks_and_subcomposition(self):
        self.assertEqual(composition_jsd([[1, 0], [1, 0]], [[1, 0], [0, 1]]), 0.5)
        self.assertEqual(composition_jsd([[1, 0], [1, 0]], [[1, 0], [0, 1]], [True, False]), 0.0)
        self.assertEqual(composition_jsd([0.2, float("nan")], [0.8, float("nan")], [True, False]), 0.0)
        self.assertIsNone(composition_jsd([float("nan")], [float("nan")], False))
        self.assertIsNone(composition_jsd([], []))
        self.assertIsNone(composition_jsd(None, [1]))

    def test_jsd_invalid_mass_and_nonfinite_values_raise(self):
        for truth, pred in (([-1, 2], [0.5, 0.5]), ([0, 0], [1, 0]),
                            ([1, 0], [0, 0]), ([1, float("nan")], [1, 0])):
            with self.subTest(truth=truth, pred=pred), self.assertRaises(ValueError):
                composition_jsd(truth, pred)
        with self.assertRaises(ValueError):
            composition_jsd(1, 1)

    def test_torch_inputs_are_detached_for_evaluation(self):
        import torch
        torch.set_num_threads(2)
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        self.assertEqual(masked_mae(x, torch.tensor([2.0, 1.0])), 1.0)
        self.assertEqual(composition_jsd(torch.tensor([0.2, 0.8]), torch.tensor([0.2, 0.8])), 0.0)
        self.assertIsNone(x.grad)


class DistributionMetricsTest(unittest.TestCase):
    def test_singleton_mmd_squared_hand_result_and_bandwidth(self):
        self.assertAlmostEqual(distribution_mmd([[0]], [[2]]), 2 - 2 * math.exp(-2), places=14)
        self.assertAlmostEqual(distribution_mmd([[0]], [[2]], bandwidth=2), 2 - 2 * math.exp(-0.5), places=14)
        self.assertEqual(distribution_mmd([[0]], [[0]]), 0.0)

    def test_two_point_formula(self):
        x, y = [0, 2], [1, 3]
        kernel = lambda a, b: math.exp(-0.5 * (a - b) ** 2)
        expected = (sum(kernel(a, b) for a in x for b in x) / 4
                    + sum(kernel(a, b) for a in y for b in y) / 4
                    - 2 * sum(kernel(a, b) for a in x for b in y) / 4)
        self.assertAlmostEqual(distribution_mmd(np.array(x)[:, None], np.array(y)[:, None]), expected, places=14)

    def test_row_and_common_dimension_masks(self):
        nan = float("nan")
        value = distribution_mmd([[0, nan], [nan, nan]], [[2, nan], [nan, nan]],
                                  x_mask=[True, False], y_mask=[True, False], feature_mask=[True, False])
        self.assertAlmostEqual(value, 2 - 2 * math.exp(-2), places=14)
        self.assertIsNone(distribution_mmd([[nan]], [[nan]], x_mask=False))
        self.assertIsNone(distribution_mmd([[nan]], [[nan]], feature_mask=False))
        self.assertIsNone(distribution_mmd(np.empty((0, 2)), [[0, 1]]))
        self.assertIsNone(distribution_mmd(None, [[0]]))

    def test_invalid_nonfinite_shapes_masks_and_kernel_parameters(self):
        with self.assertRaises(ValueError):
            distribution_mmd([[float("nan")]], [[0]])
        with self.assertRaises(ValueError):
            distribution_mmd([0, 1], [[0]])
        with self.assertRaises(ValueError):
            distribution_mmd([[0, 1]], [[0]])
        with self.assertRaises(ValueError):
            distribution_mmd([[0, 1]], [[0, 1]], x_mask=[[True, False]])
        for bandwidth in (0, -1, float("nan"), float("inf")):
            with self.subTest(bandwidth=bandwidth), self.assertRaises(ValueError):
                distribution_mmd([[0]], [[1]], bandwidth=bandwidth)
        for chunk in (0, 1.5, True):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                distribution_mmd([[0]], [[1]], chunk_size=chunk)

    def test_permutation_chunking_and_translation_invariance(self):
        x = np.arange(96, dtype=np.float64).reshape(32, 3) / 8
        y = np.arange(111, dtype=np.float64).reshape(37, 3) / 8 + 0.25
        reference = distribution_mmd(x, y, chunk_size=1)
        self.assertAlmostEqual(distribution_mmd(x[::-1], y[::-1], chunk_size=7), reference, places=13)
        self.assertAlmostEqual(distribution_mmd(x + 10000, y + 10000), reference, places=13)
        self.assertAlmostEqual(distribution_mmd(x, x[::-1]), 0.0, places=13)

    def test_finite_large_float32_inputs_use_safe_evaluation_precision(self):
        x = np.array([[1e20, 1e20], [2e20, 2e20]], dtype=np.float32)
        y = np.array([[1e20, 1e20], [3e20, 3e20]], dtype=np.float32)
        self.assertEqual(distribution_mmd(x, y), 0.5)


class PatientResponseMetricsTest(unittest.TestCase):
    def report(self, labels, probabilities, **kwargs):
        kwargs.setdefault("patient_ids", list(range(len(labels))))
        kwargs.setdefault("endpoint_ids", [0] * len(labels))
        return patient_response_metrics(labels, probabilities, **kwargs)

    def test_hand_computable_auc_ap_and_brier(self):
        report = self.report([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
        values = report["by_endpoint"][0]
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["n_patients"], 4)
        self.assertEqual(values["n_positive"], 2)
        self.assertEqual(values["n_negative"], 2)
        self.assertEqual(values["auroc"], 0.75)
        self.assertAlmostEqual(values["auprc"], 5 / 6, places=14)
        self.assertAlmostEqual(values["brier"], 0.158125, places=14)

    def test_tied_scores_one_threshold_not_order_dependent(self):
        expected = self.report([0, 1, 0, 1], [0.5] * 4)["by_endpoint"][0]
        self.assertEqual(expected["auroc"], 0.5)
        self.assertEqual(expected["auprc"], 0.5)
        self.assertEqual(expected["brier"], 0.25)
        self.assertEqual(expected, self.report([1, 1, 0, 0], [0.5] * 4)["by_endpoint"][0])

    def test_single_class_auc_ap_none_brier_still_defined(self):
        for labels, probabilities in (([1, 1], [0.7, 0.8]), ([0, 0], [0.2, 0.3])):
            with self.subTest(labels=labels):
                values = self.report(labels, probabilities)["by_endpoint"][0]
                self.assertIsNone(values["auroc"])
                self.assertIsNone(values["auprc"])
                self.assertAlmostEqual(values["brier"], 0.065, places=14)

    def test_endpoint_stratification_same_patient_distinct_endpoints(self):
        report = self.report([0, 1, 0, 1], [0.1, 0.9, 0.9, 0.1],
                             patient_ids=["a", "b", "a", "b"], endpoint_ids=[0, 0, 1, 1])
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["n_patients"], 2)
        self.assertEqual(set(report["by_endpoint"]), {0, 1})
        self.assertEqual(report["by_endpoint"][0]["auroc"], 1.0)
        self.assertEqual(report["by_endpoint"][1]["auroc"], 0.0)
        self.assertEqual(report["by_endpoint"][0]["auprc"], 1.0)
        self.assertEqual(report["by_endpoint"][1]["auprc"], 0.5)
        self.assertNotIn("auroc", report)
        json.dumps(report, allow_nan=False)

    def test_duplicate_patient_endpoint_rejected_even_identical(self):
        with self.assertRaisesRegex(ValueError, "duplicate patient/endpoint"):
            self.report([1, 1], [0.8, 0.8], patient_ids=["same", "same"])
        report = self.report([1, float("nan")], [0.8, float("nan")],
                             patient_ids=["same", "same"], mask=[True, False])
        self.assertEqual(report["n"], 1)

    def test_masks_ignore_nan_and_invalid_unused_ids(self):
        report = self.report([0, 1, float("nan")], [0.1, 0.8, float("nan")],
                             patient_ids=["a", "b", None], endpoint_ids=[0, 0, None],
                             mask=[True, True, False])
        self.assertEqual(report["n"], 2)
        self.assertEqual(report["by_endpoint"][0]["auroc"], 1.0)

    def test_empty_masked_and_none_reports_are_explicit(self):
        expected = {"n": 0, "n_patients": 0, "by_endpoint": {}}
        self.assertEqual(self.report([], []), expected)
        self.assertEqual(self.report([float("nan")], [float("nan")], mask=False), expected)
        self.assertEqual(patient_response_metrics(None, None, patient_ids=[], endpoint_ids=[]), expected)

    def test_soft_labels_invalid_probability_and_ids_raise(self):
        for label in (0.5, -1, 2, float("nan")):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.report([label], [0.8])
        for probability in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                self.report([1], [probability])
        for patient in (None, "", "  ", True, 1.5):
            with self.subTest(patient=patient), self.assertRaises(ValueError):
                self.report([1], [0.5], patient_ids=[patient])
        for endpoint in (-1, 0.5, "named", True):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                self.report([1], [0.5], endpoint_ids=[endpoint])
        with self.assertRaises(ValueError):
            self.report([[0, 1]], [[0.3, 0.7]])

    def test_optional_sklearn_matches_tied_probability_metrics(self):
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
        except ImportError:
            self.skipTest("sklearn not installed; pure NumPy implementation is independent")
        rng = np.random.default_rng(31)
        for size in (4, 17, 71):
            for _ in range(5):
                labels = rng.integers(0, 2, size)
                probabilities = rng.integers(0, 6, size) / 5
                values = self.report(labels, probabilities)["by_endpoint"][0]
                self.assertAlmostEqual(values["brier"], brier_score_loss(labels, probabilities), places=14)
                if len(np.unique(labels)) == 2:
                    self.assertAlmostEqual(values["auroc"], roc_auc_score(labels, probabilities), places=14)
                    self.assertAlmostEqual(values["auprc"], average_precision_score(labels, probabilities), places=14)
                else:
                    self.assertIsNone(values["auroc"])
                    self.assertIsNone(values["auprc"])


class NaiveBaselineTest(unittest.TestCase):
    def test_copy_all_explicit_pre_summaries_without_aliasing(self):
        pre = {"composition": np.array([0.25, 0.75]), "density": np.array([1, 2]),
               "counts": np.array([3, 4]), "programs": np.array([-1, 2]),
               "distribution": np.array([[1, 2], [3, 4]]), "spatial": np.array([-2, 3])}
        result = post_equals_pre_baseline(pre)
        for name, value in pre.items():
            np.testing.assert_array_equal(result["predictions"]["post_" + name], value)
            self.assertTrue(result["masks"]["post_" + name].all())
        result["predictions"]["post_composition"][0] = 100
        self.assertEqual(pre["composition"][0], 0.25)
        self.assertNotIn("response", result["predictions"])
        self.assertNotIn("response_logit", result["predictions"])

    def test_partial_masks_keep_unknown_nan_and_copy_masks(self):
        mask = np.array([True, False])
        source = np.array([1.0, float("nan")])
        result = post_equals_pre_baseline({"programs": source}, {"programs": mask})
        prediction = result["predictions"]["post_programs"]
        self.assertEqual(prediction[0], 1.0)
        self.assertTrue(np.isnan(prediction[1]))
        self.assertEqual(masked_mae([2, float("nan")], prediction, result["masks"]["post_programs"]), 1.0)
        result["masks"]["post_programs"][0] = False
        self.assertTrue(mask[0])
        np.testing.assert_array_equal(source, [1.0, float("nan")])

    def test_missing_and_all_masked_do_not_invent_density_counts_or_other_heads(self):
        result = post_equals_pre_baseline({"composition": [0.2, 0.8]})
        for name in ("density", "counts", "programs", "distribution", "spatial"):
            self.assertIsNone(result["predictions"]["post_" + name])
            self.assertIs(result["masks"]["post_" + name], False)
        result = post_equals_pre_baseline({"density": [float("nan")], "programs": []}, {"density": False})
        self.assertIsNone(result["predictions"]["post_density"])
        self.assertIsNone(result["predictions"]["post_programs"])
        self.assertTrue(all(value is None for value in post_equals_pre_baseline({})["predictions"].values()))
        self.assertIsNone(post_equals_pre_baseline({"density": [2.0]})["predictions"]["post_counts"])

    def test_unsupported_prior_response_raw_units_or_invalid_values_rejected(self):
        for name in ("pi_prior", "response", "target_area"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                post_equals_pre_baseline({name: [1]})
        with self.assertRaises(ValueError):
            post_equals_pre_baseline({"composition": [[0.2, 0.8], [0.5, 0.5]]})
        with self.assertRaises(ValueError):
            post_equals_pre_baseline({"distribution": [0, 1]})
        for name in ("composition", "density", "counts"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                post_equals_pre_baseline({name: [-1]})
        with self.assertRaises(ValueError):
            post_equals_pre_baseline({"programs": [float("nan")]})


if __name__ == "__main__":
    unittest.main()
