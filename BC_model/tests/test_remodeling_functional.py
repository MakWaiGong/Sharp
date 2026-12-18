"""Regression tests for explicit, research-only RNA functional summaries."""
import json
import unittest

import numpy as np
import torch

from bc_model.remodeling_functional import derive_active_masks, score_cell_functions


class CellFunctionScoreTests(unittest.TestCase):
    def test_hand_calculated_scores_trace_explicit_sets_and_classify(self):
        # A and B are the two measured members of the three-member set (X is
        # not present); repeated B is not double counted. On the input scale,
        # cytotoxicity means are 5, 6, 5 and 3; exhaustion scores are 1, 3, 2, 1.
        scores = score_cell_functions(
            [[8., 2., 1.], [8., 4., 3.], [8., 2., 2.], [4., 2., 1.]],
            ["A", "B", "E"],
            {"cytotoxicity": ["B", "A", "B", "X"],
             "exhaustion": ["E"], "antigen_presentation": ["E", "HLA-X"]},
            min_gene_coverage=2 / 3,
        )
        cyt = scores["cytotoxicity"]
        self.assertEqual(cyt, {
            "scores": [5., 6., 5., 3.],
            "available_mask": [True, True, True, True],
            "coverage": [2 / 3] * 4,
            "matched_feature_ids": ["B", "A"],
            "gene_set_feature_ids": ["B", "A", "X"],
            "gene_set_size": 3,
            "min_gene_coverage": 2 / 3,
        })
        self.assertEqual(scores["exhaustion"]["scores"], [1., 3., 2., 1.])
        self.assertEqual(scores["antigen_presentation"]["scores"], [None] * 4)
        self.assertEqual(scores["antigen_presentation"]["coverage"], [.5] * 4)
        self.assertEqual(scores["antigen_presentation"]["gene_set_feature_ids"], ["E", "HLA-X"])
        # At cyt=5 and exhaustion=2: >= includes the cyt boundary, but <
        # excludes the exhaustion boundary. The last cell misses cyt entirely.
        active = derive_active_masks(scores, cytotoxic_threshold=5, exhaustion_threshold=2)
        self.assertEqual(active, {"active": [True, False, False, False],
                                  "available_mask": [True] * 4})
        json.dumps({"scores": scores, "active": active}, allow_nan=False)

    def test_means_remain_on_callers_scale_without_clipping_or_normalization(self):
        sets = {"arbitrary_name": ["A", "B"]}
        first = score_cell_functions([[1., 3.], [-3., 1.]], ["A", "B"], sets,
                                     min_gene_coverage=1.)
        # A linear transformation of the supplied values transforms the mean
        # identically; negative input values are not changed to zero.
        changed = score_cell_functions([[10., 16.], [-2., 10.]], ["A", "B"], sets,
                                       min_gene_coverage=1.)
        self.assertEqual(first["arbitrary_name"]["scores"], [2., -1.])
        self.assertEqual(changed["arbitrary_name"]["scores"], [13., 4.])

    def test_per_cell_mask_gate_and_measured_zero(self):
        expression = np.array([[0., 100., 1., np.nan],
                               [2., 4., 2., 999.],
                               [999., np.nan, np.inf, 999.]])
        mask = np.array([[1, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)
        sets = {"cytotoxicity": ["A", "B"], "exhaustion": ["E"]}
        features = ["A", "B", "E", "other"]
        scores = score_cell_functions(expression, features, sets, feature_mask=mask,
                                      min_gene_coverage=.5)
        self.assertEqual(scores["cytotoxicity"]["scores"], [0., 3., None])
        self.assertEqual(scores["cytotoxicity"]["coverage"], [.5, 1., 0.])
        self.assertEqual(scores["cytotoxicity"]["available_mask"], [True, True, False])
        self.assertEqual(scores["exhaustion"]["scores"], [1., 2., None])
        self.assertEqual(derive_active_masks(scores, cytotoxic_threshold=0, exhaustion_threshold=2),
                         {"active": [True, False, None], "available_mask": [True, True, False]})
        # Masked placeholders, including NaN and infinity, are not observations.
        alternate = np.where(mask, np.nan_to_num(expression), -1e90)
        self.assertEqual(scores, score_cell_functions(alternate, features, sets, feature_mask=mask,
                                                      min_gene_coverage=.5))
        above = score_cell_functions(expression, features, sets, feature_mask=mask,
                                     min_gene_coverage=.50001)
        self.assertEqual(above["cytotoxicity"]["scores"], [None, 3., None])
        zero = score_cell_functions(expression, features, sets, feature_mask=mask,
                                    min_gene_coverage=0.)
        self.assertIsNone(zero["cytotoxicity"]["scores"][2])
        self.assertFalse(zero["cytotoxicity"]["available_mask"][2])
        none_masked = score_cell_functions([[4., None]], ["A", "B"], {"p": ["A", "B"]},
                                           feature_mask=[[1, 0]], min_gene_coverage=.5)["p"]
        self.assertEqual(none_masked["scores"], [4.])
        self.assertEqual(none_masked["coverage"], [.5])
        with self.assertRaises(ValueError):
            score_cell_functions([[4., None]], ["A", "B"], {"p": ["A", "B"]},
                                 min_gene_coverage=.5)

    def test_broadcast_mask_exact_ids_empty_and_no_match(self):
        broadcast = score_cell_functions([[0., np.nan], [2., 999.]], [10, 11],
                                         {"p": [10, 11, 12]}, feature_mask=[1, 0],
                                         min_gene_coverage=1 / 3)["p"]
        self.assertEqual(broadcast["scores"], [0., 2.])
        self.assertEqual(broadcast["coverage"], [1 / 3, 1 / 3])
        # String "42" and integer 42 are distinct; names do not infer members.
        scores = score_cell_functions([[8., 4.]], [42, "42"],
                                      {"p": ["42", 42, 42, 90],
                                       "empty": [], "absent": ["not-measured"]},
                                      min_gene_coverage=0.)
        self.assertEqual(scores["p"]["scores"], [6.])
        self.assertEqual(scores["p"]["coverage"], [2 / 3])
        self.assertEqual(scores["p"]["matched_feature_ids"], ["42", 42])
        self.assertEqual(scores["p"]["gene_set_feature_ids"], ["42", 42, 90])
        for name in ("empty", "absent"):
            self.assertEqual(scores[name]["scores"], [None])
            self.assertEqual(scores[name]["available_mask"], [False])
            self.assertEqual(scores[name]["coverage"], [0.])
        self.assertEqual(scores["empty"]["gene_set_feature_ids"], [])
        self.assertEqual(scores["absent"]["gene_set_feature_ids"], ["not-measured"])
        json.dumps(scores, allow_nan=False)

    def test_antigen_presentation_uses_only_explicit_hla_and_tap_selection(self):
        # HLA-B is measured but was not selected; HLA-C is selected but absent.
        # Thus (HLA-A + TAP1) / 2 gives 5 and 2, at coverage 2/3.
        score = score_cell_functions([[2., 8., 100.], [4., 0., 777.]],
                                     ["HLA-A", "TAP1", "HLA-B"],
                                     {"antigen_presentation": ["HLA-A", "TAP1", "HLA-C"]},
                                     min_gene_coverage=2 / 3)["antigen_presentation"]
        self.assertEqual(score["scores"], [5., 2.])
        self.assertEqual(score["coverage"], [2 / 3, 2 / 3])
        self.assertEqual(score["matched_feature_ids"], ["HLA-A", "TAP1"])
        self.assertEqual(score["gene_set_feature_ids"], ["HLA-A", "TAP1", "HLA-C"])

    def test_numpy_identifiers_generators_and_detached_cpu_tensors(self):
        x = torch.tensor([[0., float("nan")], [2., 99.]])
        result = score_cell_functions(x, torch.tensor([10, 11]),
                                      {"p": (g for g in [np.int64(11), np.int64(10), 12])},
                                      feature_mask=torch.tensor([True, False]),
                                      min_gene_coverage=1 / 3)["p"]
        self.assertEqual(result["scores"], [0., 2.])
        self.assertEqual(result["gene_set_feature_ids"], [11, 10, 12])
        self.assertEqual(result["matched_feature_ids"], [11, 10])
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            score_cell_functions(torch.ones(1, 1, requires_grad=True), [10], {"p": [10]},
                                 min_gene_coverage=1.)

    def test_default_full_coverage_and_invalid_threshold(self):
        result = score_cell_functions([[1.]], ["A"], {"complete": ["A"], "partial": ["A", "B"]})
        self.assertEqual(result["complete"]["min_gene_coverage"], 1.0)
        self.assertEqual(result["complete"]["scores"], [1.0])
        self.assertEqual(result["partial"]["scores"], [None])
        for cutoff in (None, True, "0.5", -0.01, 1.01, float("nan"), float("inf"), -float("inf")):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                score_cell_functions([[1.]], ["A"], {"p": ["A"]}, min_gene_coverage=cutoff)

    def test_invalid_score_inputs_are_rejected(self):
        base = {"expression": [[1., 2.]], "feature_ids": ["A", "B"],
                "gene_sets": {"p": ["A"]}, "min_gene_coverage": .5}
        cases = [
            {"feature_ids": ["A", "A"]},
            {"feature_ids": ["A", True]},
            {"feature_ids": ["A", 1.0]},
            {"feature_ids": ["A", " "]},
            {"feature_ids": [["A"], ["B"]]},
            {"feature_ids": []},
            {"gene_sets": None},
            {"gene_sets": {"p": "A"}},
            {"gene_sets": {"p": [False]}},
            {"gene_sets": {"p": [float("nan")]}},
            {"gene_sets": {" ": ["A"]}},
            {"expression": [1., 2.]},
            {"expression": []},
            {"expression": [[1.]]},
            {"expression": [[1., 2.], [3.]]},
            {"expression": [[1., "not-a-number"]]},
            {"expression": [[1., "2"]]},  # numeric-looking strings are not RNA values
            {"expression": [[True, False]]},
            {"expression": [[1., True]]},  # NumPy would otherwise coerce True to 1
            {"expression": np.array([[1., "2"]], dtype=object)},
            {"expression": [[1., 10 ** 400]]},
            {"expression": [[1., np.nan]]},  # measured, even outside p
            {"expression": [[1., np.inf]]},
            {"expression": [[1., 2. + 1.j]]},
            {"feature_mask": [1]},
            {"feature_mask": [1, 2]},
            {"feature_mask": [1, np.nan]},
            {"feature_mask": ["yes", "no"]},
        ]
        for change in cases:
            params = {**base, **change}
            with self.subTest(change=repr(change)), self.assertRaises(ValueError):
                score_cell_functions(**params)
        # Even an empty mapping cannot bypass validation of the input matrix.
        with self.assertRaises(ValueError):
            score_cell_functions([[np.nan]], ["A"], {}, min_gene_coverage=0.)
        self.assertEqual(score_cell_functions([[1.]], ["A"], {}, min_gene_coverage=0.), {})

    def test_extreme_finite_sum_overflow_is_reported_not_published(self):
        # The underlying float64 sum overflows, although the ideal mean is
        # representable. Fail explicitly rather than returning an infinite score.
        with self.assertRaisesRegex(ValueError, "overflow"):
            score_cell_functions([[1e308, 1e308]], ["A", "B"], {"p": ["A", "B"]},
                                 min_gene_coverage=1.)

    def test_masked_arrays_cannot_silently_lose_their_masks(self):
        base = {"expression": [[1., 2.]], "feature_ids": ["A", "B"],
                "gene_sets": {"p": ["A"]}, "min_gene_coverage": .5}
        cases = [
            {"expression": np.ma.array([[1., 2.]], mask=[[0, 1]])},
            {"feature_mask": np.ma.array([1, 0], mask=[0, 1])},
            {"feature_ids": np.ma.array(["A", "B"], mask=[0, 1])},
            {"gene_sets": {"p": np.ma.array(["A", "B"], mask=[0, 1])}},
        ]
        for change in cases:
            with self.subTest(change=repr(change)), self.assertRaisesRegex(ValueError, "masked array"):
                score_cell_functions(**{**base, **change})


class ActiveMaskTests(unittest.TestCase):
    def test_missing_scores_thresholds_and_sets_are_unavailable_not_false(self):
        scores = {
            "cytotoxicity": {"scores": [5., 1., None, float("nan"), float("inf"), 999.],
                             "available_mask": [1, 1, 1, 1, 0, 0]},
            "exhaustion": {"scores": [1.] * 6, "available_mask": [1] * 6},
        }
        expected = {"active": [True, False, None, None, None, None],
                    "available_mask": [True, True, False, False, False, False]}
        self.assertEqual(derive_active_masks(scores, cytotoxic_threshold=5, exhaustion_threshold=2),
                         expected)
        unavailable = {"active": [None] * 6, "available_mask": [False] * 6}
        self.assertEqual(derive_active_masks(scores), unavailable)
        self.assertEqual(derive_active_masks(scores, cytotoxic_threshold=5), unavailable)
        self.assertEqual(derive_active_masks(scores, exhaustion_threshold=2), unavailable)
        self.assertEqual(derive_active_masks({"exhaustion": scores["exhaustion"]},
                                             cytotoxic_threshold=5, exhaustion_threshold=2), unavailable)
        json.dumps(expected, allow_nan=False)

    def test_thresholds_are_finite_real_numbers_and_boundaries_are_explicit(self):
        scores = {"cytotoxicity": {"scores": [5., 5., 4.], "available_mask": [True] * 3},
                  "exhaustion": {"scores": [1., 2., 1.], "available_mask": [True] * 3}}
        self.assertEqual(derive_active_masks(scores, cytotoxic_threshold=5, exhaustion_threshold=2),
                         {"active": [True, False, False], "available_mask": [True] * 3})
        for bad in (True, "1", float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad, threshold="cytotoxic"), self.assertRaises(ValueError):
                derive_active_masks(scores, cytotoxic_threshold=bad, exhaustion_threshold=2)
            with self.subTest(bad=bad, threshold="exhaustion"), self.assertRaises(ValueError):
                derive_active_masks(scores, cytotoxic_threshold=5, exhaustion_threshold=bad)

    def test_invalid_series_lengths_masks_and_values_are_rejected(self):
        valid = {"scores": [1., 2.], "available_mask": [1, 1]}
        bad_records = [
            None,
            {},
            {"scores": [1., 2.]},
            {"scores": [[1., 2.]], "available_mask": [[1, 1]]},
            {"scores": [1., 2.], "available_mask": [1]},
            {"scores": [1., 2.], "available_mask": [1, 2]},
            {"scores": [1., 2.], "available_mask": [1, float("nan")]},
            {"scores": [1., 2.], "available_mask": ["1", "0"]},
            {"scores": [1., float("inf")], "available_mask": [1, 1]},
            {"scores": [1., True], "available_mask": [1, 1]},
            {"scores": [1., "2"], "available_mask": [1, 1]},
            {"scores": np.ma.array([1., 2.], mask=[0, 1]), "available_mask": [1, 1]},
            {"scores": [1., 2.], "available_mask": np.ma.array([1, 1], mask=[0, 1])},
        ]
        for record in bad_records:
            with self.subTest(record=repr(record)), self.assertRaises(ValueError):
                derive_active_masks({"cytotoxicity": record}, cytotoxic_threshold=0,
                                    exhaustion_threshold=2)
        with self.assertRaises(ValueError):
            derive_active_masks({})
        with self.assertRaises(ValueError):
            derive_active_masks({"cytotoxicity": valid,
                                 "exhaustion": {"scores": [1.], "available_mask": [1]}},
                                cytotoxic_threshold=0, exhaustion_threshold=2)


if __name__ == "__main__":
    unittest.main()
