"""Regression tests for explicit pathway and research-only spatial analysis."""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from scipy import sparse

from bc_model.spatial_analysis import (
    compare_pathways,
    plot_virtual_tissue,
    score_pathways,
    summarize_spatial,
)


_MPL_TEMP = None
_OLD_MPLCONFIGDIR = None


def setUpModule():
    global _MPL_TEMP, _OLD_MPLCONFIGDIR
    _MPL_TEMP = tempfile.TemporaryDirectory(prefix="bc_mpl_test_")
    _OLD_MPLCONFIGDIR = os.environ.get("MPLCONFIGDIR")
    os.environ["MPLCONFIGDIR"] = _MPL_TEMP.name


def tearDownModule():
    if _OLD_MPLCONFIGDIR is None:
        os.environ.pop("MPLCONFIGDIR", None)
    else:
        os.environ["MPLCONFIGDIR"] = _OLD_MPLCONFIGDIR
    _MPL_TEMP.cleanup()


class PathwayTests(unittest.TestCase):
    def test_masked_nan_zero_coverage_and_duplicate_members(self):
        x = np.array([[0., np.nan, 100.], [2., 4., np.nan], [np.nan, np.nan, 9.]])
        mask = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
        scores = score_pathways(x, ["A", "B", "C"], {"p": ["A", "B", "B", "D"], "missing": ["D"]}, mask)
        p = scores["p"]
        np.testing.assert_allclose(p["scores"][:2], [0., 3.])
        self.assertTrue(math.isnan(p["scores"][2]))
        np.testing.assert_array_equal(p["available_gene_count"], [1, 2, 0])
        np.testing.assert_allclose(p["coverage"], [1 / 3, 2 / 3, 0])
        self.assertEqual(p["matched_gene_count"], 2)
        self.assertEqual(p["gene_set_size"], 3)
        self.assertEqual(p["matched_feature_ids"], ["A", "B"])
        self.assertTrue(np.isnan(scores["missing"]["scores"]).all())
        self.assertEqual(scores["missing"]["matched_gene_count"], 0)
        # Changing false-mask placeholders, including huge values and NaNs,
        # cannot change a score.
        alternate = np.where(mask, np.nan_to_num(x), -1e90)
        result2 = score_pathways(alternate, ["A", "B", "C"], {"p": ["A", "B", "D"]}, mask)
        np.testing.assert_allclose(result2["p"]["scores"], p["scores"], equal_nan=True)

    def test_mask_omission_requires_finite_values_and_rejects_bad_masks(self):
        with self.assertRaisesRegex(ValueError, "explicit mask"):
            score_pathways([[1., np.nan]], ["A", "B"], {"p": ["A", "B"]})
        with self.assertRaisesRegex(ValueError, "only boolean"):
            score_pathways([[1., 2.]], ["A", "B"], {"p": ["A"]}, [[1, 2]])
        with self.assertRaisesRegex(ValueError, "unique"):
            score_pathways([[1., 2.]], ["A", "A"], {"p": ["A"]})
        with self.assertRaisesRegex(ValueError, "caller-supplied"):
            score_pathways([[1.]], ["A"], None)
        with self.assertRaisesRegex(ValueError, "not a string"):
            score_pathways([[1.]], ["A"], {"p": "A"})

    def test_feature_broadcast_empty_set_and_cpu_tensors(self):
        x = torch.tensor([[0., float("nan")], [2., 100.]])
        result = score_pathways(x, torch.tensor([10, 11]), {"p": [10, 11], "empty": []}, torch.tensor([True, False]))
        np.testing.assert_allclose(result["p"]["scores"], [0., 2.])
        np.testing.assert_allclose(result["p"]["coverage"], [0.5, 0.5])
        self.assertTrue(np.isnan(result["empty"]["scores"]).all())
        np.testing.assert_allclose(result["empty"]["coverage"], [0., 0.])
        tensor_members = score_pathways(torch.tensor([[2., 4.]]), torch.tensor([10, 11]),
                                        {"p": torch.tensor([10, 11])})
        np.testing.assert_allclose(tensor_members["p"]["scores"], [3.])
        with self.assertRaisesRegex(ValueError, "detached CPU tensor"):
            score_pathways(torch.ones(2, 1, requires_grad=True), [10], {"p": [10]})

    def test_comparison_uses_same_common_genes_not_paired_units(self):
        before = np.array([[1., 10., np.nan], [3., np.nan, 5.]])
        after = np.array([[3., 20., np.nan], [np.nan, 40., np.nan], [9., np.nan, 999.]])
        m0 = np.array([[1, 1, 0], [1, 0, 1]], bool)
        m1 = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 0]], bool)
        result = compare_pathways(before, after, ["A", "B", "C"], {"p": ["A", "B", "C", "X"]}, m0, m1)["p"]
        # A's means are 2 and 6; B's means are 10 and 30. C is not
        # jointly observed and must not affect either arm.
        self.assertEqual(result["mean_before"], 6.)
        self.assertEqual(result["mean_after"], 18.)
        self.assertEqual(result["delta"], 12.)
        self.assertEqual(result["common_feature_ids"], ["A", "B"])
        self.assertEqual(result["common_gene_count"], 2)
        self.assertEqual(result["common_coverage"], .5)
        self.assertFalse(result["paired_units"])
        self.assertEqual(result["measured_before_gene_count"], 3)
        self.assertEqual(result["measured_after_gene_count"], 2)

    def test_no_common_genes_is_unavailable_not_zero(self):
        result = compare_pathways([[2., np.nan]], [[np.nan, 9.]], ["A", "B"], {"p": ["A", "B"]},
                                  [[1, 0]], [[0, 1]])["p"]
        self.assertEqual(result["common_gene_count"], 0)
        self.assertTrue(math.isnan(result["mean_before"]))
        self.assertTrue(math.isnan(result["mean_after"]))
        self.assertTrue(math.isnan(result["delta"]))


class SpatialTests(unittest.TestCase):
    def test_soft_hard_valid_mask_spot_regions_and_directed_edges(self):
        result = summarize_spatial(
            ["A", "A", "B", "B"], unit_kind="spot",
            type_probabilities=[[1., 0.], [np.nan, 9.], [.5, .5], [0., 1.]],
            type_valid=[1, 0, 1, 1], type_names=["T", "B"],
            cell_types=np.array(["T", None, "T", "B"], dtype=object),
            coordinates=[[0, 0], [1, 0], [0, 0], [0, 1]],
            adjacency=[[0, 1, 2, 3], [1, 0, 3, 2]],
            region_membership=[[1, 0], [.4, .6], [0, 1], [0, 1]])
        a, b = result["groups"]
        self.assertEqual(result["unit_kind"], "spot")
        self.assertEqual(a["type_summary"]["valid_unit_count"], 1)
        self.assertEqual(a["hard_type_summary"]["valid_unit_count"], 1)
        self.assertEqual(a["neighborhood"]["directed_edge_count"], 2)
        self.assertEqual(a["neighborhood"]["type_frequency"]["valid_directed_edge_count"], 0)
        self.assertIsNone(a["neighborhood"]["type_frequency"]["frequency"])
        np.testing.assert_allclose(b["type_summary"]["proportions"], [.25, .75])
        self.assertAlmostEqual(b["type_summary"]["shannon_natural_log"], -(.25 * math.log(.25) + .75 * math.log(.75)))
        self.assertAlmostEqual(b["type_summary"]["simpson_diversity_1_minus_sum_p2"], .375)
        np.testing.assert_allclose(b["neighborhood"]["type_frequency"]["frequency"], [[0., .25], [.25, .5]])
        np.testing.assert_allclose(a["region_occupancy"]["proportions"], [.7, .3])
        np.testing.assert_allclose(b["region_occupancy"]["proportions"], [0., 1.])
        self.assertIn("local to this group", a["region_occupancy"]["interpretation"])
        self.assertIn("not measured cell counts", b["type_summary"]["mass_interpretation"])
        self.assertIn("not observed cell contacts", b["neighborhood"]["type_frequency"]["interpretation"])

    def test_groups_reject_cross_edges_even_if_rows_are_invalid(self):
        with self.assertRaisesRegex(ValueError, "crossing groups"):
            summarize_spatial(["a", "b"], unit_kind="cell", type_probabilities=[[np.nan], [np.nan]],
                              type_valid=[False, False], adjacency=[[0], [1]])
        with self.assertRaisesRegex(ValueError, "self-edges"):
            summarize_spatial(["a"], unit_kind="cell", adjacency=[[0], [0]])
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            summarize_spatial(["a", "a"], unit_kind="cell", adjacency=[[0], [2]])

    def test_mixed_group_identifier_types_cannot_silently_merge(self):
        with self.assertRaisesRegex(ValueError, "one consistent scalar type"):
            summarize_spatial([1, "1"], unit_kind="cell", adjacency=[[0], [1]])
        with self.assertRaisesRegex(ValueError, "one consistent scalar type"):
            summarize_spatial([1, True], unit_kind="spot", adjacency=[[0], [1]])

    def test_no_graph_is_inferred_from_coordinates_or_missing_coordinates(self):
        with_coordinates = summarize_spatial([0, 0], unit_kind="cell", cell_types=["T", "B"],
                                             coordinates=[[0., 0.], [0., 1.]])
        self.assertIsNone(with_coordinates["groups"][0]["neighborhood"])
        self.assertFalse(with_coordinates["adjacency_provided"])
        without_coordinates = summarize_spatial([0, 0], unit_kind="spot", adjacency=[[0], [1]])
        self.assertFalse(without_coordinates["groups"][0]["coordinates_provided"])
        self.assertEqual(without_coordinates["groups"][0]["neighborhood"]["directed_edge_count"], 1)
        self.assertIsNone(without_coordinates["groups"][0]["neighborhood"]["type_frequency"])

    def test_sparse_weighted_edges_are_directed_and_properly_normalized(self):
        graph = sparse.coo_matrix(([1., 3.], ([0, 1], [1, 0])), shape=(2, 2))
        group = summarize_spatial([7, 7], unit_kind="cell", cell_types=["T", "B"], adjacency=graph)["groups"][0]
        self.assertEqual(group["neighborhood"]["edge_weight"], 4.)
        np.testing.assert_allclose(group["neighborhood"]["type_frequency"]["frequency"], [[0., .25], [.75, 0.]])
        bad = sparse.coo_matrix(([1.], ([0], [1])), shape=(2, 2))
        with self.assertRaisesRegex(ValueError, "crossing groups"):
            summarize_spatial([0, 1], unit_kind="cell", adjacency=bad)

    def test_invalid_rows_override_hard_and_soft_and_missing_is_not_zero(self):
        result = summarize_spatial(torch.tensor([0, 0]), unit_kind="cell", cell_types=["T", None],
                                   type_probabilities=[[.25, .75], [np.nan, np.nan]],
                                   type_valid=torch.tensor([True, False]), type_names=["T", "B"])
        group = result["groups"][0]
        self.assertEqual(group["unit_count"], 2)
        self.assertEqual(group["type_summary"]["valid_unit_count"], 1)
        np.testing.assert_allclose(group["type_summary"]["proportions"], [.25, .75])
        self.assertEqual(group["hard_type_summary"]["type_names"], ["T"])
        np.testing.assert_allclose(group["hard_type_summary"]["proportions"], [1.])
        with self.assertRaisesRegex(ValueError, "missing cell type"):
            summarize_spatial([0, 0], unit_kind="cell", cell_types=["T", None], type_valid=[1, 1])
        with self.assertRaisesRegex(ValueError, "sum to one"):
            summarize_spatial([0, 0], unit_kind="spot", type_probabilities=[[1., 0.], [0., 0.]])

    def test_all_invalid_has_no_distribution_or_diversity(self):
        group = summarize_spatial([0, 0], unit_kind="spot", type_probabilities=[[np.nan, np.nan], [4, -9]],
                                  type_valid=[0, 0], type_names=["a", "b"])["groups"][0]
        self.assertEqual(group["type_summary"]["valid_unit_count"], 0)
        self.assertEqual(group["type_summary"]["proportions"], [None, None])
        self.assertIsNone(group["type_summary"]["shannon_natural_log"])
        self.assertIsNone(group["type_summary"]["simpson_diversity_1_minus_sum_p2"])

    def test_large_unique_hard_types_use_sparse_pairs_and_local_summaries(self):
        n = 1000
        labels = [f"type-{i}" for i in range(n)]
        edges = np.stack([np.arange(n - 1), np.arange(1, n)])
        result = summarize_spatial(np.zeros(n, dtype=int), unit_kind="cell", cell_types=labels, adjacency=edges)
        frequency = result["groups"][0]["neighborhood"]["type_frequency"]
        self.assertEqual(frequency["frequency_format"], "sparse_pairs")
        self.assertIsNone(frequency["frequency"])
        self.assertEqual(len(frequency["sparse_pairs"]), n - 1)
        self.assertAlmostEqual(sum(p["frequency"] for p in frequency["sparse_pairs"]), 1.)
        separate = summarize_spatial(np.arange(n), unit_kind="cell", cell_types=labels)
        self.assertEqual(len(separate["groups"]), n)
        self.assertTrue(all(len(g["type_summary"]["type_names"]) == 1 for g in separate["groups"]))

    def test_large_soft_neighborhood_uses_exact_factorization(self):
        k = 40
        probabilities = np.zeros((2, k))
        probabilities[0, :] = 1. / k
        probabilities[1, 7] = 1.
        group = summarize_spatial([0, 0], unit_kind="spot", type_probabilities=probabilities,
                                  adjacency=[[0], [1]])["groups"][0]
        frequency = group["neighborhood"]["type_frequency"]
        self.assertEqual(frequency["frequency_format"], "factorized_exact")
        self.assertIsNone(frequency["frequency"])
        factored = frequency["factorized"]
        edge = factored["edges"][0]
        actual = edge["normalized_weight"] * np.outer(factored["type_probabilities"][edge["source_index"]],
                                                       factored["type_probabilities"][edge["target_index"]])
        np.testing.assert_allclose(actual, np.outer(probabilities[0], probabilities[1]))

    def test_input_validation(self):
        with self.assertRaisesRegex(ValueError, "unit_kind"):
            summarize_spatial([0], unit_kind="tissue")
        with self.assertRaisesRegex(ValueError, "coordinates"):
            summarize_spatial([0], unit_kind="cell", coordinates=[[np.nan, 0.]])
        with self.assertRaisesRegex(ValueError, "sum to one"):
            summarize_spatial([0], unit_kind="cell", region_membership=[[0., 0.]])
        with self.assertRaisesRegex(ValueError, "type_valid requires"):
            summarize_spatial([0], unit_kind="cell", type_valid=[1])


class PlotTests(unittest.TestCase):
    def test_render_manifest_mask_and_no_after_coordinate_reuse(self):
        with tempfile.TemporaryDirectory(prefix="bc_plot_test_") as root:
            output = Path(root) / "plots"
            result = plot_virtual_tissue(
                output_dir=output, unit_kind="spot", group_ids={"before": ["a", "a"], "after": ["b", "b", "b"]},
                coordinates_before=[[0., 0.], [1., 0.]],
                before=[[1., np.nan], [0., 2.]], after=[[2., 4.], [3., 5.], [1., 9.]],
                mask_before=[[1, 0], [1, 1]], feature_ids=["A", "B"],
                cell_types_before=["T", None],
                gene_sets={"p": iter(["A", "B", "missing"])}, selected_features=["B"],
                selected_pathways=["p"], uncertainty_before=[.1, np.nan], source_label="SYNTHETIC - NOT CLINICAL")
            manifest_path = Path(result["manifest"])
            self.assertTrue(manifest_path.exists())
            def reject_constant(value):
                raise AssertionError("invalid JSON constant: " + value)
            with manifest_path.open(encoding="utf-8") as stream:
                manifest = json.load(stream, parse_constant=reject_constant)
            self.assertEqual(manifest["label"], "PREDICTED")
            self.assertEqual(manifest["unit_kind"], "spot")
            self.assertEqual(manifest["source_label"], "SYNTHETIC - NOT CLINICAL")
            self.assertIn("NOT CLINICAL", manifest["purpose"])
            self.assertIn("NOT H&E", manifest["purpose"])
            self.assertFalse(manifest["stages"]["after"]["coordinates_provided"])
            self.assertIn("no coordinates were inferred", manifest["stages"]["after"]["plot_status"])
            self.assertEqual(manifest["stages"]["after"]["files"], [])
            self.assertEqual(manifest["stages"]["before"]["pathways"]["p"]["gene_set_size"], 3)
            self.assertEqual(manifest["stages"]["after"]["pathways"]["p"]["gene_set_size"], 3)
            self.assertEqual(len(result["files"]), 4)
            self.assertTrue(all(Path(p).is_file() for p in result["files"]))
            self.assertTrue(all(f["source_label"] == "SYNTHETIC - NOT CLINICAL" for f in manifest["files"]))
            self.assertTrue(all(f["stage"] == "before" for f in manifest["files"]))

    def test_distinct_after_coordinates_and_all_missing_pathway_json_null(self):
        with tempfile.TemporaryDirectory(prefix="bc_plot_test_") as root:
            result = plot_virtual_tissue(
                output_dir=Path(root) / "plot", unit_kind="cell", group_ids={"before": [0], "after": [1, 1]},
                coordinates_before=[[0, 0]], coordinates_after=[[1, 1], [2, 2]],
                before=[[np.nan]], after=[[3.], [4.]], feature_ids=["A"], mask_before=[[0]],
                gene_sets={"p": ["A"]}, selected_pathways=["p"])
            with open(result["manifest"], encoding="utf-8") as stream:
                manifest = json.load(stream, parse_constant=lambda value: self.fail(value))
            self.assertIsNone(manifest["stages"]["before"]["pathways"]["p"]["scores"][0])
            self.assertTrue(manifest["stages"]["after"]["coordinates_provided"])
            self.assertEqual(len(manifest["stages"]["before"]["files"]), 2)
            self.assertEqual(len(manifest["stages"]["after"]["files"]), 2)
            self.assertEqual(manifest["source_label"], "INPUT SOURCE UNSPECIFIED")

    def test_refuses_existing_directory_and_preserves_contents(self):
        with tempfile.TemporaryDirectory(prefix="bc_plot_test_") as root:
            out = Path(root) / "existing"
            out.mkdir()
            sentinel = out / "sentinel.txt"
            sentinel.write_text("do not overwrite", encoding="utf-8")
            kwargs = dict(output_dir=out, unit_kind="cell", group_ids=[0], coordinates_before=[[0, 0]])
            with self.assertRaises(FileExistsError):
                plot_virtual_tissue(**kwargs)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not overwrite")
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["sentinel.txt"])

    def test_refuses_existing_file_and_link(self):
        with tempfile.TemporaryDirectory(prefix="bc_plot_test_") as root:
            root = Path(root)
            file_path = root / "existing.txt"
            file_path.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                plot_virtual_tissue(output_dir=file_path, unit_kind="cell", group_ids=[0], coordinates_before=[[0, 0]])
            self.assertEqual(file_path.read_text(encoding="utf-8"), "unchanged")
            link = root / "existing-link"
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaises(FileExistsError):
                plot_virtual_tissue(output_dir=link, unit_kind="cell", group_ids=[0], coordinates_before=[[0, 0]])

    def test_bad_inputs_do_not_create_directory(self):
        with tempfile.TemporaryDirectory(prefix="bc_plot_test_") as root:
            output = Path(root) / "new"
            with self.assertRaisesRegex(ValueError, "explicitly supplied coordinates"):
                plot_virtual_tissue(output_dir=output, unit_kind="cell", group_ids=[0], after=[[1.]], feature_ids=["A"])
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, "caller-supplied gene_sets"):
                plot_virtual_tissue(output_dir=output, unit_kind="cell", group_ids=[0], coordinates_before=[[0, 0]],
                                    before=[[1.]], feature_ids=["A"], selected_pathways=["p"])
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, "source_label"):
                plot_virtual_tissue(output_dir=output, unit_kind="cell", group_ids=[0], coordinates_before=[[0, 0]],
                                    source_label="")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
