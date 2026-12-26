"""Hand-checkable regression tests for research-only remodeling metrics."""
import json
import unittest

from bc_model.remodeling_spatial import analyze_remodeling_spatial


class RemodelingSpatialTests(unittest.TestCase):
    def test_neighborhood_and_weighted_enrichment_are_within_group(self):
        result = analyze_remodeling_spatial(
            coordinates=[[0, 0], [1, 0], [0, 1], [4, 0], [5, 0], [0, 0]],
            group_ids=["patient1-fov1"] * 5 + ["patient1-fov2"],
            unit_kind="cell", coordinate_unit="um", radius_um=1.1,
            tumor_mask=[1, 0, 0, 1, 0, 0], cd8_mask=[0, 1, 0, 0, 0, 1],
            cd8_weights=[0, 2, 0, 0, 0, 999],
            active_mask=[0, 1, 0, 0, 0, 1],
        )
        group, other = result["groups"]
        # Two tumor centers have CD8 neighbor fractions 1/2 and 0/1;
        # the FOV-wide CD8 proportion is 1/5. The second FOV is isolated.
        self.assertAlmostEqual(group["neighborhood_enrichment"]["value"], 1.25)
        self.assertAlmostEqual(group["state_weighted_enrichment"]["value"], 1.25)
        self.assertAlmostEqual(group["effective_neighbor_frequency"]["value"], 0.5)
        self.assertEqual(group["neighborhood_enrichment"]["n_tumor_centers"], 2)
        self.assertEqual(other["neighborhood_enrichment"]["status"], "unavailable")
        self.assertEqual(result["status"], "partial")
        json.dumps(result, allow_nan=False)

    def test_nest_and_boundary_use_median_distance_not_mean(self):
        result = analyze_remodeling_spatial(
            coordinates=[[3, 1], [6, 1], [13, 1]], group_ids=["g"] * 3,
            unit_kind="cell", coordinate_unit="um", radius_um=2,
            tumor_mask=[0, 0, 0], cd8_mask=[1, 1, 1], effector_mask=[1, 1, 1],
            tumor_polygons={"g": [[0, 0], [2, 0], [2, 2], [0, 2]]},
        )
        group = result["groups"][0]
        # Distances to the square are [1, 4, 11]: median 4, mean 16/3.
        for name in ("tumor_nest_proximity_um", "immune_exclusion_distance_um"):
            metric = group[name]
            self.assertEqual(metric["status"], "available")
            self.assertEqual(metric["aggregation"], "median")
            self.assertEqual(metric["n_query_cells"], 3)
            self.assertAlmostEqual(metric["value"], 4.0)

    def test_inside_nest_has_zero_distance_but_boundary_distance_is_unsigned(self):
        result = analyze_remodeling_spatial(
            coordinates=[[1, 1]], group_ids=["g"], unit_kind="cell",
            coordinate_unit="um", radius_um=2, cd8_mask=[1], effector_mask=[1],
            tumor_polygons={"g": [[0, 0], [2, 0], [2, 2], [0, 2]]},
        )
        group = result["groups"][0]
        self.assertEqual(group["tumor_nest_proximity_um"]["value"], 0)
        self.assertEqual(group["immune_exclusion_distance_um"]["value"], 1)
        self.assertEqual(group["immune_exclusion_distance_um"]["n_inside_tumor_union"], 1)

    def test_density_ratio_requires_regions_areas_and_nonzero_denominator(self):
        args = dict(coordinates=[[0, 0], [1, 0], [2, 0]], group_ids=["g"] * 3,
                    unit_kind="cell", coordinate_unit="um", radius_um=1,
                    immune_mask=[1, 1, 1], region_labels=["core", "core", "stroma"])
        group = analyze_remodeling_spatial(**args, region_areas_um2={"g": {"core": 100, "stroma": 100}})["groups"][0]
        self.assertEqual(group["core_stroma_density_ratio"]["value"], 2.0)
        missing = analyze_remodeling_spatial(**args)["groups"][0]["core_stroma_density_ratio"]
        self.assertEqual(missing["status"], "unavailable")
        self.assertIsNone(missing["value"])
        args["immune_mask"] = [1, 1, 0]
        zero = analyze_remodeling_spatial(**args, region_areas_um2={"g": {"core": 100, "stroma": 100}})["groups"][0]["core_stroma_density_ratio"]
        self.assertEqual(zero["status"], "unavailable")
        self.assertIsNone(zero["value"])

    def test_unknown_state_is_not_treated_as_inactive(self):
        args = dict(coordinates=[[0, 0], [1, 0]], group_ids=["g", "g"],
                    unit_kind="cell", coordinate_unit="um", radius_um=2,
                    tumor_mask=[1, 0], cd8_mask=[0, 1],
                    state_valid=[1, 0], active_mask=[0, 0], cd8_weights=[0, 10])
        group = analyze_remodeling_spatial(**args)["groups"][0]
        self.assertEqual(group["state_weighted_enrichment"]["status"], "unavailable")
        self.assertEqual(group["effective_neighbor_frequency"]["status"], "unavailable")
        self.assertEqual(group["effective_neighbor_frequency"]["n_unresolved_tumor_centers"], 1)

    def test_missing_boundaries_and_cell_free_fovs_are_unavailable(self):
        result = analyze_remodeling_spatial(
            coordinates=[[0, 0], [0, 0]], group_ids=[("patient", "fov1"), ("patient", "fov2")],
            unit_kind="cell", coordinate_unit="um", radius_um=1,
            tumor_mask=[1, 0], cd8_mask=[0, 1], effector_mask=[0, 1],
        )
        first, second = result["groups"]
        self.assertEqual(first["neighborhood_enrichment"]["status"], "unavailable")
        self.assertEqual(first["neighborhood_enrichment"]["n_cd8_cells"], 0)
        self.assertEqual(second["tumor_nest_proximity_um"]["status"], "unavailable")
        self.assertIsNone(second["tumor_nest_proximity_um"]["value"])
        self.assertEqual(second["sibi"]["status"], "unavailable")

    def test_spots_are_not_interpreted_as_single_cells(self):
        result = analyze_remodeling_spatial(
            coordinates=[[0, 0], [1, 0]], group_ids=["g", "g"],
            unit_kind="spot", coordinate_unit="um", radius_um=2,
            tumor_mask=[1, 0], cd8_mask=[0, 1],
        )
        group = result["groups"][0]
        self.assertEqual(result["status"], "unavailable")
        for key in ("neighborhood_enrichment", "tumor_nest_proximity_um", "immune_exclusion_distance_um",
                    "core_stroma_density_ratio", "state_weighted_enrichment", "effective_neighbor_frequency", "sibi"):
            self.assertEqual(group[key]["status"], "unavailable")
            self.assertIsNone(group[key]["value"])

    def test_physical_unit_and_finite_coordinates_are_required(self):
        base = dict(coordinates=[[0, 0]], group_ids=["g"], unit_kind="cell",
                    coordinate_unit="um", radius_um=2)
        with self.assertRaisesRegex(ValueError, "micrometres"):
            analyze_remodeling_spatial(**{**base, "coordinate_unit": "pixel"})
        with self.assertRaisesRegex(ValueError, "finite"):
            analyze_remodeling_spatial(**{**base, "coordinates": [[float("nan"), 0]]})
        with self.assertRaisesRegex(ValueError, "positive"):
            analyze_remodeling_spatial(**{**base, "radius_um": 0})

    def test_unknown_immune_region_makes_density_unavailable(self):
        result = analyze_remodeling_spatial(
            coordinates=[[0, 0], [1, 0]], group_ids=["g", "g"],
            unit_kind="cell", coordinate_unit="um", radius_um=1,
            immune_mask=[1, 1], region_labels=[None, "stroma"],
            region_areas_um2={"g": {"core": 10, "stroma": 10}},
        )
        metric = result["groups"][0]["core_stroma_density_ratio"]
        self.assertEqual(metric["status"], "unavailable")
        self.assertIsNone(metric["value"])

    def test_unknown_type_in_radius_does_not_become_negative_contact(self):
        result = analyze_remodeling_spatial(
            coordinates=[[0, 0], [1, 0]], group_ids=["g", "g"],
            unit_kind="cell", coordinate_unit="um", radius_um=2,
            tumor_mask=[1, 0], cd8_mask=[0, 0], valid_mask=[1, 0],
            active_mask=[0, 0], state_valid=[1, 0],
        )
        metric = result["groups"][0]["effective_neighbor_frequency"]
        self.assertEqual(metric["status"], "unavailable")
        self.assertEqual(metric["n_unresolved_tumor_centers"], 1)

    def test_missing_active_state_is_allowed_only_when_explicitly_invalid(self):
        args = dict(coordinates=[[0, 0], [1, 0]], group_ids=["g", "g"],
                    unit_kind="cell", coordinate_unit="um", radius_um=2,
                    tumor_mask=[1, 0], cd8_mask=[0, 1], active_mask=[False, None])
        metric = analyze_remodeling_spatial(**args, state_valid=[True, False])["groups"][0]["effective_neighbor_frequency"]
        self.assertEqual(metric["status"], "unavailable")
        with self.assertRaises(ValueError):
            analyze_remodeling_spatial(**args, state_valid=[True, True])

    def test_overlapping_polygons_are_not_claimed_as_union_boundary(self):
        outer = [[0, 0], [10, 0], [10, 10], [0, 10]]
        inner = [[4, 4], [6, 4], [6, 6], [4, 6]]
        group = analyze_remodeling_spatial(
            coordinates=[[5, 5]], group_ids=["g"], unit_kind="cell",
            coordinate_unit="um", radius_um=2, cd8_mask=[1], effector_mask=[1],
            tumor_polygons={"g": [outer, inner]},
        )["groups"][0]
        self.assertEqual(group["tumor_nest_proximity_um"]["value"], 0)
        self.assertEqual(group["immune_exclusion_distance_um"]["status"], "unavailable")
        self.assertIsNone(group["immune_exclusion_distance_um"]["value"])

    def test_disjoint_polygon_boundary_remains_available(self):
        left = [[0, 0], [2, 0], [2, 2], [0, 2]]
        right = [[4, 0], [6, 0], [6, 2], [4, 2]]
        group = analyze_remodeling_spatial(
            coordinates=[[3, 1]], group_ids=["g"], unit_kind="cell",
            coordinate_unit="um", radius_um=2, cd8_mask=[1],
            tumor_polygons={"g": [left, right]},
        )["groups"][0]
        self.assertEqual(group["immune_exclusion_distance_um"]["status"], "available")
        self.assertEqual(group["immune_exclusion_distance_um"]["value"], 1)

    def test_missing_active_state_has_no_evaluated_center_counts(self):
        group = analyze_remodeling_spatial(
            coordinates=[[0, 0], [1, 0]], group_ids=["g", "g"],
            unit_kind="cell", coordinate_unit="um", radius_um=2,
            tumor_mask=[1, 0], cd8_mask=[0, 1],
        )["groups"][0]
        metric = group["effective_neighbor_frequency"]
        self.assertEqual(metric["status"], "unavailable")
        for key in ("n_positive_tumor_centers", "n_resolved_tumor_centers", "n_unresolved_tumor_centers"):
            self.assertIsNone(metric[key])

    def test_huge_integer_radius_raises_value_error(self):
        with self.assertRaises(ValueError):
            analyze_remodeling_spatial(coordinates=[[0, 0]], group_ids=["g"],
                unit_kind="cell", coordinate_unit="um", radius_um=10 ** 1000)

    def test_touching_and_crossing_polygons_are_conservatively_unavailable(self):
        square = [[0, 0], [2, 0], [2, 2], [0, 2]]
        crossing = [[1, -1], [3, -1], [3, 1], [1, 1]]
        touching = [[2, 0], [4, 0], [4, 2], [2, 2]]
        for other in (crossing, touching):
            with self.subTest(other=other):
                group = analyze_remodeling_spatial(
                    coordinates=[[1, 1]], group_ids=["g"], unit_kind="cell",
                    coordinate_unit="um", radius_um=1, cd8_mask=[1], effector_mask=[1],
                    tumor_polygons={"g": [square, other]},
                )["groups"][0]
                self.assertEqual(group["immune_exclusion_distance_um"]["status"], "unavailable")
                self.assertEqual(group["tumor_nest_proximity_um"]["value"], 0)


if __name__ == "__main__":
    unittest.main()
