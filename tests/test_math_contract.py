"""Independent mathematical/API contract checks (standard-library unittest).

Run on the server, without installing anything::
    PYTHONPATH=src /data/conda/miniconda3/envs/cell2location/bin/python \
        -m unittest discover -s tests -p 'test_math_contract.py' -v

Fixtures below are deliberately independent of the synthetic-data implementation.
No missing implementation is skipped: an unavailable public API is an import error.
"""
from dataclasses import replace
import unittest

import torch

from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.encoders import FeatureEncoder
from bc_model.backbone import HierarchicalBackbone
from bc_model.heads import TaskHeads
from bc_model.losses import compute_losses


torch.set_num_threads(2)
REGULARIZERS_OFF = {
    "region_smooth": 0.0,
    "region_entropy": 0.0,
    "region_occupancy": 0.0,
}
HEAD_KEYS = {
    "region_probs", "phenotype_logits", "composition_base", "post_composition",
    "post_density", "post_counts", "post_programs", "post_distribution",
    "post_spatial", "response_logit", "communication_delta",
}


def make_config(**overrides):
    values = dict(
        n_features=16, n_cell_types=3, n_phenotypes=4, d_model=12,
        n_regions=5, n_layers_base=2, n_layers_transition=2, n_conditions=3,
        n_programs=4, n_spatial_stats=3, n_response_endpoints=2, n_comm=4,
        n_distribution_points=5, n_assays=3, n_unit_types=2, u_dim=2,
        k_neighbors=2, max_distance=None, tau=0.8, dropout=0.0,
        use_pi_branch=True, feature_chunk_size=2,
    )
    values.update(overrides)
    return ModelConfig(**values)


def make_block(config, *, with_pi=True, spatial=True, transition="drug"):
    """Eight measured observations; two FOVs deliberately overlap in coordinates."""
    rng = torch.Generator().manual_seed(1049)
    n, f, k = 8, 6, config.n_cell_types
    x = 3.0 * torch.rand(n, f, generator=rng)
    x[0, 0] = 0.0  # measured zero, not missing
    measured = torch.ones(n, f, dtype=torch.bool)
    measured[1, 2] = False
    measured[5, 4] = False
    x[~measured] = 0.0
    pos = torch.tensor([[0., 0.], [1., 0.], [0., 2.], [2., 2.]]).repeat(2, 1)
    pi = torch.rand(n, k, generator=rng) + 0.2
    pi = pi / pi.sum(-1, keepdim=True)
    lr = torch.rand(n, k, k, generator=rng)
    block = ObservationBlock(
        x=x, feature_ids=torch.tensor([6, 1, 9, 3, 12, 0]),
        feature_mask=measured, pos=pos if spatial else None,
        group_ids=torch.tensor([10, 10, 10, 10, 90, 90, 90, 90]),
        sample_id="independent-math-fixture", patient_id="fixture-patient",
        assay_id=1, unit_id=0, modality="rna",
        pi_prior=pi if with_pi else None,
        pi_valid=torch.ones(n, dtype=torch.bool) if with_pi else None,
        pi_confidence=torch.linspace(0.4, 0.9, n) if with_pi else None,
        pi_source="synthetic-test-only" if with_pi else "unavailable",
        pi_kind="test-proportions" if with_pi else "unavailable",
        lr_prior=lr if with_pi else None,
        lr_valid=torch.ones(n, k, k, dtype=torch.bool) if with_pi else None,
        u=torch.randn(n, config.u_dim, generator=rng),
        condition_id=1 if transition == "drug" else -1,
        horizon=7.0, horizon_known=True, transition_mode=transition,
        endpoint_id=0, density_enabled=True, target_area=12.5,
        targets={}, target_masks={}, metadata={"synthetic": True},
    )
    return block.validate(config)


def select_rows(block, selection):
    """Slice observation-indexed fields without using a production data adapter."""
    updates = {}
    for key in ("x", "pos", "group_ids", "pi_prior", "pi_valid", "pi_confidence",
                "u", "lr_prior", "lr_valid"):
        value = getattr(block, key)
        if value is not None:
            updates[key] = value[selection].clone()
    updates["feature_mask"] = (
        block.feature_mask[selection].clone()
        if block.feature_mask.ndim == 2 else block.feature_mask.clone()
    )
    return replace(block, **updates)


def predict(backbone, heads, block):
    stages = backbone(block)
    pred = heads(stages["baseline"], stages["conditional"], block)
    return {**pred, **stages}


def all_targets(config, block):
    n, k = block.n_obs, config.n_cell_types
    comp = torch.arange(1, k + 1, dtype=block.x.dtype)
    comp = comp / comp.sum()
    return {
        "region_labels": torch.tensor([3, 3, 8, 8, 3, 3, 8, 8]),
        "phenotype": torch.arange(n) % config.n_phenotypes,
        "composition_base": comp.repeat(n, 1),
        "post_composition": comp,
        "post_density": torch.linspace(0.3, 1.2, k),
        "post_counts": torch.linspace(0.3, 1.2, k) * block.target_area,
        "post_programs": torch.linspace(-0.4, 0.7, config.n_programs),
        "post_distribution": torch.linspace(-1., 1., 7 * config.n_programs).reshape(7, -1),
        "post_spatial": torch.linspace(0.2, 0.9, config.n_spatial_stats),
        "response": torch.tensor(1.0),
        "communication_delta": torch.linspace(-0.2, 0.4, config.n_comm),
    }


class ContractCase(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261204)
        self.config = make_config()
        self.block = make_block(self.config)

    def assertClose(self, actual, expected, *, atol=2e-6, rtol=2e-5, msg=None):
        try:
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        except AssertionError as exc:
            self.fail((msg + "\n" if msg else "") + str(exc))

    def assertFinite(self, value, name="tensor"):
        self.assertTrue(torch.isfinite(value).all().item(), f"{name} contains NaN/Inf")

    def assertStageFinite(self, stage):
        for name in ("z", "h", "s", "pooled", "region_tokens", "region_mass", "region_graph"):
            value = getattr(stage, name)
            if value is not None:
                self.assertFinite(value, name)
        for layer, assignment in enumerate(stage.layer_assignments):
            self.assertFinite(assignment, f"layer_assignments[{layer}]")

    def assertSameLocalState(self, left, right, *, msg=""):
        for name in ("z", "h", "s", "pooled", "region_tokens", "region_mass", "region_graph"):
            a, b = getattr(left, name), getattr(right, name)
            if a is None or b is None:
                self.assertIs(a, b, f"{name}: {msg}")
            else:
                self.assertClose(a, b, msg=f"{name}: {msg}")
        self.assertEqual(len(left.layer_assignments), len(right.layer_assignments))
        for a, b in zip(left.layer_assignments, right.layer_assignments):
            self.assertClose(a, b, msg=msg)


class FeatureMathTests(ContractCase):
    def test_feature_permutation_invariance(self):
        encoder = FeatureEncoder(self.config).eval()
        order = torch.tensor([5, 2, 0, 4, 1, 3])
        shuffled = replace(self.block, x=self.block.x[:, order],
                           feature_ids=self.block.feature_ids[order],
                           feature_mask=self.block.feature_mask[:, order])
        self.assertClose(encoder(self.block), encoder(shuffled),
                         msg="Canonical feature IDs, not column positions, must determine encoding")

    def test_masked_nan_inf_and_large_values_have_zero_effect(self):
        encoder = FeatureEncoder(self.config).eval()
        expected = encoder(self.block)
        for sentinel in (float("nan"), float("inf"), float("-inf"), 1e25, -1e25):
            with self.subTest(sentinel=sentinel):
                x = self.block.x.clone()
                x[~self.block.feature_mask] = sentinel
                actual = encoder(replace(self.block, x=x))
                self.assertFinite(actual)
                self.assertClose(actual, expected)

    def test_observed_zero_is_not_an_unmeasured_feature(self):
        encoder = FeatureEncoder(self.config).eval()
        measured_zero = encoder(self.block)
        mask = self.block.feature_mask.clone()
        self.assertEqual(self.block.x[0, 0].item(), 0.0)
        mask[0, 0] = False
        missing = encoder(replace(self.block, feature_mask=mask))
        self.assertGreater((measured_zero[0] - missing[0]).abs().max().item(), 1e-7,
                           "A measured zero was conflated with absence of a feature")
        self.assertClose(measured_zero[1:], missing[1:])

    def test_feature_mask_broadcast_matches_explicit_matrix(self):
        encoder = FeatureEncoder(self.config).eval()
        mask = torch.tensor([True, False, True, True, False, True])
        vector = replace(self.block, feature_mask=mask)
        matrix = replace(self.block, feature_mask=mask.expand(self.block.n_obs, -1).clone())
        self.assertClose(encoder(vector), encoder(matrix))

    def test_chunk_size_changes_memory_not_math(self):
        encoder = FeatureEncoder(self.config).eval()
        other = FeatureEncoder(make_config(feature_chunk_size=17)).eval()
        other.load_state_dict(encoder.state_dict())
        self.assertClose(encoder(self.block), other(self.block))

    def test_each_supported_modality_is_finite_and_distinct(self):
        encoder = FeatureEncoder(self.config).eval()
        outputs = []
        for modality in ("rna", "protein", "image_embedding"):
            with self.subTest(modality=modality):
                out = encoder(replace(self.block, modality=modality))
                self.assertEqual(tuple(out.shape), (8, self.config.d_model))
                self.assertFinite(out)
                outputs.append(out)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertGreater((outputs[i] - outputs[j]).abs().max().item(), 1e-7,
                               "Distinct modality value encoders must not be a shared identity path")


class HierarchyMathTests(ContractCase):
    def test_soft_s_normalization_and_layer_recomputation(self):
        stages = HierarchicalBackbone(self.config).eval()(self.block)
        for name, depth in (("baseline", self.config.n_layers_base),
                            ("conditional", self.config.n_layers_transition)):
            with self.subTest(stage=name):
                stage = stages[name]
                self.assertStageFinite(stage)
                self.assertEqual(len(stage.layer_assignments), depth)
                for assignment in stage.layer_assignments:
                    self.assertEqual(tuple(assignment.shape), (8, self.config.n_regions))
                    self.assertTrue(assignment.requires_grad)
                    self.assertTrue((assignment >= 0).all().item())
                    self.assertClose(assignment.sum(-1), torch.ones(8))
                # Final S is an additional readout from final Z (lead's frozen clarification).
                self.assertEqual(tuple(stage.s.shape), (8, self.config.n_regions))
                self.assertTrue(stage.s.requires_grad)
                self.assertClose(stage.s.sum(-1), torch.ones(8))
                for first, second in zip(stage.layer_assignments, stage.layer_assignments[1:]):
                    self.assertNotEqual(first.data_ptr(), second.data_ptr(),
                                        "Layers reused the same S tensor instead of recomputing")
                    self.assertGreater((first - second).abs().max().item(), 1e-7,
                                       "Distinct layers returned identical fixed assignments")
        model = HierarchicalBackbone(self.config).eval()
        first = model(self.block)
        changed_x = self.block.x.clone()
        changed_x[0, 0] += 2.5
        second = model(replace(self.block, x=changed_x))
        for name in ("baseline", "conditional"):
            for a, b in zip(first[name].layer_assignments, second[name].layer_assignments):
                self.assertGreater((a - b).abs().max().item(), 1e-8,
                                   f"{name}: assignments did not react to measured input")

    def test_region_mass_and_graph_match_soft_linear_algebra(self):
        stages = HierarchicalBackbone(self.config).eval()(self.block)
        n, r = self.block.n_obs, self.config.n_regions
        for name, stage in stages.items():
            with self.subTest(stage=name):
                self.assertEqual(tuple(stage.region_tokens.shape), (2, r, self.config.d_model))
                self.assertEqual(tuple(stage.region_graph.shape), (2, r, r))
                adjacency = torch.zeros(n, n, dtype=stage.s.dtype)
                src, dst = stage.edge_index
                adjacency[src, dst] = 1.0
                self.assertTrue(torch.equal(self.block.group_ids[src], self.block.group_ids[dst]))
                for group_index, group in enumerate(stage.group_values):
                    keep = self.block.group_ids == group
                    s = stage.s[keep]
                    expected_mass = s.sum(0)
                    expected_graph = s.T @ adjacency[keep][:, keep] @ s
                    self.assertClose(stage.region_mass[group_index], expected_mass)
                    self.assertClose(stage.region_graph[group_index], expected_graph,
                                     msg="Public region_graph must represent S^T A S within its group")
                    self.assertClose(stage.region_mass[group_index].sum(), keep.sum().to(s.dtype))
                    self.assertClose(stage.region_graph[group_index], stage.region_graph[group_index].T)

    def test_baseline_is_exactly_condition_horizon_and_mode_invariant(self):
        model = HierarchicalBackbone(self.config).eval()
        reference = model(self.block)["baseline"]
        variants = (
            replace(self.block, condition_id=0, horizon=42.),
            replace(self.block, condition_id=2, horizon=0., horizon_known=False),
            replace(self.block, condition_id=-1, transition_mode="cohort", horizon=99.),
            replace(self.block, condition_id=-1, transition_mode="disabled", horizon_known=False),
        )
        for block in variants:
            with self.subTest(condition=block.condition_id, mode=block.transition_mode):
                actual = model(block)["baseline"]
                self.assertSameLocalState(reference, actual, msg="a=0 leaked treatment/time")
                self.assertTrue(torch.equal(reference.z, actual.z),
                                "Baseline condition independence must be exact in eval mode")

    def test_transition_requires_explicit_mode_and_responds_to_condition(self):
        model = HierarchicalBackbone(self.config).eval()
        disabled = model(replace(self.block, transition_mode="disabled", condition_id=-1))
        self.assertIsNone(disabled["conditional"])
        drug0 = model(replace(self.block, condition_id=0))["conditional"]
        drug2 = model(replace(self.block, condition_id=2))["conditional"]
        self.assertGreater((drug0.z - drug2.z).abs().max().item(), 1e-7)
        cohort = model(replace(self.block, transition_mode="cohort", condition_id=-1))["conditional"]
        self.assertIsNotNone(cohort)
        self.assertStageFinite(cohort)

    def test_missing_pi_is_a_true_h_bypass(self):
        block = make_block(self.config, with_pi=False)
        stages = HierarchicalBackbone(self.config).eval()(block)
        for stage in stages.values():
            self.assertIsNone(stage.h, "Absent pi must not be filled with uniform/zero latent H")
            self.assertStageFinite(stage)
            self.assertEqual(tuple(stage.z.shape), (8, self.config.d_model))

    def test_all_invalid_pi_equals_no_pi_not_nan_propagation(self):
        model = HierarchicalBackbone(self.config).eval()
        missing = make_block(self.config, with_pi=False)
        invalid = replace(missing, pi_prior=torch.full((8, self.config.n_cell_types), float("nan")),
                          pi_valid=torch.zeros(8, dtype=torch.bool))
        expected, actual = model(missing), model(invalid)
        for name in expected:
            self.assertStageFinite(actual[name])
            self.assertClose(actual[name].z, expected[name].z,
                             msg="All invalid type rows must contribute exactly zero through H")
            self.assertClose(actual[name].pooled, expected[name].pooled)

    def test_partial_pi_and_lr_masks_ignore_invalid_values(self):
        model = HierarchicalBackbone(self.config).eval()
        valid = torch.tensor([True, False, True, False, True, False, True, False])
        pi = self.block.pi_prior.clone()
        pi[~valid] = 0.0
        lr_mask = self.block.lr_valid.clone()
        lr_mask[1::2] = False
        lr_mask[:, 0, 1] = False
        lr = self.block.lr_prior.clone()
        lr[~lr_mask] = 0.0
        clean = replace(self.block, pi_prior=pi, pi_valid=valid, lr_prior=lr, lr_valid=lr_mask)
        bad_pi, bad_lr = pi.clone(), lr.clone()
        bad_pi[~valid], bad_lr[~lr_mask] = float("nan"), float("nan")
        dirty = replace(clean, pi_prior=bad_pi, lr_prior=bad_lr)
        expected, actual = model(clean), model(dirty)
        for name in expected:
            self.assertStageFinite(actual[name])
            self.assertSameLocalState(expected[name], actual[name])

    def test_overlapping_groups_match_separate_forwards_at_every_hierarchy(self):
        model = HierarchicalBackbone(self.config).eval()
        combined = model(self.block)
        for group in (10, 90):
            selection = self.block.group_ids == group
            separate = model(select_rows(self.block, selection))
            for name in combined:
                with self.subTest(group=group, stage=name):
                    whole, one = combined[name], separate[name]
                    self.assertClose(whole.z[selection], one.z,
                                     msg="Unit/region message passed across independent groups")
                    self.assertClose(whole.h[selection], one.h)
                    self.assertClose(whole.s[selection], one.s)
                    index = (whole.group_values == group).nonzero().item()
                    for key in ("region_tokens", "region_mass", "region_graph"):
                        self.assertClose(getattr(whole, key)[index], getattr(one, key)[0], msg=key)
                    for a, b in zip(whole.layer_assignments, one.layer_assignments):
                        self.assertClose(a[selection], b)
        for name, stage in combined.items():
            individual_pools = torch.stack([
                model(select_rows(self.block, self.block.group_ids == group))[name].pooled
                for group in (10, 90)
            ])
            self.assertClose(stage.pooled, individual_pools.mean(0),
                             msg="Block pool must balance groups, not leak them into local states")

    def test_other_group_intervention_cannot_change_local_z_h_or_regions(self):
        model = HierarchicalBackbone(self.config).eval()
        first = model(self.block)
        x, u, pi, lr, pos = [getattr(self.block, key).clone() for key in
                             ("x", "u", "pi_prior", "lr_prior", "pos")]
        x[4:] = x[4:] * 7 + 9
        u[4:] = u[4:] * -3
        pi[4:] = pi[4:].roll(1, -1)
        lr[4:] = lr[4:] * 4
        pos[4:] = pos[4:] * 0.3
        second = model(replace(self.block, x=x, u=u, pi_prior=pi, lr_prior=lr, pos=pos))
        for name in first:
            a, b = first[name], second[name]
            for key in ("z", "h", "s"):
                self.assertClose(getattr(a, key)[:4], getattr(b, key)[:4], msg=f"{name}.{key}")
            index = (a.group_values == 10).nonzero().item()
            for key in ("region_tokens", "region_mass", "region_graph"):
                self.assertClose(getattr(a, key)[index], getattr(b, key)[index], msg=f"{name}.{key}")

    def test_no_pos_has_no_spatial_partition_even_when_u_exists(self):
        block = make_block(self.config, spatial=False)
        stages = HierarchicalBackbone(self.config).eval()(block)
        for stage in stages.values():
            self.assertFalse(stage.spatial_enabled)
            self.assertIsNone(stage.s)
            self.assertIsNone(stage.region_tokens)
            self.assertIsNone(stage.region_mass)
            self.assertIsNone(stage.region_graph)
            self.assertEqual(stage.layer_assignments, [])
            self.assertEqual(tuple(stage.edge_index.shape), (2, 0))
            self.assertStageFinite(stage)

    def test_singleton_groups_and_underoccupied_slots_are_finite(self):
        block = select_rows(self.block, torch.tensor([0, 4]))
        stages = HierarchicalBackbone(self.config).eval()(block)
        for stage in stages.values():
            self.assertEqual(stage.edge_index.numel(), 0)
            self.assertEqual(tuple(stage.region_mass.shape), (2, self.config.n_regions))
            self.assertStageFinite(stage)
            self.assertClose(stage.s.sum(-1), torch.ones(2))
            self.assertClose(stage.region_graph, torch.zeros_like(stage.region_graph))

    def test_numerically_empty_region_slots_are_safe(self):
        config = make_config(n_regions=17, tau=1e-5)
        stages = HierarchicalBackbone(config).eval()(make_block(config))
        for stage in stages.values():
            self.assertTrue((stage.region_mass < 1e-8).any().item(),
                            "Fixture must actually exercise empty/near-empty soft slots")
            self.assertStageFinite(stage)
            self.assertClose(stage.s.sum(-1), torch.ones(8))

    def test_targets_do_not_enter_encoder_backbone_or_heads(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        first = predict(backbone, heads, self.block)
        changed = replace(self.block, targets=all_targets(self.config, self.block))
        second = predict(backbone, heads, changed)
        self.assertSameLocalState(first["baseline"], second["baseline"])
        self.assertSameLocalState(first["conditional"], second["conditional"])
        for key in HEAD_KEYS:
            if first[key] is not None:
                self.assertClose(first[key], second[key], msg=f"Head {key} leaked a target")

    def test_unequal_groups_have_equal_weight_in_block_pool(self):
        block = select_rows(self.block, torch.tensor([0, 4, 5, 6, 7]))
        stages = HierarchicalBackbone(self.config).eval()(block)
        for name, stage in stages.items():
            per_group = torch.stack([stage.z[block.group_ids == group].mean(0)
                                     for group in stage.group_values])
            self.assertClose(stage.pooled, per_group.mean(0),
                             msg=f"{name}: a four-unit group received more weight than a singleton")

    def test_unavailable_horizon_value_does_not_enter_conditional_state(self):
        model = HierarchicalBackbone(self.config).eval()
        first = model(replace(self.block, horizon=0., horizon_known=False))
        second = model(replace(self.block, horizon=500., horizon_known=False))
        self.assertSameLocalState(first["baseline"], second["baseline"])
        self.assertSameLocalState(first["conditional"], second["conditional"],
                                  msg="Unavailable horizon leaked through its availability mask")

    def test_missing_u_and_explicit_pi_branch_disable_remain_finite(self):
        config = make_config(use_pi_branch=False)
        model = HierarchicalBackbone(config).eval()
        block = replace(make_block(config), u=None)
        for stage in model(block).values():
            self.assertIsNone(stage.h, "use_pi_branch=False must disable H despite a supplied prior")
            self.assertStageFinite(stage)
            self.assertClose(stage.s.sum(-1), torch.ones(8))

    def test_feature_order_invariance_survives_full_hierarchy_and_heads(self):
        backbone, heads = HierarchicalBackbone(self.config).eval(), TaskHeads(self.config).eval()
        order = torch.tensor([4, 0, 5, 2, 3, 1])
        shuffled = replace(self.block, x=self.block.x[:, order],
                           feature_ids=self.block.feature_ids[order],
                           feature_mask=self.block.feature_mask[:, order])
        first, second = predict(backbone, heads, self.block), predict(backbone, heads, shuffled)
        for stage in ("baseline", "conditional"):
            self.assertSameLocalState(first[stage], second[stage])
        for key in HEAD_KEYS:
            self.assertClose(first[key], second[key], msg=key)


class HeadAndMaskTests(ContractCase):
    def setUp(self):
        super().setUp()
        self.backbone = HierarchicalBackbone(self.config).eval()
        self.heads = TaskHeads(self.config).eval()

    def test_all_public_head_shapes_normalization_and_count_units(self):
        stages = self.backbone(self.block)
        outputs = self.heads(stages["baseline"], stages["conditional"], self.block)
        self.assertEqual(set(outputs), HEAD_KEYS)
        shapes = {
            "region_probs": (8, 5), "phenotype_logits": (8, 4),
            "composition_base": (8, 3), "post_composition": (3,),
            "post_density": (3,), "post_counts": (3,), "post_programs": (4,),
            "post_distribution": (5, 4), "post_spatial": (3,),
            "response_logit": (), "communication_delta": (4,),
        }
        for key, shape in shapes.items():
            with self.subTest(head=key):
                self.assertIsNotNone(outputs[key])
                self.assertEqual(tuple(outputs[key].shape), shape)
                self.assertFinite(outputs[key], key)
        self.assertClose(outputs["region_probs"], stages["baseline"].s)
        self.assertClose(outputs["composition_base"].sum(-1), torch.ones(8))
        self.assertClose(outputs["post_composition"].sum(), torch.tensor(1.))
        self.assertTrue((outputs["post_density"] > 0).all().item())
        self.assertClose(outputs["post_counts"], outputs["post_density"] * self.block.target_area)
        direct = self.heads.response_from_pooled(stages["baseline"].pooled,
                                                stages["conditional"].pooled, self.block)
        self.assertClose(outputs["response_logit"], direct)

    def test_density_and_counts_availability_gates(self):
        disabled = predict(self.backbone, self.heads, replace(self.block, density_enabled=False))
        self.assertIsNone(disabled["post_density"])
        self.assertIsNone(disabled["post_counts"])
        no_area = predict(self.backbone, self.heads, replace(self.block, target_area=None))
        self.assertIsNotNone(no_area["post_density"])
        self.assertIsNone(no_area["post_counts"])
        first = predict(self.backbone, self.heads, self.block)
        doubled = predict(self.backbone, self.heads, replace(self.block, target_area=25.))
        self.assertClose(first["post_density"], doubled["post_density"])
        self.assertClose(first["post_counts"] * 2, doubled["post_counts"])

    def test_missing_pi_lr_and_valid_zero_lr_are_different_availability_states(self):
        no_pi = predict(self.backbone, self.heads, make_block(self.config, with_pi=False))
        self.assertIsNone(no_pi["communication_delta"])
        self.assertIsNotNone(no_pi["post_composition"])
        absent = predict(self.backbone, self.heads, replace(self.block, lr_prior=None, lr_valid=None))
        self.assertIsNone(absent["communication_delta"])
        invalid = replace(self.block, lr_prior=torch.full_like(self.block.lr_prior, float("nan")),
                          lr_valid=torch.zeros_like(self.block.lr_valid))
        self.assertIsNone(predict(self.backbone, self.heads, invalid)["communication_delta"])
        zero = replace(self.block, lr_prior=torch.zeros_like(self.block.lr_prior))
        self.assertIsNotNone(predict(self.backbone, self.heads, zero)["communication_delta"],
                             "Observed zero LR evidence is not an unavailable prior")

    def test_unknown_treatment_uses_baseline_response_not_fabricated_post_heads(self):
        block = make_block(self.config, transition="disabled")
        outputs = predict(self.backbone, self.heads, block)
        self.assertIsNone(outputs["conditional"])
        for key in HEAD_KEYS:
            if key.startswith("post_") or key == "communication_delta":
                self.assertIsNone(outputs[key], key)
        self.assertFinite(outputs["response_logit"])
        direct = self.heads.response_from_pooled(outputs["baseline"].pooled, None, block)
        self.assertClose(direct, outputs["response_logit"])

    def test_nonspatial_heads_never_claim_region_or_spatial_predictions(self):
        outputs = predict(self.backbone, self.heads, make_block(self.config, spatial=False))
        self.assertIsNone(outputs["region_probs"])
        self.assertIsNone(outputs["post_spatial"])
        for key in HEAD_KEYS - {"region_probs", "post_spatial"}:
            self.assertIsNotNone(outputs[key], key)
            self.assertFinite(outputs[key], key)

    def test_endpoint_id_selects_a_response_head(self):
        first = predict(self.backbone, self.heads, self.block)["response_logit"]
        second = predict(self.backbone, self.heads, replace(self.block, endpoint_id=1))["response_logit"]
        self.assertGreater((first - second).abs().item(), 1e-8,
                           "Distinct endpoints were silently merged into the same response head")

    def test_false_masks_override_present_nan_targets(self):
        targets = all_targets(self.config, self.block)
        targets = {key: torch.full_like(value, -999) if not value.is_floating_point()
                   else torch.full_like(value, float("nan")) for key, value in targets.items()}
        block = replace(self.block, targets=targets, target_masks={key: False for key in targets})
        pred = predict(self.backbone, self.heads, self.block)
        losses = compute_losses(pred, block, weights=REGULARIZERS_OFF)
        self.assertFinite(losses["total"])
        self.assertEqual(losses["total"].item(), 0.0)
        self.assertTrue(losses["total"].requires_grad)
        self.assertEqual(losses["active_tasks"], [])
        self.assertEqual(losses["components"], {})

    def test_masked_numeric_and_categorical_target_sentinels_do_not_leak(self):
        block = make_block(self.config, with_pi=False)
        pred = predict(self.backbone, self.heads, block)
        targets = all_targets(self.config, block)
        targets.pop("communication_delta")
        targets.pop("region_labels")
        for key, target in targets.items():
            if target.ndim == 0:
                continue
            with self.subTest(target=key):
                mask = torch.ones_like(target, dtype=torch.bool)
                mask.reshape(-1)[::3] = False
                clean, dirty = target.clone(), target.clone()
                clean[~mask] = 0
                dirty[~mask] = float("nan") if target.is_floating_point() else -999
                a = replace(block, targets={key: clean}, target_masks={key: mask})
                b = replace(block, targets={key: dirty}, target_masks={key: mask})
                expected = compute_losses(pred, a, weights=REGULARIZERS_OFF)
                actual = compute_losses(pred, b, weights=REGULARIZERS_OFF)
                self.assertIn(key, actual["active_tasks"])
                self.assertFinite(actual["total"], key)
                self.assertClose(actual["total"], expected["total"], msg=key)

    def test_region_supervision_is_permutation_invariant(self):
        pred = predict(self.backbone, self.heads, self.block)
        labels = torch.tensor([0, 0, 1, 1, 0, 0, 1, -1])
        renamed = torch.tensor([81, 81, 19, 19, 81, 81, 19, -1])
        a = compute_losses(pred, replace(self.block, targets={"region_labels": labels}), REGULARIZERS_OFF)
        b = compute_losses(pred, replace(self.block, targets={"region_labels": renamed}), REGULARIZERS_OFF)
        self.assertIn("region_labels", a["active_tasks"])
        self.assertClose(a["total"], b["total"])

    def test_composition_auxiliary_does_not_copy_valid_input_pi(self):
        pred = predict(self.backbone, self.heads, self.block)
        guarded = replace(self.block, targets={"composition_base": self.block.pi_prior.clone()})
        losses = compute_losses(pred, guarded, REGULARIZERS_OFF)
        self.assertNotIn("composition_base", losses["active_tasks"])
        self.assertEqual(losses["total"].item(), 0.0)
        missing = make_block(self.config, with_pi=False)
        missing = replace(missing, targets={"composition_base": self.block.pi_prior.clone()})
        active = compute_losses(predict(self.backbone, self.heads, missing), missing, REGULARIZERS_OFF)
        self.assertIn("composition_base", active["active_tasks"])
        self.assertFinite(active["total"])

    def test_disabled_heads_cannot_activate_their_losses(self):
        block = replace(make_block(self.config, with_pi=False, spatial=False), density_enabled=False)
        block = replace(block, targets=all_targets(self.config, block))
        losses = compute_losses(predict(self.backbone, self.heads, block), block, REGULARIZERS_OFF)
        for key in ("post_density", "post_counts", "post_spatial", "communication_delta", "region_labels"):
            self.assertNotIn(key, losses["active_tasks"])
            self.assertNotIn(key, losses["components"])
        self.assertFinite(losses["total"])

    def test_supervised_total_normalizes_only_active_tasks(self):
        pred = predict(self.backbone, self.heads, self.block)
        targets = {"post_programs": torch.zeros(self.config.n_programs), "response": torch.tensor(1.)}
        block = replace(self.block, targets=targets)
        losses = compute_losses(pred, block, REGULARIZERS_OFF)
        self.assertEqual(set(losses["active_tasks"]), set(targets))
        expected = torch.stack([losses["components"][key] for key in targets]).mean()
        self.assertClose(losses["total"], expected,
                         msg="Missing labels must not change the supervised normalization denominator")

    def test_communication_requires_overlapping_valid_pi_and_lr(self):
        pi_valid = torch.tensor([True, True, True, True, False, False, False, False])
        lr_valid = ~pi_valid
        block = replace(self.block, pi_valid=pi_valid, lr_valid=lr_valid)
        pred = predict(self.backbone, self.heads, block)
        self.assertIsNone(pred["communication_delta"],
                          "Disjoint valid pi/LR rows do not constitute usable paired evidence")
        block = replace(block, targets={"communication_delta": torch.zeros(self.config.n_comm)})
        losses = compute_losses(pred, block, REGULARIZERS_OFF)
        self.assertNotIn("communication_delta", losses["active_tasks"])

    def test_distribution_mmd_is_invariant_to_point_order(self):
        pred = predict(self.backbone, self.heads, self.block)
        target = all_targets(self.config, self.block)["post_distribution"]
        block = replace(self.block, targets={"post_distribution": target})
        first = compute_losses(pred, block, REGULARIZERS_OFF)
        permuted_pred = {**pred, "post_distribution": pred["post_distribution"][[4, 1, 3, 0, 2]]}
        permuted_block = replace(block, targets={"post_distribution": target[[5, 0, 2, 6, 1, 4, 3]]})
        second = compute_losses(permuted_pred, permuted_block, REGULARIZERS_OFF)
        self.assertIn("post_distribution", first["active_tasks"])
        self.assertClose(first["total"], second["total"],
                         msg="MMD treats unordered post-program points as aligned observations")

    def test_partial_pi_anticopy_guard_masks_only_prior_supplied_rows(self):
        valid = torch.tensor([True, False, True, False, True, False, True, False])
        block = replace(self.block, pi_valid=valid)
        pred = predict(self.backbone, self.heads, block)
        target = self.block.pi_prior.clone()
        clean = replace(block, targets={"composition_base": target})
        dirty_target = target.clone()
        dirty_target[valid] = float("nan")
        dirty = replace(block, targets={"composition_base": dirty_target})
        first = compute_losses(pred, clean, REGULARIZERS_OFF)
        second = compute_losses(pred, dirty, REGULARIZERS_OFF)
        self.assertIn("composition_base", first["active_tasks"])
        self.assertFinite(second["total"])
        self.assertClose(first["total"], second["total"],
                         msg="Anti-copy rows leaked targets into the auxiliary composition loss")

    def test_masked_region_label_ids_never_change_pair_loss(self):
        pred = predict(self.backbone, self.heads, self.block)
        labels = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
        mask = torch.tensor([True, True, True, False, True, True, True, False])
        clean = replace(self.block, targets={"region_labels": labels},
                        target_masks={"region_labels": mask})
        changed = labels.clone()
        changed[~mask] = torch.tensor([918, -999])
        dirty = replace(clean, targets={"region_labels": changed})
        first = compute_losses(pred, clean, REGULARIZERS_OFF)
        second = compute_losses(pred, dirty, REGULARIZERS_OFF)
        self.assertClose(first["total"], second["total"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
