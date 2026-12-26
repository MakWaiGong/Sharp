"""Unit tests for masked virtual tissue proposals, not biological validation."""
import math
import unittest

import torch

from bc_model.virtual_tissue import VirtualTissueHead, sample_virtual_cells


GEOMETRY_KEYS = (
    "predicted_position", "position_delta", "birth_displacement",
    "presence_logit", "birth_logit",
)


class VirtualTissueHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(730)
        self.head = VirtualTissueHead(d_model=5, n_features=8, n_cell_types=3)
        self.z_base = torch.randn(3, 5)
        self.z_cond = torch.randn(3, 5)
        self.x = torch.tensor([[0.0, float("nan"), 3.0, -float("inf")],
                               [1.0, 2.0, float("inf"), 0.0],
                               [float("nan"), 0.0, 5.0, 1.0]])
        self.ids = torch.tensor([7, 1, 4, 2], dtype=torch.long)
        self.mask = torch.tensor([[True, False, True, False],
                                  [True, True, False, True],
                                  [False, True, True, True]])
        self.pos = torch.tensor([[1.0, 3.0], [5.0, -2.0], [0.5, 0.0]])

    def call(self, **changes):
        args = dict(z_base=self.z_base, z_cond=self.z_cond, x=self.x,
                    feature_ids=self.ids, feature_mask=self.mask)
        args.update(changes)
        return self.head(**args)

    def test_masked_nonfinite_cleaned_zero_delta_and_original_scale(self):
        # Equal states must cancel bit-for-bit even in training mode.
        self.head.train()
        out = self.call(z_cond=self.z_base.clone())
        self.assertEqual(out["expression"].shape, (3, 4))
        self.assertEqual(out["type_logits"].shape, (3, 3))
        self.assertTrue(torch.equal(out["expression_mask"], self.mask))
        self.assertTrue(torch.equal(out["expression_delta"], torch.zeros(3, 4)))
        expected = torch.where(self.mask, self.x, torch.zeros_like(self.x))
        self.assertTrue(torch.equal(out["expression"], expected))
        self.assertTrue(torch.isfinite(out["expression"]).all())
        self.assertTrue(torch.isfinite(out["expression_std"]).all())
        self.assertTrue((out["expression_std"] > 0).all())
        # Measured zero and missing zero are distinguishable only by the mask.
        self.assertEqual(out["expression"][0, 0].item(), 0.0)
        self.assertEqual(out["expression"][0, 1].item(), 0.0)
        self.assertTrue(out["expression_mask"][0, 0].item())
        self.assertFalse(out["expression_mask"][0, 1].item())
        self.assertEqual(out["expression_std"][0, 1].item(), torch.finfo(self.x.dtype).eps)
        self.assertTrue(all(out[key] is None for key in GEOMETRY_KEYS))

    def test_masked_values_do_not_affect_outputs_or_gradients(self):
        x = self.x.clone().requires_grad_()
        z_base = self.z_base.clone().requires_grad_()
        z_cond = self.z_cond.clone().requires_grad_()
        out = self.call(x=x, z_base=z_base, z_cond=z_cond)
        clean = torch.where(self.mask, self.x, torch.zeros_like(self.x))
        other = self.call(x=clean)
        for key in ("expression", "expression_delta", "expression_std", "type_logits"):
            torch.testing.assert_close(out[key], other[key])
        loss = (out["expression"].sum() + out["expression_std"].sum()
                + out["type_logits"].square().sum())
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad[~self.mask], torch.zeros_like(x.grad[~self.mask])))
        self.assertTrue(torch.equal(x.grad[self.mask], torch.ones_like(x.grad[self.mask])))
        for grad in (z_base.grad, z_cond.grad,
                     self.head.feature_embedding.weight.grad,
                     self.head.std_feature_embedding.weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0.0)

    def test_shared_vector_mask_and_feature_permutation(self):
        mask = torch.tensor([True, False, True, False])
        x = torch.tensor([[0.0, float("nan"), 10.0, float("inf")],
                          [-1.0, -float("inf"), 2.0, float("nan")],
                          [3.0, float("nan"), 4.0, float("inf")]])
        out = self.call(x=x, feature_mask=mask)
        self.assertTrue(torch.equal(out["expression_mask"], mask.expand(3, 4)))
        self.assertTrue(torch.equal(out["expression"][~out["expression_mask"]], torch.zeros(6)))
        perm = torch.tensor([2, 0, 3, 1])
        permuted = self.call(x=x[:, perm], feature_ids=self.ids[perm], feature_mask=mask[perm])
        for name in ("expression", "expression_delta", "expression_std", "expression_mask"):
            torch.testing.assert_close(permuted[name], out[name][:, perm])
        torch.testing.assert_close(permuted["type_logits"], out["type_logits"])

    def test_geometry_exact_gate_and_identical_state_position(self):
        for unit, enabled, pos in (("spot", True, self.pos),
                                   ("unknown", True, self.pos),
                                   ("cell", False, self.pos),
                                   ("cell", True, None),
                                   ("Cell", True, self.pos)):
            with self.subTest(unit=unit, enabled=enabled, has_pos=pos is not None):
                out = self.call(pos=pos, spatial_unit=unit, allow_geometry=enabled)
                self.assertTrue(all(out[key] is None for key in GEOMETRY_KEYS))
                with self.assertRaisesRegex(ValueError, "enabled cell-level geometry"):
                    sample_virtual_cells(out)
        out = self.call(pos=self.pos, spatial_unit="cell", allow_geometry=True,
                        z_cond=self.z_base.clone())
        for key in ("predicted_position", "position_delta", "birth_displacement"):
            self.assertEqual(out[key].shape, (3, 2))
            self.assertTrue(torch.isfinite(out[key]).all())
        for key in ("presence_logit", "birth_logit"):
            self.assertEqual(out[key].shape, (3,))
        self.assertTrue(torch.equal(out["position_delta"], torch.zeros_like(self.pos)))
        self.assertTrue(torch.equal(out["predicted_position"], self.pos))

    def test_geometry_and_position_sampling_backpropagate(self):
        pos = self.pos.clone().requires_grad_()
        z_base = self.z_base.clone().requires_grad_()
        z_cond = self.z_cond.clone().requires_grad_()
        out = self.call(pos=pos, z_base=z_base, z_cond=z_cond,
                        spatial_unit="cell", allow_geometry=True)
        sampled = sample_virtual_cells({**out, "presence_logit": torch.full((3,), 100.0),
                                        "birth_logit": torch.full((3,), 100.0)},
                                       generator=torch.Generator().manual_seed(50))
        self.assertEqual(sampled["positions"].shape, (6, 2))
        loss = (sampled["positions"].square().sum() + out["presence_logit"].sum()
                + out["birth_logit"].sum())
        loss.backward()
        for grad in (pos.grad, z_base.grad, z_cond.grad,
                     self.head.position_score[0].weight.grad,
                     self.head.birth_offset_head[0].weight.grad,
                     self.head.presence_head[0].weight.grad,
                     self.head.birth_head[0].weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0.0)

    def test_empty_nodes_and_empty_feature_panel(self):
        for f in (0, 4):
            with self.subTest(features=f):
                out = self.head(torch.empty(0, 5), torch.empty(0, 5), torch.empty(0, f),
                                torch.arange(f), torch.ones(f, dtype=torch.bool),
                                pos=torch.empty(0, 2), spatial_unit="cell", allow_geometry=True)
                self.assertEqual(out["expression"].shape, (0, f))
                self.assertEqual(out["expression_mask"].shape, (0, f))
                self.assertEqual(out["type_logits"].shape, (0, 3))
                sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(5))
                self.assertEqual(sampled["positions"].shape, (0, 2))
                for key in ("source_indices", "is_birth", "group_ids"):
                    self.assertEqual(sampled[key].shape, (0,))
                self.assertEqual(sampled["is_birth"].dtype, torch.bool)
                self.assertEqual(sampled["source_indices"].dtype, torch.long)
                self.assertEqual(sampled["group_ids"].dtype, torch.long)
        out = self.head(self.z_base, self.z_cond, torch.empty(3, 0),
                        torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool))
        self.assertEqual(out["expression"].shape, (3, 0))
        self.assertEqual(out["type_logits"].shape, (3, 3))

    def test_double_dtype_and_masked_only_feature(self):
        self.head.double()
        x = self.x.double()
        out = self.head(self.z_base.double(), self.z_cond.double(), x,
                        self.ids, torch.zeros_like(self.mask))
        self.assertEqual(out["expression"].dtype, torch.float64)
        self.assertTrue(torch.equal(out["expression"], torch.zeros_like(x)))
        self.assertTrue((out["expression_std"] > 0).all())
        self.assertFalse(out["expression_mask"].any())

    def test_cpu_autocast_output_dtype_and_sampling(self):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = self.call(z_cond=self.z_base.clone(), pos=self.pos,
                            spatial_unit="cell", allow_geometry=True)
            sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(9))
        for name, value in out.items():
            if value is not None and name != "expression_mask":
                self.assertEqual(value.dtype, torch.float32, name)
        self.assertEqual(sampled["positions"].dtype, torch.float32)
        self.assertTrue(torch.equal(out["expression_delta"], torch.zeros_like(self.x)))
        self.assertTrue(torch.equal(out["position_delta"], torch.zeros_like(self.pos)))

    def test_no_observation_feature_latent_product_saved_for_backward(self):
        n, f, d = 7, 13, 11
        head = VirtualTissueHead(d, 20, 2)
        base, cond = torch.randn(n, d, requires_grad=True), torch.randn(n, d, requires_grad=True)
        saved_shapes = []
        def pack(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            out = head(base, cond, torch.randn(n, f), torch.arange(f), torch.ones(f, dtype=torch.bool))
            (out["expression"].sum() + out["expression_std"].sum()).backward()
        self.assertNotIn((n, f, d), saved_shapes)
        self.assertNotIn((n, d, f), saved_shapes)

    def test_invalid_constructor_and_inputs(self):
        for dims in ((0, 8, 3), (5, 0, 3), (5, 8, 0),
                     (-1, 8, 3), (True, 8, 3), (5.0, 8, 3)):
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                VirtualTissueHead(*dims)
        valid_x = torch.where(self.mask, self.x, torch.zeros_like(self.x))
        bad_x = valid_x.clone()
        bad_x[0, 0] = float("nan")
        bad_z = self.z_cond.clone()
        bad_z[0, 0] = float("inf")
        bad_pos = self.pos.clone()
        bad_pos[0, 0] = float("nan")
        cases = [
            {"x": valid_x.unsqueeze(0)},
            {"z_base": torch.randn(3, 4)},
            {"z_cond": torch.randn(2, 5)},
            {"z_cond": bad_z},
            {"x": bad_x},
            {"x": valid_x.double()},
            {"z_base": self.z_base.long()},
            {"feature_ids": torch.tensor([7, 1, 1, 2])},
            {"feature_ids": torch.tensor([7, 1, 4, -1])},
            {"feature_ids": torch.tensor([7, 1, 4, 8])},
            {"feature_ids": self.ids.float()},
            {"feature_ids": self.ids[:3]},
            {"feature_mask": self.mask.float()},
            {"feature_mask": self.mask[:2]},
            {"pos": bad_pos},
            {"pos": self.pos.long()},
            {"pos": self.pos.double()},
            {"pos": self.pos[:, :1]},
            {"spatial_unit": None},
            {"spatial_unit": ""},
            {"allow_geometry": 1},
        ]
        for changes in cases:
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.call(**changes)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_device_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"):
            self.call(feature_ids=self.ids.cuda())
        with self.assertRaisesRegex(ValueError, "device"):
            self.call(feature_mask=self.mask.cuda())
        with self.assertRaisesRegex(ValueError, "device"):
            self.call(pos=self.pos.cuda())
        self.head.cuda()
        out = self.head(self.z_base.cuda(), self.z_cond.cuda(), self.x.cuda(),
                        self.ids.cuda(), self.mask.cuda(), pos=self.pos.cuda(),
                        spatial_unit="cell", allow_geometry=True)
        with self.assertRaisesRegex(ValueError, "generator device"):
            sample_virtual_cells(out, generator=torch.Generator().manual_seed(1))
        with self.assertRaisesRegex(ValueError, "group_ids"):
            sample_virtual_cells(out, group_ids=torch.zeros(3, dtype=torch.long))
        gpu_gen = torch.Generator(device=out["predicted_position"].device).manual_seed(11)
        self.assertEqual(sample_virtual_cells(out, generator=gpu_gen)["positions"].device.type, "cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            amp_out = self.head(self.z_base.cuda(), self.z_base.cuda(), self.x.cuda(),
                                self.ids.cuda(), self.mask.cuda(), pos=self.pos.cuda(),
                                spatial_unit="cell", allow_geometry=True)
            gpu_gen = torch.Generator(device="cuda").manual_seed(13)
            amp_sample = sample_virtual_cells(amp_out, generator=gpu_gen)
        for name, value in amp_out.items():
            if value is not None and name != "expression_mask":
                self.assertEqual(value.dtype, torch.float32, name)
        self.assertEqual(amp_sample["positions"].dtype, torch.float32)
        self.assertTrue(torch.equal(amp_out["expression_delta"], torch.zeros_like(self.x.cuda())))


class VirtualCellSamplerTests(unittest.TestCase):
    def make_outputs(self, n=3, presence=100.0, birth=100.0):
        return {"predicted_position": torch.arange(n * 2, dtype=torch.float32).reshape(n, 2),
                "birth_displacement": torch.full((n, 2), 0.25),
                "presence_logit": torch.full((n,), presence),
                "birth_logit": torch.full((n,), birth)}

    def test_forced_retention_and_at_most_one_birth_per_node(self):
        out = self.make_outputs()
        groups = torch.tensor([11, 22, 11])
        sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(2), group_ids=groups)
        self.assertTrue(torch.equal(sampled["source_indices"], torch.tensor([0, 1, 2, 0, 1, 2])))
        self.assertTrue(torch.equal(sampled["is_birth"], torch.tensor([False, False, False, True, True, True])))
        self.assertTrue(torch.equal(sampled["group_ids"], groups[sampled["source_indices"]]))
        torch.testing.assert_close(sampled["positions"][:3], out["predicted_position"])
        torch.testing.assert_close(sampled["positions"][3:], out["predicted_position"] + out["birth_displacement"])
        self.assertEqual(set(sampled), {"positions", "source_indices", "is_birth", "group_ids"})

    def test_sampling_independent_retention_and_birth(self):
        out = self.make_outputs(presence=-100.0, birth=100.0)
        sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(2))
        self.assertTrue(sampled["is_birth"].all())
        self.assertTrue(torch.equal(sampled["source_indices"], torch.arange(3)))
        self.assertTrue(torch.equal(sampled["group_ids"], torch.zeros(3, dtype=torch.long)))
        out["birth_logit"].fill_(-100.0)
        sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(2))
        self.assertEqual(sampled["positions"].shape, (0, 2))
        self.assertEqual(sampled["source_indices"].shape, (0,))
        self.assertEqual(sampled["is_birth"].shape, (0,))
        self.assertEqual(sampled["group_ids"].shape, (0,))

    def test_fixed_seed_reproducibility_and_group_inheritance(self):
        n = 128
        out = self.make_outputs(n=n, presence=0.3, birth=-0.4)
        groups = (torch.arange(n) % 4) * 10
        first = sample_virtual_cells(out, generator=torch.Generator().manual_seed(300), group_ids=groups)
        second = sample_virtual_cells(out, generator=torch.Generator().manual_seed(300), group_ids=groups)
        third = sample_virtual_cells(out, generator=torch.Generator().manual_seed(301), group_ids=groups)
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)
        self.assertFalse(torch.equal(first["source_indices"], third["source_indices"]))
        self.assertTrue(torch.equal(first["group_ids"], groups[first["source_indices"]]))
        for is_birth in (False, True):
            indexes = first["source_indices"][first["is_birth"] == is_birth]
            self.assertEqual(torch.unique(indexes).numel(), indexes.numel())
        original = out["predicted_position"][first["source_indices"]]
        expected = original + first["is_birth"].to(original.dtype).unsqueeze(1) * 0.25
        torch.testing.assert_close(first["positions"], expected)

    def test_probability_is_sigmoid_of_each_logit(self):
        n = 20000
        out = self.make_outputs(n=n, presence=math.log(0.8 / 0.2), birth=math.log(0.2 / 0.8))
        sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(12))
        birth_fraction = sampled["is_birth"].sum().item() / n
        retention_fraction = (~sampled["is_birth"]).sum().item() / n
        self.assertAlmostEqual(retention_fraction, 0.8, delta=0.015)
        self.assertAlmostEqual(birth_fraction, 0.2, delta=0.015)

    def test_bfloat16_rare_event_sampling_uses_sufficient_precision(self):
        n = 100000
        out = {key: value.to(torch.bfloat16)
               for key, value in self.make_outputs(n=n, presence=-6.0, birth=-6.0).items()}
        sampled = sample_virtual_cells(out, generator=torch.Generator().manual_seed(123))
        expected = torch.sigmoid(torch.tensor(-6.0)).item()
        for is_birth in (False, True):
            observed = (sampled["is_birth"] == is_birth).sum().item() / n
            self.assertAlmostEqual(observed, expected, delta=0.0007)

    def test_invalid_sampler_inputs(self):
        out = self.make_outputs()
        bad_position = out["predicted_position"].clone()
        bad_position[0, 0] = float("nan")
        cases = [
            ({**out, "predicted_position": None}, {}),
            ({**out, "predicted_position": bad_position}, {}),
            ({**out, "birth_displacement": torch.ones(3, 3)}, {}),
            ({**out, "birth_displacement": out["birth_displacement"].double()}, {}),
            ({**out, "presence_logit": torch.zeros(3, 1)}, {}),
            ({**out, "birth_logit": torch.full((3,), float("inf"))}, {}),
            (out, {"group_ids": torch.zeros(3)}),
            (out, {"group_ids": torch.zeros(2, dtype=torch.long)}),
            (out, {"generator": 1}),
        ]
        for bad_out, kwargs in cases:
            with self.subTest(kwargs=kwargs, keys=list(bad_out)), self.assertRaises(ValueError):
                sample_virtual_cells(bad_out, **kwargs)
        with self.assertRaises(ValueError):
            sample_virtual_cells({})
        with self.assertRaises(ValueError):
            sample_virtual_cells(None)


if __name__ == "__main__":
    unittest.main()
