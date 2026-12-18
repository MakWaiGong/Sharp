"""Synthetic-only STAIG adapter tests; run with unittest and an explicit STAIG PYTHONPATH."""
import copy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import anndata as ad
import staig
from bc_model.staig_context import STAIGContext


class ContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.x = np.array([[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 2, 1], [3, 0, 1], [0, 3, 2]], dtype=np.float32)
        cls.coords = np.array([[0, 0], [10, 0], [1, 0], [11, 0], [2, 0], [12, 0]], dtype=float)
        cls.ids = ["u0", "u1", "u2", "u3", "u4", "u5"]
        cls.batch = ["A", "B", "A", "B", "A", "B"]
        train = ad.AnnData(X=cls.x.copy())
        train.obsm["spatial"] = cls.coords.copy()
        train.obsm["X_staig_input"] = cls.x.copy()
        train.obs["batch"] = cls.batch
        cls.staig = staig.STAIG(epochs=1, n_neighbors=1, hidden_dim=4, proj_dim=4,
                                edge_removal="fixed", debias="none", device="cpu", verbose=False)
        cls.staig.fit(train, batch_key="batch")

    def setUp(self):
        self.adapter = STAIGContext(copy.deepcopy(self.staig.net), ["g1", "g2", "g3"], "synthetic-v1", 5, n_neighbors=1)
        self.args = (self.x, self.coords, self.ids, self.ids, ["g1", "g2", "g3"], "synthetic-v1", self.batch)

    def train_projection(self):
        self.adapter.train()
        opt = torch.optim.SGD(self.adapter.projection.parameters(), lr=0.1)
        opt.zero_grad()
        out = self.adapter.training_context(*self.args)
        out.square().mean().backward()
        self.assertIsNotNone(self.adapter.projection.weight.grad)
        opt.step()
        self.adapter.mark_trained()

    def test_training_inference_roundtrip_and_no_fit(self):
        with self.assertRaises(RuntimeError):
            self.adapter.infer(*self.args)
        self.train_projection()
        with patch.object(staig.STAIG, "fit", side_effect=AssertionError("fit during inference")):
            actual = self.adapter.infer(*self.args)
            self.assertEqual(tuple(actual.shape), (6, 5))
            self.assertFalse(actual.requires_grad)
            with tempfile.TemporaryDirectory() as td:
                path = td + "/context.pt"
                self.adapter.save(path)
                restored = STAIGContext.load(path, copy.deepcopy(self.staig.net))
                torch.testing.assert_close(actual, restored.infer(*self.args))

    def test_coordinate_identity_and_feature_contract(self):
        self.train_projection()
        for index, value in [(1, None), (1, np.full((6, 2), np.nan)),
                             (3, self.ids[::-1]), (4, ["g2", "g1", "g3"]),
                             (5, "different"), (6, ["A", None, "A", "B", "A", "B"])]:
            args = list(self.args)
            args[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.adapter.infer(*args)

    def test_bc_model_joint_training_then_inference(self):
        from dataclasses import replace
        from test_math_contract import make_block, make_config, select_rows
        from bc_model.model import BCModel
        config = make_config()
        block = select_rows(make_block(config), torch.arange(6))
        block = replace(block, pos=torch.as_tensor(self.coords, dtype=torch.float32),
                        group_ids=torch.tensor([0, 1, 0, 1, 0, 1]))
        self.adapter = STAIGContext(copy.deepcopy(self.staig.net), ["g1", "g2", "g3"], "synthetic-v1", config.d_model, n_neighbors=1)
        model = BCModel(config)
        optimizer = torch.optim.SGD(list(model.parameters()) + list(self.adapter.parameters()), lr=0.01)
        model.train()
        self.adapter.train()
        optimizer.zero_grad()
        context = self.adapter.training_context(*self.args)
        loss = model(block, unit_context=context)["baseline"].z.square().mean()
        loss.backward()
        self.assertIsNotNone(self.adapter.projection.weight.grad)
        optimizer.step()
        self.adapter.mark_trained()
        model.eval()
        with torch.no_grad(), patch.object(staig.STAIG, "fit", side_effect=AssertionError("fit during validation")):
            result = model(block, unit_context=self.adapter.infer(*self.args))
        self.assertTrue(torch.isfinite(result["baseline"].z).all())

    def test_staig_graph_and_embedding_match_in_original_order(self):
        self.train_projection()
        actual = self.adapter.infer(*self.args)
        a = ad.AnnData(X=self.x.copy())
        a.obsm["spatial"] = self.coords.copy()
        a.obsm["X_staig_input"] = self.x.copy()
        a.obs["batch"] = self.batch
        staig.graph.spatial_neighbors(a, n_neighbors=1, batch_key="batch")
        adj = a.obsp["spatial_connectivities"].tocoo()
        self.assertTrue(all(self.batch[i] == self.batch[j] for i, j in zip(adj.row, adj.col)))
        self.staig.net = self.adapter.net
        self.staig.config.embedding = "encoder"
        expected = self.staig.embed(a)
        with torch.no_grad():
            expected = self.adapter.projection(torch.as_tensor(expected))
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
