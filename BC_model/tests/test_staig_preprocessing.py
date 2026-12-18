import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bc_model.staig_preprocessing import STAIGPreprocessor


def fit(**kwargs):
    args = dict(feature_names=["g1", "g2"], sample_ids=["a", "b", "c"],
                group_ids=["p1", "p1", "p2"], layer="caller_normalized")
    args.update(kwargs)
    return STAIGPreprocessor.fit_train([[1, 7], [3, 7], [5, 7]], **args)


def transform(p, x, **kwargs):
    args = dict(feature_names=["g1", "g2"], sample_ids=["d"], group_ids=["p3"],
                layer="caller_normalized", split="validation")
    args.update(kwargs)
    return p.transform(x, **args)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


class TestSTAIGPreprocessing(unittest.TestCase):
    def test_training_only_statistics_constant_and_reuse(self):
        p = fit()
        np.testing.assert_allclose(transform(p, [[7, 9]]), [[4 / np.sqrt(8 / 3), 2]])
        with patch.object(STAIGPreprocessor, "fit_train", side_effect=AssertionError("fit invoked")):
            np.testing.assert_allclose(transform(p, [[7, 9]], split="test"), [[4 / np.sqrt(8 / 3), 2]])
            train = transform(p, [[1, 7], [3, 7], [5, 7]], split="train", sample_ids=["a", "b", "c"], group_ids=["p1", "p1", "p2"])
        np.testing.assert_allclose(train.mean(axis=0), [0, 0])

    def test_features_layer_and_identifiers_are_strict(self):
        p = fit()
        for names in (["g2", "g1"], ["g1"], ["g1", "g2", "g3"], ["g1", "g1"], ["g1", " "]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                transform(p, [[1, 2]], feature_names=names)
        with self.assertRaisesRegex(ValueError, "layer"):
            transform(p, [[1, 2]], layer="raw")
        for kw in (dict(sample_ids=["a"]), dict(group_ids=["p1"]), dict(split="train"), dict(split="other"), dict(sample_ids=[""])):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                transform(p, [[1, 2]], **kw)
        with self.assertRaises(ValueError):
            fit(sample_ids=["a", "a", "c"])
        with self.assertRaises(ValueError):
            fit(group_ids=["p1", "", "p2"])

    def test_nonfinite_inputs_statistics_and_outputs(self):
        p = fit()
        for n in (np.nan, np.inf, -np.inf):
            with self.subTest(n=n), self.assertRaises(ValueError):
                transform(p, [[n, 1]])
            with self.subTest(n=n), self.assertRaises(ValueError):
                STAIGPreprocessor.fit_train([[n]], feature_names=["a"], sample_ids=["a"], group_ids=["g"], layer="X")
        with self.assertRaises(ValueError):
            STAIGPreprocessor.fit_train([[1e308], [-1e308]], feature_names=["a"], sample_ids=["a", "b"], group_ids=["g1", "g2"], layer="X")
        q = STAIGPreprocessor.fit_train([[-1e308]], feature_names=["a"], sample_ids=["a"], group_ids=["g1"], layer="X")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            q.transform([[1e308]], feature_names=["a"], sample_ids=["b"], group_ids=["g2"], layer="X", split="test")

    def test_identity_and_no_platform_inference(self):
        p = fit(standardize=False)
        np.testing.assert_array_equal(transform(p, [[100, -3]]), [[100, -3]])
        with self.assertRaises(ValueError):
            fit(layer=" ")

    def test_checkpoint_deterministic_tamper_and_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            p = fit()
            a, b = Path(directory) / "a.json", Path(directory) / "b.json"
            p.save(a)
            fit().save(b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            before = a.read_bytes()
            with self.assertRaises(FileExistsError):
                p.save(a)
            self.assertEqual(a.read_bytes(), before)
            text = a.read_text()
            self.assertNotIn('"a"', text)
            self.assertNotIn('"p1"', text)
            loaded = STAIGPreprocessor.load(a)
            self.assertEqual(loaded.preprocessing_id, p.preprocessing_id)
            np.testing.assert_array_equal(transform(loaded, [[4, 8]]), transform(p, [[4, 8]]))
            envelope = json.loads(text)
            envelope["payload"]["mean"][0] += 1
            a.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError, "hash"):
                STAIGPreprocessor.load(a)
            envelope["payload"]["scale"][0] = 0
            envelope["sha256"] = hashlib.sha256(canonical(envelope["payload"])).hexdigest()
            a.write_bytes(canonical(envelope))
            with self.assertRaisesRegex(ValueError, "scale"):
                STAIGPreprocessor.load(a)
            a.write_text('{"payload":NaN,"sha256":"x"}')
            with self.assertRaises(ValueError):
                STAIGPreprocessor.load(a)
            a.write_text('{"payload":{},"payload":{},"sha256":"x"}')
            with self.assertRaises(ValueError):
                STAIGPreprocessor.load(a)

    def test_context_contract_and_mismatch(self):
        import torch
        from bc_model.staig_context import STAIGContext
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Linear(3, 2, bias=False)])
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = Encoder()
                self.fc2 = torch.nn.Linear(2, 2)
        p = fit()
        ctx = STAIGContext(Net(), p.feature_names, p.preprocessing_id, d_model=2)
        self.assertEqual(ctx.preprocessing_id, p.preprocessing_id)
        self.assertEqual(ctx.feature_names, p.feature_names)
        with self.assertRaisesRegex(ValueError, "preprocessing contract"):
            ctx.training_context([[0, 0]], [[0, 0]], ["d"], ["d"], p.feature_names, "wrong", None)

    def test_runtime_mutation_rejected(self):
        p = fit()
        p._payload["mean"][0] = 10
        with self.assertRaisesRegex(ValueError, "modified"):
            transform(p, [[1, 2]])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "modified"):
                p.save(Path(directory) / "state.json")


if __name__ == "__main__":
    unittest.main()
