"""Safety, panel and audit tests for the virtual-data manifest adapter."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from bc_model import virtual_data
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig
from bc_model.virtual_data import VirtualRecord, load_virtual_manifest


class VirtualDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = FeatureRegistry.from_training_keys(
            ["RNA:A", "RNA:B", "RNA:C", "RNA:D"], "test-ref-v1")
        self.config = ModelConfig(n_features=4, feature_registry_sha256=self.registry.sha256,
                                  n_cell_types=2, u_dim=2)
        self.base_arrays = dict(
            x=np.array([[1., 2., np.nan], [3., 0., 4.]], dtype=np.float32),
            feature_keys=np.array(["RNA:C", "RNA:A", "RNA:B"]),
            feature_mask=np.array([[True, True, False], [True, False, True]]),
            pos=np.array([[1., 2.], [3., 4.]], dtype=np.float32),
            group_ids=np.array([0, 0]),
            pi_prior=np.array([[0.2, 0.8], [0.6, 0.4]], dtype=np.float32),
            pi_valid=np.array([True, True]),
            u=np.array([[8., 9.], [10., 11.]], dtype=np.float32),
            unit_ids=np.array(["unit1", "unit2"]))
        self.post_arrays = dict(
            x=np.array([[7., np.nan], [8., 9.]], dtype=np.float32),
            feature_keys=np.array(["RNA:D", "RNA:A"]),
            feature_mask=np.array([[True, False], [True, True]]),
            pos=np.array([[2., 3.], [4., 5.]], dtype=np.float32),
            group_ids=np.array([0, 0]), unit_ids=np.array(["unit1", "unit2"]))
        np.savez(self.root / "base.npz", **self.base_arrays)
        np.savez(self.root / "post.npz", **self.post_arrays)
        self.record = {
            "patient_id": "p1", "sample_id": "b1", "split": "train",
            "baseline": {"path": "base.npz", "input_phase": "baseline", "unit": "cell"},
            "post": {"path": "post.npz", "input_phase": "post", "unit": "cell", "sample_id": "f1"},
            "condition_id": 1, "transition_mode": "drug", "horizon_known": True,
            "horizon": 7., "endpoint_id": 0, "response": 1,
            "survival": {"endpoint": "OS", "time": 10., "event": 1},
            "provenance": {"join": "caller-declared"}}

    def load(self, records=None, split=None, config=None, *, include_followup=True, cell_type_names=None,
             **manifest_fields):
        path = self.root / "manifest.json"
        document = {"records": records if records is not None else [self.record]}
        if cell_type_names is not None:
            document["cell_type_names"] = cell_type_names
        document.update(manifest_fields)
        path.write_text(json.dumps(document), encoding="utf-8")
        return load_virtual_manifest(path, self.registry, config or self.config, split=split,
                                     include_followup=include_followup)

    def second(self, *, patient="p2", sample="b2", split="test", path="absent.npz"):
        return {"patient_id": patient, "sample_id": sample, "split": split,
                "baseline": {"path": path, "input_phase": "baseline", "unit": "spot"},
                "endpoint_id": 0}

    def test_mixed_datasets_and_legacy_identifier(self):
        first = copy.deepcopy(self.record)
        first["dataset_id"] = "cohort-a"
        second = self.second(split="train", path="base.npz")
        second["dataset_id"] = "cohort-b"
        legacy = self.second(patient="p3", sample="b3", split="train", path="base.npz")
        records = self.load([first, second, legacy], split="train", include_followup=False)
        self.assertEqual([r.dataset_id for r in records], ["cohort-a", "cohort-b", "__legacy__"])
        self.assertEqual([r.baseline.metadata["dataset_id"] for r in records],
                         ["cohort-a", "cohort-b", "__legacy__"])

    def test_cross_dataset_global_patient_split_and_clinical_audit(self):
        first = copy.deepcopy(self.record)
        first["dataset_id"] = "cohort-a"
        other = copy.deepcopy(first)
        other.update(dataset_id="cohort-b", sample_id="b2", split="test")
        other.pop("post")
        other["baseline"]["path"] = "absent.npz"
        with self.assertRaisesRegex(ValueError, "patient records disagree"):
            self.load([first, other], split="train")
        other["split"] = "train"
        other["response"] = 0
        with self.assertRaisesRegex(ValueError, "patient records disagree"):
            self.load([first, other], split="train")

    def test_dataset_identifier_validation_in_unselected_split(self):
        for invalid in (None, "", "  cohort", "unknown", 1):
            with self.subTest(invalid=invalid):
                other = self.second()
                other["dataset_id"] = invalid
                with self.assertRaisesRegex(ValueError, "dataset_id"):
                    self.load([self.record, other], split="train")

    def test_unselected_dataset_payload_is_not_opened(self):
        other = self.second()
        other["dataset_id"] = "cohort-b"
        first = copy.deepcopy(self.record)
        first["dataset_id"] = "cohort-a"
        result = self.load([first, other], split="train", include_followup=False)
        self.assertEqual([r.dataset_id for r in result], ["cohort-a"])

    def ecm_declaration(self, **changes):
        result = {"path": "ecm.npz", "input_phase": "baseline", "patient_id": "p1",
                  "anchor_sample_id": "b1", "source_sample_id": "image1",
                  "channel_names": ["COL1", "COL2"], "registration_declared": True}
        result.update(changes)
        return result

    def save_ecm(self, **changes):
        arrays = {"values": np.array([[1., np.nan], [2., 3.]], dtype=np.float32),
                  "mask": np.array([[True, False], [True, True]]),
                  "positions": np.array([[1., 2.], [3., 4.]], dtype=np.float32),
                  "group_ids": np.array([0, 0]), "anchor_indices": np.array([0, 1]),
                  "channel_names": np.array(["COL1", "COL2"])}
        arrays.update(changes)
        np.savez(self.root / "ecm.npz", **arrays)

    def post_ecm_declaration(self, **changes):
        result = {"path": "post_ecm.npz", "input_phase": "post", "patient_id": "p1",
                  "source_sample_id": "image2", "channel_names": ["COL2", "COL3"],
                  "registration_declared": True, "provenance": {"source": "caller declaration"}}
        result.update(changes)
        return result

    def save_post_ecm(self, **changes):
        arrays = {"values": np.array([[2., np.nan], [3., 4.]], dtype=np.float32),
                  "mask": np.array([[True, False], [True, True]]),
                  "channel_names": np.array(["COL2", "COL3"])}
        arrays.update(changes)
        np.savez(self.root / "post_ecm.npz", **arrays)

    def test_registry_mapping_metadata_and_different_followup_panel(self):
        rec, = self.load()
        self.assertIsInstance(rec, VirtualRecord)
        self.assertEqual(rec.baseline.feature_ids.tolist(), [2, 0, 1])
        self.assertEqual(rec.followup["feature_ids"].tolist(), [3, 0])
        self.assertEqual(rec.followup["feature_keys"], ["RNA:D", "RNA:A"])
        self.assertEqual(tuple(rec.followup["x"].shape), (2, 2))
        self.assertFalse(rec.followup["feature_mask"][0, 1])
        self.assertTrue(torch.isnan(rec.followup["x"][0, 1]))
        meta = rec.baseline.metadata
        self.assertEqual(meta["feature_index_scope"], "frozen_train_registry")
        self.assertEqual(meta["registry_sha256"], self.registry.sha256)
        self.assertEqual(meta["registry_n_features"], 4)
        self.assertEqual(meta["selected_canonical_keys"], ["RNA:C", "RNA:A", "RNA:B"])
        self.assertEqual((meta["input_phase"], meta["spatial_unit"]), ("baseline", "cell"))
        self.assertEqual(meta["unit_ids"], ["unit1", "unit2"])
        self.assertEqual(rec.followup["unit_ids"], ["unit1", "unit2"])
        rec.baseline.validate(self.config)

    def test_target_and_followup_never_enter_baseline_inputs(self):
        rec, = self.load()
        self.assertEqual(rec.response, 1.0)
        self.assertEqual(rec.survival, {"endpoint": "OS", "time": 10., "event": 1})
        self.assertEqual(rec.provenance, {"join": "caller-declared"})
        self.assertEqual(rec.baseline.targets, {})
        self.assertEqual(rec.baseline.target_masks, {})
        self.assertTrue(torch.allclose(rec.baseline.x, torch.from_numpy(self.base_arrays["x"]), equal_nan=True))
        self.assertTrue(torch.equal(rec.baseline.u, torch.from_numpy(self.base_arrays["u"])))
        self.assertTrue(torch.equal(rec.baseline.pi_prior, torch.from_numpy(self.base_arrays["pi_prior"])))
        self.assertNotIn("response", rec.baseline.metadata)
        self.assertNotIn("survival", rec.baseline.metadata)

    def test_reader_to_virtual_model_registered_ecm_and_label_isolation(self):
        from bc_model.virtual_pipeline import VirtualBCModel
        self.save_ecm()
        self.record["ecm"] = self.ecm_declaration()
        before, = self.load()
        model = VirtualBCModel(self.config, registry=self.registry, n_ecm_features=2,
                               ecm_channel_names=["COL1", "COL2"]).eval()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.no_grad():
                first = model(before.baseline, ecm=before.ecm)["response_logit"]
            changed = copy.deepcopy(self.record)
            changed["response"] = 0
            changed["survival"]["time"] = 99
            altered = dict(self.post_arrays)
            altered["x"] = np.array([[700., np.nan], [800., 900.]], dtype=np.float32)
            np.savez(self.root / "post.npz", **altered)
            after, = self.load([changed])
            with torch.no_grad():
                second = model(after.baseline, ecm=after.ecm)["response_logit"]
            self.assertTrue(torch.equal(first, second))
        finally:
            torch.set_num_threads(previous_threads)

    def test_post_ecm_is_supervision_and_not_forward_input(self):
        from bc_model.virtual_pipeline import VirtualBCModel
        from bc_model.virtual_losses import compute_virtual_block_losses
        self.save_ecm()
        self.save_post_ecm(group_ids=np.array([0, 0]))
        self.record["ecm"] = self.ecm_declaration()
        self.record["post_ecm"] = self.post_ecm_declaration()
        rec, = self.load()
        self.assertEqual(rec.ecm_followup["input_phase"], "post")
        self.assertEqual(rec.ecm_followup["patient_id"], "p1")
        self.assertEqual(rec.ecm_followup["source_sample_id"], "image2")
        self.assertEqual(rec.ecm_followup["channel_names"], ["COL2", "COL3"])
        self.assertTrue(torch.isnan(rec.ecm_followup["values"][0, 1]))
        self.assertFalse(rec.ecm_followup["mask"][0, 1])
        self.assertEqual(rec.baseline.targets, {})
        self.assertNotIn("post_ecm", rec.baseline.metadata)
        model = VirtualBCModel(self.config, registry=self.registry, n_ecm_features=2,
                               ecm_channel_names=["COL1", "COL2"]).eval()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.no_grad():
                output1 = model(rec.baseline, ecm=rec.ecm)
                losses1 = compute_virtual_block_losses(output1, rec.baseline, ecm_followup=rec.ecm_followup)
                rec.ecm_followup["values"][1, 0] += 100
                output2 = model(rec.baseline, ecm=rec.ecm)
                losses2 = compute_virtual_block_losses(output2, rec.baseline, ecm_followup=rec.ecm_followup)
            self.assertTrue(torch.equal(output1["response_logit"], output2["response_logit"]))
            self.assertIn("ecm_mean", losses1["active_tasks"])
            self.assertFalse(torch.equal(losses1["ecm_mean"], losses2["ecm_mean"]))
        finally:
            torch.set_num_threads(previous_threads)

    def test_post_ecm_provenance_and_phase_are_required_across_splits(self):
        self.save_post_ecm()
        self.record["post_ecm"] = self.post_ecm_declaration()
        for key, value in (("patient_id", "other"), ("input_phase", "baseline"),
                           ("source_sample_id", "unknown"), ("registration_declared", 1),
                           ("channel_names", ["COL2", "COL2"])):
            invalid = copy.deepcopy(self.record)
            invalid["post_ecm"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load([invalid])
        missing = copy.deepcopy(self.record)
        del missing["post_ecm"]["provenance"]
        with self.assertRaises(ValueError):
            self.load([missing])
        other = self.second()
        other["post_ecm"] = self.post_ecm_declaration(path="missing-post-ecm.npz", patient_id="p2")
        self.assertEqual(len(self.load([self.record, other], split="train")), 1)
        other["post_ecm"]["patient_id"] = "p1"
        with self.assertRaisesRegex(ValueError, "patient_id"):
            self.load([self.record, other], split="train")

    def test_post_ecm_npz_mask_names_and_shapes_are_validated(self):
        self.record["post_ecm"] = self.post_ecm_declaration()
        bad = ({"mask": np.array([[1, 2], [1, 1]])},
               {"mask": np.array([True])},
               {"values": np.array([[np.nan, 1.], [2., 3.]])},
               {"channel_names": np.array(["COL3", "COL2"])},
               {"channel_names": np.array(["COL2", "COL3"], dtype=object)},
               {"group_ids": np.array([0])},
               {"values": np.empty((0, 2))},
               {"response": np.array([1])})
        for change in bad:
            with self.subTest(change=change):
                self.save_post_ecm(**change)
                with self.assertRaises(ValueError):
                    self.load()
        self.save_post_ecm()
        rec, = self.load()
        self.assertIsNone(rec.ecm_followup["group_ids"])

    def test_prediction_mode_never_opens_post_payloads(self):
        self.record["post"]["path"] = "missing-post.npz"
        self.record["post_ecm"] = self.post_ecm_declaration(path="missing-post-ecm.npz")
        rec, = self.load(include_followup=False)
        self.assertIsNone(rec.followup)
        self.assertIsNone(rec.ecm_followup)
        self.assertEqual(rec.response, 1.)
        self.assertEqual(rec.survival["endpoint"], "OS")
        self.assertEqual(rec.baseline.targets, {})
        with self.assertRaises(FileNotFoundError):
            self.load(include_followup=True)
        with self.assertRaisesRegex(ValueError, "include_followup"):
            self.load(include_followup=1)

    def test_condition_and_response_vocabularies_shared_across_splits(self):
        conditions = ["unused condition", "treatment B", "treatment A"]
        endpoints = ["response B", "response A"]
        validation = self.second(patient="p2", sample="b2", split="validation", path="validation.npz")
        validation.update(condition_id=2, transition_mode="drug", endpoint_id=1)
        validation["post"] = {"path": "missing-heldout-post.npz", "input_phase": "post",
                              "unit": "cell", "sample_id": "f2"}
        test = self.second(patient="p3", sample="b3", split="test", path="test.npz")
        np.savez(self.root / "validation.npz", **self.base_arrays)
        np.savez(self.root / "test.npz", **self.base_arrays)
        self.record["post"]["path"] = "missing-selected-post.npz"
        self.record["post_ecm"] = self.post_ecm_declaration(path="missing-selected-post-ecm.npz")
        records = [self.record, validation, test]
        fields = {"condition_names": conditions, "response_endpoint_names": endpoints}
        for split, expected_file, condition_id, endpoint_id in (
                ("train", "base.npz", 1, 0),
                ("validation", "validation.npz", 2, 1),
                ("test", "test.npz", -1, 0)):
            with self.subTest(split=split):
                with patch("bc_model.virtual_data._npz", wraps=virtual_data._npz) as open_npz:
                    rec, = self.load(records, split=split, include_followup=False, **fields)
                self.assertEqual([call.args[0].name for call in open_npz.call_args_list], [expected_file])
                self.assertEqual(rec.baseline.metadata["condition_names"], conditions)
                self.assertEqual(rec.baseline.metadata["response_endpoint_names"], endpoints)
                self.assertEqual(rec.baseline.condition_id, condition_id)
                self.assertEqual(rec.baseline.endpoint_id, endpoint_id)
                self.assertIsNone(rec.followup)
                self.assertIsNone(rec.ecm_followup)
        all_records = self.load(records, include_followup=False, **fields)
        self.assertEqual(len(all_records), 3)
        all_records[0].baseline.metadata["condition_names"][0] = "changed locally"
        all_records[0].baseline.metadata["response_endpoint_names"][0] = "changed locally"
        for rec in all_records[1:]:
            self.assertEqual(rec.baseline.metadata["condition_names"], conditions)
            self.assertEqual(rec.baseline.metadata["response_endpoint_names"], endpoints)
        self.record["post"]["path"] = "post.npz"
        self.save_post_ecm()
        self.record["post_ecm"]["path"] = "post_ecm.npz"
        with patch("bc_model.virtual_data._npz", wraps=virtual_data._npz) as open_npz:
            train, = self.load(records, split="train", include_followup=True, **fields)
        self.assertEqual([call.args[0].name for call in open_npz.call_args_list],
                         ["base.npz", "post.npz", "post_ecm.npz"])
        self.assertIsNotNone(train.followup)
        self.assertIsNotNone(train.ecm_followup)

    def test_optional_condition_and_response_vocabularies(self):
        conditions = ["untreated", "treatment B", "treatment A"]
        endpoints = ["response B", "response A"]
        for fields in ({}, {"condition_names": None}, {"response_endpoint_names": None},
                       {"condition_names": None, "response_endpoint_names": None}):
            with self.subTest(fields=fields):
                rec, = self.load(include_followup=False, **fields)
                self.assertNotIn("condition_names", rec.baseline.metadata)
                self.assertNotIn("response_endpoint_names", rec.baseline.metadata)
        for absent, present, names in (("condition_names", "response_endpoint_names", endpoints),
                                       ("response_endpoint_names", "condition_names", conditions)):
            rec, = self.load(include_followup=False, **{absent: None, present: names})
            self.assertNotIn(absent, rec.baseline.metadata)
            self.assertEqual(rec.baseline.metadata[present], names)
        config = copy.deepcopy(self.config)
        config.n_conditions = 4
        config.n_response_endpoints = 3
        rec, = self.load(config=config, include_followup=False,
                         condition_names=conditions + ["treatment C"],
                         response_endpoint_names=endpoints + ["response C"])
        self.assertEqual(len(rec.baseline.metadata["condition_names"]), config.n_conditions)
        self.assertEqual(len(rec.baseline.metadata["response_endpoint_names"]), config.n_response_endpoints)

    def test_invalid_condition_and_response_vocabularies_fail_before_npz(self):
        conditions = ["untreated", "treatment B", "treatment A"]
        endpoints = ["response B", "response A"]
        for name, valid, other_name, other_valid in (
                ("condition_names", conditions, "response_endpoint_names", endpoints),
                ("response_endpoint_names", endpoints, "condition_names", conditions)):
            invalid_values = ([], valid[:-1], valid + ["extra"], [valid[0]] * len(valid),
                              valid[:-1] + [""], valid[:-1] + ["  "], valid[:-1] + [" trailing "],
                              valid[:-1] + ["bad\u0000name"], valid[:-1] + ["x" * 1025],
                              valid[:-1] + [None], valid[:-1] + [7], "not a list", {"name": "x"}, True)
            for invalid in invalid_values:
                with self.subTest(field=name, value=invalid):
                    with patch("bc_model.virtual_data._npz", side_effect=AssertionError("NPZ opened")) as open_npz:
                        with self.assertRaisesRegex(ValueError, name):
                            self.load(split="train", include_followup=False,
                                      **{name: invalid, other_name: other_valid})
                        open_npz.assert_not_called()

    def test_multisurvival_preserves_labels_and_patient_consistency(self):
        label1 = {"endpoint": "OS", "time": 10., "event": 1}
        label2 = {"endpoint": "PFS", "time": 7., "event": 0}
        self.record["survival"] = [label1, label2]
        other = copy.deepcopy(self.record)
        other["sample_id"] = "b2"
        other.pop("post")
        other["survival"] = [copy.deepcopy(label2), copy.deepcopy(label1)]
        a, b = self.load([self.record, other])
        self.assertEqual(a.survival, [label1, label2])
        self.assertEqual(b.survival, [label2, label1])
        other["survival"][0]["time"] = 8.
        with self.assertRaisesRegex(ValueError, "patient records"):
            self.load([self.record, other])
        self.record["survival"] = [label1, copy.deepcopy(label1)]
        with self.assertRaisesRegex(ValueError, "endpoints must be unique"):
            self.load()
        self.record["survival"] = []
        with self.assertRaisesRegex(ValueError, "survival list"):
            self.load()
        self.record["survival"] = label1
        rec, = self.load()
        self.assertIsInstance(rec.survival, dict)
        self.assertEqual(rec.survival, label1)
        other["survival"] = [label1]
        self.assertEqual(len(self.load([self.record, other])), 2)

    def test_cell_type_vocab_and_masked_post_labels(self):
        typed = dict(self.post_arrays, cell_type_ids=np.array([1, -1]),
                     cell_type_valid=np.array([True, False]))
        np.savez(self.root / "post.npz", **typed)
        rec, = self.load(cell_type_names=["T", "B"])
        self.assertEqual(rec.baseline.metadata["cell_type_names"], ["T", "B"])
        self.assertEqual(rec.followup["cell_type_names"], ["T", "B"])
        self.assertEqual(rec.followup["cell_type_ids"].tolist(), [1, -1])
        self.assertEqual(rec.followup["cell_type_valid"].tolist(), [True, False])
        self.assertNotIn("cell_type_ids", rec.baseline.metadata)
        self.assertEqual(rec.baseline.targets, {})
        self.assertEqual(rec.baseline.target_masks, {})
        typed.pop("cell_type_valid")
        typed["cell_type_ids"] = np.array([1, 0])
        np.savez(self.root / "post.npz", **typed)
        rec, = self.load(cell_type_names=["T", "B"])
        self.assertEqual(rec.followup["cell_type_valid"].tolist(), [True, True])

    def test_cell_type_requires_cell_and_declared_vocabulary(self):
        arrays = dict(self.post_arrays, cell_type_ids=np.array([0, 1]))
        np.savez(self.root / "post.npz", **arrays)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.load()
        self.record["post"]["unit"] = "spot"
        with self.assertRaisesRegex(ValueError, "unit='cell'"):
            self.load(cell_type_names=["T", "B"])
        self.record["post"]["unit"] = "cell"
        for names in (["T"], ["T", "T"], ["T", ""], ["T", "B", "C"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.load(cell_type_names=names)
        for changes in ({"cell_type_ids": np.array([0, 2])},
                        {"cell_type_ids": np.array([0, -1]), "cell_type_valid": np.array([True, True])},
                        {"cell_type_ids": np.array([0., 1.])},
                        {"cell_type_ids": np.array([0, 1]), "cell_type_valid": np.array([True])}):
            np.savez(self.root / "post.npz", **dict(self.post_arrays, **changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.load(cell_type_names=["T", "B"])
        np.savez(self.root / "post.npz", **dict(self.post_arrays, cell_type_valid=np.array([True, False])))
        with self.assertRaisesRegex(ValueError, "without cell_type_ids"):
            self.load(cell_type_names=["T", "B"])

    def test_missing_followup_and_default_unknown_condition(self):
        rec = copy.deepcopy(self.record)
        for key in ("post", "condition_id", "transition_mode", "horizon_known", "horizon", "response", "survival"):
            rec.pop(key)
        result, = self.load([rec])
        self.assertIsNone(result.followup)
        self.assertIsNone(result.response)
        self.assertIsNone(result.survival)
        self.assertEqual(result.baseline.condition_id, -1)
        self.assertEqual(result.baseline.transition_mode, "disabled")
        self.assertFalse(result.baseline.horizon_known)

    def test_wrong_registry_binding_or_keys_rejected(self):
        cases = [ModelConfig(n_features=3, feature_registry_sha256=self.registry.sha256),
                 ModelConfig(n_features=4), ModelConfig(n_features=4, feature_registry_sha256="0" * 64)]
        for cfg in cases:
            with self.subTest(config=cfg), self.assertRaisesRegex(ValueError, "registry"):
                self.load(config=cfg)
        for keys in (np.array(["RNA:C", "RNA:A", "RNA:unknown"]),
                     np.array(["RNA:C", "RNA:A", "RNA:A"]),
                     np.array(["C", "A", "B"])):
            with self.subTest(keys=keys):
                np.savez(self.root / "base.npz", **dict(self.base_arrays, feature_keys=keys))
                with self.assertRaises(ValueError):
                    self.load()

    def test_feature_mask_nonfinite_and_dtype(self):
        for change in (
                {"x": np.array([[1., np.nan, 2.], [3., 4., 5.]], dtype=np.float32)},
                {"feature_mask": np.array([[1, 1, 2], [1, 0, 1]])},
                {"feature_mask": np.array([[0, 0, 0], [1, 0, 1]])},
                {"feature_keys": np.array(["RNA:C", "RNA:A", "RNA:B"], dtype=object)},
                {"x": np.empty((0, 3), dtype=np.float32)},
                {"feature_mask": np.ones((2, 1), dtype=bool)}):
            with self.subTest(change=change):
                np.savez(self.root / "base.npz", **dict(self.base_arrays, **change))
                with self.assertRaises(ValueError):
                    self.load()
        np.savez(self.root / "base.npz", **self.base_arrays)
        rec, = self.load()
        self.assertTrue(torch.isnan(rec.baseline.x[0, 2]))
        self.assertFalse(rec.baseline.feature_mask[0, 2])

    def test_masked_pi_nan_allowed_but_valid_nan_rejected(self):
        pi = np.array([[0.2, 0.8], [np.nan, np.nan]], dtype=np.float32)
        np.savez(self.root / "base.npz", **dict(self.base_arrays, pi_prior=pi, pi_valid=np.array([True, False])))
        rec, = self.load()
        self.assertTrue(torch.isnan(rec.baseline.pi_prior[1]).all())
        np.savez(self.root / "base.npz", **dict(self.base_arrays, pi_prior=pi, pi_valid=np.array([True, True])))
        with self.assertRaisesRegex(ValueError, "pi_prior"):
            self.load()

    def test_global_patient_leakage_checked_before_filter(self):
        heldout = self.second(patient="p1", sample="b2", split="validation")
        for split in (None, "train"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "patient records"):
                self.load([self.record, heldout], split=split)

    def test_heldout_payload_is_neither_opened_nor_required(self):
        heldout = self.second()
        result = self.load([self.record, heldout], split="train")
        self.assertEqual([r.sample_id for r in result], ["b1"])
        with self.assertRaises(FileNotFoundError):
            self.load([self.record, heldout], split="test")
        heldout["baseline"]["input_phase"] = "post"
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.load([self.record, heldout], split="train")

    def test_global_sample_uniqueness_including_followup(self):
        for sample in ("b1", "f1"):
            with self.subTest(sample=sample), self.assertRaisesRegex(ValueError, "sample_id"):
                self.load([self.record, self.second(sample=sample)], split="train")

    def test_duplicate_post_then_later_baseline_rejected(self):
        heldout = self.second(sample="f1")
        with self.assertRaisesRegex(ValueError, "sample_id"):
            self.load([self.record, heldout], split="train")

    def test_identifiers_and_phases_are_not_guessed(self):
        for location, key, value in (("record", "patient_id", "unknown"), ("record", "sample_id", " "),
                                     ("baseline", "input_phase", "post"), ("post", "input_phase", "baseline"),
                                     ("baseline", "unit", "unknown"), ("post", "sample_id", "sample")):
            rec = copy.deepcopy(self.record)
            (rec if location == "record" else rec[location])[key] = value
            with self.subTest(location=location, key=key), self.assertRaises(ValueError):
                self.load([rec])

    def test_patient_metadata_and_outcomes_must_agree_across_blocks(self):
        for key, value in (("condition_id", 0), ("transition_mode", "cohort"), ("horizon", 8),
                           ("horizon_known", False), ("endpoint_id", 1), ("response", 0),
                           ("response", None), ("survival", {"endpoint": "OS", "time": 11., "event": 1})):
            other = copy.deepcopy(self.record)
            other["sample_id"] = "b2"
            other.pop("post")
            other[key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "patient records"):
                self.load([self.record, other])

    def test_invalid_clinical_values(self):
        bad = [("response", True), ("response", 0.2), ("survival", {"endpoint": "OS", "time": -1, "event": 0}),
               ("survival", {"endpoint": "OS", "time": 1, "event": 2}),
               ("survival", {"endpoint": "", "time": 1, "event": 1}),
               ("survival", {"endpoint": True, "time": 1, "event": 1}),
               ("horizon_known", "false"), ("condition_id", True), ("endpoint_id", True)]
        for key, value in bad:
            rec = copy.deepcopy(self.record)
            rec[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.load([rec])
        rec = copy.deepcopy(self.record)
        rec["condition_id"] = -1
        with self.assertRaises(ValueError):
            self.load([rec])

    def test_declared_pairing_and_registered_geometry(self):
        rec = copy.deepcopy(self.record)
        rec["post"].update(paired_unit_correspondence_declared=True, same_physical_roi_declared=True,
                           coordinates_registered_declared=True, physical_group_correspondence_declared=True)
        data, = self.load([rec])
        self.assertTrue(data.followup["paired_unit_correspondence_declared"])
        np.savez(self.root / "post.npz", **dict(self.post_arrays, unit_ids=np.array(["unit2", "unit1"])))
        with self.assertRaisesRegex(ValueError, "ordered unit_ids"):
            self.load([rec])

    def test_ecm_declarations_masks_and_provenance(self):
        self.save_ecm()
        self.record["ecm"] = self.ecm_declaration()
        rec, = self.load()
        self.assertTrue(rec.ecm["registration_declared"])
        self.assertEqual(rec.ecm["channel_names"], ["COL1", "COL2"])
        self.assertEqual(rec.ecm["source_sample_id"], "image1")
        self.assertEqual(rec.ecm["anchor_sample_id"], "b1")
        self.assertTrue(torch.isnan(rec.ecm["values"][0, 1]))
        self.assertEqual(rec.baseline.targets, {})
        for key, value in (("input_phase", "post"), ("patient_id", "other"),
                           ("anchor_sample_id", "other"), ("source_sample_id", "unknown"),
                           ("channel_names", ["COL2", "COL1"])):
            invalid = copy.deepcopy(self.record)
            invalid["ecm"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load([invalid])

    def test_ecm_unregistered_requires_no_anchors(self):
        self.save_ecm()
        self.record["ecm"] = self.ecm_declaration(registration_declared=False)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            self.load()
        self.save_ecm(anchor_indices=np.array([-1, -1]))
        rec, = self.load()
        self.assertFalse(rec.ecm["registration_declared"])
        self.assertEqual(rec.ecm["anchor_indices"].tolist(), [-1, -1])

    def test_ecm_registered_requires_matched_groups_and_baseline_positions(self):
        self.record["ecm"] = self.ecm_declaration()
        self.save_ecm(group_ids=np.array([0, 5]))
        with self.assertRaisesRegex(ValueError, "same baseline group"):
            self.load()
        self.save_ecm(anchor_indices=np.array([0, 2]))
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.load()
        self.save_ecm()
        arrays = dict(self.base_arrays)
        arrays.pop("pos")
        np.savez(self.root / "base.npz", **arrays)
        with self.assertRaisesRegex(ValueError, "baseline positions"):
            self.load()

    def test_ecm_channels_across_splits_checked_without_reading_heldout(self):
        self.save_ecm()
        self.record["ecm"] = self.ecm_declaration()
        other = self.second()
        other["ecm"] = {"path": "also-absent.npz", "input_phase": "baseline", "patient_id": "p2",
                        "anchor_sample_id": "b2", "source_sample_id": "im2", "registration_declared": False,
                        "channel_names": ["COL1", "COL2"]}
        self.assertEqual(len(self.load([self.record, other], split="train")), 1)
        other["ecm"]["channel_names"] = ["COL2", "COL1"]
        with self.assertRaisesRegex(ValueError, "channel order"):
            self.load([self.record, other], split="train")

    def test_strict_json_and_unknown_npz_members(self):
        path = self.root / "manifest.json"
        for text in ('{"records":[],"records":[]}', '{"records": [], "label": NaN}',
                     '{"records": [], "provenance": {"unrelated": 1e999}}'):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_virtual_manifest(path, self.registry, self.config)
        np.savez(self.root / "base.npz", **dict(self.base_arrays, response=np.array([1])))
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            self.load()

    def test_bounds_are_checked_before_numpy_allocates_npz_arrays(self):
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, {"descr": "<f4", "fortran_order": False,
                                                     "shape": (999999999, 1)})
        with zipfile.ZipFile(self.root / "bad.npz", "w") as archive:
            archive.writestr("x.npy", header.getvalue())
            for name in ("feature_keys", "feature_mask"):
                buf = io.BytesIO()
                np.save(buf, np.array(["RNA:A"]) if name == "feature_keys" else np.array([True]))
                archive.writestr(name + ".npy", buf.getvalue())
        rec = copy.deepcopy(self.record)
        rec["baseline"]["path"] = "bad.npz"
        with patch("bc_model.virtual_data.np.load", side_effect=AssertionError("must not allocate")):
            with self.assertRaisesRegex(ValueError, "bounds"):
                self.load([rec])

    def test_post_pii_and_label_arrays_are_not_accepted(self):
        np.savez(self.root / "post.npz", **dict(self.post_arrays, response=np.array([1])))
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            self.load()


if __name__ == "__main__":
    unittest.main()
