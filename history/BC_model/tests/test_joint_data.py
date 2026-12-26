"""Synthetic CPU-only guards for the opt-in joint development-data boundary.

Every fixture payload has a real SHA256. No production data are accessed.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from bc_model import joint_data as jd


class Synthetic:
    def __init__(self, tmp_path):
        self.root = tmp_path / "data"
        self.root.mkdir()
        self.manifest = {"version": jd.VERSION, "data_root": str(self.root),
                         "observations": [], "distribution_groups": [], "clinical_endpoints": []}
        self.assignments = {}

    def add(self, rid, *, split="train", patient=None, source="public_study",
            phase="baseline", keys=("RNA:G1", "RNA:G2"), x=None, mask=None,
            role="public", isolation=None, modality="rna", unit="spot", unknown=False):
        if x is None:
            x = np.asarray([[1.0 + i for i in range(len(keys))],
                            [3.0 + i for i in range(len(keys))]], dtype=np.float64)
        else:
            x = np.asarray(x, dtype=np.float64)
        if mask is None:
            mask = np.ones(x.shape, dtype=bool)
        path = self.root / (rid + ".npz")
        np.savez(path, x=x, feature_keys=np.asarray(keys), feature_mask=np.asarray(mask),
                 unit_ids=np.asarray([f"{rid}_unit_{i}" for i in range(len(x))]),
                 group_ids=np.zeros(len(x), dtype=np.int64))
        row = {"record_id": rid, "source_id": source, "sample_id": "sample_" + rid,
               "path": path.name, "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "value_transform": "adapter_log1p_declared_v1", "phase": phase, "unit": unit,
               "modality": modality, "source_role": role,
               "patient_key": None if unknown else (patient or "patient_" + rid),
               "identity_evidence": None if unknown else "curated donor crosswalk v1, independently reviewed",
               "isolation_key": isolation}
        self.manifest["observations"].append(row)
        self.assignments[rid] = split
        return row

    def rewrite(self, row, **updates):
        path = self.root / row["path"]
        with np.load(path, allow_pickle=False) as payload:
            arrays = {key: payload[key].copy() for key in payload.files}
        arrays.update(updates)
        np.savez(path, **arrays)
        row["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    def distribution(self, gid, base, post, *, condition="drug_train"):
        by_id = {row["record_id"]: row for row in self.manifest["observations"]}
        first = by_id[base[0]]
        group = {"distribution_id": gid, "patient_key": first["patient_key"], "source_id": first["source_id"],
                 "baseline_record_ids": list(base), "post_record_ids": list(post),
                 "aggregation": "pooled_units", "pair_evidence": "audited paired donor and treatment dates",
                 "same_organ_evidence": "pathology specimen site table v1",
                 "transition_mode": "drug", "condition_name": condition}
        self.manifest["distribution_groups"].append(group)
        return group

    def endpoint(self, eid, base, *, name="response_90d", response=1):
        by_id = {row["record_id"]: row for row in self.manifest["observations"]}
        first = by_id[base[0]]
        endpoint = {"endpoint_key": eid, "endpoint_name": name, "patient_key": first["patient_key"],
                    "source_id": first["source_id"], "baseline_record_ids": list(base),
                    "response": response, "label_evidence": "clinician adjudicated response table v1",
                    "transition_mode": "disabled", "condition_name": None}
        self.manifest["clinical_endpoints"].append(endpoint)
        return endpoint

    def prepare(self, **kwargs):
        return jd.prepare_development_data(self.manifest, self.assignments, **kwargs)


@pytest.fixture
def synthetic(tmp_path):
    return Synthetic(tmp_path)


def _forbidden(*args, **kwargs):
    raise AssertionError("unauthorized payload operation")


def test_only_training_fits_statistics_and_frozen_registry(synthetic):
    s = synthetic
    train = s.add("train", x=[[1, 3], [3, 5]])
    val = s.add("val", split="validation", keys=("RNA:G1", "RNA:G2", "RNA:VAL_ONLY"),
                x=[[100, 200, 9000], [102, 202, 9999]])
    original = copy.deepcopy(s.manifest)
    first = s.prepare()
    assert s.manifest == original
    assert list(first["registry"].keys) == ["RNA:G1", "RNA:G2"]
    assert first["registry"].source_scope == "train_only"
    assert first["preprocessing"]["fit_record_ids"] == ["train"]
    np.testing.assert_allclose(first["preprocessing"]["means"], [2, 4])
    np.testing.assert_allclose(first["preprocessing"]["scales"], [1, 1])
    assert first["preprocessing"]["measured_counts"] == [2, 2]
    val_block = first["validation_data"]["observations"][0]["block"]
    np.testing.assert_allclose(val_block.x.numpy(), [[98, 196], [100, 198]])
    assert val_block.metadata["selected_canonical_keys"] == ["RNA:G1", "RNA:G2"]
    s.rewrite(val, x=np.asarray([[99999, 88888, 77777], [66666, 55555, 44444.]]))
    second = s.prepare()
    assert second["registry"].sha256 == first["registry"].sha256
    assert second["preprocessing"] == first["preprocessing"]
    assert second["bindings"]["preprocessing_sha256"] == first["bindings"]["preprocessing_sha256"]
    assert first["access_ledger"][0]["record_id"] == train["record_id"]
    assert {entry["purpose"] for entry in first["access_ledger"]} == {"train_preprocessing_and_fit", "validation_transform_only"}


def test_test_and_hospital_never_resolved_opened_or_loaded(synthetic, monkeypatch):
    s = synthetic
    s.add("train")
    s.add("val", split="validation")
    test = s.add("test", split="test", phase="unknown")
    external = s.add("hospital", split="external", source="TNBC_hospital_40", role="sealed_external")
    s.endpoint("test_label", ["test"], response=0) if test["phase"] == "baseline" else None
    # Real original hashes remain bound, but no withheld file exists to read.
    blocked_paths = {s.root / test["path"], s.root / external["path"]}
    for path in blocked_paths:
        path.unlink()
    read_ids = []
    original_read = jd._read_observation
    original_resolve, original_open = Path.resolve, Path.open

    def guard_read(row, *args, **kwargs):
        assert row["record_id"] in {"train", "val"}
        read_ids.append(row["record_id"])
        return original_read(row, *args, **kwargs)

    def guard_resolve(path, *args, **kwargs):
        assert path not in blocked_paths
        return original_resolve(path, *args, **kwargs)

    def guard_open(path, *args, **kwargs):
        assert path not in blocked_paths
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(jd, "_read_observation", guard_read)
        m.setattr(Path, "resolve", guard_resolve)
        m.setattr(Path, "open", guard_open)
        prepared = s.prepare()
    assert read_ids == ["train", "val"]
    assert {r["record_id"] for r in prepared["access_ledger"]} == {"train", "val"}
    projection = prepared["development_manifest"]
    assert projection["withheld_record_count"] == 2
    assert {r["record_id"] for r in projection["observations"]} == {"train", "val"}
    assert test["path"] not in str(projection)
    assert external["path"] not in str(projection)


def test_projection_strips_withheld_clinical_labels(synthetic):
    s = synthetic
    s.add("train")
    s.add("test", split="test")
    s.endpoint("train_ep", ["train"], response=1)
    s.endpoint("test_ep", ["test"], response=0)
    projected = jd.project_development(s.manifest, s.assignments)
    assert [e["endpoint_key"] for e in projected["clinical_endpoints"]] == ["train_ep"]
    assert "test_ep" not in str(projected)


@pytest.mark.parametrize("split,role,source,path", [
    ("test", "public", "study", "would_open.npz"),
    ("external", "sealed_external", "study", "would_open.npz"),
    ("train", "sealed_external", "study", "would_open.npz"),
    ("train", "public", "TNBC_hospital_40", "would_open.npz"),
    ("train", "public", "study", "TNBC_hospital_40/would_open.npz"),
])
def test_scope_rejected_before_resolve_hash_or_open(monkeypatch, split, role, source, path):
    row = {"split": split, "source_role": role, "source_id": source, "path": path}
    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", _forbidden)
        m.setattr(Path, "open", _forbidden)
        m.setattr(Path, "read_bytes", _forbidden)
        m.setattr(jd.hashlib, "sha256", _forbidden)
        m.setattr(jd.np, "load", _forbidden)
        with pytest.raises(ValueError, match="scope|hospital"):
            jd._read_observation(row, Path("/never-touch"), max_units=128, max_features=128, ledger=[])


def test_manifest_external_assignment_rejected_before_loader_or_root_resolution(synthetic, monkeypatch):
    s = synthetic
    s.add("train")
    s.add("hospital", split="train", source="TNBC_hospital_40", role="sealed_external")
    with monkeypatch.context() as m:
        m.setattr(jd, "_read_observation", _forbidden)
        m.setattr(Path, "resolve", _forbidden)
        m.setattr(Path, "read_bytes", _forbidden)
        with pytest.raises(ValueError, match="external|hospital"):
            s.prepare()


@pytest.mark.parametrize("path", ["../outside.npz", "/tmp/outside.npz", "nested/../../outside.npz"])
def test_path_traversal_rejected_before_resolve_or_hash(synthetic, monkeypatch, path):
    row = synthetic.add("train")
    row = dict(row, path=path, split="train")
    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", _forbidden)
        m.setattr(Path, "read_bytes", _forbidden)
        with pytest.raises(ValueError, match="relative path"):
            jd._read_observation(row, synthetic.root, max_units=128, max_features=128, ledger=[])


def test_symlink_escape_rejected_before_hash_or_payload_read(synthetic, tmp_path, monkeypatch):
    s = synthetic
    row = s.add("train")
    outside = tmp_path / "outside.npz"
    outside.write_bytes((s.root / row["path"]).read_bytes())
    link = s.root / "escape.npz"
    link.symlink_to(outside)
    row["path"] = link.name
    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", _forbidden)
        m.setattr(jd.np, "load", _forbidden)
        with pytest.raises(ValueError, match="escapes"):
            s.prepare()


def test_task_c_reads_only_declared_baseline_budget(synthetic, monkeypatch):
    s = synthetic
    s.add("train_base", patient="patient_train")
    post = s.add("train_post", patient="patient_train", phase="post", keys=("RNA:G1", "RNA:G2", "RNA:POST_ONLY"))
    extra = s.add("extra_A", phase="unknown", unknown=True, source="unidentified_study", isolation="lock_unidentified")
    s.add("val_base", split="validation", patient="patient_val")
    valpost = s.add("val_post", split="validation", patient="patient_val", phase="post")
    s.distribution("b_train", ["train_base"], ["train_post"])
    s.distribution("b_val", ["val_base"], ["val_post"])
    s.endpoint("c_train", ["train_base"])
    s.endpoint("c_val", ["val_base"], response=0)
    for row in (post, extra, valpost):
        (s.root / row["path"]).unlink()
    original_read = jd._read_observation
    visited = []

    def guard_read(row, *args, **kwargs):
        assert row["record_id"] in {"train_base", "val_base"}
        visited.append(row["record_id"])
        return original_read(row, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(jd, "_read_observation", guard_read)
        result = s.prepare(task_mode="C")
    assert visited == ["train_base", "val_base"]
    assert result["preprocessing"]["fit_record_ids"] == ["train_base"]
    assert list(result["registry"].keys) == ["RNA:G1", "RNA:G2"]
    assert result["bindings"]["resource_mode"] == "task_restricted_development_budget_unverified"
    assert result["train_data"]["distributions"] == []
    assert result["development_manifest"]["excluded_by_task_budget_count"] == 3
    assert result["train_data"]["endpoints"][0]["baseline_ids"] == ["train_base"]


def test_joint_A_preserves_true_unknown_and_post_phase(synthetic):
    s = synthetic
    s.add("baseline", patient="same_patient")
    s.add("post", patient="same_patient", phase="post")
    s.add("unidentified_record", phase="unknown", source="unknown_identity_source", unknown=True, isolation="unknown_source_lock")
    result = s.prepare(task_mode="joint")
    observations = {o["record_id"]: o for o in result["train_data"]["observations"]}
    assert set(observations) == {"baseline", "post", "unidentified_record"}
    for rid, phase in (("baseline", "baseline"), ("post", "post"), ("unidentified_record", "unknown")):
        assert observations[rid]["phase"] == phase
        assert observations[rid]["block"].metadata["input_phase"] == phase
        assert observations[rid]["block"].transition_mode == "disabled"
    assert observations["unidentified_record"]["patient_key"] is None


def test_B_observed_pre_post_and_C_independent_endpoints_share_baseline(synthetic):
    s = synthetic
    s.add("pre", patient="paired_patient")
    s.add("post", patient="paired_patient", phase="post", x=[[10, 20], [12, 22]])
    s.distribution("B", ["pre"], ["post"])
    s.endpoint("clinical_90", ["pre"], name="response_90d", response=1)
    s.endpoint("clinical_180", ["pre"], name="response_180d", response=0)
    result = s.prepare()
    distribution = result["train_data"]["distributions"][0]
    assert distribution["baseline_ids"] == ["pre"]
    assert distribution["post_ids"] == ["post"]
    endpoints = result["train_data"]["endpoints"]
    assert len(endpoints) == 2
    assert len({e["endpoint_id"] for e in endpoints}) == 2
    assert {e["response"] for e in endpoints} == {0, 1}
    assert all(e["baseline_ids"] == ["pre"] for e in endpoints)
    assert set(result["endpoint_names"]) == {"response_90d", "response_180d"}
    assert result["config"].n_response_endpoints == 2


def test_validation_cannot_add_condition_or_endpoint_vocabulary(synthetic):
    s = synthetic
    s.add("train_pre", patient="p_train")
    s.add("train_post", patient="p_train", phase="post")
    s.add("val_pre", patient="p_val", split="validation")
    s.add("val_post", patient="p_val", split="validation", phase="post")
    s.distribution("train_B", ["train_pre"], ["train_post"], condition="drug_train")
    s.distribution("val_B", ["val_pre"], ["val_post"], condition="drug_val_only")
    s.endpoint("train_C", ["train_pre"], name="response_train")
    s.endpoint("val_C", ["val_pre"], name="response_val_only")
    result = s.prepare()
    assert result["condition_names"] == ["drug_train"]
    assert result["endpoint_names"] == ["response_train"]
    assert result["validation_data"]["distributions"] == []
    assert result["validation_data"]["endpoints"] == []
    unavailable = {u["record_id"]: u for u in result["validation_data"]["unavailable"]}
    assert "training vocabulary" in unavailable["val_B"]["reason"]
    assert "training supervision" in unavailable["val_C"]["reason"]


@pytest.mark.parametrize("case", ["split", "patient", "modality", "unit", "pre_phase", "post_phase"])
def test_invalid_B_group_split_patient_modality_and_phase(synthetic, case):
    s = synthetic
    s.add("pre", patient="paired")
    post = s.add("post", patient="paired", phase="post")
    s.distribution("B", ["pre"], ["post"])
    if case == "split":
        s.assignments["post"] = "validation"
    elif case == "patient":
        post["patient_key"] = "other_patient"
    elif case == "modality":
        post["modality"] = "protein"
    elif case == "unit":
        post["unit"] = "cell"
    elif case == "pre_phase":
        s.manifest["observations"][0]["phase"] = "unknown"
    else:
        post["phase"] = "baseline"
    with pytest.raises(ValueError):
        jd.project_development(s.manifest, s.assignments)


def test_known_patient_cross_source_cannot_cross_split(synthetic):
    s = synthetic
    s.add("a", patient="shared", source="source_a")
    s.add("b", patient="shared", source="source_b", split="validation")
    with pytest.raises(ValueError, match="group"):
        jd.project_development(s.manifest, s.assignments)


def test_duplicate_patient_endpoint_is_rejected(synthetic):
    s = synthetic
    s.add("base")
    s.endpoint("one", ["base"])
    s.endpoint("two", ["base"])
    with pytest.raises(ValueError, match="duplicate"):
        jd.validate_manifest(s.manifest)


@pytest.mark.parametrize("response", [True, False, "1", "responder", None, 0.4, -1, 2, float("nan"), float("inf")])
def test_clinical_labels_must_be_actual_binary_not_proxies(synthetic, response):
    s = synthetic
    s.add("base")
    s.endpoint("clinical", ["base"], response=response)
    with pytest.raises(ValueError, match="binary"):
        jd.validate_manifest(s.manifest)


@pytest.mark.parametrize("kind", ["float_mask", "wrong_shape", "all_unmeasured_unit", "observed_nan", "observed_inf", "duplicate_keys", "duplicate_units"])
def test_bad_payload_masks_nonfinite_and_axes_fail_closed(synthetic, kind):
    s = synthetic
    row = s.add("train")
    changes = {
        "float_mask": {"feature_mask": np.ones((2, 2), dtype=np.float64)},
        "wrong_shape": {"feature_mask": np.ones((3, 2), dtype=bool)},
        "all_unmeasured_unit": {"feature_mask": np.asarray([[True, True], [False, False]])},
        "observed_nan": {"x": np.asarray([[np.nan, 1.], [2., 3.]])},
        "observed_inf": {"x": np.asarray([[np.inf, 1.], [2., 3.]])},
        "duplicate_keys": {"feature_keys": np.asarray(["RNA:G1", "RNA:G1"])},
        "duplicate_units": {"unit_ids": np.asarray(["u", "u"])},
    }
    s.rewrite(row, **changes[kind])
    with pytest.raises(ValueError):
        s.prepare()


def test_masked_nan_is_unmeasured_not_imputed_as_observation(synthetic):
    s = synthetic
    s.add("train", x=[[1, np.nan], [3, 5]], mask=[[True, False], [True, True]])
    result = s.prepare()
    assert result["preprocessing"]["measured_counts"] == [2, 1]
    np.testing.assert_allclose(result["preprocessing"]["means"], [2, 5])
    block = result["train_data"]["observations"][0]["block"]
    assert not block.feature_mask[0, 1]
    assert block.x[0, 1] == 0
    assert np.isfinite(block.x.numpy()).all()


def test_hash_mismatch_fails_before_numpy_payload_load(synthetic, monkeypatch):
    row = synthetic.add("train")
    row["file_sha256"] = "0" * 64
    with monkeypatch.context() as m:
        m.setattr(jd.np, "load", _forbidden)
        with pytest.raises(ValueError, match="payload changed"):
            synthetic.prepare()


def test_incomplete_declared_group_is_unavailable_not_silently_shrunk(synthetic):
    s = synthetic
    s.add("train")
    s.add("val_base", split="validation", patient="val_patient")
    s.add("val_missing", split="validation", patient="val_patient", keys=("RNA:VAL_X", "RNA:VAL_Y"))
    s.add("val_post", split="validation", patient="val_patient", phase="post")
    s.distribution("val_B", ["val_base", "val_missing"], ["val_post"], condition="drug_train")
    # Match B context vocabulary without introducing the validation-only features.
    s.add("train_post", patient="patient_train", phase="post")
    s.distribution("train_B", ["train"], ["train_post"], condition="drug_train")
    s.endpoint("train_C", ["train"])
    s.endpoint("val_C", ["val_base", "val_missing"])
    result = s.prepare()
    assert result["validation_data"]["distributions"] == []
    assert result["validation_data"]["endpoints"] == []
    unavailable = {u["record_id"]: u for u in result["validation_data"]["unavailable"]}
    assert unavailable["val_missing"]["task"] == "A"
    for key in ("val_B", "val_C"):
        assert "no silent group shrinking" in unavailable[key]["reason"]


@pytest.mark.parametrize("masked", [False, True])
def test_B_insufficient_shared_measured_features_explicitly_unavailable(synthetic, masked):
    s = synthetic
    if masked:
        s.add("pre", patient="paired", mask=[[True, False], [True, False]])
        s.add("post", patient="paired", phase="post", mask=[[False, True], [False, True]])
    else:
        s.add("pre", patient="paired", keys=("RNA:G1", "RNA:G2"))
        s.add("post", patient="paired", phase="post", keys=("RNA:G3", "RNA:G4"))
    s.distribution("B_no_shared", ["pre"], ["post"])
    result = s.prepare()
    assert result["train_data"]["distributions"] == []
    entries = [u for u in result["train_data"]["unavailable"] if u["record_id"] == "B_no_shared" and u["task"] == "B"]
    assert len(entries) == 1
    assert any(word in entries[0]["reason"].lower() for word in ("shared", "overlap", "measured"))


@pytest.mark.parametrize("kwargs", [{"max_units": True}, {"max_units": 1}, {"max_units": 2049}, {"max_features": 1}, {"max_features": 2.5}, {"task_mode": "bogus"}])
def test_bad_budget_or_task_mode_rejected_before_read(synthetic, monkeypatch, kwargs):
    synthetic.add("train")
    with monkeypatch.context() as m:
        m.setattr(jd, "_read_observation", _forbidden)
        with pytest.raises(ValueError):
            synthetic.prepare(**kwargs)
