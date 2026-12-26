"""CPU-only metadata split tests; bypass package __init__/training imports."""
import copy
import importlib.util
import json
from pathlib import Path
import random

import pytest

_SPEC = importlib.util.spec_from_file_location("joint_split_under_test", Path(__file__).resolve().parents[1] / "src" / "bc_model" / "joint_split.py")
js = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(js)


def rows(n, source="study_a", *, known=True, labels=False):
    return [{"record_id": f"{source}_r{i:03}", "source_id": source,
             "patient_key": f"{source}_patient{i:03}" if known else None,
             "identity_evidence": "curated donor crosswalk v1, reviewed 2026-12-08" if known else None,
             "isolation_key": None, "source_role": "public",
             "stratum": ("positive" if i % 2 else "negative") if labels else None}
            for i in range(n)]


def verify(records, plan):
    assert js.validate_plan(records, plan) is True
    assert json.loads(json.dumps(plan)) == plan
    assert plan["base"]["assignments"] == plan["base_assignments"]
    for run in [plan["base"]] + plan["runs"]:
        assert js.validate_assignments(records, run["assignments"])
        all_ids = run["train"] + run["val"] + run["test"] + run["external"]
        assert len(all_ids) == len(set(all_ids)) == len(records)
        assert set(all_ids) == {r["record_id"] for r in records}
        for key, split in (("train", "train"), ("val", "validation"), ("test", "test"), ("external", "external")):
            assert set(run[key]) == {rid for rid, value in run["assignments"].items() if value == split}
            expected = sum(run["assignments"][g["record_ids"][0]] == split for g in plan["groups"])
            assert run["counts"][key] == expected


@pytest.mark.parametrize("n,counts", [(20, (14, 3, 3)), (21, (15, 3, 3)), (22, (16, 3, 3)), (23, (16, 4, 3)), (100, (70, 15, 15)), (3, (1, 1, 1)), (4, (2, 1, 1))])
def test_large_largest_remainder(n, counts):
    records = rows(n)
    plan = js.propose_splits(records, large_min=min(n, 20))
    assert tuple(plan["base"]["counts"][key] for key in ("train", "val", "test")) == counts
    assert plan["runs"] == []
    verify(records, plan)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 19])
def test_small_all_folds(n):
    records = rows(n)
    plan = js.propose_splits(records)
    verify(records, plan)
    cluster = plan["clusters"][0]
    if n == 1:
        assert plan["runs"] == []
        assert cluster["mode"] == "train_only_exploratory"
        assert plan["base"]["counts"] == {"train": 1, "val": 0, "test": 0, "external": 0}
        return
    assert len(plan["runs"]) == len(cluster["folds"]) == n
    assert plan["runs"][0]["assignments"] == plan["base_assignments"]
    oof = []
    for run in plan["runs"]:
        assert run["counts"]["test"] == 1
        assert run["counts"]["train"] >= 1
        assert run["counts"]["val"] == (min(n - 2, max(1, ((n - 1) * 15 + 50) // 100)) if n >= 4 else 0)
        assert run["validation_mode"]["anchor"] == ("pre_fixed_inner_validation" if n >= 4 else "fixed_hyperparameters")
        assert run["anchor_test"] == run["test"]
        oof.extend(run["anchor_test"])
    assert sorted(oof) == sorted(r["record_id"] for r in records)


def test_strata_feasible_scoped_and_preserved():
    records = rows(40, labels=True)
    plan = js.propose_splits(records)
    verify(records, plan)
    assert plan["base"]["counts"] == {"train": 28, "val": 6, "test": 6, "external": 0}
    for split in ("train", "validation", "test"):
        assert {r["stratum"] for r in records if plan["base_assignments"][r["record_id"]] == split} == {"negative", "positive"}
    assert not any("stratification_unavailable" in w for w in plan["warnings"])


@pytest.mark.parametrize("kind", ["rare", "all_missing", "some_missing", "conflict", "capacity"])
def test_stratification_warning_not_fabricated(kind):
    records = rows(20)
    if kind == "rare":
        for i, row in enumerate(records):
            row["stratum"] = "rare" if i == 0 else "common"
    elif kind == "some_missing":
        for row in records[1:]:
            row["stratum"] = "observed"
    elif kind == "conflict":
        for row in records:
            row["stratum"] = "observed"
        more = dict(records[0], record_id="alternate_timepoint", stratum="changed")
        records.append(more)
    elif kind == "capacity":
        for i, row in enumerate(records):
            row["stratum"] = "class_" + str(i // 5)
    plan = js.propose_splits(records)
    verify(records, plan)
    assert any("stratification_unavailable" in w for w in plan["warnings"])
    if "missing" in kind:
        assert any("missing_stratum_retained" in w for w in plan["warnings"])


def test_cross_source_patient_and_isolation_transitivity_all_phases():
    records = rows(3, "a") + rows(3, "b") + rows(3, "c")
    records[3]["patient_key"] = records[0]["patient_key"]
    records[3]["phase"] = "post"
    records[0]["phase"] = "baseline"
    records[3]["isolation_key"] = "linked_container"
    records[6]["isolation_key"] = "linked_container"
    records[6]["task"] = "survival"
    records[6]["modality"] = "protein"
    plan = js.propose_splits(records)
    verify(records, plan)
    assert len(plan["clusters"]) == 1
    assert len(plan["groups"]) == 7
    for run in [plan["base"]] + plan["runs"]:
        assert len({run["assignments"][records[i]["record_id"]] for i in (0, 3, 6)}) == 1
    assert len(plan["runs"]) == 7


def test_group_threshold_not_record_or_patient_count():
    records = rows(30)
    for row in records:
        row["isolation_key"] = "one_aliquot_family"
    plan = js.propose_splits(records)
    assert len(plan["groups"]) == 1
    assert plan["clusters"][0]["mode"] == "train_only_exploratory"
    assert plan["base"]["counts"]["train"] == 1
    assert len(plan["base"]["train"]) == 30


def test_unknown_locks_entire_source_including_known_members():
    records = rows(8)
    records[0]["patient_key"] = None
    records[0]["identity_evidence"] = None
    plan = js.propose_splits(records)
    verify(records, plan)
    assert len(plan["groups"]) == 1
    assert set(plan["base_assignments"].values()) == {"train"}
    assert any("patient_independence_unverified" in w for w in plan["warnings"])


def test_unknown_sources_pool_separate_units_and_shared_isolation_lock():
    records = sum([rows(2, "source_" + str(i), known=False) for i in range(10)], [])
    records[0]["isolation_key"] = records[2]["isolation_key"] = "shared_unknown_batch"
    plan = js.propose_splits(records)
    verify(records, plan)
    assert len(plan["groups"]) == 9
    assert len(plan["clusters"]) == 1
    assert plan["clusters"][0]["mode"] == "source_group_exploratory_70_15_15"
    assert plan["base"]["counts"] == {"train": 6, "val": 2, "test": 1, "external": 0}
    assert plan["base_assignments"][records[0]["record_id"]] == plan["base_assignments"][records[2]["record_id"]]
    for source in {r["source_id"] for r in records}:
        assert len({plan["base_assignments"][r["record_id"]] for r in records if r["source_id"] == source}) == 1


def test_unknown_connected_study_not_silently_patient_independent():
    records = rows(2, "unidentified_study", known=False) + rows(5, "known_study")
    records[0]["isolation_key"] = records[2]["isolation_key"] = "shared"
    plan = js.propose_splits(records)
    assert len(plan["groups"]) == 1
    assert len(plan["base"]["train"]) == 7


@pytest.mark.parametrize("alias", ["TNBC_hospital_40", "hospital_tnbc_40", "TNBC-HOSPITAL-40", "/data/yat/BC/TNBC_hospital_40", "/data/yat/BC/TNBC_hospital_40/sample.h5ad", "C:\\study\\TNBC_hospital_40\\sample.h5ad", "tnbc_HOSPITAL_40/"])
def test_hospital_source_aliases_and_paths(alias):
    records = rows(2, alias)
    with pytest.raises(ValueError, match="hospital"):
        js.propose_splits(records)
    for row in records:
        row["source_role"] = "sealed_external"
    plan = js.propose_splits(records)
    verify(records, plan)
    assert set(plan["base_assignments"].values()) == {"external"}
    assert plan["clusters"][0]["source_ids"] == ["hospital_tnbc_40"]
    broken = dict(plan["base_assignments"])
    broken[records[0]["record_id"]] = "train"
    with pytest.raises(ValueError):
        js.validate_assignments(records, broken)


@pytest.mark.parametrize("key,value", [("path", "/data/yat/BC/TNBC_hospital_40/sample.h5ad"), ("aliases", ["TNBC_hospital_40"]), ("source_aliases", ["hospital_tnbc_40"]), ("source_path", "/data/yat/BC/TNBC_hospital_40")])
def test_hospital_hidden_in_metadata(key, value):
    records = rows(2, "disguised")
    records[0][key] = value
    with pytest.raises(ValueError, match="hospital"):
        js.propose_splits(records)


def test_external_shared_patient_quarantines_full_study_all_runs():
    records = rows(20, "a") + rows(2, "TNBC_hospital_40") + rows(4, "small")
    for row in records[20:22]:
        row["source_role"] = "sealed_external"
    records[20]["patient_key"] = records[0]["patient_key"]
    plan = js.propose_splits(records)
    verify(records, plan)
    for run in [plan["base"]] + plan["runs"]:
        assert len(run["external"]) == 22
        assert all(run["assignments"][r["record_id"]] == "external" for r in records[:22])
    assert not plan["execution_policy"]["hospital_development_allowed"]
    assert plan["execution_policy"]["initial_read_splits"] == ["train", "validation"]


def test_global_anchor_runs_change_only_anchor_and_unique_oof():
    records = rows(20, "large") + rows(4, "small_a") + rows(3, "small_b")
    plan = js.propose_splits(records)
    verify(records, plan)
    assert len(plan["runs"]) == 7
    group_index = {g["group_id"]: g for g in plan["groups"]}
    for cluster in plan["clusters"]:
        anchor_ids = {rid for gid in cluster["group_ids"] for rid in group_index[gid]["record_ids"]}
        anchored_runs = [r for r in plan["runs"] if r["anchor_cluster"] == cluster["cluster_id"]]
        oof = []
        for run in anchored_runs:
            for rid, split in plan["base_assignments"].items():
                if rid not in anchor_ids:
                    assert run["assignments"][rid] == split
            assert set(run["anchor_test"]) <= anchor_ids
            oof += run["anchor_test"]
        if anchored_runs:
            assert set(oof) == anchor_ids
            assert len(oof) == len(anchor_ids)
    assert any("anchor_oof_only" in w for w in plan["warnings"])


def test_determinism_input_order_and_no_global_rng_mutation():
    records = rows(40, labels=True) + rows(5, "small")
    before = copy.deepcopy(records)
    rng = random.getstate()
    plan = js.propose_splits(records)
    assert random.getstate() == rng
    assert records == before
    reverse = [dict(reversed(list(row.items()))) for row in reversed(records)]
    assert js.propose_splits(reverse) == plan
    assert js.propose_splits(records, seed=55) != plan
    assert len(plan["plan_sha256"]) == 64
    unsigned = dict(plan)
    unsigned.pop("plan_sha256")
    assert js.canonical_sha256(unsigned) == plan["plan_sha256"]


@pytest.mark.parametrize("kwargs", [{"seed": True}, {"seed": -1}, {"seed": 2**64}, {"seed": 2.5}, {"seed": "3"}, {"large_min": True}, {"large_min": 0}, {"large_min": 2}, {"large_min": 100001}, {"large_min": 20.0}])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        js.propose_splits(rows(3), **kwargs)


@pytest.mark.parametrize("field,value", [("source_role", "external"), ("source_role", None), ("patient_key", "unknown"), ("patient_key", " p1"), ("identity_evidence", None), ("identity_evidence", "unknown"), ("identity_evidence", "verified"), ("identity_evidence", "source_id namespace"), ("identity_evidence", "rawsource:a"), ("identity_evidence", "source:a"), ("identity_evidence", "dataset:a"), ("record_id", ""), ("source_id", " x"), ("stratum", 2), ("stratum", "unknown"), ("isolation_key", {}), ("source_aliases", "not a list"), ("phase", "bad\ncontrol")])
def test_invalid_input_fields(field, value):
    records = rows(3)
    records[0][field] = value
    with pytest.raises(ValueError):
        js.propose_splits(records)


def test_duplicate_missing_empty_size_roles_and_input_type():
    for records in ([], {}, iter(rows(2)), rows(1) * 2, [None]):
        with pytest.raises(ValueError):
            js.propose_splits(records)
    records = rows(2)
    del records[0]["identity_evidence"]
    with pytest.raises(ValueError):
        js.propose_splits(records)
    records = rows(2)
    records[1]["source_role"] = "sealed_external"
    with pytest.raises(ValueError, match="conflicting"):
        js.propose_splits(records)
    records = rows(1)
    records[0]["record_id"] = "x" * 4097
    with pytest.raises(ValueError, match="too long"):
        js.propose_splits(records)


def test_validation_rejects_leakage_coverage_and_tampering():
    records = rows(4)
    records.append(dict(records[0], record_id="same_patient_new_modality", modality="protein"))
    plan = js.propose_splits(records)
    assignment = dict(plan["base_assignments"])
    assignment[records[-1]["record_id"]] = "test" if assignment[records[0]["record_id"]] != "test" else "train"
    with pytest.raises(ValueError, match="group"):
        js.validate_assignments(records, assignment)
    for kind in ("missing", "extra", "invalid_split"):
        broken = dict(plan["base_assignments"])
        if kind == "missing":
            broken.pop(records[0]["record_id"])
        elif kind == "extra":
            broken["unexpected"] = "train"
        else:
            broken[records[0]["record_id"]] = "val"
        with pytest.raises(ValueError):
            js.validate_assignments(records, broken)
    for field in ("base_assignments", "runs", "warnings", "counts", "hash", "policy"):
        changed = copy.deepcopy(plan)
        if field == "base_assignments":
            changed[field][records[0]["record_id"]] = "external"
        elif field == "runs":
            changed[field].pop()
        elif field == "warnings":
            changed[field] = []
        elif field == "counts":
            changed["base"]["counts"]["train"] += 1
        elif field == "policy":
            changed["execution_policy"]["automatic_test_read"] = True
        else:
            changed["records_sha256"] = "0" * 64
        changed.pop("plan_sha256")
        changed["plan_sha256"] = js.canonical_sha256(changed)
        with pytest.raises(ValueError):
            js.validate_plan(records, changed)
    altered_records = copy.deepcopy(records)
    altered_records[0]["phase"] = "new_phase"
    with pytest.raises(ValueError):
        js.validate_plan(altered_records, plan)


def test_canonical_digest_is_json_content_binding_not_signature():
    assert js.canonical_sha256({"b": 2, "a": 1}) == js.canonical_sha256({"a": 1, "b": 2})
    assert js.canonical_sha256([1, 2]) != js.canonical_sha256([2, 1])
    for invalid in (float("nan"), float("inf"), {1: "a"}, (1, 2), {"x": object()}):
        with pytest.raises(ValueError):
            js.canonical_sha256(invalid)


def test_no_payload_or_filesystem_access(monkeypatch):
    import builtins
    import io
    import os

    def forbidden(*args, **kwargs):
        raise AssertionError("split API must not access files/payloads")

    records = rows(20)
    records[0]["path"] = "/does/not/exist/metadata_only.h5ad"
    with monkeypatch.context() as m:
        m.setattr(builtins, "open", forbidden)
        m.setattr(io, "open", forbidden)
        m.setattr(os, "stat", forbidden)
        plan = js.propose_splits(records)
        assert js.validate_plan(records, plan)
        assert js.validate_assignments(records, plan["base_assignments"])


def test_plan_expansion_budget():
    records = rows(1500)
    with pytest.raises(ValueError, match="assignment cells"):
        js.propose_splits(records, large_min=2000)


def test_hospital_alias_cannot_hide_original_source_role_conflict():
    records = rows(2, "disguised_study")
    records[0]["source_role"] = "sealed_external"
    records[0]["path"] = "/data/yat/BC/TNBC_hospital_40/sample.h5ad"
    with pytest.raises(ValueError, match="conflicting"):
        js.propose_splits(records)
