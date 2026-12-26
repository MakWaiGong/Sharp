"""Synthetic-only contract tests for the additive joint training modules."""
import copy
from dataclasses import replace

import pytest
import torch

from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.joint_model import JointBCModel
from bc_model.joint_training import (
    train_joint, evaluate_joint, load_joint_checkpoint, _b_losses,
    _b_forward, _check_bundle, _empty_coverage, _record_seed, _a_forward,
)


@pytest.fixture(autouse=True)
def bounded_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def model():
    torch.manual_seed(42)
    registry = FeatureRegistry.from_training_keys(["RNA:A", "RNA:B", "RNA:C", "RNA:D"], "joint-test-v1")
    cfg = ModelConfig(n_features=4, feature_registry_sha256=registry.sha256,
        d_model=8, n_regions=2, n_layers_base=1, n_layers_transition=1,
        n_cell_types=2, n_conditions=2, n_response_endpoints=2, u_dim=0,
        use_pi_branch=False, k_neighbors=1, dropout=0.)
    return JointBCModel(cfg, registry, condition_names=("drug_a", "drug_b"),
                        response_endpoint_names=("pCR", "HCC_response"))


def observation(m, rid, patient, *, phase="baseline", split="train", ids=(0, 1, 2), n=4, spatial=False):
    generator = torch.Generator().manual_seed(_record_seed(19, rid))
    x = torch.randn(n, len(ids), generator=generator)
    metadata = {"feature_index_scope": "frozen_train_registry", "registry_sha256": m.registry.sha256,
        "registry_n_features": m.registry.n_features, "selected_canonical_keys": [m.registry.keys[i] for i in ids],
        "input_phase": phase, "spatial_unit": "cell", "condition_names": ["drug_a", "drug_b"],
        "response_endpoint_names": ["pCR", "HCC_response"], "coordinate_unit": "micrometre"}
    block = ObservationBlock(x, torch.tensor(ids), torch.ones_like(x, dtype=torch.bool),
        sample_id=rid, patient_id=patient or "unknown", metadata=metadata,
        pos=torch.arange(n * 2, dtype=torch.float32).reshape(n, 2) if spatial else None,
        group_ids=torch.zeros(n, dtype=torch.long) if spatial else None)
    return {"record_id": rid, "source_id": "synthetic_source", "patient_key": patient,
        "isolation_key": patient or rid, "sample_id": rid, "phase": phase, "split": split,
        "modality": "rna", "unit": "cell", "block": block,
        "metric_scale": "train_feature_standardized_v1", "source_sha256": "a" * 64}


def bundle(m, *, split="train", patient="p_train", spatial=False):
    base = observation(m, patient + "_base", patient, split=split, spatial=spatial)
    post = observation(m, patient + "_post", patient, phase="post", split=split, ids=(1, 2, 3), n=5)
    dist = {"distribution_id": patient + "_distribution", "source_id": "synthetic_source",
        "patient_key": patient, "baseline_ids": [base["record_id"]], "post_ids": [post["record_id"]],
        "condition_name": "drug_a", "condition_id": 0, "transition_mode": "drug",
        "context_key": "drug_a_same_window", "aggregation": "pooled_units",
        "pair_evidence": "synthetic only", "same_organ_evidence": "synthetic only"}
    ep = {"endpoint_key": patient + "_pcr", "source_id": "synthetic_source", "patient_key": patient,
        "baseline_ids": [base["record_id"]], "endpoint_id": 0, "endpoint_name": "pCR", "response": 1.,
        "condition_name": "drug_a", "condition_id": 0, "transition_mode": "drug",
        "context_key": "drug_a_same_window", "label_evidence": "synthetic only"}
    return {"observations": [base, post], "distributions": [dist], "endpoints": [ep], "unavailable": []}


def test_a_masked_loss_updates_same_shared_core_without_phase_relabel():
    m = model()
    obs = observation(m, "post_only", None, phase="post", spatial=True)
    output, block = _a_forward(m, obs, 1)
    target = output["target_mask"]
    assert not bool((target & output["visible_mask"]).any())
    loss = (output["prediction"][target] - block.x[target]).square().mean()
    loss.backward()
    assert m.core is m.virtual.core
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.virtual.core.backbone.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.virtual.core.backbone.base_layers.parameters())
    assert obs["block"].metadata["input_phase"] == "post"
    assert all(p.grad is None for p in m.virtual.core.backbone.transition_layers.parameters())


def test_all_tasks_update_one_optimizer_and_roundtrip(tmp_path):
    m = model()
    train = bundle(m, spatial=True)
    validation = bundle(m, split="validation", patient="p_validation", spatial=True)
    tracked = [m.reconstruction_head.weight, m.virtual.virtual_head.feature_embedding.weight,
               m.core.heads.response_conditional[0][0].weight, m.core.backbone.encoder.feature_embedding.weight]
    before = [p.detach().clone() for p in tracked]
    result = train_joint(m, train, validation_data=validation, output_dir=tmp_path / "run", max_optimizer_steps=1)
    assert result["actual_optimizer_steps"] == 1
    assert set(result["loss_history"][0]["losses"]) == {"A", "B", "C"}
    assert all(not torch.equal(a, b) for a, b in zip(before, tracked))
    assert all(result["coverage"][t] for t in ("A", "B", "C"))
    assert {r["task"] for r in result["validation"]["rows"] if r["status"] == "available"} == {"A", "B", "C"}
    with pytest.raises(PermissionError):
        load_joint_checkpoint(result["checkpoint"])
    loaded, metadata = load_joint_checkpoint(result["checkpoint"], trust_checkpoint=True)
    evaluated = evaluate_joint(loaded, validation, coverage=metadata["coverage"])
    assert evaluated == result["validation"]
    with pytest.raises(FileExistsError):
        train_joint(m, train, output_dir=tmp_path / "run")
    with pytest.raises(ValueError, match="vocabulary"):
        load_joint_checkpoint(result["checkpoint"], True, condition_names=("drug_b", "drug_a"))


def test_b_unpaired_unequal_rows_missing_panels_and_permutation():
    m = model().eval()
    data = bundle(m)
    by_id = _check_bundle(m, data, "train")
    pred, pm, target, tm, ids = _b_forward(m, data["distributions"][0], by_id)
    assert pred.shape == (4, 4) and target.shape == (5, 4)
    loss, parts, common, variance = _b_losses(pred, pm, target, tm, ids)
    assert common.tolist() == [False, True, True, False]
    other = _b_losses(pred.flip(0), pm.flip(0), target.flip(0), tm.flip(0), ids)[0]
    torch.testing.assert_close(loss, other)
    assert set(parts) == {"expression_mean", "expression_variance"}
    assert variance.tolist() == common.tolist()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.virtual.virtual_head.parameters())


def test_variance_requires_two_measured_units():
    p = torch.tensor([[1., 2.]], requires_grad=True)
    t = torch.tensor([[2., 3.], [4., 5.]])
    result = _b_losses(p, torch.ones_like(p, dtype=torch.bool), t, torch.ones_like(t, dtype=torch.bool), [0, 1])
    assert set(result[1]) == {"expression_mean"}
    assert not result[3].any()


def test_duplicate_patient_endpoint_rejected(tmp_path):
    m = model()
    data = bundle(m)
    duplicate = copy.deepcopy(data["endpoints"][0])
    duplicate["endpoint_key"] = "different_string_same_endpoint"
    data["endpoints"].append(duplicate)
    with pytest.raises(ValueError, match="duplicate patient/endpoint"):
        train_joint(m, data, output_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_no_labels_unavailable_and_never_train_random_heads(tmp_path):
    m = model()
    data = bundle(m)
    data["distributions"] = []
    data["endpoints"] = []
    val = bundle(m, split="validation", patient="p_validation")
    before = m.core.heads.response_conditional[0][0].weight.detach().clone()
    result = train_joint(m, data, validation_data=val, output_dir=tmp_path / "a_only", max_optimizer_steps=1)
    assert result["coverage"]["B"] == result["coverage"]["C"] == {}
    assert torch.equal(before, m.core.heads.response_conditional[0][0].weight)
    assert all(r["status"] == "unavailable" for r in result["validation"]["rows"] if r["task"] in ("B", "C"))


def test_validation_is_deterministic_read_only_and_restores_mode(tmp_path):
    m = model()
    result = train_joint(m, bundle(m), output_dir=tmp_path / "train", max_optimizer_steps=1)
    val = bundle(m, split="validation", patient="p_validation")
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    coverage = copy.deepcopy(result["coverage"])
    m.train()
    rng = torch.random.get_rng_state().clone()
    first = evaluate_joint(m, val, coverage=coverage)
    second = evaluate_joint(m, val, coverage=coverage)
    assert first == second and m.training
    assert torch.equal(rng, torch.random.get_rng_state())
    assert coverage == result["coverage"]
    assert all(torch.equal(before[n], p) for n, p in m.named_parameters())


@pytest.mark.parametrize("split", ["test", "external"])
def test_forbidden_splits_are_rejected(tmp_path, split):
    m = model()
    data = bundle(m, split=split)
    with pytest.raises(PermissionError):
        train_joint(m, data, output_dir=tmp_path / "bad")
    with pytest.raises(PermissionError):
        evaluate_joint(m, data, coverage=_empty_coverage(m))
    assert not (tmp_path / "bad").exists()


def test_hospital_rejected_before_training(tmp_path):
    m = model()
    data = bundle(m)
    data["observations"][0]["source_id"] = "/data/yat/BC/TNBC_hospital_40"
    with pytest.raises(PermissionError, match="hospital"):
        train_joint(m, data, output_dir=tmp_path / "bad")


def test_nonbaseline_c_rejected(tmp_path):
    m = model()
    data = bundle(m)
    data["endpoints"][0]["baseline_ids"] = data["distributions"][0]["post_ids"]
    with pytest.raises(ValueError, match="baseline"):
        train_joint(m, data, output_dir=tmp_path / "bad")


def test_train_val_identity_overlap_rejected(tmp_path):
    m = model()
    with pytest.raises(ValueError, match="leakage"):
        train_joint(m, bundle(m), validation_data=bundle(m, split="validation"), output_dir=tmp_path / "bad")


def test_task_mode_and_budget_are_bound(tmp_path):
    hashes = []
    for i, (mode, budget) in enumerate((("joint", 1), ("A", 1), ("joint", 2))):
        m = model()
        result = train_joint(m, bundle(m), output_dir=tmp_path / str(i), task_mode=mode, max_optimizer_steps=budget)
        hashes.append(result["contract_sha256"])
        if mode == "A":
            assert result["coverage"]["B"] == result["coverage"]["C"] == {}
    assert len(set(hashes)) == 3


def test_checkpoint_contract_prevents_vocab_reorder_before_mutation():
    m = model()
    state = copy.deepcopy(m.state_dict())
    state["_extra_state"]["virtual_contract"]["response_endpoint_names"].reverse()
    before = m.reconstruction_head.weight.detach().clone()
    with pytest.raises(RuntimeError, match="contract"):
        m.load_state_dict(state)
    assert torch.equal(before, m.reconstruction_head.weight)


def test_selection_not_silently_implemented(tmp_path):
    m = model()
    with pytest.raises(ValueError, match="fixed_epochs"):
        train_joint(m, bundle(m), output_dir=tmp_path / "bad", selection_policy="validation")


def test_a_untrained_spatial_route_is_unavailable(tmp_path):
    m = model()
    train = bundle(m)
    train["distributions"], train["endpoints"] = [], []
    result = train_joint(m, train, output_dir=tmp_path / "expression", task_mode="A", max_optimizer_steps=2)
    val = bundle(m, split="validation", patient="p_validation", spatial=True)
    checked = evaluate_joint(m, val, coverage=result["coverage"], task_mode="A")
    baseline = next(r for r in checked["rows"] if r["record_id"].endswith("_base"))
    assert baseline["status"] == "unavailable"
    assert checked["examples"] == []


def test_untrained_condition_and_distinct_endpoint_are_unavailable(tmp_path):
    m = model()
    result = train_joint(m, bundle(m), output_dir=tmp_path / "train", max_optimizer_steps=1)
    val = bundle(m, split="validation", patient="p_validation")
    val["distributions"][0].update(condition_id=1, condition_name="drug_b")
    val["endpoints"][0].update(endpoint_id=1, endpoint_name="HCC_response", endpoint_key="validation_hcc")
    report = evaluate_joint(m, val, coverage=result["coverage"])
    assert all(r["status"] == "unavailable" for r in report["rows"] if r["task"] in ("B", "C"))
    assert next(r for r in report["rows"] if r["task"] == "C")["endpoint"] == "HCC_response"


def test_post_targets_never_enter_b_prediction():
    m = model().eval()
    data = bundle(m)
    by_id = _check_bundle(m, data, "train")
    before = _b_forward(m, data["distributions"][0], by_id)[0].detach()
    post = data["observations"][1]
    post["block"] = replace(post["block"], x=post["block"].x + 500.)
    after = _b_forward(m, data["distributions"][0], by_id)[0].detach()
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_unpaired_training_does_not_train_uncertainty_or_composition(tmp_path):
    m = model()
    std_before = m.virtual.virtual_head.std_feature_embedding.weight.detach().clone()
    type_before = m.virtual.virtual_head.type_head[0].weight.detach().clone()
    report = train_joint(m, bundle(m), output_dir=tmp_path / "train", task_mode="B", max_optimizer_steps=1)
    assert torch.equal(std_before, m.virtual.virtual_head.std_feature_embedding.weight)
    assert torch.equal(type_before, m.virtual.virtual_head.type_head[0].weight)
    assert "expression_uncertainty" in report["coverage"]["unavailable_outputs"]
    assert "cell_composition" in report["coverage"]["unavailable_outputs"]


def test_modified_checkpoint_plan_hash_is_rejected(tmp_path):
    m = model()
    report = train_joint(m, bundle(m), output_dir=tmp_path / "train", max_optimizer_steps=1)
    saved = torch.load(report["checkpoint"], weights_only=True)
    saved["metadata"]["plan"]["task_mode"] = "C"
    path = tmp_path / "tampered.pt"
    with path.open("xb") as handle:
        torch.save(saved, handle)
    with pytest.raises(ValueError, match="hash"):
        load_joint_checkpoint(path, True)


def test_balanced_scheduler_prevents_large_source_dominance(tmp_path):
    from bc_model.joint_training import _balanced_task_events
    m = model()
    observations = []
    for source, count in (("large", 30), ("tiny_one", 1), ("tiny_two", 1)):
        for i in range(count):
            obs = observation(m, source + str(i), "patient_" + source)
            obs["source_id"] = source
            observations.append(obs)
    data = {"observations": observations, "distributions": [], "endpoints": [], "unavailable": []}
    report = train_joint(m, data, task_mode="A", output_dir=tmp_path / "balanced", max_optimizer_steps=3)
    counts = report["task_source_exposures"]["A"]
    assert set(counts) == {"large", "tiny_one", "tiny_two"}
    assert all(v["successful_task_events"] == 1 for v in counts.values())
    assert all("sampling_events" in row for row in report["loss_history"])
    assert report["metadata"]["plan"]["scheduler"] == "source-patient-context-record-balanced-round-robin-v1"


def test_patient_record_multiplicity_does_not_increase_group_sampling():
    from collections import Counter
    from bc_model.joint_training import _balanced_task_events
    items = [{"record_id": "many_" + str(i), "source_id": "one_source", "patient_key": "p_many",
              "isolation_key": "p_many"} for i in range(300)]
    items.append({"record_id": "single", "source_id": "one_source", "patient_key": "p_single",
                  "isolation_key": "p_single"})
    events = list(_balanced_task_events(items, "A", seed=12, epoch=0, n_events=100))
    assert Counter(item["patient_key"] for item, _ in events) == {"p_many": 50, "p_single": 50}
    # Expanding the first patient's records leaves the patient schedule unchanged.
    short = [items[0], items[-1]]
    short_events = list(_balanced_task_events(short, "A", seed=12, epoch=0, n_events=100))
    assert [i["patient_key"] for i, _ in events] == [i["patient_key"] for i, _ in short_events]


def test_balanced_schedule_is_seeded_order_independent_and_isolation_aware():
    from collections import Counter
    from bc_model.joint_training import _balanced_task_events
    items = [{"record_id": str(i), "source_id": "s" + str(i % 3), "patient_key": None,
              "isolation_key": "isolation_" + str(i % 6)} for i in range(19)]
    first = list(_balanced_task_events(items, "A", seed=13, epoch=2, n_events=60))
    second = list(_balanced_task_events(list(reversed(items)), "A", seed=13, epoch=2, n_events=60))
    assert first == second
    assert Counter(item["source_id"] for item, _ in first) == {"s0": 20, "s1": 20, "s2": 20}
    assert len(Counter(event["sampling_group"] for _, event in first)) == 6
    assert any(event["repeated_context_cycle"] for _, event in first)


def test_clinical_multiple_endpoints_do_not_multiply_patient_exposure():
    from collections import Counter
    from bc_model.joint_training import _balanced_task_events
    base = {"source_id": "s", "condition_id": 0, "condition_name": "drug_a",
            "transition_mode": "drug", "context_key": "fixed_context"}
    items = [{**base, "patient_key": "p1", "endpoint_id": 0, "endpoint_name": "pCR", "endpoint_key": "p1_pcr"},
             {**base, "patient_key": "p1", "endpoint_id": 1, "endpoint_name": "HCC_response", "endpoint_key": "p1_hcc"},
             {**base, "patient_key": "p2", "endpoint_id": 0, "endpoint_name": "pCR", "endpoint_key": "p2_pcr"}]
    events = list(_balanced_task_events(items, "C", seed=2, epoch=0, n_events=100))
    assert Counter(item["patient_key"] for item, _ in events) == {"p1": 50, "p2": 50}
    assert Counter(item["endpoint_key"] for item, _ in events) == {"p1_pcr": 25, "p1_hcc": 25, "p2_pcr": 50}


def test_no_maskable_a_returns_explicit_unavailable_without_training(tmp_path):
    m = model()
    obs = observation(m, "one_measured_feature", "p_single", ids=(0,))
    data = {"observations": [obs], "distributions": [], "endpoints": [], "unavailable": []}
    before = {name: p.detach().clone() for name, p in m.named_parameters()}
    report = train_joint(m, data, task_mode="A", output_dir=tmp_path / "unavailable")
    assert report["actual_optimizer_steps"] == 0 and report["status"] == "unavailable"
    assert report["coverage"]["A"] == {} and report["loss_history"] == []
    assert any(row.get("record_id") == obs["record_id"] for row in report["training_unavailable"])
    assert "untrained" in report["metadata"]["selection"]
    assert all(torch.equal(before[n], p) for n, p in m.named_parameters())


def test_unmaskable_a_is_excluded_while_clinical_training_continues(tmp_path):
    m = model()
    data = bundle(m)
    for obs in data["observations"]:
        b = obs["block"]
        mask = torch.zeros_like(b.x, dtype=torch.bool)
        mask[:, 0] = True
        obs["block"] = replace(b, feature_mask=mask)
    report = train_joint(m, data, output_dir=tmp_path / "clinical", max_optimizer_steps=1)
    assert report["actual_optimizer_steps"] == 1
    assert report["coverage"]["A"] == {} and report["coverage"]["C"]
    assert "A" not in report["loss_history"][0]["sampled"]
    assert any(row.get("task") == "A" for row in report["training_unavailable"])
