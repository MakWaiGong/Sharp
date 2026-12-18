"""Synthetic-only inference contracts. No training, checkpoints or payload files."""
import builtins
import copy
from dataclasses import replace
import json
import random

import numpy as np
import pytest
import torch

from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.joint_model import JointBCModel
from bc_model.joint_training import _a_key, _context_key, _empty_coverage
from bc_model.joint_inference import predict_joint_patient, compare_candidate_conditions


@pytest.fixture(autouse=True)
def bounded_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        registry = FeatureRegistry.from_training_keys(["RNA:A", "RNA:B", "RNA:C", "RNA:D"], "synthetic-inference-v1")
        config = ModelConfig(n_features=4, feature_registry_sha256=registry.sha256,
            d_model=8, n_regions=2, n_layers_base=1, n_layers_transition=1,
            n_cell_types=2, n_conditions=3, n_response_endpoints=2, u_dim=0,
            use_pi_branch=False, k_neighbors=1, dropout=0.25)
        return JointBCModel(config, registry, condition_names=("drug_a", "drug_b", "药物丙"),
                            response_endpoint_names=("pCR", "HCC_response"))


def obs(model, rid="base1", *, ids=(0, 1, 2), spatial=True, unit="cell", n=4):
    x = torch.arange(n * len(ids), dtype=torch.float32).reshape(n, -1) / 20
    metadata = {"input_phase": "baseline", "spatial_unit": unit, "coordinate_unit": "micrometre",
        "feature_index_scope": "frozen_train_registry", "registry_sha256": model.registry.sha256,
        "registry_n_features": model.registry.n_features, "selected_canonical_keys": [model.registry.keys[i] for i in ids],
        "condition_names": list(model.virtual.condition_names), "response_endpoint_names": list(model.virtual.response_endpoint_names),
        "unit_ids": [rid + "-" + str(i) for i in range(n)], "value_transform": "source_log1p_adapter"}
    block = ObservationBlock(x=x, feature_ids=torch.tensor(ids), feature_mask=torch.ones_like(x, dtype=torch.bool),
        pos=torch.arange(n * 2, dtype=torch.float32).reshape(n, 2) if spatial else None,
        group_ids=torch.zeros(n, dtype=torch.long), patient_id="known-patient", sample_id=rid,
        unit_id={"cell": 0, "spot": 1, "roi": 2}[unit], metadata=metadata)
    return {"record_id": rid, "source_id": "synthetic-only", "patient_key": "known-patient", "sample_id": rid,
        "phase": "baseline", "modality": "rna", "unit": unit, "block": block, "split": "train",
        "isolation_key": "patient:known-patient", "metric_scale": "train_feature_standardized_v1", "source_sha256": "a" * 64}


def context(model, mode="drug", name="drug_a", endpoint="pCR"):
    return {"transition_mode": mode, "condition_name": name,
        "condition_id": -1 if name is None else model.virtual.condition_names.index(name),
        "context_key": json.dumps([mode, name], separators=(",", ":")),
        "endpoint_name": endpoint, "endpoint_id": model.virtual.response_endpoint_names.index(endpoint)}


def ledger(model, observations, *, a=(), b=(), c=(), ids=(0, 1, 2, 3)):
    coverage = _empty_coverage(model)
    coverage["successful_optimizer_steps"] = 1
    for o in a:
        coverage["A"][_a_key(o)] = {"updates": 1, "target_counts": {str(i): 1 for i in ids}}
    for ctx in b:
        for o in observations:
            coverage["B"][_context_key(ctx, o)] = {"updates": 1,
                "mean_feature_counts": {str(i): 1 for i in ids}, "variance_feature_counts": {}}
    for ctx in c:
        coverage["C"][_context_key(ctx, observations[0], True)] = {"updates": 1,
            "stage": "baseline" if ctx["transition_mode"] == "disabled" else "conditional",
            "endpoint_id": ctx["endpoint_id"], "endpoint_name": ctx["endpoint_name"]}
    return coverage


def predict(model, observations, coverage, **kwargs):
    return predict_joint_patient(model, observations, coverage=coverage, **kwargs)


def declaration(endpoint="pCR"):
    return {"endpoint_name": endpoint, "endpoint_type": "pCR", "endpoint_reviewed": True,
        "endpoint_review_evidence": "synthetic reviewer declaration, not verified",
        "same_endpoint": True, "same_clinical_setting": True,
        "clinical_setting": "synthetic neoadjuvant scenario", "time_window_scope": "same prespecified surgery window"}


def candidates():
    return [{"condition_name": name, "transition_mode": "drug"} for name in ("drug_a", "drug_b")]


def compare(model, observations, coverage, **kwargs):
    return compare_candidate_conditions(model, observations, coverage=coverage, endpoint_name="pCR",
        candidates=candidates(), comparability_declaration=declaration(), **kwargs)


def test_no_untrained_heads_exposed(model):
    result = predict(model, [obs(model)], _empty_coverage(model), endpoint_name="pCR",
                     transition_mode="drug", condition_name="drug_a")
    assert result["baseline_domains"][0]["status"] == "unavailable"
    assert "domain_ids" not in result["baseline_domains"][0]
    assert "values" not in result["anchored_post_expression"][0]
    assert result["post_expression_distribution"]["status"] == "unavailable"
    assert "probability" not in result["response"]
    for name in ("composition", "named_region_state", "geometry", "uncertainty"):
        assert result[name]["status"] == "unavailable"
    assert "expression_std" not in json.dumps(result)
    assert "type_logits" not in json.dumps(result)


def test_baseline_c_is_not_conditional_pcr_fallback(model):
    observations = [obs(model)]
    cov = ledger(model, observations, c=[context(model, "disabled", None)])
    for mode in ("drug", "cohort"):
        conditional = predict(model, observations, cov, endpoint_name="pCR", transition_mode=mode, condition_name="drug_a")
        assert conditional["response"]["status"] == "unavailable"
        assert "baseline_response" not in conditional and "probability" not in conditional["response"]
    baseline = predict(model, observations, cov, endpoint_name="pCR")
    assert baseline["response"]["status"] == "available"
    assert baseline["response"]["stage"] == "baseline"
    assert baseline["response"]["calibrated"] is False
    assert predict(model, observations, cov)["response"]["status"] == "unavailable"
    comparison = compare(model, observations, cov)
    assert comparison["status"] == "unavailable" and "ranking" not in comparison


def test_hcc_endpoint_is_preserved_not_relabelled(model):
    observations = [obs(model)]
    cov = ledger(model, observations, c=[context(model, "disabled", None, "HCC_response")])
    result = predict(model, observations, cov, endpoint_name="HCC_response")
    assert result["response"]["endpoint_name"] == "HCC_response"
    assert result["response"]["status"] == "available"
    assert predict(model, observations, cov, endpoint_name="pCR")["response"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="explicit pCR"):
        compare_candidate_conditions(model, observations, coverage=cov, endpoint_name="HCC_response",
            candidates=candidates(), comparability_declaration=declaration("HCC_response"))


@pytest.mark.parametrize("kwargs", [
    {"endpoint_name": "fake_pCR"}, {"transition_mode": "drug", "condition_name": "unknown"},
    {"transition_mode": "drug"}, {"condition_name": "drug_a"}, {"transition_mode": "regimen"},
])
def test_unknown_endpoints_conditions_and_modes_rejected(model, kwargs):
    with pytest.raises(ValueError):
        predict(model, [obs(model)], _empty_coverage(model), **kwargs)


@pytest.mark.parametrize("mutation", ["patient", "sample", "record", "phase", "targets", "target_masks", "label", "unknown_patient", "condition_id", "endpoint_id", "unit_id"])
def test_invalid_baseline_or_identity_rejected(model, mutation):
    first, second = obs(model), obs(model, "base2")
    if mutation == "patient":
        second["patient_key"] = "another-patient"
        second["block"].patient_id = "another-patient"
    elif mutation == "sample":
        second["sample_id"] = first["sample_id"]
        second["block"].sample_id = first["sample_id"]
    elif mutation == "record":
        second["record_id"] = first["record_id"]
    elif mutation == "phase":
        second["phase"] = second["block"].metadata["input_phase"] = "post"
    elif mutation == "targets":
        second["block"].targets["response"] = torch.tensor(1.)
    elif mutation == "target_masks":
        second["block"].target_masks["response"] = False
    elif mutation == "label":
        second["response"] = 1
    elif mutation == "unknown_patient":
        second["patient_key"] = second["block"].patient_id = "unknown"
    else:
        setattr(second["block"], mutation, 1)
    with pytest.raises(ValueError):
        predict(model, [first, second], _empty_coverage(model))


@pytest.mark.parametrize("mutation", ["hash", "keys", "vocab", "model_vocab", "finite", "dtype", "coverage_hash", "negative_count", "bad_feature", "bool_count"])
def test_strict_registry_vocab_finite_contract(model, mutation):
    observations = [obs(model)]
    cov = ledger(model, observations, a=observations)
    b = observations[0]["block"]
    if mutation == "hash":
        b.metadata["registry_sha256"] = "bad"
    elif mutation == "keys":
        b.metadata["selected_canonical_keys"].reverse()
    elif mutation == "vocab":
        b.metadata["condition_names"].reverse()
    elif mutation == "model_vocab":
        model.virtual.condition_names = tuple(reversed(model.virtual.condition_names))
    elif mutation == "finite":
        b.x[0, 0] = float("nan")
        b.feature_mask[0, 0] = False
    elif mutation == "dtype":
        b.x = b.x.double()
    elif mutation == "coverage_hash":
        cov["registry_sha256"] = "bad"
    else:
        counts = next(iter(cov["A"].values()))["target_counts"]
        counts["99" if mutation == "bad_feature" else "0"] = True if mutation == "bool_count" else -1
    with pytest.raises(ValueError):
        predict(model, observations, cov)


def test_a_requires_spatial_route_and_all_observed_features(model):
    spatial, nonspatial = obs(model), obs(model, "no-pos", spatial=False)
    cov = ledger(model, [spatial], a=[nonspatial])
    assert predict(model, [spatial], cov)["baseline_domains"][0]["status"] == "unavailable"
    cov = ledger(model, [spatial], a=[spatial], ids=(0,))
    assert predict(model, [spatial], cov)["baseline_domains"][0]["status"] == "unavailable"
    cov = ledger(model, [spatial], a=[spatial])
    domain = predict(model, [spatial], cov)["baseline_domains"][0]
    assert domain["status"] == "available"
    assert len(domain["domain_ids"]) == spatial["block"].x.shape[0]
    assert domain["domain_semantics"] == "research_latent_slots_not_pathology_labels"
    assert "baseline_anchor" in domain
    assert predict(model, [nonspatial], cov)["baseline_domains"][0]["status"] == "unavailable"


def test_b_masked_features_and_distribution_without_coordinates(model):
    first = obs(model, spatial=False, ids=(0, 1))
    second = obs(model, "base2", spatial=False, ids=(1, 2, 3))
    first["block"].feature_mask[0, 1] = False
    second["block"].feature_mask[:, 1] = False
    observations = [first, second]
    cov = ledger(model, observations, b=[context(model)], ids=(1, 2))
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a")
    rows = result["anchored_post_expression"]
    assert rows[0]["mask"] == [[False, False], [False, True], [False, True], [False, True]]
    assert rows[0]["values"][0] == [None, None]
    assert all(row[0] is None for row in rows[0]["values"])
    assert all(row[1:] == [None, None] for row in rows[1]["values"])
    assert rows[0]["baseline_anchor"]["status"] == "unavailable"
    assert result["baseline_domains"][0]["status"] == "unavailable"
    group = result["post_expression_distribution"]["groups"][0]
    assert group["counts"] == [0, 7, 0, 0]
    values = [r[1] for r in rows[0]["values"] if r[1] is not None] + [r[0] for r in rows[1]["values"]]
    assert group["mean"][1] == pytest.approx(np.mean(values))
    assert group["variance"][1] == pytest.approx(np.var(values))
    assert group["variance"][0] is None
    assert "expression_std" not in json.dumps(result)
    assert rows[0]["variance_supervised_features"] == [False, False]


def test_b_does_not_cross_context_or_observation_unit(model):
    first, second = obs(model), obs(model, "spot", unit="spot")
    cov = ledger(model, [first], b=[context(model)])
    result = predict(model, [first, second], cov, transition_mode="drug", condition_name="drug_a")
    assert result["anchored_post_expression"][0]["status"] == "available"
    assert result["anchored_post_expression"][1]["status"] == "unavailable"
    for mode, name in (("cohort", "drug_a"), ("drug", "drug_b")):
        result = predict(model, [first], cov, transition_mode=mode, condition_name=name)
        assert result["anchored_post_expression"][0]["status"] == "unavailable"


def test_non_ascii_loader_context_and_c_stage(model):
    observations = [obs(model)]
    ctx = context(model, "drug", "药物丙")
    cov = ledger(model, observations, c=[ctx])
    result = predict(model, observations, cov, transition_mode="drug", condition_name="药物丙", endpoint_name="pCR")
    assert result["context"]["context_key"] == ctx["context_key"]
    assert result["response"]["status"] == "available"
    next(iter(cov["C"].values()))["stage"] = "baseline"
    result = predict(model, observations, cov, transition_mode="drug", condition_name="药物丙", endpoint_name="pCR")
    assert result["response"]["status"] == "unavailable"


def test_fabricated_custom_context_cannot_be_selected(model):
    observations = [obs(model)]
    ctx = context(model)
    ctx["context_key"] = "custom-forged-context"
    cov = ledger(model, observations, b=[ctx], c=[ctx])
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
    assert result["response"]["status"] == "unavailable"
    assert result["anchored_post_expression"][0]["status"] == "unavailable"
    with pytest.raises(TypeError):
        predict(model, observations, cov, context_key="custom-forged-context")


def test_read_only_deterministic_eval_cpu_and_inference_mode(model, monkeypatch):
    observations = [obs(model), obs(model, "base2")]
    cov = ledger(model, observations, a=observations, b=[context(model)], c=[context(model)])
    model.train()
    model.core.heads.eval()  # mixed child modes must be restored too
    modes = [m.training for m in model.modules()]
    state = copy.deepcopy(model.state_dict())
    model.reconstruction_head.weight.grad = torch.ones_like(model.reconstruction_head.weight)
    grad = model.reconstruction_head.weight.grad.clone()
    before_cov, before_obs = copy.deepcopy(cov), copy.deepcopy(observations)
    rng, pyrng, nprng = torch.random.get_rng_state().clone(), random.getstate(), np.random.get_state()
    core_id, virtual_id = id(model.core), id(model.virtual)
    original = model.forward_context
    def checked(*args, **kwargs):
        assert not model.training and torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        assert all(p.device.type == "cpu" for p in model.parameters())
        return original(*args, **kwargs)
    monkeypatch.setattr(model, "forward_context", checked)
    def no_io(*args, **kwargs):
        raise AssertionError("inference must not open files")
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", no_io)
        first = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
        second = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
    assert first == second and cov == before_cov
    assert [m.training for m in model.modules()] == modes
    assert torch.equal(rng, torch.random.get_rng_state()) and pyrng == random.getstate()
    current = np.random.get_state()
    assert nprng[0] == current[0] and np.array_equal(nprng[1], current[1]) and nprng[2:] == current[2:]
    assert (core_id, virtual_id) == (id(model.core), id(model.virtual))
    assert model.core is model.virtual.core
    assert torch.equal(grad, model.reconstruction_head.weight.grad)
    for key, value in model.state_dict().items():
        assert torch.equal(state[key], value) if isinstance(value, torch.Tensor) else state[key] == value
    for before, after in zip(before_obs, observations):
        assert before["block"].metadata == after["block"].metadata
        assert torch.equal(before["block"].x, after["block"].x)
        assert after["block"].targets == after["block"].target_masks == {}


def test_exception_restores_modes_and_rng(model, monkeypatch):
    model.train()
    modes = [m.training for m in model.modules()]
    rng = torch.random.get_rng_state().clone()
    def fail(*args, **kwargs):
        torch.rand(7)
        raise RuntimeError("synthetic forward failure")
    monkeypatch.setattr(model, "forward_context", fail)
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        predict(model, [obs(model)], _empty_coverage(model))
    assert modes == [m.training for m in model.modules()]
    assert torch.equal(rng, torch.random.get_rng_state())


def preprocessing(model):
    return {"version": "train_feature_standardized_v1", "keys": list(model.registry.keys),
        "means": [10., 20., 30., 40.], "scales": [2., 3., 4., 5.], "source_transforms": ["source_log1p_adapter"]}


def test_inverse_frozen_adapter_scale_not_raw_counts(model):
    observations = [obs(model)]
    cov = ledger(model, observations, b=[context(model)])
    prep = preprocessing(model)
    before = copy.deepcopy(prep)
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", preprocessing=prep)
    assert prep == before
    row = result["anchored_post_expression"][0]
    assert row["adapter_scale"]["values"][0][1] == pytest.approx(row["values"][0][1] * 3 + 20)
    assert row["adapter_scale"]["baseline_values"][0][1] == pytest.approx(row["baseline_values"][0][1] * 3 + 20)
    dist = result["post_expression_distribution"]
    assert dist["adapter_scale"]["groups"][0]["variance"][1] == pytest.approx(dist["groups"][0]["variance"][1] * 9)
    assert "not_raw_counts" in row["adapter_scale"]["semantics"]


@pytest.mark.parametrize("field,value", [("keys", ["RNA:bad"] * 4), ("means", [0.]), ("means", [float("nan")] * 4),
    ("scales", [0.] * 4), ("scales", [-1.] * 4), ("scales", [float("inf")] * 4)])
def test_bad_preprocessing_rejected(model, field, value):
    prep = preprocessing(model)
    prep[field] = value
    with pytest.raises(ValueError, match="preprocessing"):
        predict(model, [obs(model)], _empty_coverage(model), preprocessing=prep)


def test_preprocessing_fingerprint_mismatch_rejected(model):
    observation = obs(model)
    observation["block"].metadata["preprocessing_sha256"] = "wrong"
    with pytest.raises(ValueError, match="preprocessing_sha256"):
        predict(model, [observation], _empty_coverage(model), preprocessing=preprocessing(model))


def test_comparison_requires_every_conditional_c_candidate(model):
    observations = [obs(model)]
    cov = ledger(model, observations, c=[context(model)])
    result = compare(model, observations, cov)
    assert result["status"] == "unavailable"
    assert [r["status"] for r in result["candidates"]] == ["available", "unavailable"]
    assert "ranking" not in result and "highest_model_probability" not in result
    assert all("probability" not in r for r in result["candidates"])
    assert result["comparability_status"] == "caller_declared_not_verified"


def test_supported_comparison_one_endpoint_same_baseline_and_no_mutation(model):
    observations = [obs(model), obs(model, "base2")]
    cov = ledger(model, observations, c=[context(model), context(model, name="drug_b")])
    state = copy.deepcopy(model.state_dict())
    previous_cov = copy.deepcopy(cov)
    rng = torch.random.get_rng_state().clone()
    result = compare(model, observations, cov)
    assert result["status"] == "available"
    assert result["ranking_metric"] == "highest_model_probability"
    assert result["baseline_record_ids"] == ["base1", "base2"]
    assert {r["endpoint_name"] for r in result["ranking"]} == {"pCR"}
    assert result["highest_model_probability"]["probability"] == max(r["probability"] for r in result["candidates"])
    assert all(r["calibrated"] is False for r in result["candidates"])
    assert cov == previous_cov and torch.equal(rng, torch.random.get_rng_state())
    for key, value in model.state_dict().items():
        assert torch.equal(state[key], value) if isinstance(value, torch.Tensor) else state[key] == value


@pytest.mark.parametrize("field", ["endpoint_name", "endpoint_type", "endpoint_reviewed", "same_endpoint", "same_clinical_setting", "endpoint_review_evidence", "clinical_setting", "time_window_scope"])
def test_missing_or_unreviewed_comparability_refused(model, field):
    dec = declaration()
    del dec[field]
    with pytest.raises(ValueError):
        compare_candidate_conditions(model, [obs(model)], coverage=_empty_coverage(model), endpoint_name="pCR",
            candidates=candidates(), comparability_declaration=dec)


def test_comparison_unknown_condition_and_candidate_labels_rejected(model):
    for candidate in ({"condition_name": "unknown", "transition_mode": "drug"},
                      {"condition_name": "drug_a", "transition_mode": "drug", "response": 1}):
        with pytest.raises(ValueError):
            compare_candidate_conditions(model, [obs(model)], coverage=_empty_coverage(model), endpoint_name="pCR",
                candidates=[candidate], comparability_declaration=declaration())


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_zero_updates_cannot_authorize_heads(model, task):
    observations = [obs(model)]
    cov = ledger(model, observations, a=observations, b=[context(model)], c=[context(model)])
    for entry in cov[task].values():
        entry["updates"] = 0
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
    target = {"A": result["baseline_domains"][0], "B": result["anchored_post_expression"][0], "C": result["response"]}[task]
    assert target["status"] == "unavailable"


def test_actual_forward_stage_cannot_fall_back_to_baseline(model, monkeypatch):
    observations = [obs(model)]
    cov = ledger(model, observations, c=[context(model)])
    original = model.forward_context
    def wrong_stage(blocks, **kwargs):
        return original(blocks, condition_id=-1, transition_mode="disabled", endpoint_id=kwargs["endpoint_id"])
    monkeypatch.setattr(model, "forward_context", wrong_stage)
    with pytest.raises(RuntimeError, match="baseline fallback forbidden"):
        predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
    assert model.training


def test_nonfinite_forward_never_serializes_probability(model, monkeypatch):
    observations = [obs(model)]
    cov = ledger(model, observations, c=[context(model)])
    original = model.forward_context
    def nonfinite(*args, **kwargs):
        output = original(*args, **kwargs)
        output["response_logit"] = torch.tensor(float("nan"))
        return output
    monkeypatch.setattr(model, "forward_context", nonfinite)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
    assert model.training


def test_non_cpu_inputs_rejected_without_device_transfer(model):
    observation = obs(model)
    observation["block"].x = observation["block"].x.to("meta")
    with pytest.raises(ValueError, match="CPU"):
        predict(model, [observation], _empty_coverage(model))
    assert next(model.parameters()).device.type == "cpu"


def test_single_anchor_mean_is_available_but_variance_is_not(model):
    observations = [obs(model, spatial=False, n=1)]
    cov = ledger(model, observations, b=[context(model)])
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a")
    group = result["post_expression_distribution"]["groups"][0]
    assert group["mean_mask"] == [True, True, True]
    assert group["variance"] == [None, None, None]
    assert group["variance_mask"] == [False, False, False]


def test_distribution_never_pools_different_observation_units(model):
    observations = [obs(model), obs(model, "spot-sample", unit="spot")]
    cov = ledger(model, observations, b=[context(model)])
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a")
    groups = result["post_expression_distribution"]["groups"]
    assert {g["unit"] for g in groups} == {"cell", "spot"}
    assert all(g["counts"] == [4, 4, 4] for g in groups)


def test_c_stage_endpoint_fields_are_checked_even_with_matching_key(model):
    observations = [obs(model)]
    cov = ledger(model, observations, c=[context(model)])
    entry = next(iter(cov["C"].values()))
    entry["endpoint_id"], entry["endpoint_name"] = 1, "HCC_response"
    result = predict(model, observations, cov, transition_mode="drug", condition_name="drug_a", endpoint_name="pCR")
    assert result["response"]["status"] == "unavailable"
    assert "probability" not in result["response"]


# Actual STAIGNet source, synthetic graph/source contract; NOT full native integration.
# Importing these fixtures does not execute any of test_joint_staig's training tests.
from test_joint_staig import contracts as staig_contracts, enabled as enabled_staig, mark_fixture_fitted


@pytest.fixture
def staig_model(staig_contracts):
    return enabled_staig()


def staig_observation(model, rid='fusion-baseline', **kwargs):
    observation = obs(model, rid, **kwargs)
    observation['block'].metadata.update(staig_preprocessing_sha256='a' * 64,
        staig_source_feature_keys=['synthetic-original-' + str(i) for i in observation['block'].feature_ids.tolist()])
    return observation


def test_bc_only_explicit_actual_mode(model):
    result = predict(model, [obs(model)], _empty_coverage(model))
    assert result['staig_fusion']['configured'] is False
    assert result['staig_fusion']['actual_mode'] == 'bc_only'
    assert result['staig_fusion']['used_block_count'] == 0
    assert result['staig_fusion']['blocks'][0]['reason'] == 'adapter_not_configured'


def test_staig_inference_routes_through_adapter_and_shared_context(staig_model, monkeypatch):
    model = staig_model
    observations = [staig_observation(model), staig_observation(model, 'expression-only', spatial=False)]
    mark_fixture_fitted(model, observations[0])  # fabricated fixture, not actual pretraining
    model.staig_adapter.projection_consumed_steps = 1  # fabricated fixture, not optimizer work
    cov = ledger(model, observations, a=observations, b=[context(model)], c=[context(model)])
    seen_adapter, seen_context = [], []
    original_adapter = model.staig_adapter.context
    original_patient = model.virtual.forward_patient
    def capture_adapter(block, registry, **kwargs):
        seen_adapter.append(block.sample_id)
        return original_adapter(block, registry, **kwargs)
    def capture_patient(blocks, **kwargs):
        seen_context.extend(kwargs['unit_contexts'])
        return original_patient(blocks, **kwargs)
    monkeypatch.setattr(model.staig_adapter, 'context', capture_adapter)
    monkeypatch.setattr(model.virtual, 'forward_patient', capture_patient)
    before = copy.deepcopy(model.state_dict())
    rng, pyrng, nprng = torch.random.get_rng_state().clone(), random.getstate(), np.random.get_state()
    modes = [module.training for module in model.modules()]
    result = predict(model, observations, cov, endpoint_name='pCR', transition_mode='drug', condition_name='drug_a')
    assert seen_adapter == ['fusion-baseline', 'expression-only']
    assert seen_context[0] is not None and seen_context[1] is None
    fusion = result['staig_fusion']
    assert fusion['configured'] and fusion['actual_mode'] == 'mixed_fused_and_bc_fallback'
    assert fusion['used_block_count'] == 1
    assert fusion['blocks'][0]['status'] == 'fused' and fusion['blocks'][0]['projection_status'] == 'trained'
    assert fusion['blocks'][1]['reason'] == 'no_coordinates'
    assert result['response']['status'] == 'available'
    assert result['anchored_post_expression'][0]['status'] == 'available'
    assert result['anchored_post_expression'][1]['status'] == 'available'
    assert modes == [module.training for module in model.modules()]
    assert torch.equal(rng, torch.random.get_rng_state()) and pyrng == random.getstate()
    current = np.random.get_state()
    assert nprng[0] == current[0] and np.array_equal(nprng[1], current[1]) and nprng[2:] == current[2:]
    for key, value in model.state_dict().items():
        assert torch.equal(before[key], value) if isinstance(value, torch.Tensor) else before[key] == value
    assert model.core is model.virtual.core


def test_untrained_fused_projection_withholds_all_dependent_outputs(staig_model):
    model = staig_model
    observations = [staig_observation(model), staig_observation(model, 'bc-fallback', spatial=False)]
    mark_fixture_fitted(model, observations[0])
    assert model.staig_adapter.projection_consumed_steps == 0
    cov = ledger(model, observations, a=observations, b=[context(model)], c=[context(model)])
    result = predict(model, observations, cov, endpoint_name='pCR', transition_mode='drug', condition_name='drug_a')
    assert result['staig_fusion']['blocks'][0]['projection_status'] == 'untrained'
    assert result['baseline_domains'][0]['status'] == 'unavailable'
    assert 'untrained' in result['baseline_domains'][0]['reason']
    assert 'domain_ids' not in result['baseline_domains'][0]
    assert result['anchored_post_expression'][0]['status'] == 'unavailable'
    assert 'values' not in result['anchored_post_expression'][0]
    assert result['anchored_post_expression'][1]['status'] == 'available'  # legitimate BC-only block
    assert result['response']['status'] == 'unavailable' and 'probability' not in result['response']
    assert result['post_expression_distribution']['status'] == 'unavailable'
    assert result['post_expression_distribution']['groups'] == []  # cannot silently omit affected block
    assert 'baseline_response' not in result


def test_untrained_fused_projection_never_ranks_candidates(staig_model):
    model = staig_model
    observations = [staig_observation(model)]
    mark_fixture_fitted(model, observations[0])
    cov = ledger(model, observations, c=[context(model), context(model, name='drug_b')])
    result = compare(model, observations, cov)
    assert result['status'] == 'unavailable' and 'ranking' not in result and 'highest_model_probability' not in result
    assert len(result['candidates']) == 2
    assert all(row['status'] == 'unavailable' and 'probability' not in row for row in result['candidates'])
    assert all(row['staig_fusion']['blocks'][0]['projection_status'] == 'untrained' for row in result['candidates'])


def test_configured_adapter_without_source_ids_reports_bc_fallback(staig_model):
    model = staig_model
    observation = staig_observation(model)
    del observation['block'].metadata['staig_source_feature_keys']
    cov = ledger(model, [observation], c=[context(model, 'disabled', None)])
    result = predict(model, [observation], cov, endpoint_name='pCR')
    assert result['staig_fusion']['configured'] and result['staig_fusion']['actual_mode'] == 'bc_fallback'
    assert result['staig_fusion']['blocks'][0]['reason'] == 'nonunique_or_missing_source_feature_keys'
    assert result['response']['status'] == 'available'
    assert any('fallback' in warning for warning in result['warnings'])


def test_configured_adapter_missing_execution_status_fails_closed(staig_model, monkeypatch):
    model = staig_model
    original = model.forward_context
    def omit_status(*args, **kwargs):
        result = original(*args, **kwargs)
        result.pop('staig_fusion')
        return result
    monkeypatch.setattr(model, 'forward_context', omit_status)
    with pytest.raises(RuntimeError, match='one actual fusion status'):
        predict(model, [staig_observation(model)], _empty_coverage(model))


def test_optional_dependencies_cannot_change_python_numpy_rng(model, monkeypatch):
    original = model.forward_context
    pyrng, nprng = random.getstate(), np.random.get_state()
    def consuming(*args, **kwargs):
        random.random()
        np.random.random(4)
        return original(*args, **kwargs)
    monkeypatch.setattr(model, 'forward_context', consuming)
    predict(model, [obs(model)], _empty_coverage(model))
    assert pyrng == random.getstate()
    current = np.random.get_state()
    assert nprng[0] == current[0] and np.array_equal(nprng[1], current[1]) and nprng[2:] == current[2:]
