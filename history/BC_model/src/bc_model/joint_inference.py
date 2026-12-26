"""Coverage-gated, CPU-only joint inference on already-loaded baseline blocks.

No files, fitting, optimizer, checkpoint loading, labels, or clinical decisions.
Coverage is a caller-supplied consumed-supervision ledger, not authentication.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import random
import re

import numpy as np
import torch

from .joint_model import JointBCModel
from .joint_training import SCALE, _a_key, _context_key
from .schemas import ObservationBlock

__all__ = ["predict_joint_patient", "compare_candidate_conditions"]

_WARNINGS = [
    "Research only: uncalibrated model probabilities, not clinical advice or prescriptions.",
    "Coverage is caller-declared consumed supervision, not independent verification or validation.",
    "Registry compatibility permits computation, not cross-platform clinical support; input/source/modality shifts remain possible.",
    "Patient identity, baseline provenance, source transforms and comparability are caller-declared, not verified.",
    "Baseline coordinates are baseline anchors only, not measured post-treatment geometry or migration.",
    "Domains are research latent slots, not named regions or pathology labels.",
]
_LABEL_FIELDS = {"response", "label", "labels", "y", "y_true", "targets", "target_masks", "outcome", "outcomes"}


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(field + " must be nonempty trimmed text")
    return value


def _positive(value):
    return type(value) is int and value > 0


def _unavailable(reason, **fields):
    return {"status": "unavailable", "reason": reason, **fields}


def _finite_cpu(value, field):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(field + " must be on CPU; inference never moves the model")
        if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
            raise ValueError(field + " must be finite, including masked values")
    elif isinstance(value, dict):
        for key, child in value.items():
            _finite_cpu(child, field + "." + str(key))
    elif isinstance(value, (tuple, list)):
        for child in value:
            _finite_cpu(child, field)


def _context(model, mode, name, endpoint):
    if mode not in ("disabled", "cohort", "drug"):
        raise ValueError("transition_mode must be disabled/cohort/drug")
    names = model.virtual.condition_names
    endpoints = model.virtual.response_endpoint_names
    if names is None or endpoints is None:
        raise ValueError("fixed condition and endpoint vocabularies are required")
    if mode == "disabled" and name is not None:
        raise ValueError("disabled mode cannot assert a condition")
    if name is not None:
        _text(name, "condition_name")
        if name not in names or name == "__no_trained_condition__":
            raise ValueError("condition_name is absent from the trained vocabulary")
    if mode == "drug" and name is None:
        raise ValueError("drug mode requires a known condition_name")
    if endpoint is not None:
        _text(endpoint, "endpoint_name")
        if endpoint not in endpoints or endpoint == "__no_supervised_endpoint__":
            raise ValueError("endpoint_name is absent from the trained vocabulary")
    # Exactly joint_data.load's construction, including default ensure_ascii=True.
    return {"context_key": json.dumps([mode, name], separators=(",", ":")),
            "transition_mode": mode, "condition_name": name,
            "condition_id": -1 if name is None else names.index(name),
            "endpoint_name": endpoint,
            "endpoint_id": 0 if endpoint is None else endpoints.index(endpoint)}


def _validate(model, observations, coverage):
    if not isinstance(model, JointBCModel):
        raise TypeError("model must be JointBCModel")
    model.virtual._config_unchanged()
    contract = model.get_extra_state()
    if (contract["virtual_contract"] != model.virtual.get_extra_state() or
            contract["registry"]["sha256"] != model.registry.sha256 or
            contract["registry"]["keys"] != list(model.registry.keys) or
            model.core.registry is not model.registry or
            model.config.feature_registry_sha256 != model.registry.sha256):
        raise ValueError("model registry/vocabulary differs from its frozen semantic contract")
    for name, value in list(model.named_parameters()) + list(model.named_buffers()):
        _finite_cpu(value, "model." + name)
    if (not isinstance(coverage, dict) or coverage.get("format") != "bc-joint-coverage-v1" or
            coverage.get("registry_sha256") != model.registry.sha256 or
            any(not isinstance(coverage.get(task), dict) for task in ("A", "B", "C"))):
        raise ValueError("coverage must be a joint ledger bound to the same registry")
    if type(coverage.get("successful_optimizer_steps")) is not int or coverage["successful_optimizer_steps"] < 0:
        raise ValueError("coverage successful_optimizer_steps must be a nonnegative integer")
    for task in ("A", "B", "C"):
        for key, entry in coverage[task].items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                raise ValueError("invalid coverage entry")
            if type(entry.get("updates")) is not int or entry["updates"] < 0:
                raise ValueError("coverage updates must be a nonnegative integer")
            fields = ("target_counts",) if task == "A" else (("mean_feature_counts", "variance_feature_counts") if task == "B" else ())
            for field in fields:
                counts = entry.get(field)
                if not isinstance(counts, dict):
                    raise ValueError("coverage feature counts must be a mapping")
                for fid, count in counts.items():
                    if (not isinstance(fid, str) or not fid.isdecimal() or str(int(fid)) != fid or
                            not 0 <= int(fid) < model.registry.n_features or type(count) is not int or count < 0):
                        raise ValueError("coverage feature IDs/counts must match registry")
    if not isinstance(observations, list) or not observations:
        raise ValueError("observations must be a nonempty joint_data loaded observation list")
    seen = set()
    for obs in observations:
        if not isinstance(obs, dict):
            raise ValueError("observation must be a mapping")
        if _LABEL_FIELDS & set(obs):
            raise ValueError("inference observations must not contain labels or targets")
        for field in ("record_id", "source_id", "patient_key", "sample_id", "modality", "unit"):
            _text(obs.get(field), field)
        if obs["record_id"] in seen:
            raise ValueError("duplicate observation record_id")
        seen.add(obs["record_id"])
        if obs.get("phase") != "baseline":
            raise ValueError("all observations must be baseline")
        if obs.get("metric_scale") != SCALE:
            raise ValueError("observations must already use the frozen training scale; inference does not fit or standardize")
        block = obs.get("block")
        if not isinstance(block, ObservationBlock):
            raise ValueError("loaded observation requires ObservationBlock")
        if not isinstance(block.targets, dict) or not isinstance(block.target_masks, dict) or block.targets or block.target_masks:
            raise ValueError("block targets and target_masks must be empty")
        if not isinstance(block.metadata, dict) or _LABEL_FIELDS & set(block.metadata):
            raise ValueError("block metadata must be a label-free mapping")
        if (block.metadata.get("input_phase") != "baseline" or
                block.metadata.get("spatial_unit") != obs["unit"] or block.modality != obs["modality"] or
                block.patient_id != obs["patient_key"] or block.sample_id != obs["sample_id"]):
            raise ValueError("observation phase/unit/modality/identity differs from block")
        if obs["unit"] not in ("cell", "spot", "roi", "aoi", "fov") or block.unit_id != {"cell": 0, "spot": 1, "roi": 2, "aoi": 3, "fov": 4}[obs["unit"]]:
            raise ValueError("unit must match the joint_data unit ID contract")
        # Loaded blocks are neutral. All treatment/endpoint selection belongs to this API.
        if block.transition_mode != "disabled" or block.condition_id != -1 or block.endpoint_id != 0:
            raise ValueError("loaded block must have neutral condition/endpoint IDs")
        for field in ("pi_prior", "pi_valid", "pi_confidence", "lr_prior", "lr_valid", "u", "regimen", "target_area"):
            if getattr(block, field) is not None:
                raise ValueError("inference accepts loaded joint_data blocks without extra priors: " + field)
        if block.horizon_known or block.horizon != 0 or block.density_enabled:
            raise ValueError("loaded block must not carry horizon or density assumptions")
        for field in block.__dataclass_fields__:
            _finite_cpu(getattr(block, field), "block." + field)
        block.validate(model.config)
        model.virtual._baseline_required(block)
        model.virtual._input_dtype_required(block)
        model.virtual._type_vocabulary_required(block)
        meta = block.metadata
        if (meta.get("feature_index_scope") != "frozen_train_registry" or
                meta.get("registry_sha256") != model.registry.sha256 or
                meta.get("registry_n_features") != model.registry.n_features or
                not isinstance(meta.get("selected_canonical_keys"), (list, tuple)) or
                model.registry.encode(meta["selected_canonical_keys"]) != block.feature_ids.tolist()):
            raise ValueError("observation registry/feature IDs differ from model")
    model.virtual._patient_ids_required([obs["block"] for obs in observations])


def _preprocessing(model, observations, preprocessing):
    if preprocessing is None:
        return None
    if not isinstance(preprocessing, dict) or preprocessing.get("version") != SCALE:
        raise ValueError("preprocessing requires the joint_data frozen version")
    if preprocessing.get("keys") != list(model.registry.keys):
        raise ValueError("preprocessing keys must exactly match registry order")
    for field in ("means", "scales"):
        values = preprocessing.get(field)
        if (not isinstance(values, (list, tuple)) or len(values) != model.registry.n_features or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError("preprocessing " + field + " must be finite and registry-length")
    if any(s <= 0 for s in preprocessing["scales"]):
        raise ValueError("preprocessing scales must be positive")
    transforms = preprocessing.get("source_transforms")
    if not isinstance(transforms, list) or not transforms or any(not isinstance(t, str) or not t.strip() for t in transforms):
        raise ValueError("preprocessing must declare source_transforms (adapter scales, not raw counts)")
    digest = hashlib.sha256(json.dumps(preprocessing, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    for obs in observations:
        meta = obs["block"].metadata
        if meta.get("value_transform") not in transforms:
            raise ValueError("baseline adapter scale is absent from preprocessing source_transforms")
        if meta.get("preprocessing_sha256") is not None and meta["preprocessing_sha256"] != digest:
            raise ValueError("preprocessing differs from baseline preprocessing_sha256")
    return preprocessing


@contextmanager
def _inference(model):
    modes = [(module, module.training) for module in model.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        # Optional native graph dependencies must not alter caller RNG either.
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            model.eval()
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        for module, training in modes:
            module.training = training


def _fusion_status(model, observations, output):
    """Serialize actual per-block use, never infer use from a configured mode."""
    configured = getattr(model, "staig_adapter", None) is not None
    rows = output.get("staig_fusion")
    if not configured:
        if rows is not None:
            raise RuntimeError("BC-only model unexpectedly returned STAIG fusion claims")
        rows = [{"status": "not_fused", "reason": "adapter_not_configured"} for _ in observations]
    if not isinstance(rows, list) or len(rows) != len(observations):
        raise RuntimeError("configured STAIG must return one actual fusion status per block")
    cleaned = []
    for observation, row in zip(observations, rows):
        if not isinstance(row, dict) or row.get("status") not in ("fused", "not_fused"):
            raise RuntimeError("invalid actual STAIG fusion status")
        item = {"record_id": observation["record_id"], "source_id": observation["source_id"], "status": row["status"]}
        if row["status"] == "not_fused":
            item["reason"] = _text(row.get("reason"), "fusion fallback reason")
        else:
            if row.get("projection_status") not in ("trained", "untrained"):
                raise RuntimeError("fused output requires explicit projection training status")
            names = row.get("feature_names")
            if not isinstance(names, list) or not names or not set(names) <= set(model.registry.keys):
                raise RuntimeError("fused feature_names must match model registry")
            item.update(projection_status=row["projection_status"], feature_names=list(names),
                        unit_ids_sha256=_text(row.get("unit_ids_sha256"), "fused unit_ids_sha256"))
        cleaned.append(item)
    used = sum(row["status"] == "fused" for row in cleaned)
    mode = ("bc_only" if not configured else "bc_fallback" if used == 0 else
            "staig_fused" if used == len(cleaned) else "mixed_fused_and_bc_fallback")
    return {"configured": configured, "actual_mode": mode, "used_block_count": used,
            "total_blocks": len(cleaned), "blocks": cleaned,
            "notice": "Actual execution status only; configured/training mode is not proof of fusion use or validation."}


def _entry(coverage, task, key):
    entry = coverage[task].get(key, {})
    return entry if _positive(coverage["successful_optimizer_steps"]) and _positive(entry.get("updates")) else {}


def _response_support(coverage, context, obs):
    if context["endpoint_name"] is None:
        return False, "endpoint_name was not explicitly requested", None
    key = _context_key(context, obs, clinical=True)
    entry = _entry(coverage, "C", key)
    stage = "baseline" if context["transition_mode"] == "disabled" else "conditional"
    if not entry:
        return False, "no consumed C supervision for exact context/mode/condition/endpoint; baseline fallback forbidden", key
    if (entry.get("stage") != stage or type(entry.get("endpoint_id")) is not int or
            entry["endpoint_id"] != context["endpoint_id"] or entry.get("endpoint_name") != context["endpoint_name"]):
        return False, "C ledger stage/endpoint does not match requested response", key
    return True, None, key


def _masked(values, mask):
    # None is deliberately used instead of an apparent zero prediction.
    return [[float(v) if yes else None for v, yes in zip(row, valid)]
            for row, valid in zip(values.tolist(), mask.tolist())]


def _identity(obs):
    block = obs["block"]
    return {"record_id": obs["record_id"], "source_id": obs["source_id"], "sample_id": obs["sample_id"],
            "modality": obs["modality"], "unit": obs["unit"],
            "unit_ids": list(block.metadata.get("unit_ids", range(block.x.shape[0])))}


def _anchor(block):
    if block.pos is None:
        return _unavailable("no measured baseline coordinates")
    return {"status": "available", "semantics": "baseline_anchor_not_post_treatment_geometry",
            "positions": block.pos.tolist(), "coordinate_unit": block.metadata.get("coordinate_unit"),
            "group_ids": None if block.group_ids is None else block.group_ids.tolist()}


def _decode(values, ids, preprocessing):
    if preprocessing is None:
        return values
    # float64 inverse transform reduces avoidable overflow; still fail on nonfinite results.
    means = torch.tensor([preprocessing["means"][i] for i in ids], dtype=torch.float64)
    scales = torch.tensor([preprocessing["scales"][i] for i in ids], dtype=torch.float64)
    decoded = values.double() * scales + means
    _finite_cpu(decoded, "adapter-scale prediction")
    return decoded


def _distribution(parts, registry):
    groups = []
    for kind in sorted({(p[0]["modality"], p[0]["unit"]) for p in parts}):
        chosen = [p for p in parts if (p[0]["modality"], p[0]["unit"]) == kind]
        ids = sorted({i for _, _, _, fids in chosen for i in fids})
        means, variances, counts = [], [], []
        for fid in ids:
            chunks = [values[:, fids.index(fid)][mask[:, fids.index(fid)]]
                      for _, values, mask, fids in chosen if fid in fids]
            values = torch.cat(chunks).double()
            count = values.numel()
            counts.append(count)
            means.append(float(values.mean()) if count else None)
            variances.append(float(values.var(unbiased=False)) if count >= 2 else None)
        groups.append({"status": "available" if any(counts) else "unavailable",
            "reason": None if any(counts) else "no covered observed features",
            "modality": kind[0], "unit": kind[1], "record_ids": [p[0]["record_id"] for p in chosen],
            "feature_ids": ids, "feature_keys": [registry.keys[i] for i in ids],
            "mean": means, "variance": variances, "counts": counts,
            "mean_mask": [n > 0 for n in counts], "variance_mask": [n >= 2 for n in counts]})
    return {"status": "available" if any(g["status"] == "available" for g in groups) else "unavailable",
            "reason": None if any(g["status"] == "available" for g in groups) else "no covered B expression predictions",
            "aggregation": "pooled_covered_units_within_modality_and_unit",
            "variance_semantics": "population_variance_of_predicted_expression_across_baseline_anchors_not_predictive_uncertainty",
            "minimum_units_for_variance": 2, "scale": SCALE, "groups": groups}


def predict_joint_patient(model, observations, *, coverage, endpoint_name=None,
                          transition_mode="disabled", condition_name=None, preprocessing=None):
    """Return a JSON-safe dict without exposing unsupported heads.

    ``observations`` is the joint_data *loaded observation list*, all from one
    known patient's distinct baseline samples, with empty targets/target_masks.
    All tensors/model must already be finite and on CPU; model identity, weights,
    training flags, extra state, coverage and RNG are preserved. Preprocessing is
    optional frozen joint_data metadata (``keys/means/scales``), never fitted here.
    A separate explicit call with disabled mode can request a baseline response;
    a conditional request never silently falls back to that baseline head.
    """
    from .weak_joint_model import WeakJointBCModel
    if isinstance(model, WeakJointBCModel) and endpoint_name is not None:
        raise ValueError('weak C inference is not implemented here; refusing to use the legacy response head')
    _validate(model, observations, coverage)
    context = _context(model, transition_mode, condition_name, endpoint_name)
    preprocessing = _preprocessing(model, observations, preprocessing)
    response_ok, response_reason, ckey = _response_support(coverage, context, observations[0])
    a_entries, b_entries = [], []
    for obs in observations:
        a_entries.append(_entry(coverage, "A", _a_key(obs)))
        b_entries.append(_entry(coverage, "B", _context_key(context, obs)))
    domains, anchored, parts, decoded_parts = [], [], [], []
    # Preserve exact per-module modes, not just the root .training flag.
    with _inference(model):
        output = model.forward_context([o["block"] for o in observations],
            condition_id=context["condition_id"], transition_mode=transition_mode,
            endpoint_id=context["endpoint_id"])
        model.virtual._require_finite_outputs(output)
        fusion_status = _fusion_status(model, observations, output)
        if (output.get("patient_id") != observations[0]["patient_key"] or
                output.get("endpoint_id") != context["endpoint_id"] or
                len(output.get("blocks", [])) != len(observations)):
            raise RuntimeError("shared model returned a different patient/endpoint/block contract")
        if any((raw.get("conditional") is not None) != (transition_mode != "disabled")
               for raw in output["blocks"]):
            raise RuntimeError("shared model returned a different transition stage; baseline fallback forbidden")
        untrained_fusion = any(row.get("projection_status") == "untrained" for row in fusion_status["blocks"])
        if untrained_fusion:
            response_ok = False
            response_reason = "at least one baseline block uses an untrained STAIG projection; no patient shrinking or baseline fallback"
        for obs, raw, a_entry, b_entry, fused in zip(observations, output["blocks"], a_entries, b_entries, fusion_status["blocks"]):
            block = obs["block"]
            identity = _identity(obs)
            ids = block.feature_ids.tolist()
            if fused.get("projection_status") == "untrained":
                reason = "actual STAIG context uses an untrained downstream projection; dependent predictions withheld"
                domains.append(_unavailable(reason, **identity))
                anchored.append(_unavailable(reason, **identity, coverage_key=_context_key(context, obs),
                    feature_ids=ids, feature_keys=[model.registry.keys[i] for i in ids],
                    mask=torch.zeros_like(block.x, dtype=torch.bool).tolist()))
                continue
            a_columns = torch.tensor([_positive(a_entry.get("target_counts", {}).get(str(i))) for i in ids])
            observed_columns = block.expanded_feature_mask.any(0)
            domain_reason = None
            if block.pos is None:
                domain_reason = "no measured baseline coordinates; spatial domains unavailable"
            elif not bool(a_columns[observed_columns].all()):
                domain_reason = "not all observed features have consumed A spatial-route supervision"
            elif raw.get("region_probs") is None:
                domain_reason = "shared core did not produce spatial latent slots"
            if domain_reason:
                domains.append(_unavailable(domain_reason, **identity))
            else:
                probabilities = raw["region_probs"]
                domains.append({"status": "available", **identity,
                    "coverage_key": _a_key(obs), "feature_ids": ids,
                    "domain_semantics": "research_latent_slots_not_pathology_labels",
                    "domain_ids": probabilities.argmax(-1).tolist(), "slot_probabilities": probabilities.tolist(),
                    "baseline_anchor": _anchor(block)})
            tissue = raw.get("virtual_tissue")
            bkey = _context_key(context, obs)
            columns = torch.tensor([_positive(b_entry.get("mean_feature_counts", {}).get(str(i))) for i in ids])
            mask = block.expanded_feature_mask & columns
            if transition_mode == "disabled" or tissue is None or not bool(mask.any()):
                anchored.append(_unavailable("no consumed B mean supervision for requested context/modality/unit and observed features",
                    **identity, coverage_key=bkey, feature_ids=ids,
                    feature_keys=[model.registry.keys[i] for i in ids],
                    mask=torch.zeros_like(block.x, dtype=torch.bool).tolist()))
                continue
            mask = mask & tissue["expression_mask"]
            values = tissue["expression"]
            row = {"status": "available" if bool(mask.any()) else "unavailable", **identity,
                "coverage_key": bkey, "feature_ids": ids, "feature_keys": [model.registry.keys[i] for i in ids],
                "values": _masked(values, mask), "mask": mask.tolist(), "scale": SCALE,
                "baseline_values": _masked(block.x, block.expanded_feature_mask),
                "baseline_mask": block.expanded_feature_mask.tolist(), "baseline_anchor": _anchor(block),
                "semantics": "unpaired_distribution_supervised_expression_at_baseline_anchors_not_observed_followup",
                "variance_supervised_features": [_positive(b_entry.get("variance_feature_counts", {}).get(str(i))) for i in ids]}
            parts.append((obs, values, mask, ids))
            if preprocessing is not None:
                decoded = _decode(values, ids, preprocessing)
                decoded_base = _decode(block.x, ids, preprocessing)
                row["adapter_scale"] = {"values": _masked(decoded, mask),
                    "baseline_values": _masked(decoded_base, block.expanded_feature_mask),
                    "transform": block.metadata["value_transform"],
                    "semantics": "inverse_frozen_standardization_only_not_raw_counts"}
                decoded_parts.append((obs, decoded, mask, ids))
            anchored.append(row)
        response = (_unavailable(response_reason, endpoint_name=endpoint_name, coverage_key=ckey)
                    if not response_ok else {"status": "available", "endpoint_name": endpoint_name,
                    "endpoint_id": context["endpoint_id"], "coverage_key": ckey,
                    "stage": "baseline" if transition_mode == "disabled" else "conditional",
                    "probability": float(output["response_logit"].sigmoid()),
                    "aggregation": output["aggregation"], "calibrated": False,
                    "semantics": "uncalibrated_research_probability_not_clinical_advice"})
        distribution = (_unavailable("at least one baseline block uses an untrained STAIG projection; patient distribution withheld without dropping blocks", groups=[])
                        if untrained_fusion else _distribution(parts, model.registry))
        if preprocessing is not None and not untrained_fusion:
            # Never pool different declared adapter transforms just because gene IDs match.
            transformed = {o["block"].metadata["value_transform"] for o, _, _, _ in decoded_parts}
            if len(transformed) == 1:
                adapter_dist = _distribution(decoded_parts, model.registry)
                adapter_dist["scale"] = next(iter(transformed))
                adapter_dist["semantics"] = "inverse_frozen_standardization_only_not_raw_counts"
                distribution["adapter_scale"] = adapter_dist
            else:
                distribution["adapter_scale"] = _unavailable("no covered predictions or differing adapter transforms; no cross-scale pooling")
    result = {"format": "bc-joint-inference-v1", "status": "completed", "patient_key": observations[0]["patient_key"],
        "context": context, "registry_sha256": model.registry.sha256,
        "baseline_domains": domains, "anchored_post_expression": anchored,
        "post_expression_distribution": distribution, "response": response,
        "composition": _unavailable("no consumed composition supervision"),
        "named_region_state": _unavailable("no named-region supervision; latent slots are not named regions"),
        "uncertainty": _unavailable("no paired predictive-uncertainty supervision; dispersion is not uncertainty"),
        "geometry": _unavailable("no post-treatment geometry supervision; baseline anchors only"),
        "staig_fusion": fusion_status,
        "warnings": list(_WARNINGS), "coverage_status": "caller_declared_consumed_supervision_not_verified"}
    if fusion_status["configured"] and fusion_status["used_block_count"] != fusion_status["total_blocks"]:
        result["warnings"].append("STAIG configured but not used for every block; explicit per-block BC fallback reasons are retained.")
    if any(row.get("projection_status") == "untrained" for row in fusion_status["blocks"]):
        result["warnings"].append("STAIG was used with an untrained downstream projection; fusion status is not supervised support or validation.")
    # Plain lists/scalars, CPU results, and no nonfinite output or random-head tensors.
    json.dumps(result, allow_nan=False)
    return result


def _comparison_declaration(endpoint_name, declaration):
    if not isinstance(declaration, dict):
        raise ValueError("comparability_declaration must be an explicit mapping")
    if (declaration.get("endpoint_name") != endpoint_name or declaration.get("endpoint_type") != "pCR" or
            declaration.get("endpoint_reviewed") is not True or declaration.get("same_endpoint") is not True or
            declaration.get("same_clinical_setting") is not True):
        raise ValueError("comparison requires explicitly reviewed pCR, same endpoint and same clinical setting")
    # No aliasing HCC_response (or any generic response label) to a pCR endpoint.
    if not re.search(r"(^|[^a-z0-9])pcr($|[^a-z0-9])", endpoint_name.casefold()):
        raise ValueError("comparison endpoint must have an explicit pCR name; HCC response is not pCR")
    for field in ("endpoint_review_evidence", "clinical_setting", "time_window_scope"):
        _text(declaration.get(field), field)
    return {field: declaration[field] for field in (
        "endpoint_name", "endpoint_type", "endpoint_reviewed", "endpoint_review_evidence", "same_endpoint",
        "same_clinical_setting", "clinical_setting", "time_window_scope")}


def compare_candidate_conditions(model, observations, *, coverage, endpoint_name,
                                 candidates, comparability_declaration):
    """Research-only same-patient/same-pCR conditional probability comparison.

    candidates: nonempty list of {condition_name, transition_mode}, where mode
    is drug or cohort. Every candidate must have exact conditional C coverage.
    Any missing coverage invalidates the whole comparison, without ranking or
    silently deleting candidates. Declarations are never treated as verified.
    """
    _validate(model, observations, coverage)
    _text(endpoint_name, "endpoint_name")
    _context(model, "disabled", None, endpoint_name)
    declaration = _comparison_declaration(endpoint_name, comparability_declaration)
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a nonempty list")
    contexts, rows, seen = [], [], set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != {"condition_name", "transition_mode"}:
            raise ValueError("candidate requires only condition_name and transition_mode (no labels or custom context_key)")
        if candidate["transition_mode"] not in ("drug", "cohort") or candidate["condition_name"] is None:
            raise ValueError("candidate requires a named drug/cohort condition, not a baseline fallback")
        context = _context(model, candidate["transition_mode"], candidate["condition_name"], endpoint_name)
        identity = (context["transition_mode"], context["condition_name"])
        if identity in seen:
            raise ValueError("duplicate candidate condition/mode")
        seen.add(identity)
        contexts.append(context)
        supported, reason, key = _response_support(coverage, context, observations[0])
        rows.append({**candidate, "endpoint_name": endpoint_name, "condition_id": context["condition_id"],
            "status": "available" if supported else "unavailable", "reason": reason, "coverage_key": key})
    result = {"format": "bc-joint-condition-comparison-v1", "patient_key": observations[0]["patient_key"],
        "baseline_record_ids": [o["record_id"] for o in observations], "endpoint_name": endpoint_name,
        "comparability_declaration": declaration, "comparability_status": "caller_declared_not_verified",
        "candidates": rows, "warnings": list(_WARNINGS) + [
            "Ranking is only highest_model_probability: not causal treatment benefit, not a clinical recommendation, and no prescription.",
            "No baseline probability fallback, no candidate deletion, no observed outcome labels."]}
    if any(row["status"] != "available" for row in rows):
        result.update(status="unavailable", reason="at least one candidate lacks exact conditional C coverage; whole comparison withheld")
        return result
    for row, context in zip(rows, contexts):
        prediction = predict_joint_patient(model, observations, coverage=coverage,
            endpoint_name=endpoint_name, transition_mode=context["transition_mode"], condition_name=context["condition_name"])
        row["staig_fusion"] = prediction["staig_fusion"]
        row["status"] = prediction["response"]["status"]
        if row["status"] == "available":
            row["probability"] = prediction["response"]["probability"]
            row["calibrated"] = False
        else:
            row["reason"] = prediction["response"]["reason"]
    if any(row["status"] != "available" for row in rows):
        for row in rows:
            row.pop("probability", None)
            row.pop("calibrated", None)
        result.update(status="unavailable", reason="at least one candidate failed actual inference support; whole comparison withheld without dropping candidates")
        return result
    ranking = sorted(rows, key=lambda row: -row["probability"])
    maximum = ranking[0]["probability"]
    result.update(status="available", ranking_metric="highest_model_probability", ranking=ranking,
        highest_model_probability={"probability": maximum,
            "candidates": [{"condition_name": row["condition_name"], "transition_mode": row["transition_mode"]}
                           for row in ranking if row["probability"] == maximum]})
    json.dumps(result, allow_nan=False)
    return result
