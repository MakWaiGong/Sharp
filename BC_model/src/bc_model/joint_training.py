"""Bounded joint A/B/C development training on approved in-memory bundles.

Only fixed_epochs selection is implemented. Test/external and hospital bundles
are rejected before any model operation. No observation source file is opened.
Coverage means consumed supervision, not biological or clinical validation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from .artifact_paths import resolve_artifact_path
import random
from collections import Counter

import torch
from torch.nn import functional as F

from .feature_registry import FeatureRegistry
from .joint_model import JointBCModel, JOINT_FORMAT
from .schemas import ModelConfig, ObservationBlock
from .virtual_losses import compute_virtual_block_losses, compute_virtual_patient_losses

TRAIN_FORMAT = "bc-joint-training-v1"
SCALE = "train_feature_standardized_v1"
_TASKS = ("A", "B", "C")
_BLOCK_WEIGHTS = dict.fromkeys(("expression_mean", "expression_variance", "paired_expression_nll",
    "ecm_mean", "ecm_variance", "geometry_mean", "geometry_variance", "expected_count",
    "type_composition", "paired_type_ce"), 0.)


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(name + " must be nonempty trimmed text")
    return value


def _hospital(value):
    text = str(value).replace("\\", "/").casefold()
    return "hospital_tnbc_40" in text or "tnbc_hospital_40" in text


def _mode(task_mode):
    if task_mode not in ("joint", "A", "B", "C"):
        raise ValueError("task_mode must be joint, A, B, or C")
    return _TASKS if task_mode == "joint" else (task_mode,)


def _check_context(item, model, *, clinical=False):
    mode, cid, name = item.get("transition_mode"), item.get("condition_id"), item.get("condition_name")
    modes = ("disabled", "cohort", "drug") if clinical else ("cohort", "drug")
    if mode not in modes or type(cid) is not int or not -1 <= cid < model.config.n_conditions:
        raise ValueError("invalid treatment mode or condition_id")
    names = model.virtual.condition_names
    if cid >= 0 and (names is None or name != names[cid]):
        raise ValueError("condition name/ID differs from frozen vocabulary")
    if cid == -1 and name is not None:
        raise ValueError("unknown condition must have null name")
    if mode == "drug" and cid < 0:
        raise ValueError("drug mode requires a known condition")
    if mode == "disabled" and (cid != -1 or name is not None):
        raise ValueError("disabled context must not assert a treatment")
    _text(item.get("context_key"), "context_key")


def _check_bundle(model, data, split):
    if not isinstance(data, dict) or set(data) != {"observations", "distributions", "endpoints", "unavailable"}:
        raise ValueError("bundle requires observations, distributions, endpoints, unavailable")
    if any(not isinstance(data[k], list) for k in data):
        raise ValueError("bundle collections must be lists")
    by_id = {}
    for obs in data["observations"]:
        if not isinstance(obs, dict):
            raise ValueError("observation must be a mapping")
        for field in ("record_id", "source_id", "isolation_key", "sample_id", "modality", "unit", "source_sha256"):
            _text(obs.get(field), field)
        if any(_hospital(obs.get(k, "")) for k in ("source_id", "record_id", "sample_id")):
            raise PermissionError("hospital payload access is sealed")
        if obs.get("split") != split or split not in ("train", "validation"):
            raise PermissionError("only explicitly authorized train/validation observations are accepted")
        if obs.get("phase") not in ("baseline", "on_treatment", "post", "unknown"):
            raise ValueError("invalid observation phase")
        if obs.get("metric_scale") != SCALE:
            raise ValueError("observations must use the frozen train feature scale")
        patient = obs.get("patient_key")
        if patient is not None:
            _text(patient, "patient_key")
        rid = obs["record_id"]
        if rid in by_id:
            raise ValueError("duplicate observation record_id")
        block = obs.get("block")
        if not isinstance(block, ObservationBlock):
            raise ValueError("loaded observation requires an ObservationBlock")
        if (block.metadata.get("input_phase") != obs["phase"] or
                block.metadata.get("spatial_unit") != obs["unit"] or block.modality != obs["modality"]):
            raise ValueError("observation phase/unit/modality differs from block metadata")
        if block.sample_id != obs["sample_id"] or (patient is not None and block.patient_id != patient):
            raise ValueError("observation identity differs from block")
        block.validate(model.config)
        # BCModel.forward also checks these; verify before starting optimizer work.
        meta = block.metadata
        if (meta.get("feature_index_scope") != "frozen_train_registry" or
                meta.get("registry_sha256") != model.registry.sha256 or
                meta.get("registry_n_features") != model.registry.n_features):
            raise ValueError("observation registry binding differs from model")
        keys = meta.get("selected_canonical_keys")
        if keys is None or model.registry.encode(keys) != block.feature_ids.detach().cpu().tolist():
            raise ValueError("observation feature IDs differ from canonical keys")
        # New probe-capable models enforce disjoint feature namespaces before
        # optimizer work. Legacy models preserve their historical behavior.
        from .probe_model import ProbeBCModel
        if isinstance(model.core, ProbeBCModel):
            expected = {'probe': 'PROBE:', 'rna': 'RNA:', 'protein': 'PROTEIN:',
                        'image_embedding': 'IMAGE_EMBEDDING:'}.get(block.modality)
            if expected is None or any(not key.startswith(expected) for key in keys):
                raise ValueError('observation modality differs from feature namespace')
        model.virtual._type_vocabulary_required(block)
        by_id[rid] = obs
    endpoint_keys, clinical_keys, distribution_ids = set(), set(), set()
    for task, entries in (("B", data["distributions"]), ("C", data["endpoints"])):
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("task group must be a mapping")
            for field in ("source_id", "patient_key"):
                _text(item.get(field), field)
            if _hospital(item["source_id"]):
                raise PermissionError("hospital task access is sealed")
            _check_context(item, model, clinical=task == "C")
            if task == "C" and _weak_model(model) and item['transition_mode'] != 'disabled':
                raise ValueError('weak C currently supports baseline-only inputs, not treatment-conditioned response')
            base_ids = item.get("baseline_ids")
            if not isinstance(base_ids, list) or not base_ids or len(set(base_ids)) != len(base_ids):
                raise ValueError("baseline_ids must be nonempty and unique")
            post_ids = item.get("post_ids", []) if task == "B" else []
            if task == "B" and (not isinstance(post_ids, list) or not post_ids or len(set(post_ids)) != len(post_ids)):
                raise ValueError("post_ids must be nonempty and unique")
            if set(base_ids) & set(post_ids):
                raise ValueError("baseline and post observations must differ")
            if any(rid not in by_id for rid in base_ids + post_ids):
                raise ValueError("task references an unknown observation")
            selected = [by_id[rid] for rid in base_ids + post_ids]
            if any(o["patient_key"] != item["patient_key"] or o["source_id"] != item["source_id"] for o in selected):
                raise ValueError("task observations must share source and patient identity")
            if any(by_id[rid]["phase"] != "baseline" for rid in base_ids):
                raise ValueError("B/C forward inputs must be baseline")
            if task == "C" and _weak_model(model) and len({(by_id[rid]["modality"], by_id[rid]["unit"]) for rid in base_ids}) != 1:
                raise ValueError("weak C patient bags require one modality and unit; multimodal pairing is not inferred")
            if any(by_id[rid]["phase"] not in ("on_treatment", "post") for rid in post_ids):
                raise ValueError("B target must be an observed later phase")
            if len({by_id[rid]["sample_id"] for rid in base_ids}) != len(base_ids):
                raise ValueError("baseline samples must be unique")
            if task == "B":
                did = _text(item.get("distribution_id"), "distribution_id")
                if did in distribution_ids:
                    raise ValueError("duplicate distribution_id")
                distribution_ids.add(did)
                if item.get("aggregation") != "pooled_units":
                    raise ValueError("only explicit pooled_units B aggregation is implemented")
                for name in ("pair_evidence", "same_organ_evidence"):
                    _text(item.get(name), name)
                if len({o["modality"] for o in selected}) != 1:
                    raise ValueError("B cannot combine modality families")
                if len({o["unit"] for o in selected}) != 1:
                    raise ValueError("B cannot silently compare different observation units")
                if len({o["sample_id"] for o in selected}) != len(selected):
                    raise ValueError("B requires distinct unique biological samples")
            else:
                eid = item.get("endpoint_id")
                names = model.virtual.response_endpoint_names
                if type(eid) is not int or not 0 <= eid < model.config.n_response_endpoints or names is None:
                    raise ValueError("invalid endpoint_id")
                if item.get("endpoint_name") != names[eid]:
                    raise ValueError("endpoint name differs from frozen vocabulary")
                key = _text(item.get("endpoint_key"), "endpoint_key")
                patient_endpoint = (item["patient_key"], eid)
                if key in endpoint_keys or patient_endpoint in clinical_keys:
                    raise ValueError("duplicate patient/endpoint clinical label")
                endpoint_keys.add(key)
                clinical_keys.add(patient_endpoint)
                value = item.get("response")
                if type(value) not in (float, int) or value not in (0, 1):
                    raise ValueError("response requires a real observed binary label")
                _text(item.get("label_evidence"), "label_evidence")
    if model.staig_adapter is not None:
        fit = model.staig_adapter.fit_record
        records = {o["record_id"] for o in by_id.values()}
        patients = {o["patient_key"] for o in by_id.values() if o["patient_key"] is not None}
        isolation = {o["isolation_key"] for o in by_id.values()}
        if split == "validation" and (records & set(fit.get("record_ids", [])) or
                patients & set(fit.get("patient_ids", [])) or isolation & set(fit.get("isolation_keys", []))):
            raise ValueError("STAIG pretraining/validation identity leakage")
        if split == "train" and (not set(fit.get("record_ids", [])) <= records or
                not set(fit.get("patient_ids", [])) <= patients or
                not set(fit.get("isolation_keys", [])) <= isolation):
            raise ValueError("STAIG pretraining identities are outside this train bundle")
    return by_id


def _fusion_coverage(model, data):
    adapter = model.staig_adapter
    rows = []
    for obs in data["observations"]:
        _, reason = adapter.eligibility(obs["block"], model.registry)
        if reason is None and adapter.fit_record.get("status") != "fitted":
            reason = "native_net_untrained"
        rows.append({"record_id": obs["record_id"], "status": "not_fused" if reason else "fused",
                     "reason": reason, "projection_status": "trained" if adapter.projection_consumed_steps else "untrained"})
    return {"contract": adapter.contract(), "observations": rows}


def _device_block(model, obs):
    return obs["block"].to(next(model.parameters()).device)


def _context_key(item, obs, clinical=False):
    fields = [item["context_key"], item["transition_mode"], item["condition_id"],
              item["condition_name"]]
    if clinical:
        fields += [item["endpoint_id"], item["endpoint_name"]]
    else:
        fields += [obs["modality"], obs["unit"]]
    return _json(fields)


def _a_key(obs):
    # A spatial hierarchy unseen during reconstruction must not become an
    # apparently trained domain map merely because feature IDs overlap.
    route = "spatial" if obs["block"].pos is not None else "expression_only"
    return _json([obs["modality"], obs["unit"], route])


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed % (2**63 - 1))


def _record_seed(seed, record_id):
    return int(hashlib.sha256((str(seed) + ":" + record_id).encode()).hexdigest()[:15], 16)


def _a_forward(model, obs, seed):
    block = _device_block(model, obs)
    output = model.forward_reconstruction(block, generator=_generator(block.x.device, seed))
    return output, block


def _pool(parts, ids):
    """Align panels by ID and concatenate rows; index_copy retains gradients."""
    lookup = {fid: i for i, fid in enumerate(ids)}
    values, masks = [], []
    for x, mask, feature_ids in parts:
        mask = mask.expand_as(x) if mask.ndim == 1 else mask
        columns = torch.tensor([lookup[i] for i in feature_ids.detach().cpu().tolist()],
                               dtype=torch.long, device=x.device)
        clean = torch.where(mask, x, torch.zeros_like(x))
        values.append(x.new_zeros((x.shape[0], len(ids))).index_copy(1, columns, clean))
        masks.append(torch.zeros((x.shape[0], len(ids)), dtype=torch.bool,
                                 device=x.device).index_copy(1, columns, mask))
    return torch.cat(values), torch.cat(masks)


def _b_forward(model, item, by_id):
    blocks = [_device_block(model, by_id[rid]) for rid in item["baseline_ids"]]
    output = model.forward_context(blocks, condition_id=item["condition_id"],
                                   transition_mode=item["transition_mode"])
    predictions = [(o["virtual_tissue"]["expression"], o["virtual_tissue"]["expression_mask"], b.feature_ids)
                   for o, b in zip(output["blocks"], blocks)]
    targets = []
    for rid in item["post_ids"]:
        b = _device_block(model, by_id[rid])
        targets.append((b.x.detach(), b.expanded_feature_mask, b.feature_ids))
    ids = sorted({int(i) for _, _, f in predictions + targets for i in f.detach().cpu().tolist()})
    prediction, pmask = _pool(predictions, ids)
    target, tmask = _pool(targets, ids)
    return prediction, pmask, target, tmask, ids


def _b_losses(pred, pmask, target, tmask, ids):
    device = pred.device
    feature_ids = torch.tensor(ids, dtype=torch.long, device=device)
    block = {"feature_ids": feature_ids, "metadata": {}, "group_ids": None}
    common = pmask.any(0) & tmask.any(0)
    variance = (pmask.sum(0) >= 2) & (tmask.sum(0) >= 2)
    components = {}
    for name, columns in (("expression_mean", common), ("expression_variance", variance)):
        if not bool(columns.any()):
            continue
        weights = {**_BLOCK_WEIGHTS, name: 1.}
        result = compute_virtual_block_losses(
            {"virtual_tissue": {"expression": pred, "expression_mask": pmask & columns}},
            block, followup={"x": target, "feature_ids": feature_ids,
                             "feature_mask": tmask & columns,
                             "paired_unit_correspondence_declared": False,
                             "physical_group_correspondence_declared": False}, weights=weights)
        if name in result["active_tasks"]:
            components[name] = result[name]
    loss = torch.stack(list(components.values())).mean() if components else None
    return loss, components, common, variance


def _weak_model(model):
    from .weak_joint_model import WeakJointBCModel
    return isinstance(model, WeakJointBCModel)


def _weak_key(item, obs):
    # A source/endpoint head trained on one modality/unit is not evidence for
    # another; coverage must not be borrowed across RNA, protein, or probes.
    return _json(['weak-source-endpoint-modality-unit-v1', item['source_id'],
                  item['endpoint_name'], obs['modality'], obs['unit']])


def _c_forward(model, item, by_id):
    blocks = [_device_block(model, by_id[rid]) for rid in item["baseline_ids"]]
    if _weak_model(model):
        return model.weak_forward(blocks, source=item['source_id'], endpoint=item['endpoint_name'])
    return model.forward_context(blocks, condition_id=item["condition_id"],
        transition_mode=item["transition_mode"], endpoint_id=item["endpoint_id"])


def _empty_coverage(model):
    return {"format": "bc-joint-coverage-v1", "registry_sha256": model.registry.sha256,
            "A": {}, "B": {}, "C": {}, "successful_optimizer_steps": 0,
            "unavailable_outputs": ["expression_uncertainty", "cell_composition",
                "named_region_state", "cell_geometry", "migration", "new_section"],
            "notice": "Consumed supervision only; not scientific or clinical validation"}


def _increment_counts(destination, ids, counts):
    for fid, count in zip(ids, counts):
        if int(count) > 0:
            key = str(int(fid))
            destination[key] = destination.get(key, 0) + int(count)


def _update_coverage(coverage, events):
    for task, key, payload in events:
        if task == "A":
            entry = coverage[task].setdefault(key, {"target_counts": {}, "updates": 0})
            _increment_counts(entry["target_counts"], payload["ids"], payload["counts"])
        elif task == "B":
            entry = coverage[task].setdefault(key, {"mean_feature_counts": {}, "variance_feature_counts": {}, "updates": 0})
            _increment_counts(entry["mean_feature_counts"], payload["ids"], payload["mean"])
            _increment_counts(entry["variance_feature_counts"], payload["ids"], payload["variance"])
        else:
            entry = coverage[task].setdefault(key, {"updates": 0, "stage": payload["stage"],
                "endpoint_id": payload["endpoint_id"], "endpoint_name": payload["endpoint_name"]})
            if payload.get('stage') == 'weak_baseline':
                label = payload.get('observed_train_label')
                if type(label) not in (int, float) or label not in (0, 1):
                    raise ValueError('weak coverage requires a binary observed training label')
                counts = entry.setdefault('train_label_exposure_counts', {'0': 0, '1': 0})
                counts[str(int(label))] += 1
        entry["updates"] += 1
    coverage["successful_optimizer_steps"] += 1


def _row(obs, task, *, record_id=None, endpoint=None, status="available", reason=None, metrics=None):
    b = obs["block"]
    return {"record_id": record_id or obs["record_id"], "source_id": obs["source_id"],
            "patient_key": obs["patient_key"], "isolation_key": obs["isolation_key"],
            "task": task, "endpoint": endpoint, "modality": obs["modality"],
            "unit": obs["unit"], "split": "validation", "status": status,
            "reason": reason, "metrics": metrics or {}, "metric_scale": obs["metric_scale"],
            "n_units": int(b.x.shape[0]), "n_features": int(b.x.shape[1])}


def _observed_mean(value, mask):
    return torch.where(mask, value, torch.zeros_like(value)).sum(0) / mask.sum(0).clamp_min(1)


def evaluate_joint(model, data, *, coverage, seed=20261208, task_mode="joint"):
    """Validation only, fixed per-record A masks, no parameter/coverage mutation."""
    tasks = _mode(task_mode)
    if _weak_model(model):
        if task_mode != 'C':
            raise ValueError('weak C currently requires C-only mode to protect baseline-only representations')
        if not isinstance(data, dict):
            raise ValueError('weak C validation bundle must be a mapping')
        if any(not isinstance(obs, dict) or obs.get('phase') != 'baseline' for obs in data.get('observations', [])):
            raise ValueError('weak C validation bundle must contain baseline observations only')
    by_id = _check_bundle(model, data, "validation")
    if not isinstance(coverage, dict) or coverage.get("registry_sha256") != model.registry.sha256:
        raise ValueError("coverage must be bound to the same feature registry")
    if not all(isinstance(coverage.get(t), dict) for t in _TASKS):
        raise ValueError("invalid task coverage ledger")
    rows, examples = [], []
    unavailable = copy.deepcopy(data["unavailable"])
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if "A" in tasks:
                for obs in data["observations"]:
                    covered = coverage["A"].get(_a_key(obs), {}).get("target_counts", {})
                    if not covered or not bool((obs["block"].expanded_feature_mask.sum(1) >= 2).any()):
                        rows.append(_row(obs, "A", status="unavailable", reason="no trained reconstruction features or no maskable observations"))
                        continue
                    output, block = _a_forward(model, obs, _record_seed(seed, obs["record_id"]))
                    columns = torch.tensor([covered.get(str(i), 0) > 0 for i in block.feature_ids.cpu().tolist()],
                                           dtype=torch.bool, device=block.x.device)
                    target_mask = output["target_mask"] & columns
                    if not bool(target_mask.any()):
                        rows.append(_row(obs, "A", status="unavailable", reason="fixed mask has no trained feature targets"))
                        continue
                    mse = float((output["prediction"][target_mask] - block.x[target_mask]).square().mean())
                    row = _row(obs, "A", metrics={"masked_mse": mse, "masked_targets": int(target_mask.sum())})
                    row["n_features"] = int(target_mask.any(0).sum())
                    rows.append(row)
                    if block.pos is not None and output["region_probs"] is not None:
                        examples.append({"source_id": obs["source_id"], "record_id": obs["record_id"],
                            "task": "A", "split": "validation", "pos": block.pos[:128].cpu().tolist(),
                            "domain": output["region_probs"][:128].argmax(-1).cpu().tolist(),
                            "coordinate_unit": block.metadata.get("coordinate_unit", "unspecified"),
                            "unit": obs["unit"], "domain_semantics": "research_latent_slots_not_pathology_labels",
                            "truncated": block.x.shape[0] > 128})
            if "B" in tasks:
                for item in data["distributions"]:
                    obs = by_id[item["baseline_ids"][0]]
                    covered = coverage["B"].get(_context_key(item, obs), {}).get("mean_feature_counts", {})
                    row = _row(obs, "B", record_id=item["distribution_id"])
                    if not covered:
                        row.update(status="unavailable", reason="expression treatment/modality/unit context was not trained")
                        rows.append(row)
                        continue
                    pred, pmask, target, tmask, ids = _b_forward(model, item, by_id)
                    selected = pmask.any(0) & tmask.any(0) & torch.tensor(
                        [covered.get(str(i), 0) > 0 for i in ids], device=pred.device, dtype=torch.bool)
                    if not bool(selected.any()):
                        row.update(status="unavailable", reason="no common trained expression features")
                        rows.append(row)
                        continue
                    predicted, observed = _observed_mean(pred, pmask)[selected], _observed_mean(target, tmask)[selected]
                    delta = predicted - observed
                    row["metrics"] = {"expression_mean_mse": float(delta.square().mean()),
                                      "expression_mean_mae": float(delta.abs().mean())}
                    row.update(n_units=int(pred.shape[0]), n_features=int(selected.sum()), aggregation="pooled_units")
                    rows.append(row)
                    selected_ids = [i for i, yes in zip(ids, selected.cpu().tolist()) if yes]
                    examples.append({"source_id": item["source_id"], "record_id": item["distribution_id"],
                        "task": "B", "split": "validation", "observed_mean": observed[:64].cpu().tolist(),
                        "predicted_mean": predicted[:64].cpu().tolist(),
                        "feature_names": [model.registry.keys[i] for i in selected_ids[:64]],
                        "scale": SCALE, "aggregation": "pooled_units", "truncated": len(selected_ids) > 64})
            if "C" in tasks:
                for item in data["endpoints"]:
                    obs = by_id[item["baseline_ids"][0]]
                    row = _row(obs, "C", record_id=item["endpoint_key"], endpoint=item["endpoint_name"])
                    key = _weak_key(item, obs) if _weak_model(model) else _context_key(item, obs, True)
                    if key not in coverage["C"]:
                        row.update(status="unavailable", reason=("response source/endpoint head was not trained" if _weak_model(model)
                                   else "response stage/context/endpoint head was not trained"))
                    elif _weak_model(model) and not all(
                            type(coverage['C'][key].get('train_label_exposure_counts', {}).get(label)) is int
                            and coverage['C'][key]['train_label_exposure_counts'][label] > 0
                            for label in ('0', '1')):
                        row.update(status='unavailable', reason='weak response did not consume both training classes for this source/endpoint/modality/unit')
                    else:
                        output = _c_forward(model, item, by_id)
                        if _weak_model(model):
                            from .weak_supervision import patient_binary_loss
                            loss = patient_binary_loss([output], [item['response']], [True])
                            logit = output['logit']
                            row['selected_sample_ids'] = list(output['sample_ids'])
                        else:
                            loss = compute_virtual_patient_losses(output, response=item["response"])["response"]
                            logit = output['response_logit']
                        row.update(metrics={"log_loss": float(loss)}, y_true=float(item["response"]),
                                   probability=float(logit.sigmoid()), metric_scale="binary_endpoint",
                                   n_units=sum(int(by_id[r]["block"].x.shape[0]) for r in item["baseline_ids"]
                                               if not _weak_model(model) or by_id[r]['sample_id'] in output['sample_ids']))
                    rows.append(row)
    finally:
        model.train(was_training)
    for task in tasks:
        if not any(row["task"] == task for row in rows):
            unavailable.append({"task": task, "status": "unavailable", "reason": "no eligible validation records/labels"})
    for row in rows:
        if any(v is not None and (type(v) not in (float, int) or not math.isfinite(v)) for v in row["metrics"].values()):
            raise FloatingPointError("nonfinite validation metric")
    _json({"rows": rows, "examples": examples, "unavailable": unavailable})
    result = {"rows": rows, "examples": examples, "unavailable": unavailable}
    if model.staig_adapter is not None:
        result["staig_fusion"] = _fusion_coverage(model, data)
    return result


def _write(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _bundle_binding(data):
    return {"observations": [{k: o[k] for k in ("record_id", "source_id", "patient_key", "isolation_key",
                "sample_id", "phase", "split", "modality", "unit", "metric_scale", "source_sha256")}
             for o in data["observations"]], "distributions": copy.deepcopy(data["distributions"]),
            "endpoints": copy.deepcopy(data["endpoints"])}


def _balanced_task_events(items, task, *, seed, epoch, n_events):
    """Source -> patient/isolation -> context -> item, each level round-robin.

    Independently seeded, sorted strata make source/patient probabilities
    insensitive to the number/order of records belonging to another stratum.
    A one-event-per-source first cycle is guaranteed for every eligible task.
    """
    if not items:
        return
    id_field = {"A": "record_id", "B": "distribution_id", "C": "endpoint_key"}[task]
    tree = {}
    for item in items:
        patient = item.get("patient_key")
        group = _json(["patient", patient]) if patient is not None else _json(["isolation", item["isolation_key"]])
        context = "A_observation" if task == "A" else _json([
            item["context_key"], item["transition_mode"], item["condition_id"], item["condition_name"],
            *([item["endpoint_id"], item["endpoint_name"]] if task == "C" else [])])
        tree.setdefault(item["source_id"], {}).setdefault(group, {}).setdefault(context, []).append(item)

    def shuffled(values, level, *keys):
        values = list(values)
        random.Random(_record_seed(seed, _json([epoch, task, level, *keys]))).shuffle(values)
        return values

    sources = shuffled(sorted(tree), "source")
    groups = {s: shuffled(sorted(tree[s]), "patient", s) for s in sources}
    contexts = {(s, g): shuffled(sorted(tree[s][g]), "context", s, g)
                for s in sources for g in groups[s]}
    leaves = {(s, g, c): shuffled(sorted(tree[s][g][c], key=lambda x: x[id_field]), "record", s, g, c)
              for s in sources for g in groups[s] for c in contexts[s, g]}
    source_visits, group_visits, context_visits = Counter(), Counter(), Counter()
    for index in range(n_events):
        source = sources[index % len(sources)]
        group = groups[source][source_visits[source] % len(groups[source])]
        context = contexts[source, group][group_visits[source, group] % len(contexts[source, group])]
        values = leaves[source, group, context]
        item = values[context_visits[source, group, context] % len(values)]
        source_visits[source] += 1
        group_visits[source, group] += 1
        context_visits[source, group, context] += 1
        yield item, {"task": task, "event_id": item[id_field], "source_id": source,
                     "patient_key": item.get("patient_key"), "sampling_group": group,
                     "sampling_context": context, "source_exposure_in_epoch": source_visits[source],
                     "group_exposure_in_epoch": group_visits[source, group],
                     "context_exposure_in_epoch": context_visits[source, group, context],
                     "repeated_context_cycle": context_visits[source, group, context] > len(values)}


def _exposure_counts(history):
    result = {}
    for row in history:
        for event in row["sampling_events"].values():
            entry = result.setdefault(event["task"], {}).setdefault(event["source_id"],
                {"successful_task_events": 0, "groups": {}, "event_ids": {}})
            entry["successful_task_events"] += 1
            for field, key in (("groups", event["sampling_group"]), ("event_ids", event["event_id"])):
                entry[field][key] = entry[field].get(key, 0) + 1
    return result


def train_joint(model, train_data, *, validation_data=None, output_dir, epochs=1,
                max_optimizer_steps=24, lr=1e-3, seed=20261208, task_mode="joint",
                task_weights=None, device="cpu", bindings=None, selection_policy="fixed_epochs",
                artifact_prefix=None):
    """One AdamW; each bounded step contains at most one A/B/C objective.

    Sources and then patients/isolation groups cycle with equal exposure;
    context and record cycles occur only inside the selected patient group.
    Each epoch has the longest eligible task-list length, capped by the global
    step budget. C remains one pooled patient/endpoint term per sampled event.
    Repeated exposure from balancing is explicit in history and coverage.

    artifact_prefix=None preserves new-directory output. A safe nonempty ASCII
    prefix selects an existing, symlink-free directory and exclusive flat files
    named prefix + '__' + original_name. Its immutable reservation is retained
    on failure and never claims successful completion; no directories are made.
    """
    if not isinstance(model, JointBCModel):
        raise TypeError("model must be JointBCModel")
    tasks = _mode(task_mode)
    if _weak_model(model):
        if task_mode != 'C':
            raise ValueError('weak C currently requires C-only mode to protect baseline-only representations')
        if not isinstance(train_data, dict) or (validation_data is not None and not isinstance(validation_data, dict)):
            raise ValueError('weak C bundles must be mappings')
        if any(not isinstance(obs, dict) or obs.get('phase') != 'baseline' for obs in train_data.get('observations', [])):
            raise ValueError('weak C training bundle must contain baseline observations only')
        if validation_data is not None and any(not isinstance(obs, dict) or obs.get('phase') != 'baseline' for obs in validation_data.get('observations', [])):
            raise ValueError('weak C validation bundle must contain baseline observations only')
    if selection_policy != "fixed_epochs":
        raise ValueError("only fixed_epochs is implemented; no early stopping/model selection is claimed")
    if type(epochs) is not int or epochs < 1 or type(max_optimizer_steps) is not int or max_optimizer_steps < 1:
        raise ValueError("positive epochs and max_optimizer_steps are required")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    if type(lr) not in (int, float) or not math.isfinite(lr) or not 0 < lr <= 1:
        raise ValueError("invalid learning rate")
    weights = dict.fromkeys(_TASKS, 1.)
    if task_weights is not None:
        if not isinstance(task_weights, dict) or set(task_weights) - set(_TASKS):
            raise ValueError("task_weights accepts only A, B, C")
        weights.update(task_weights)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("task weights must be nonnegative finite numbers")
    by_id = _check_bundle(model, train_data, "train")
    if validation_data is not None:
        val_ids = _check_bundle(model, validation_data, "validation")
        train_patients = {o["patient_key"] for o in by_id.values() if o["patient_key"] is not None}
        val_patients = {o["patient_key"] for o in val_ids.values() if o["patient_key"] is not None}
        if (set(by_id) & set(val_ids) or train_patients & val_patients or
                {o["isolation_key"] for o in by_id.values()} & {o["isolation_key"] for o in val_ids.values()}):
            raise ValueError("train/validation patient, record, or isolation leakage")
    output = resolve_artifact_path(output_dir)
    artifact_names = ("loss_history.json", "config.json", "bindings.json",
                      "coverage.json", "validation.json", "checkpoint.pt")
    if artifact_prefix is None:
        if output.exists() or output.is_symlink():
            raise FileExistsError("refusing existing output directory")
        if not output.parent.is_dir():
            raise FileNotFoundError("output parent must already exist")
        artifacts = {name: output / name for name in artifact_names}
    else:
        import re
        if not isinstance(artifact_prefix, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", artifact_prefix) is None:
            raise ValueError("artifact_prefix must be 1-80 safe ASCII characters")
        # Check both the supplied path and configured artifact-path mapping.
        for directory in (Path(output_dir).absolute(), output.absolute()):
            if ".." in directory.parts or any(p.is_symlink() for p in (directory, *directory.parents)):
                raise ValueError("flat output requires a directory path without symlinks or '..'")
        if not output.is_dir():
            raise NotADirectoryError("flat output directory must already exist")
        artifacts = {name: output / (artifact_prefix + "__" + name) for name in artifact_names}
        reservation = output / (artifact_prefix + "__reservation.json")
        for path in (*artifacts.values(), reservation):
            if path.exists() or path.is_symlink():
                raise FileExistsError("refusing existing flat artifact: " + str(path))
    bindings = copy.deepcopy({} if bindings is None else bindings)
    if artifact_prefix is not None:
        if "output_layout" in bindings:
            raise ValueError("output_layout is reserved for actual flat output bindings")
        bindings["output_layout"] = {"mode": "flat_prefixed", "artifact_prefix": artifact_prefix,
            "output_dir": str(output), "artifacts": {name: str(path) for name, path in artifacts.items()},
            "reservation": str(reservation)}
    _json(bindings)
    device = torch.device(device)
    if device.type != "cpu":
        raise ValueError("this bounded development trainer currently supports CPU only")
    model.to(device)
    candidates = {
        "A": [o for o in train_data["observations"] if bool((o["block"].expanded_feature_mask.sum(1) >= 2).any())],
        "B": list(train_data["distributions"]), "C": list(train_data["endpoints"])}
    candidates = {t: v for t, v in candidates.items() if t in tasks and weights[t] > 0 and v}
    training_unavailable = copy.deepcopy(train_data["unavailable"])
    if _weak_model(model):
        groups = {}
        for item in train_data['endpoints']:
            head = (item['source_id'], item['endpoint_name'])
            if head not in model.weak_supervisor.endpoint_keys:
                raise ValueError('training source/endpoint not registered in weak model')
            obs = by_id[item['baseline_ids'][0]]
            key = (head[0], head[1], obs['modality'], obs['unit'])
            groups.setdefault(key, set()).add(item['response'])
        eligible = {key for key, labels in groups.items() if labels == {0, 1}}
        for key in sorted(set(groups) - eligible):
            training_unavailable.append({'task': 'C', 'source_id': key[0], 'endpoint': key[1],
                'modality': key[2], 'unit': key[3], 'status': 'unavailable',
                'reason': 'training_fold_requires_both_classes_per_modality_unit'})
        if 'C' in candidates:
            candidates['C'] = [item for item in candidates['C']
                if (item['source_id'], item['endpoint_name'],
                    by_id[item['baseline_ids'][0]]['modality'], by_id[item['baseline_ids'][0]]['unit']) in eligible]
            if not candidates['C']:
                del candidates['C']
    if "A" in tasks and weights["A"] > 0:
        maskable_ids = {o["record_id"] for o in candidates.get("A", [])}
        for obs in train_data["observations"]:
            if obs["record_id"] not in maskable_ids:
                training_unavailable.append({"task": "A", "record_id": obs["record_id"],
                    "source_id": obs["source_id"], "status": "unavailable",
                    "reason": "no measured row has at least two features for a real masking target"})
    for task in tasks:
        if task not in candidates:
            training_unavailable.append({"task": task, "status": "unavailable",
                "reason": "no eligible positive-weight training events"})
    plan = {"format": TRAIN_FORMAT, "model_format": JOINT_FORMAT,
            "task_mode": task_mode, "task_weights": weights, "epochs": epochs,
            "max_optimizer_steps": max_optimizer_steps, "lr": lr, "seed": seed,
            "selection_policy": selection_policy, "scheduler": "source-patient-context-record-balanced-round-robin-v1",
            "scheduler_epoch_length": "maximum eligible task-list length; global successful-step cap",
            "scheduler_exposure": "source equal, patient/isolation equal within source; context then record cycles",
            "eligible_sources_by_task": {t: sorted({i["source_id"] for i in v}) for t, v in candidates.items()},
            "optimizer": "AdamW", "weight_decay": 0.01, "gradient_clip_norm": 1.0,
            "mask_probability": 0.3, "B_objective": "mean-of-available-mean-and-variance-MSE",
            "B_min_variance_observations_per_feature": 2,
            "registry_sha256": model.registry.sha256,
            "train_bundle_sha256": _digest(_bundle_binding(train_data)),
            "validation_bundle_sha256": None if validation_data is None else _digest(_bundle_binding(validation_data)),
            "bindings": bindings, "model_contract": model.get_extra_state()}
    contract_hash = _digest(plan)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    coverage, history = _empty_coverage(model), []
    if artifact_prefix is None:
        output.mkdir()
    else:
        _write(reservation, {"format": "bc-joint-flat-reservation-v1",
            "status": "reserved", "notice": "Reservation only; not evidence of successful completion. Retained on failure.",
            "output_layout": bindings["output_layout"], "contract_sha256": contract_hash})
        for path in artifacts.values():
            if path.exists() or path.is_symlink():
                raise FileExistsError("refusing existing flat artifact after reservation: " + str(path))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for epoch in range(epochs):
            epoch_length = min(max(map(len, candidates.values()), default=0), max_optimizer_steps - len(history))
            schedules = {task: iter(_balanced_task_events(items, task, seed=seed, epoch=epoch,
                                                        n_events=epoch_length))
                         for task, items in candidates.items()}
            for offset in range(epoch_length):
                if len(history) >= max_optimizer_steps:
                    break
                model.train()
                optimizer.zero_grad(set_to_none=True)
                components, events, sampled, sampling_events = {}, [], {}, {}
                for task, schedule in schedules.items():
                    item, sampling_event = next(schedule)
                    if task == "A":
                        result, block = _a_forward(model, item, _record_seed(seed + len(history), item["record_id"]))
                        target = result["target_mask"]
                        loss = (result["prediction"][target] - block.x[target].detach()).square().mean()
                        events.append(("A", _a_key(item), {"ids": block.feature_ids.cpu().tolist(),
                                       "counts": target.sum(0).cpu().tolist()}))
                        sampled[task] = item["record_id"]
                    elif task == "B":
                        pred, pmask, target, tmask, ids = _b_forward(model, item, by_id)
                        loss, _, mean_columns, var_columns = _b_losses(pred, pmask, target, tmask, ids)
                        if loss is None:
                            continue
                        events.append(("B", _context_key(item, by_id[item["baseline_ids"][0]]),
                                       {"ids": ids, "mean": mean_columns.cpu().tolist(), "variance": var_columns.cpu().tolist()}))
                        sampled[task] = item["distribution_id"]
                    else:
                        result = _c_forward(model, item, by_id)
                        if _weak_model(model):
                            from .weak_supervision import patient_binary_loss
                            loss = patient_binary_loss([result], [item['response']], [True])
                            key = _weak_key(item, by_id[item['baseline_ids'][0]])
                            sampling_event['selected_sample_ids'] = list(result['sample_ids'])
                            sampling_event['bag_seed'] = model.weak_seed
                        else:
                            loss = compute_virtual_patient_losses(result, response=item["response"])["response"]
                            key = _context_key(item, by_id[item["baseline_ids"][0]], True)
                        c_event = {"stage": "weak_baseline" if _weak_model(model) else ("baseline" if item["transition_mode"] == "disabled" else "conditional"),
                                   "endpoint_id": item["endpoint_id"], "endpoint_name": item["endpoint_name"]}
                        if _weak_model(model):
                            c_event['observed_train_label'] = item['response']
                        events.append(("C", key, c_event))
                        sampled[task] = item["endpoint_key"]
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("nonfinite " + task + " loss")
                    components[task] = loss
                    sampling_events[task] = sampling_event
                if not components:
                    continue
                total = sum(weights[t] * value for t, value in components.items())
                if not bool(torch.isfinite(total)):
                    raise FloatingPointError("nonfinite joint objective")
                total.backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients):
                    raise FloatingPointError("missing or nonfinite shared-model gradients")
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
                    raise FloatingPointError("nonfinite parameter after optimizer step")
                if model.staig_adapter is not None:
                    model.staig_adapter.record_optimizer_step()
                _update_coverage(coverage, events)
                history.append({"step": len(history) + 1, "epoch": epoch + 1,
                    "total": float(total.detach()), "losses": {t: float(v.detach()) for t, v in components.items()},
                    "gradient_norm_before_clip": float(norm), "sampled": sampled,
                    "sampling_events": sampling_events})
            if len(history) >= max_optimizer_steps:
                break
    exposure_counts = _exposure_counts(history)
    coverage["task_source_exposures"] = exposure_counts
    model.eval()
    validation = ({"rows": [], "examples": [], "unavailable": [{"reason": "validation not supplied"}]}
                  if validation_data is None else evaluate_joint(model, validation_data,
                    coverage=coverage, seed=seed, task_mode=task_mode))
    if model.staig_adapter is not None:
        coverage["staig_fusion"] = _fusion_coverage(model, train_data)
        plan["model_contract"] = model.get_extra_state()
        contract_hash = _digest(plan)
    metadata = {"format": TRAIN_FORMAT, "plan": plan, "contract_sha256": contract_hash,
                "coverage": coverage, "actual_optimizer_steps": len(history),
                "notice": "RESEARCH DEVELOPMENT ONLY; no clinical validation; no new section or migration",
                "selection": ("last successful step under predeclared fixed_epochs budget" if history else
                              "untrained: no eligible observed supervision"),
                "status": "trained" if history else "unavailable",
                "task_source_exposures": exposure_counts, "training_unavailable": training_unavailable}
    _write(artifacts["loss_history.json"], {"history": history, "contract_sha256": contract_hash,
        "task_source_exposures": exposure_counts, "training_unavailable": training_unavailable})
    _write(artifacts["config.json"], {"config": model.config.to_dict(), "plan": plan, "contract_sha256": contract_hash})
    _write(artifacts["bindings.json"], bindings)
    _write(artifacts["coverage.json"], coverage)
    _write(artifacts["validation.json"], validation)
    with artifacts["checkpoint.pt"].open("xb") as handle:
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "metadata": metadata}, handle)
    return {"output_dir": str(output), "checkpoint": str(artifacts["checkpoint.pt"]),
            "output_mode": "new_directory" if artifact_prefix is None else "flat_prefixed",
            "artifact_prefix": artifact_prefix,
            "actual_optimizer_steps": len(history), "task_mode": task_mode,
            "contract_sha256": contract_hash, "coverage": coverage,
            "validation": validation, "loss_history": history, "metadata": metadata,
            "status": metadata["status"], "task_source_exposures": exposure_counts,
            "training_unavailable": training_unavailable}


def load_joint_checkpoint(path, trust_checkpoint=False, *, registry=None, condition_names=None,
                          response_endpoint_names=None, device="cpu"):
    """Load only trusted local joint checkpoints, returning (model, metadata).

    weights_only is not a guarantee against malicious files in PyTorch 2.5.
    Optional expected registry/vocabularies provide independent caller binding.
    """
    if trust_checkpoint is not True:
        raise PermissionError("explicit trust_checkpoint=True required; never load untrusted pickle containers")
    with resolve_artifact_path(path).open("rb") as handle:
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"model_state", "optimizer_state", "metadata"}:
        raise ValueError("not a joint checkpoint")
    metadata = checkpoint["metadata"]
    if not isinstance(metadata, dict) or metadata.get("format") != TRAIN_FORMAT:
        raise ValueError("unsupported joint checkpoint format")
    plan = metadata.get("plan")
    if not isinstance(plan, dict) or _digest(plan) != metadata.get("contract_sha256"):
        raise ValueError("joint plan binding hash mismatch")
    contract = plan["model_contract"]
    saved = contract["registry"]
    frozen = FeatureRegistry(tuple(saved["keys"]), saved["reference_version"], saved["source_scope"])
    if frozen.sha256 != saved["sha256"] or frozen.sha256 != plan["registry_sha256"]:
        raise ValueError("checkpoint registry binding mismatch")
    if registry is not None and (registry.sha256 != frozen.sha256 or registry.keys != frozen.keys):
        raise ValueError("supplied registry differs from checkpoint")
    virtual = contract["virtual_contract"]
    for supplied, name in ((condition_names, "condition_names"), (response_endpoint_names, "response_endpoint_names")):
        if supplied is not None and list(supplied) != virtual[name]:
            raise ValueError("supplied " + name + " differs from checkpoint vocabulary")
    config = ModelConfig(**virtual["model_config"])
    adapter = None
    if "staig_fusion" in contract:
        from .joint_staig import JointSTAIGAdapter
        adapter = JointSTAIGAdapter.from_contract(contract["staig_fusion"])
    model_type = JointBCModel
    model_options = {}
    if 'weak_joint' in contract:
        from .weak_joint_model import WeakJointBCModel
        weak = contract['weak_joint']
        if not isinstance(weak, dict) or weak.get('format') != WeakJointBCModel.FORMAT or 'probe_model_format' in contract:
            raise ValueError('unsupported weak model contract')
        model_type = WeakJointBCModel
        model_options = {'endpoint_keys': weak['endpoint_keys'], 'max_blocks': weak['max_blocks'],
                         'seed': weak['seed'], 'probe_encoder': weak['probe_encoder']}
    elif "probe_model_format" in contract:
        from .probe_model import ProbeJointBCModel
        if contract["probe_model_format"] != ProbeJointBCModel.FORMAT:
            raise ValueError("unsupported probe model contract")
        model_type = ProbeJointBCModel
    model = model_type(config, frozen, condition_names=virtual["condition_names"],
                       response_endpoint_names=virtual["response_endpoint_names"], staig_adapter=adapter, **model_options)
    if model.get_extra_state() != contract:
        raise ValueError("unsupported or inconsistent model contract")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if adapter is not None:
        from .joint_staig import parameter_sha
        if parameter_sha(adapter.net) != adapter._expected_net_sha:
            raise ValueError("STAIG net parameter SHA256 mismatch")
        del adapter._expected_net_sha
        if metadata["coverage"].get("staig_fusion", {}).get("contract") != adapter.contract():
            raise ValueError("STAIG coverage/checkpoint contract mismatch")
    if metadata["coverage"].get("registry_sha256") != frozen.sha256:
        raise ValueError("checkpoint coverage registry mismatch")
    if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise FloatingPointError("checkpoint contains nonfinite parameters")
    model.to(device).eval()
    return model, metadata
