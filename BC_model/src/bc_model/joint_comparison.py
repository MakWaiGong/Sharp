"""Metadata-only, native-only common comparison contracts; never opens payloads.

A digest binds declarations, not authenticity, execution, or absence of hidden IO.
This module deliberately does not import joint_data (numpy/torch/payload loaders).
"""
from collections import Counter
from copy import deepcopy
import re
import unicodedata

from .joint_split import canonical_sha256, validate_assignments

__all__ = ["propose_comparison_budget", "verify_comparison_budget", "audit_run_access"]
VERSION = "bc_joint_comparison_v1"
SPLITS = ("train", "validation", "test")
DEFAULT_PREPROCESSING = {
    "raw_counts": "same_declared_raw_counts_and_hash_per_record",
    "qc": "identical_prespecified_units_no_model_specific_filtering",
    "features": "identical_exact_feature_ids_per_record",
    "fit_scope": "train",
    "heldout": "frozen_transform_only",
    "native_methods": "allowed_with_same_inputs_qc_features_and_train_fit_scope",
}
DEFAULT_SELECTION = {
    "seed": 0, "selection_basis": "prespecified_metadata_only",
    "train_rule": "fit_only", "validation_rule": "checkpoint_selection_only",
    "test_rule": "frozen_evaluation_only", "trial_count": 1, "subsets": {},
}
LIMITATIONS = [
    "Metadata declarations are not payload/coordinate/identity authentication.",
    "No baseline training or evaluation is performed by this artifact.",
    "An actual ledger proves only reported access, not absence of hidden access.",
    "Digests are content bindings, not signatures; retain trusted originals externally.",
    "Hospital/external evaluation is not implemented by this budget.",
]


def _text(value, field):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(field + " must be a nonempty trimmed string")
    return value


def _ids(value, field, *, empty=False):
    if type(value) is not list or (not value and not empty):
        raise ValueError(field + " must be an explicit ID list")
    for item in value:
        _text(item, field)
    if len(value) != len(set(value)):
        raise ValueError(field + " contains duplicate IDs")
    return sorted(value)


def _sha(value, field):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(field + " must be a lowercase SHA256")
    return value


def _hospital(row):
    def match(value):
        if type(value) is str:
            parts = re.split(r"[/.:]", unicodedata.normalize("NFKC", value).casefold().replace("\\", "/"))
            return any(re.sub(r"[^a-z0-9]", "", p) in {"tnbchospital40", "hospitaltnbc40"} for p in parts)
        if type(value) is list:
            return any(match(v) for v in value)
        return False
    return any(match(v) for v in row.values())


def _split_projection(rows):
    # Same contract as joint_data.split_records, with aliases retained for sealing.
    fields = ("record_id", "source_id", "patient_key", "identity_evidence",
              "isolation_key", "source_role", "stratum", "phase", "path")
    result = []
    for row in rows:
        item = {k: row.get(k) for k in fields}
        for key in ("aliases", "source_aliases"):
            if key in row:
                item[key] = row[key]
        result.append(item)
    return result


def _resources(resources):
    if resources is None:
        return []
    if type(resources) is not list:
        raise ValueError("extra_resources must be an explicit list (default none)")
    result, seen = [], set()
    fields = {"resource_id", "sha256", "role", "input_token", "record_ids", "allowed_stages", "fit_scope"}
    for raw in resources:
        if type(raw) is not dict or set(raw) != fields:
            raise ValueError("each shared resource requires exactly " + ", ".join(sorted(fields)))
        item = deepcopy(raw)
        rid = _text(item["resource_id"], "resource_id")
        if rid in seen:
            raise ValueError("duplicate resource_id")
        seen.add(rid)
        _sha(item["sha256"], "resource sha256")
        _text(item["role"], "resource role")
        if item["input_token"] is not None:
            _text(item["input_token"], "resource input_token")
        item["record_ids"] = _ids(item["record_ids"], "resource record_ids", empty=True)
        item["allowed_stages"] = _ids(item["allowed_stages"], "allowed_stages")
        if not set(item["allowed_stages"]) <= set(SPLITS) or item["fit_scope"] not in ("train", "none"):
            raise ValueError("resource fits must be train-only; stages must be train/validation/test")
        if item["fit_scope"] == "train" and "train" not in item["allowed_stages"]:
            raise ValueError("fit resource must declare train access")
        result.append(item)
    return sorted(result, key=lambda x: x["resource_id"])


def _policies(preprocessing, selection):
    preprocessing = deepcopy(DEFAULT_PREPROCESSING if preprocessing is None else preprocessing)
    if type(preprocessing) is not dict or any(preprocessing.get(k) != v for k, v in DEFAULT_PREPROCESSING.items()):
        raise ValueError("preprocessing must preserve common raw-count/QC/features/train-only fit invariants")
    if set(preprocessing) - set(DEFAULT_PREPROCESSING) - {"native_method_details", "qc_specification"}:
        raise ValueError("unknown preprocessing policy field")
    selection = deepcopy(DEFAULT_SELECTION if selection is None else selection)
    if type(selection) is not dict or set(selection) != set(DEFAULT_SELECTION):
        raise ValueError("selection_policy requires exact seed/rules/trial_count/subsets fields; caps are not subset evidence")
    for key in ("selection_basis", "train_rule", "validation_rule", "test_rule"):
        if selection[key] != DEFAULT_SELECTION[key]:
            raise ValueError("selection may not use results for sampling or test for tuning")
    if type(selection["seed"]) is not int or not 0 <= selection["seed"] < 2**64:
        raise ValueError("selection seed must be an unsigned 64-bit integer")
    if type(selection["trial_count"]) is not int or selection["trial_count"] < 1:
        raise ValueError("trial_count must be positive")
    if type(selection["subsets"]) is not dict:
        raise ValueError("subsets must map record IDs to exact unit_ids and feature_ids")
    for rid, subset in selection["subsets"].items():
        _text(rid, "subset record_id")
        if type(subset) is not dict or set(subset) != {"unit_ids", "feature_ids"}:
            raise ValueError("subset requires exact unit_ids and feature_ids, not max_units/max_features")
        for key in subset:
            subset[key] = _ids(subset[key], key)
    return preprocessing, selection


def _token_present(row, token, resources, split):
    declarations = row.get("declared_inputs", [])
    evidence = row.get("input_evidence", {})
    if type(declarations) is not list or type(evidence) is not dict:
        return False
    if token == "gene_expression":
        return row.get("modality") == "rna"
    if token == "spatial_coordinates":
        return row.get("has_coordinates") is not False and (row.get("has_coordinates") is True or token in declarations) and bool(
            row.get("coordinate_unit") and row.get("coordinate_evidence"))
    if token == "supported_spatial_lattice":
        return token in declarations and bool(evidence.get(token))
    if token in {"registered_histology", "single_cell_reference", "cell_type_reference_signatures"}:
        return token in declarations and bool(evidence.get(token)) and any(
            r["input_token"] == token and split in r["allowed_stages"]
            and (not r["record_ids"] or row["record_id"] in r["record_ids"])
            for r in resources)
    # Unknown tokens cannot be satisfied by prose or arbitrary booleans.
    return False


def _axes(row, selection, pending):
    rid = row["record_id"]
    units, features = row.get("unit_ids"), row.get("feature_ids", row.get("feature_keys"))
    for value, name in ((units, "unit_ids"), (features, "feature_ids")):
        if value is not None:
            _ids(value, name)
    subset = selection["subsets"].get(rid)
    if subset is not None:
        if units is None or features is None:
            raise ValueError("subset requires declared full unit/feature axes: " + rid)
        if not set(subset["unit_ids"]) <= set(units) or not set(subset["feature_ids"]) <= set(features):
            raise ValueError("subset contains IDs outside metadata axes: " + rid)
        units, features = subset["unit_ids"], subset["feature_ids"]
    if units is None or features is None:
        pending.append("exact_unit_feature_ids_missing:" + rid)
    return {"unit_ids": None if units is None else sorted(units),
            "feature_ids": None if features is None else sorted(features)}


def _groups(manifest, rows, assignments, task, endpoint):
    groups, target_ids, excluded = [], set(), []
    items = manifest.get("distribution_groups" if task == "B" else "clinical_endpoints", [])
    if type(items) is not list:
        raise ValueError("task groups must be a list")
    seen = set()
    for group in items:
        key_field = "distribution_id" if task == "B" else "endpoint_key"
        key = _text(group.get(key_field), key_field)
        if key in seen:
            raise ValueError("duplicate task group ID")
        seen.add(key)
        if task == "C" and group.get("endpoint_name") != endpoint:
            excluded.append({"group_id": key, "reasons": ["different_endpoint"]})
            continue
        base = _ids(group.get("baseline_record_ids"), "baseline_record_ids")
        post = _ids(group.get("post_record_ids"), "post_record_ids") if task == "B" else []
        if set(base) & set(post) or any(rid not in rows for rid in base + post):
            raise ValueError("invalid task-group observations")
        patient = _text(group.get("patient_key"), "group patient_key")
        if any(rows[rid].get("patient_key") != patient for rid in base + post):
            raise ValueError("group must belong to one global patient")
        if any(rows[rid]["phase"] != "baseline" for rid in base):
            raise ValueError("B/C inputs must be baseline")
        if any(rows[rid]["phase"] not in ("post", "on_treatment") for rid in post):
            raise ValueError("B targets must be originally declared followup")
        if len({assignments[rid] for rid in base + post}) != 1:
            raise ValueError("task group crosses splits")
        if any(rows[rid]["source_id"] != group.get("source_id") for rid in base + post):
            raise ValueError("group source does not match observation source")
        if task == "B":
            _text(group.get("pair_evidence"), "pair_evidence")
            organ = _text(group.get("same_organ_evidence"), "same_organ_evidence")
            if organ.casefold() in {"unknown", "none", "unavailable"} or group.get("aggregation") != "pooled_units":
                raise ValueError("B requires original paired, organ-comparable pooled_units targets")
            if len({(rows[r]["modality"], rows[r]["unit"]) for r in base + post}) != 1:
                raise ValueError("B cannot mix modalities or observation scales")
        else:
            _text(group.get("label_evidence"), "label_evidence")
            if type(group.get("response")) not in (int, float) or group["response"] not in (0, 1):
                raise ValueError("C requires a declared binary endpoint label, not a proxy")
        groups.append({"group_id": key, "source_id": group["source_id"], "patient_key": patient,
                       "baseline_record_ids": base, "post_record_ids": post,
                       "split": assignments[base[0]], "original_group_sha256": canonical_sha256(group)})
        target_ids.update(base + post)
    if task == "C":
        identities = [(g["patient_key"], endpoint) for g in groups]
        if len(identities) != len(set(identities)):
            raise ValueError("duplicate patient/endpoint supervision")
    return groups, target_ids, excluded


def propose_comparison_budget(manifest, assignments, *, task, output_kind, model_ids,
                              capability_catalog, endpoint_name=None,
                              evaluation_mode="inductive", extra_resources=None,
                              preprocessing_policy=None, selection_policy=None):
    """Return a JSON-compatible frozen declaration; no IO, training or file writer.

    C requires one exact endpoint. Unknown/unsupported models make the WHOLE
    comparison unavailable. Exact unit/feature IDs absent => pending review, not
    access equivalence. All fits, including resource/preprocessing fits, are train-only.
    """
    for value in (manifest, assignments, capability_catalog):
        canonical_sha256(value)
    if type(manifest) is not dict or manifest.get("version") != "bc_joint_manifest_v1":
        raise ValueError("unsupported joint manifest")
    if task not in ("A", "B", "C") or evaluation_mode not in ("inductive", "transductive"):
        raise ValueError("invalid task/evaluation_mode")
    _text(output_kind, "output_kind")
    if task == "C":
        _text(endpoint_name, "C endpoint_name")
    elif endpoint_name is not None:
        raise ValueError("endpoint_name is allowed only for C")
    models = _ids(model_ids, "model_ids")
    preprocessing, selection = _policies(preprocessing_policy, selection_policy)
    resources = _resources(extra_resources)
    raw_rows = manifest.get("observations")
    if type(raw_rows) is not list or not raw_rows:
        raise ValueError("manifest requires observations")
    validate_assignments(_split_projection(raw_rows), assignments)
    rows = {r["record_id"]: r for r in raw_rows}
    for row in rows.values():
        _text(row.get("sample_id"), "sample_id")
        _sha(row.get("file_sha256"), "file_sha256")
        _text(row.get("value_transform"), "value_transform")
        if row.get("phase") not in {"baseline", "post", "on_treatment", "unknown"}:
            raise ValueError("invalid observation phase")
        if row.get("unit") not in {"cell", "spot", "roi", "aoi", "fov"} or row.get("modality") not in {"rna", "probe", "protein", "image_embedding"}:
            raise ValueError("invalid observation modality/unit")
    if set(selection["subsets"]) - set(rows):
        raise ValueError("subset refers to unknown record")
    for resource in resources:
        if set(resource["record_ids"]) - set(rows):
            raise ValueError("resource refers to unknown record")
    catalog_rows = capability_catalog.get("models", [])
    if type(catalog_rows) is not list:
        raise ValueError("capability_catalog requires models list")
    catalog = {}
    for item in catalog_rows:
        mid = _text(item.get("model_id"), "catalog model_id")
        if mid in catalog:
            raise ValueError("duplicate model capability")
        catalog[mid] = item
    fatal, pending, model_checks = [], [], []
    for resource in resources:
        pending.append("extra_resource_provenance_requires_review:" + resource["resource_id"])
        if _hospital(resource) or any(assignments[rid] == "external" or rows[rid]["source_role"] != "public" or _hospital(rows[rid]) for rid in resource["record_ids"]):
            fatal.append("hospital_or_external_resource_forbidden:" + resource["resource_id"])
        if resource["role"] not in {"pretrainedweights", "STAIG", "images", "referenceannotations", "single_cell_reference", "cell_type_reference_signatures"}:
            fatal.append("unregistered_resource_role:" + resource["resource_id"])
    requirements = {}
    for mid in models:
        capability = catalog.get(mid)
        reasons = []
        if capability is None:
            reasons.append("unknown_model")
        elif task not in capability.get("native_tasks", []) or output_kind not in capability.get("native_outputs", {}).get(task, []):
            reasons.append("native_output_unsupported_no_automatic_extension")
        else:
            tokens = capability.get("required_inputs_by_output", {}).get(task, {}).get(output_kind)
            if type(tokens) is not list or any(type(t) is not str for t in tokens):
                reasons.append("required_input_tokens_not_registered")
            else:
                requirements[mid] = sorted(set(tokens))
            review = capability.get("execution_review", {})
            reviewed = (review.get("status") == "approved" and evaluation_mode in review.get("evaluation_modes", [])
                        and review.get("fit_scope") == "train" and bool(review.get("evidence")))
            if not reviewed:
                pending.append("execution_mode_unreviewed:" + mid + ":" + evaluation_mode)
            if review.get("status") == "approved" and evaluation_mode not in review.get("evaluation_modes", []):
                reasons.append("evaluation_mode_not_supported_by_review")
            if review.get("fit_scope") not in (None, "train"):
                reasons.append("execution_requires_nontrain_fit")
        fatal.extend(mid + ":" + r for r in reasons)
        model_checks.append({"model_id": mid, "native_output_supported": not reasons,
                             "reasons": reasons, "required_input_tokens": requirements.get(mid, []),
                             "capability_sha256": None if capability is None else canonical_sha256(capability)})
    if task == "A":
        groups, candidates, excluded_groups = [], {rid for rid, row in rows.items() if row["phase"] == "baseline"}, []
    else:
        groups, candidates, excluded_groups = _groups(manifest, rows, assignments, task, endpoint_name)
    reasons_by_id = {rid: [] for rid in rows}
    for rid, row in rows.items():
        reasons = reasons_by_id[rid]
        if rid not in candidates:
            reasons.append("outside_task_baseline_budget" if task == "A" else "outside_requested_pair_or_endpoint")
        if assignments[rid] == "external" or row["source_role"] != "public" or _hospital(row):
            reasons.append("hospital_or_external_excluded")
        for mid, tokens in requirements.items():
            for token in tokens:
                if not _token_present(row, token, resources, assignments[rid]):
                    reasons.append("missing_necessary_input:" + mid + ":" + token)
        if fatal:
            reasons.append("comparison_unavailable_for_requested_model_set")
    # Fixed-point group closure also covers overlapping original pairs.
    rejected_groups = set()
    changed = True
    while changed:
        changed = False
        for group in groups:
            ids = group["baseline_record_ids"] + group["post_record_ids"]
            rejected = [rid for rid in ids if reasons_by_id[rid]]
            if rejected and group["group_id"] not in rejected_groups:
                rejected_groups.add(group["group_id"])
                reason = "incomplete_common_group:" + group["group_id"]
                for rid in ids:
                    reasons_by_id[rid].append(reason)
                excluded_groups.append({"group_id": group["group_id"], "reasons": [reason], "rejected_record_ids": rejected})
                changed = True
    included = sorted(rid for rid, reasons in reasons_by_id.items() if not reasons)
    if not included:
        fatal.append("empty_strict_common_eligible_universe")
    included_set = set(included)
    groups = [g for g in groups if set(g["baseline_record_ids"] + g["post_record_ids"]) <= included_set]
    records, payload, labels = [], [], []
    for rid in included:
        row, split = rows[rid], assignments[rid]
        axes = _axes(row, selection, pending)
        if row["value_transform"] not in ("raw_counts", "counts"):
            pending.append("raw_counts_declaration_requires_review:" + rid)
        identity = "declared_global_patient" if row.get("patient_key") and row.get("identity_scope") == "global" else "source_local_or_unknown_identity_not_patient_independence"
        record = {k: row.get(k) for k in ("record_id", "source_id", "sample_id", "patient_key", "isolation_key", "identity_evidence", "phase", "modality", "unit", "value_transform", "file_sha256")}
        record.update(axes, split=split, identity_status=identity)
        records.append(record)
        role = ("fit_input" if split == "train" else "predict_input")
        if task == "B" and row["phase"] != "baseline":
            role = "fit_target" if split == "train" else "score_target"
        payload.append({"stage": split, "split": split, "role": role,
                        "record_id": rid, "source_id": row["source_id"], "sample_id": row["sample_id"],
                        "unit_ids": axes["unit_ids"], "feature_ids": axes["feature_ids"],
                        "sha256": row["file_sha256"]})
    if task == "C":
        endpoint_index = {e["endpoint_key"]: e for e in manifest.get("clinical_endpoints", [])}
        for group in groups:
            entry = endpoint_index[group["group_id"]]
            labels.append({"stage": group["split"], "split": group["split"],
                           "role": "fit_target" if group["split"] == "train" else "score_target",
                           "source_id": group["source_id"], "patient_key": group["patient_key"],
                           "endpoint_key": group["group_id"], "endpoint_name": endpoint_name,
                           "baseline_record_ids": group["baseline_record_ids"],
                           "label_sha256": canonical_sha256({"response": entry["response"], "label_evidence": entry["label_evidence"]})})
    for group in groups:
        group["feature_contract"] = {r["record_id"]: r["feature_ids"] for r in records
                                     if r["record_id"] in group["baseline_record_ids"] + group["post_record_ids"]}
    resource_ledger = []
    for resource in resources:
        for stage in resource["allowed_stages"]:
            resource_ledger.append({"stage": stage, "resource_id": resource["resource_id"],
                                    "sha256": resource["sha256"], "role": resource["role"],
                                    "fit": stage == "train" and resource["fit_scope"] == "train",
                                    "record_ids": resource["record_ids"]})
    for split in SPLITS:
        if not any(r["split"] == split for r in records):
            pending.append("no_common_records_in_split:" + split)
    budget = {
        "schema_version": VERSION,
        "status": "unavailable" if fatal else "pending_execution_review" if pending else "declared_budget_only",
        "task": task, "output_kind": output_kind, "endpoint_name": endpoint_name,
        "model_ids": models, "evaluation_mode": evaluation_mode,
        "unavailable_reasons": sorted(set(fatal)), "pending_reviews": sorted(set(pending)),
        "model_checks": model_checks,
        "bindings": {"manifest_sha256": canonical_sha256(manifest), "assignments_sha256": canonical_sha256(assignments),
                     "capabilities_sha256": canonical_sha256(capability_catalog)},
        "global_assignments": deepcopy(assignments),
        "global_split_records": [{k: rows[rid].get(k) for k in ("record_id", "source_id", "sample_id", "patient_key", "isolation_key", "identity_scope", "identity_evidence", "source_role")} for rid in sorted(rows)],
        "included_record_ids": included,
        "excluded_records": [{"record_id": rid, "reasons": sorted(set(reasons_by_id[rid]))}
                             for rid in sorted(rows) if reasons_by_id[rid]],
        "split_record_ids": {s: [rid for rid in included if assignments[rid] == s] for s in SPLITS},
        "records": records, "groups": groups, "excluded_groups": sorted(excluded_groups, key=lambda g: g["group_id"]),
        "extra_resources": resources, "preprocessing_policy": preprocessing, "selection_policy": selection,
        "expected_access": {"payload_access_ledger": payload, "label_access_ledger": labels,
                            "resource_access_ledger": resource_ledger,
                            "fit_record_ids": [r["record_id"] for r in records if r["split"] == "train"],
                            "fit_resource_ids": [r["resource_id"] for r in resources if r["fit_scope"] == "train"]},
        "identity_claim": "global declared keys are preserved; source-local/unknown keys do not establish patient independence",
        "test_access_policy": "frozen evaluation only; this proposal never authorizes automatic test loading",
        "fit_policy": "all learned preprocessing/model/resource fitting uses train only, in either evaluation mode",
        "supervision_policy": "A baseline only, no labels; B original baseline/followup pairs only; C selected endpoint baseline/labels only",
        "limitations": LIMITATIONS.copy(),
    }
    budget["budget_sha256"] = canonical_sha256(budget)
    return budget


def verify_comparison_budget(budget, manifest=None, assignments=None, capability_catalog=None):
    """Raise ValueError on mutation; return True. With originals, regenerate ALL fields.

    Without originals this is self-integrity only; an attacker can recompute SHA256.
    Never use an untrusted digest as a signature or an execution approval.
    """
    if type(budget) is not dict or budget.get("schema_version") != VERSION:
        raise ValueError("unsupported comparison budget")
    body = {k: v for k, v in budget.items() if k != "budget_sha256"}
    if budget.get("budget_sha256") != canonical_sha256(body):
        raise ValueError("comparison budget digest mismatch")
    provided = (manifest is not None, assignments is not None, capability_catalog is not None)
    if any(provided) and not all(provided):
        raise ValueError("verification needs all three trusted originals or none")
    if all(provided):
        expected = propose_comparison_budget(manifest, assignments, task=budget["task"], output_kind=budget["output_kind"],
            model_ids=budget["model_ids"], capability_catalog=capability_catalog, endpoint_name=budget["endpoint_name"],
            evaluation_mode=budget["evaluation_mode"], extra_resources=budget["extra_resources"],
            preprocessing_policy=budget["preprocessing_policy"], selection_policy=budget["selection_policy"])
        if canonical_sha256(expected) != canonical_sha256(budget):
            raise ValueError("comparison differs from trusted manifest/assignments/capabilities or full regeneration")
    return True


def _ledger_diff(expected, actual):
    """Multiset comparison includes every submitted field; extras never disappear."""
    if type(expected) is not list or any(type(x) is not dict for x in expected):
        return {"missing": [], "excess": deepcopy(actual) if type(actual) is list else [],
                "errors": ["reference ledger must be an explicit list of objects"]}
    if type(actual) is not list or any(type(x) is not dict for x in actual):
        return {"missing": deepcopy(expected), "excess": [], "errors": ["ledger must be an explicit list of objects"]}
    def canonical(entry):
        result = deepcopy(entry)
        for key in ("unit_ids", "feature_ids", "baseline_record_ids", "record_ids"):
            if key in result and result[key] is not None:
                result[key] = _ids(result[key], key, empty=True)
        return result
    try:
        expected_rows, actual_rows = [canonical(e) for e in expected], [canonical(e) for e in actual]
        expected_counts = Counter(canonical_sha256(e) for e in expected_rows)
        actual_counts = Counter(canonical_sha256(e) for e in actual_rows)
        lookup = {canonical_sha256(e): e for e in expected_rows + actual_rows}
        return {"missing": [lookup[k] for k, n in sorted((expected_counts - actual_counts).items()) for _ in range(n)],
                "excess": [lookup[k] for k, n in sorted((actual_counts - expected_counts).items()) for _ in range(n)], "errors": []}
    except (ValueError, TypeError) as error:
        return {"missing": deepcopy(expected), "excess": deepcopy(actual), "errors": [str(error)]}


def _audit_one(budget, run):
    if type(run) is not dict:
        raise ValueError("run_record must be a JSON object")
    canonical_sha256(run)
    errors = []
    expected_fields = {"budget_sha256": budget["budget_sha256"], "evaluation_mode": budget["evaluation_mode"],
                       "preprocessing_policy_sha256": canonical_sha256(budget["preprocessing_policy"]),
                       "selection_policy_sha256": canonical_sha256(budget["selection_policy"]),
                       "selection_usage": {"seed": budget["selection_policy"]["seed"],
                                           "trial_count": budget["selection_policy"]["trial_count"],
                                           "selection_split": "validation", "test_tuning": False}}
    for key, value in expected_fields.items():
        if canonical_sha256(run.get(key)) != canonical_sha256(value):
            errors.append("run_contract_mismatch:" + key)
    if run.get("model_id") not in budget["model_ids"]:
        errors.append("run_model_not_in_budget")
    if run.get("ledger_kind") != "actual":
        errors.append("actual_access_ledger_required_not_declared_budget_copy")
    deltas = {key: _ledger_diff(budget["expected_access"][key], run.get(key))
              for key in ("payload_access_ledger", "label_access_ledger", "resource_access_ledger")}
    for key in ("fit_record_ids", "fit_resource_ids"):
        try:
            if _ids(run.get(key), key, empty=True) != sorted(budget["expected_access"][key]):
                errors.append("fit_scope_mismatch:" + key)
        except ValueError as error:
            errors.append(str(error))
    unresolved = any(r["unit_ids"] is None or r["feature_ids"] is None for r in budget["records"])
    if unresolved:
        errors.append("exact_axis_contract_missing_cannot_establish_access_equivalence")
    matched = not errors and all(not d["missing"] and not d["excess"] and not d["errors"] for d in deltas.values())
    ready = budget["status"] == "declared_budget_only"
    return {"model_id": run.get("model_id"), "reported_access_matches_budget": matched,
            "strict_comparison_eligible": matched and ready,
            "status": "reported_access_matches" if matched else "access_mismatch",
            "errors": errors, "differences": deltas,
            "budget_execution_status": budget["status"], "limitations": LIMITATIONS.copy()}


def audit_run_access(budget, run_record):
    """Audit one actual union ledger, or a list of exactly two runs for equivalence.

    Stages/roles/source/sample/unit/feature/endpoint/hashes/fit resources are exact.
    Ledger multiplicity is compared too. Repeated raw IO events should first be
    aggregated into one union entry per stage/role/record by the external recorder.
    No run, including a perfectly matching supplied ledger, proves no hidden IO.
    """
    verify_comparison_budget(budget)
    if type(run_record) is not list:
        return _audit_one(budget, run_record)
    if len(run_record) != 2:
        raise ValueError("cross-run comparison requires exactly two actual run records")
    audits = [_audit_one(budget, run) for run in run_record]
    keys = ("payload_access_ledger", "label_access_ledger", "resource_access_ledger")
    differences = {key: _ledger_diff(run_record[0].get(key, []), run_record[1].get(key)) for key in keys}
    ledger_equal = all(not d["missing"] and not d["excess"] and not d["errors"] for d in differences.values())
    context_keys = ("evaluation_mode", "fit_record_ids", "fit_resource_ids", "preprocessing_policy_sha256",
                    "selection_policy_sha256", "selection_usage", "budget_sha256")
    mismatches = [key for key in context_keys if run_record[0].get(key) != run_record[1].get(key)]
    same_reported = ledger_equal and not mismatches and all(a["reported_access_matches_budget"] for a in audits)
    return {"same_reported_access": same_reported, "strict_comparison_eligible": same_reported and all(a["strict_comparison_eligible"] for a in audits),
            "audits": audits, "cross_run_differences": differences, "context_mismatches": mismatches,
            "limitations": LIMITATIONS.copy()}
