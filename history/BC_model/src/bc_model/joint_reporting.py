"""Validation-only, in-memory research reporting; never loads training data.

Public functions return strict JSON-compatible dictionaries. See
``docs/JOINT_VALIDATION.md`` for the aggregation and figure contracts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import numbers
import re
from collections import defaultdict
from pathlib import Path
from .artifact_paths import resolve_artifact_path
from .joint_objectives import RECONSTRUCTION, MOMENTS, DIRECT_RESPONSE, V1_KEYS, objective_name

__all__ = ["summarize_validation", "write_validation_report"]
_DEFINITION = ("task", "endpoint", "modality", "unit", "metric_scale")
_REQUIRED = ("record_id", "source_id", "patient_key", "isolation_key", "task",
             "endpoint", "modality", "unit", "split", "status", "reason",
             "metrics", "metric_scale", "n_units", "n_features")
_C_METRICS = ("brier", "roc_auc", "average_precision")
_NOTICE = "RESEARCH DEVELOPMENT VALIDATION — NOT CLINICAL"


def _text(value, name, nullable=False):
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string" + (" or null" if nullable else ""))
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _identity(row, global_patients=False):
    if row["patient_key"] is not None:
        return (None if global_patients else row["source_id"], "patient", row["patient_key"])
    if row["isolation_key"] is not None:
        return (row["source_id"], "isolation", row["isolation_key"])
    return (row["source_id"], "record", row["record_id"])


def _rows(rows):
    result, seen, c_seen = [], set(), set()
    for index, original in enumerate(rows):
        if not isinstance(original, dict):
            raise ValueError(f"row {index} must be a dict")
        missing = set(_REQUIRED) - original.keys()
        if missing:
            raise ValueError(f"row {index} missing fields: {sorted(missing)}")
        row = {key: original[key] for key in _REQUIRED}
        if row["split"] != "validation":
            raise ValueError("only split='validation' is allowed; train/test/external are forbidden")
        for key in ("record_id", "source_id", "modality", "metric_scale"):
            _text(row[key], key)
        for key in ("patient_key", "isolation_key", "endpoint", "reason"):
            _text(row[key], key, nullable=True)
        row["task"] = objective_name(row["task"])
        if row["unit"] not in ("cell", "spot", "roi", "aoi", "fov"):
            raise ValueError("invalid task or unit")
        if row["status"] not in ("available", "unavailable"):
            raise ValueError("invalid status")
        if row["status"] == "unavailable" and row["reason"] is None:
            row["reason"] = "caller marked unavailable; reason not supplied"
        for key in ("n_units", "n_features"):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
            row[key] = int(value)
        if not isinstance(row["metrics"], dict):
            raise ValueError("metrics must be a dict")
        row["metrics"] = {_text(name, "metric name"): None if value is None else _number(value, name)
                          for name, value in row["metrics"].items()}
        record_key = (row["source_id"], row["record_id"])
        if record_key in seen:
            raise ValueError("duplicate source/record_id")
        seen.add(record_key)
        if row["task"] == DIRECT_RESPONSE:
            response_key = (_identity(row), row["endpoint"])
            if response_key in c_seen:
                raise ValueError("duplicate response for source/patient-or-fallback/endpoint")
            c_seen.add(response_key)
            y, probability = original.get("y_true"), original.get("probability")
            if y is not None:
                if isinstance(y, bool) or not isinstance(y, numbers.Real) or y not in (0, 1):
                    raise ValueError("y_true must be 0, 1 or null")
                y = int(y)
            if probability is not None:
                probability = _number(probability, "probability")
                if not 0 <= probability <= 1:
                    raise ValueError("probability must be in [0, 1]")
            row.update(y_true=y, probability=probability)
        result.append(row)
    return result


def _mean(values):
    # Divide before summing to avoid overflow from finite, large observations.
    return math.fsum(value / len(values) for value in values) if values else None


def _counts(identities):
    identities = set(identities)
    patients = sum(identity[1] == "patient" for identity in identities)
    fallback = len(identities) - patients
    basis = "patient" if patients and not fallback else "mixed_patient_and_nonpatient_groups" if patients else "nonpatient_groups" if fallback else "none"
    return {"n_groups": len(identities), "n_patients": patients,
            "n_nonpatient_groups": fallback, "identity_basis": basis,
            "patient_independence_established": False}


def _metric(value, identities, reason=None):
    return {"value": value, **_counts(identities),
            "n_sources": len({identity[0] for identity in identities}), "reason": reason}


def _classification(rows, global_patients=False):
    usable = [row for row in rows if row["status"] == "available"
              and row.get("y_true") is not None and row.get("probability") is not None]
    groups = defaultdict(list)
    for row in usable:
        groups[_identity(row, global_patients)].append(row)
    identities = list(groups)
    if not usable:
        return {name: _metric(None, [], "no available paired y_true/probability") for name in _C_METRICS}
    pairs = []
    for grouped_rows in groups.values():
        labels = {row["y_true"] for row in grouped_rows}
        if len(labels) != 1:
            raise ValueError("conflicting response labels for the same declared global patient/endpoint")
        pairs.append((_mean([row["probability"] for row in grouped_rows]), next(iter(labels))))
    result = {"brier": _metric(_mean([(p - y) ** 2 for p, y in pairs]), identities)}
    positives = sum(y for _, y in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        for name in ("roc_auc", "average_precision"):
            result[name] = _metric(None, identities, "both classes required; only one observed class")
        return result
    # Tied probabilities receive half credit in rank AUC.
    tied = defaultdict(lambda: [0, 0])
    for p, y in pairs:
        tied[p][y] += 1
    lower_negatives, wins = 0, 0.0
    for p in sorted(tied):
        negative, positive = tied[p]
        wins += positive * (lower_negatives + negative / 2)
        lower_negatives += negative
    result["roc_auc"] = _metric(wins / (positives * negatives), identities)
    # Noninterpolated AP, grouped at each unique score (sklearn convention).
    tp, total, ap = 0, 0, 0.0
    for p in sorted(tied, reverse=True):
        negative, positive = tied[p]
        tp += positive
        total += positive + negative
        ap += (positive / positives) * (tp / total)
    result["average_precision"] = _metric(ap, identities)
    return result


def _aggregate(rows, global_patients=False):
    metrics = {}
    names = sorted({name for row in rows for name in row["metrics"]})
    for name in names:
        groups, contributing_sources = defaultdict(list), set()
        for row in rows:
            value = row["metrics"].get(name)
            if row["status"] == "available" and value is not None:
                groups[_identity(row, global_patients)].append(value)
                contributing_sources.add(row["source_id"])
        metrics[name] = _metric(_mean([_mean(values) for values in groups.values()]), list(groups),
                                None if groups else "no available finite metric observations")
        metrics[name]["n_sources"] = len(contributing_sources)
    if rows and rows[0]["task"] == DIRECT_RESPONSE:
        # Never trust caller-provided values under these reserved names.
        metrics.update(_classification(rows, global_patients))
        paired_sources = {row["source_id"] for row in rows if row["status"] == "available"
                          and row.get("y_true") is not None and row.get("probability") is not None}
        for name in _C_METRICS:
            metrics[name]["n_sources"] = len(paired_sources)
    if global_patients:
        for metric in metrics.values():
            metric["patient_count_scope"] = "distinct_declared_global_patient_keys"
            metric["patient_independence_established"] = False
    available = [row for row in rows if row["status"] == "available"]
    return {"status": "available" if available else "unavailable",
            "reason": None if available else "no available validation records",
            "n_records": len(rows), "n_available_records": len(available),
            **_counts([_identity(row) for row in available]), "metrics": metrics}


def summarize_validation(rows, *, source_ids=None):
    """Validate and aggregate supplied validation rows without filesystem I/O.

    patient_key is a caller-declared global key. Unknown patients remain explicitly
    nonpatient groups; no clinical interpretation or threshold is inferred.
    """
    rows = _rows(rows)
    if source_ids is None:
        sources = list(dict.fromkeys(row["source_id"] for row in rows))
    else:
        if isinstance(source_ids, (str, bytes)):
            raise ValueError("source_ids must be an iterable of source IDs, not a string")
        sources = [_text(source, "source_id") for source in source_ids]
        if len(set(sources)) != len(sources):
            raise ValueError("source_ids contains duplicates")
        if {row["source_id"] for row in rows} - set(sources):
            raise ValueError("row source_id is absent from the complete source_ids list")
    grouped, comparable = defaultdict(list), defaultdict(list)
    for row in rows:
        definition = tuple(row[key] for key in _DEFINITION)
        grouped[(row["source_id"],) + definition].append(row)
        comparable[definition].append(row)
    coverage = []
    for source in sources:
        selected = [row for row in rows if row["source_id"] == source]
        available = sum(row["status"] == "available" for row in selected)
        coverage.append({"source_id": source, "status": "available" if available else "unavailable",
                         "n_records": len(selected), "n_available_records": available,
                         "reason": None if available else "no validation rows" if not selected else "all validation rows unavailable"})
    per_source = []
    for key, selected in grouped.items():
        per_source.append({"source_id": key[0], **dict(zip(_DEFINITION, key[1:])), **_aggregate(selected)})
    cross_source = []
    for definition, selected in comparable.items():
        corresponding = [item for item in per_source if tuple(item[key] for key in _DEFINITION) == definition]
        # A single source is not a cross-source comparison.
        if len(corresponding) < 2:
            continue
        micro = _aggregate(selected, global_patients=True)
        metrics = {}
        for name, pooled in micro["metrics"].items():
            valid = [item for item in corresponding if item["metrics"].get(name, {}).get("value") is not None]
            contributors = [item["metrics"][name] for item in valid]
            macro = {"value": _mean([item["value"] for item in contributors]),
                     "n_sources": len(valid), "n_groups": sum(item["n_groups"] for item in contributors),
                     "n_patients": sum(item["n_patients"] for item in contributors),
                     "n_nonpatient_groups": sum(item["n_nonpatient_groups"] for item in contributors),
                     "reason": None if valid else "no source has a defined metric"}
            macro["n_source_patient_groups"] = macro["n_patients"]
            macro["n_source_groups"] = macro["n_groups"]
            valid_sources = {item["source_id"] for item in valid}
            contributing_rows = [row for row in selected if row["source_id"] in valid_sources
                                 and row["status"] == "available"
                                 and ((row.get("y_true") is not None and row.get("probability") is not None)
                                      if row["task"] == DIRECT_RESPONSE and name in _C_METRICS
                                      else row["metrics"].get(name) is not None)]
            macro.update(_counts([_identity(row, True) for row in contributing_rows]))
            macro["patient_count_scope"] = "distinct_declared_global_patient_keys"
            macro["weighting_note"] = "source equal; a declared patient may contribute to multiple source means"
            metrics[name] = {"source_equal_macro": macro, "group_equal_micro": pooled}
        cross_source.append({**dict(zip(_DEFINITION, definition)), "n_sources_with_rows": len(corresponding),
                             "metrics": metrics})
    result = {"schema_version": "2.0", "scope": "validation", "notice": _NOTICE,
              "per_record": rows, "source_coverage": coverage, "per_source": per_source,
              "cross_source": cross_source,
              "warnings": ["Caller-supplied status describes training coverage; it is not independently verified.",
                           "Only identical task/endpoint/modality/unit/metric_scale definitions are pooled.",
                           "Unknown patient identities are NOT established patient-independent observations.",
                           "patient_key is a declared global key; micro deduplicates it across sources, without independently verifying identity.",
                           "Source differences prohibit simple ranking; tiny samples have no clinical interpretation."]}
    json.dumps(result, allow_nan=False)
    return result


def _slug(*parts):
    raw = json.dumps(parts, ensure_ascii=True, separators=(",", ":"))
    readable = re.sub(r"[^A-Za-z0-9_-]+", "-", str(parts[0])).strip("-_")[:32] or "source"
    return readable + "-" + hashlib.sha256(raw.encode()).hexdigest()[:20]


def _vector(values, name):
    try:
        return [_number(value, name) for value in values]
    except TypeError as exc:
        raise ValueError(f"{name} must be a numeric vector") from exc


def _prepare_examples(examples, rows):
    prepared, omissions, counts = [], [], defaultdict(int)
    lookup = {(row["source_id"], row["record_id"]): row for row in rows}
    for example in ([] if examples is None else examples):
        if not isinstance(example, dict):
            raise ValueError("each example must be a dict")
        for key in ("source_id", "record_id", "task", "split"):
            if key not in example:
                raise ValueError(f"example missing {key}")
        if example["split"] != "validation":
            raise ValueError("example split must be validation")
        source, record, task = example["source_id"], example["record_id"], objective_name(example["task"])
        row = lookup.get((source, record))
        if row is None or row["task"] != task:
            raise ValueError("example must reference a matching validation row")
        base = {"source_id": source, "record_id": record, "task": task, "endpoint": row["endpoint"]}
        if task == DIRECT_RESPONSE:
            omissions.append({**base, "reason": "response figures use only paired labels/probabilities from rows, not examples"})
            continue
        if row["status"] != "available":
            omissions.append({**base, "reason": "record marked unavailable"})
            continue
        if counts[(source, task)] >= 2:
            omissions.append({**base, "reason": "maximum two examples per source/task"})
            continue
        if task == RECONSTRUCTION:
            if example.get("pos") is None or example.get("domain") is None:
                omissions.append({**base, "reason": "reconstruction requires pos and latent domain labels; no spatial figure produced"})
                continue
            position = [_vector(pair, "pos") for pair in example["pos"]]
            domain = list(example["domain"])
            if not position or any(len(pair) != 2 for pair in position) or len(domain) != len(position):
                raise ValueError("reconstruction requires nonempty pos Nx2 and domain N")
            for label in domain:
                if not isinstance(label, (str, numbers.Real)) or isinstance(label, bool):
                    raise ValueError("domain labels must be strings or finite numbers")
                if isinstance(label, numbers.Real):
                    _number(label, "domain")
            unit = _text(example.get("unit"), "reconstruction unit")
            if unit != row["unit"]:
                raise ValueError("reconstruction example unit must match its row")
            prepared.append({**base, "pos": position, "domain": [str(label) for label in domain],
                             "coordinate_unit": _text(example.get("coordinate_unit"), "coordinate_unit"), "unit": unit})
        elif task == MOMENTS:
            if example.get("observed_mean") is None or example.get("predicted_mean") is None:
                omissions.append({**base, "reason": "expression moments require observed and predicted feature means"})
                continue
            observed = _vector(example["observed_mean"], "observed_mean")
            predicted = _vector(example["predicted_mean"], "predicted_mean")
            names = example.get("feature_names")
            if not isinstance(names, (list, tuple)) or not observed or len(observed) != len(predicted) or len(names) != len(observed):
                raise ValueError("expression moments require matching nonempty means and feature_names")
            for name in names:
                _text(name, "feature name")
            prepared.append({**base, "observed_mean": observed, "predicted_mean": predicted,
                             "feature_names": list(names), "scale": _text(example.get("scale"), "scale")})
        counts[(source, task)] += 1
    # Every reconstruction or expression row without an example has an explicit omission.
    referenced = {(item["source_id"], item["record_id"]) for item in prepared + omissions}
    for row in rows:
        if row["task"] in (RECONSTRUCTION, MOMENTS) and (row["source_id"], row["record_id"]) not in referenced:
            omissions.append({"source_id": row["source_id"], "record_id": row["record_id"], "task": row["task"],
                              "endpoint": row["endpoint"], "reason": "no example supplied; no spatial/feature evidence inferred"})
    c_groups = defaultdict(list)
    for row in rows:
        if row["task"] == DIRECT_RESPONSE:
            c_groups[(row["source_id"], row["endpoint"])].append(row)
    for (source, endpoint), selected in c_groups.items():
        base = {"source_id": source, "record_id": None, "task": DIRECT_RESPONSE, "endpoint": endpoint}
        usable = [row for row in selected if row["status"] == "available" and row.get("y_true") is not None and row.get("probability") is not None]
        if not usable:
            omissions.append({**base, "reason": "no available paired y_true/probability; labels are never fabricated"})
        elif counts[(source, DIRECT_RESPONSE)] >= 2:
            omissions.append({**base, "reason": "maximum two endpoint figures per source/task; endpoints not mixed"})
        else:
            prepared.append({**base, "rows": usable})
            counts[(source, DIRECT_RESPONSE)] += 1
    return prepared, omissions


def _draw(directory, prepared):
    if not prepared:
        return []
    # Do not import pyplot or change the process-wide backend/rcParams.
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figures = []
    with matplotlib.rc_context({"text.usetex": False, "text.parse_math": False}):
        for index, example in enumerate(prepared):
            task = example["task"]
            figure = Figure(figsize=(8, 5 if task != MOMENTS else 6), constrained_layout=True)
            canvas = FigureCanvasAgg(figure)
            if task == RECONSTRUCTION:
                axis = figure.add_subplot(111)
                domains = list(dict.fromkeys(example["domain"]))
                for domain in domains:
                    selected = [point for point, label in zip(example["pos"], example["domain"]) if label == domain]
                    axis.scatter([point[0] for point in selected], [point[1] for point in selected], s=15, label=f"latent domain {domain}")
                axis.set_xlabel(f"x ({example['coordinate_unit']})")
                axis.set_ylabel(f"y ({example['coordinate_unit']})")
                axis.set_aspect("equal", adjustable="datalim")
                axis.legend(fontsize=7)
                caption = f"Masked reconstruction: latent-domain scatter; coordinate unit={example['coordinate_unit']}; unit={example['unit']}. Not H&E or cell-contact evidence."
            elif task == MOMENTS:
                axis = figure.add_subplot(121)
                observed, predicted = example["observed_mean"], example["predicted_mean"]
                axis.scatter(observed, predicted, s=20)
                axis.set_xlabel(f"Observed feature mean ({example['scale']})")
                axis.set_ylabel(f"Predicted feature mean ({example['scale']})")
                distribution = figure.add_subplot(122)
                distribution.boxplot([observed, predicted])
                distribution.set_xticks([1, 2], ["Observed", "Predicted"])
                distribution.set_ylabel(f"Feature means ({example['scale']})")
                caption = f"Expression moments: {len(observed)} feature means and distribution summary; scale={example['scale']}. Not pointwise ROI registration; no paired spatial evidence inferred."
            else:
                axis = figure.add_subplot(111)
                selected = example["rows"]
                for y in (0, 1):
                    positions = [i for i, row in enumerate(selected) if row["y_true"] == y]
                    axis.scatter(positions, [selected[i]["probability"] for i in positions], label=f"true label {y}", marker="o" if y else "x")
                axis.set_ylim(-0.05, 1.05)
                axis.set_xlabel("Patient / fallback group index")
                axis.set_title(f"Endpoint: {example['endpoint']}", fontsize=9)
                axis.set_ylabel("Predicted probability (0–1)")
                axis.legend(fontsize=8)
                identity = _counts([_identity(row) for row in selected])["identity_basis"]
                caption = f"Direct response: endpoint={example['endpoint']!r}; probability scale=0–1; identity={identity}. True labels supplied by caller; no threshold or clinical interpretation."
            caption = _NOTICE + ". " + caption
            figure.suptitle(_NOTICE + "\n" + f"Objective: {task.replace('_', ' ')} | source={example['source_id']}", fontsize=9)
            relative = "figures/" + _slug(example["source_id"], task, example["endpoint"], example["record_id"], index) + ".png"
            canvas.print_png(str(directory / relative))
            figure.clear()
            figures.append({key: example[key] for key in ("source_id", "record_id", "task", "endpoint")}
                           | {"path": relative, "caption": caption})
    return figures


def _csv(path, report):
    fields = ["level", "source_id", *_DEFINITION, "metric", "aggregation", "value",
              "n_sources", "n_groups", "n_patients", "n_nonpatient_groups", "identity_basis", "reason"]
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        for group in report["per_source"]:
            for name, metric in group["metrics"].items():
                writer.writerow({**{key: group[key] for key in ("source_id", *_DEFINITION)}, **metric,
                                 "level": "per_source", "metric": name, "aggregation": "patient_or_fallback_group_equal"})
        for group in report["cross_source"]:
            for name, aggregations in group["metrics"].items():
                for aggregation, metric in aggregations.items():
                    writer.writerow({**{key: group[key] for key in _DEFINITION}, **metric,
                                     "level": "cross_source", "metric": name, "aggregation": aggregation})


def write_validation_report(output, rows, *, examples=None, source_ids=None, context=None):
    """Exclusively create a report directory whose parent already exists.

    Never overwrites. A write failure may leave a partial directory, which is
    deliberately not removed or silently reused. Caller metadata is unverified.
    """
    report = summarize_validation(rows, source_ids=source_ids)
    prepared, omissions = _prepare_examples(examples, report["per_record"])
    if context is not None and not isinstance(context, dict):
        raise ValueError("context must be a JSON-compatible dict or null")
    # Strict serialization also copies metadata; no implicit paths are opened.
    copied_context = json.loads(json.dumps(context, allow_nan=False, ensure_ascii=True))
    output = resolve_artifact_path(output)
    if not output.parent.is_dir():
        raise ValueError("output parent must already exist")
    output.mkdir(exist_ok=False)  # Exclusive creation, including dangling symlinks.
    (output / "figures").mkdir()
    report.update(context=copied_context, context_verified=False,
                  figures=_draw(output, prepared), figure_omissions=omissions,
                  artifacts={"json": "validation.json", "metrics_csv": "metrics.csv", "readme": "README.md", "figures_directory": "figures"})
    report["figure_counts"] = {"total": len(report["figures"]),
                              "by_task": {task: sum(item["task"] == task for item in report["figures"]) for task in V1_KEYS}}
    with (output / "validation.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, allow_nan=False, ensure_ascii=True, indent=2)
        handle.write("\n")
    _csv(output / "metrics.csv", report)
    lines = ["# Joint validation report", "", _NOTICE, "",
             "Only supplied validation rows are used. No source data, training, hospital labels or test labels are loaded.",
             "Caller-provided validation labels are not independently provenance-checked. Extra row fields are ignored.",
             "Only comparable metrics (identical task, endpoint, modality, unit and metric_scale) may be macro-aggregated.",
             "Source differences cannot be simply ranked. Unavailable is missing, never zero.",
             "Within each source, metric observations are averaged within patient, then patients receive equal weight.",
             "Unknown identities use isolation_key or record_id; these are NOT established patient-independent observations.",
             "patient_key is a caller-declared global key: cross-source micro first averages within each global patient; unknown keys stay source-local.",
             "source_equal_macro averages valid source metrics (the same patient may contribute to multiple sources); group_equal_micro deduplicates declared global patients and retains source-local fallback groups.",
             "For response micro, repeated global-patient probabilities are averaged; conflicting true labels are rejected; ROC-AUC/AP are then recomputed, not averaged over patients.",
             "Direct response reserves brier, roc_auc, average_precision; both classes are required for the latter two.",
             "No threshold is chosen or optimized. Endpoint names are preserved; HCCresponse is not relabeled pCR.",
             "Tiny validation samples have no clinical interpretation. Caller context (seed/fold/train-config hash) is UNVERIFIED.",
             "", f"## Figures ({len(report['figures'])})", "",
             "At most two figures per source/objective. Each expression example produces ONE PNG with two panels.",
             "Direct response uses one endpoint per PNG; additional endpoints beyond the cap are explicitly omitted, never mixed.",
             ""]
    for item in report["figures"]:
        lines += [f"![{item['task']} validation figure]({item['path']})", "", item["caption"], ""]
    lines += ["## Figure omissions", "", "```json", json.dumps(omissions, allow_nan=False, ensure_ascii=True, indent=2), "```", "",
              "See validation.json for complete per-record data, coverage, denominators and unverified context."]
    with (output / "README.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return report
