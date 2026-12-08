"""Metadata-only joint splitting. No payload/file access and no global RNG state.

Patient keys are GLOBAL audited identities, never source-qualified by this module.
A content digest binds metadata; it is not a signature or an identity audit.
"""
from collections import defaultdict
import hashlib
import json
import math
import re
import unicodedata

__all__ = ["propose_splits", "validate_assignments", "validate_plan", "canonical_sha256"]

_SPLITS = ("train", "validation", "test", "external")
_REQUIRED = {"record_id", "source_id", "patient_key", "identity_evidence", "isolation_key", "source_role"}
_MAX_RECORDS = 100_000
_MAX_CELLS = 2_000_000
_MAX_TEXT = 4096
_PLACEHOLDERS = {"", "nan", "none", "na", "n/a", "n.a.", "null", "<na>", "unknown", "unk", "unavailable", "missing", "unassigned", "not available", "not applicable", "patient", "sample", "placeholder", "tbd", "todo", "-", "?", "未知", "未填写", "none provided"}
_HOSPITAL = "hospital_tnbc_40"


def canonical_sha256(value):
    """SHA-256 of canonical UTF-8 JSON, not a signature. Reject non-JSON values."""
    def check(node, depth=0):
        if depth > 32:
            raise ValueError("JSON nesting exceeds 32")
        if node is None or type(node) in (str, bool, int):
            return
        if type(node) is float and math.isfinite(node):
            return
        if type(node) is list:
            for item in node:
                check(item, depth + 1)
            return
        if type(node) is dict and all(type(key) is str for key in node):
            for item in node.values():
                check(item, depth + 1)
            return
        raise ValueError("canonical_sha256 requires finite JSON values with string keys")
    check(value)
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _text(value, field, nullable=False, placeholders=False):
    if value is None and nullable:
        return value
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(field + " must be a nonempty trimmed string" + (" or null" if nullable else ""))
    if len(value) > _MAX_TEXT or any(unicodedata.category(c).startswith("C") for c in value):
        raise ValueError(field + " too long or contains control characters")
    if not placeholders and value.casefold() in _PLACEHOLDERS:
        raise ValueError(field + " contains a placeholder; use null for missing identity/stratum")
    return value


def _hospital(value):
    # Pure lexical inspection: deliberately no Path.resolve(), stat(), or payload IO.
    if type(value) is not str:
        return False
    text = unicodedata.normalize("NFKC", value).casefold().replace("\\", "/")
    parts = re.split(r"[/.:]", text)
    return any(re.sub(r"[^a-z0-9]", "", part) in {"tnbchospital40", "hospitaltnbc40"} for part in parts)


def _normalize(records):
    if type(records) is not list or not 1 <= len(records) <= _MAX_RECORDS:
        raise ValueError("records must be a nonempty list of at most 100000 metadata records")
    rows, seen, roles, raw_roles = [], set(), {}, {}
    for row in records:
        if type(row) is not dict or not _REQUIRED <= row.keys() or len(row) > 40:
            raise ValueError("each record requires " + ", ".join(sorted(_REQUIRED)) + "; at most 40 fields")
        clean = {}
        for key, value in row.items():
            _text(key, "metadata field name")
            if key in {"aliases", "source_aliases"}:
                if type(value) is not list or len(value) > 64:
                    raise ValueError(key + " must be a list of at most 64 strings")
                clean[key] = [_text(v, key) for v in value]
            else:
                clean[key] = _text(value, key, nullable=key not in {"record_id", "source_id", "source_role"}, placeholders=key not in _REQUIRED and key != "stratum")
        rid, source, role = clean["record_id"], clean["source_id"], clean["source_role"]
        if rid in seen:
            raise ValueError("duplicate record_id: " + rid)
        seen.add(rid)
        if role not in {"public", "sealed_external"}:
            raise ValueError("unknown source_role: " + role)
        if source in raw_roles and raw_roles[source] != role:
            raise ValueError("conflicting source_role for original source " + source)
        raw_roles[source] = role
        # Check all metadata strings, including caller-supplied aliases and paths.
        markers = [v for v in clean.values() if type(v) is str]
        for key in ("aliases", "source_aliases"):
            markers.extend(clean.get(key, []))
        if any(_hospital(v) for v in markers):
            if role != "sealed_external":
                raise ValueError("hospital metadata must be sealed_external")
            # A hospital path/alias cannot disguise itself under a public source ID.
            source = _HOSPITAL
        clean["source_id"] = source
        if source in roles and roles[source] != role:
            raise ValueError("conflicting source_role for " + source)
        roles[source] = role
        patient, evidence = clean["patient_key"], clean["identity_evidence"]
        if patient is not None:
            if evidence is None:
                raise ValueError("known patient_key requires identity_evidence")
            folded = re.sub(r"[^a-z0-9]", "", evidence.casefold())
            if (evidence in {patient, row["source_id"]} or folded in {"true", "yes", "verified", "audit", "audited", "provided", "evidence"}
                    or any(token in folded for token in ("namespace", "rawsource", "sourceid", "datasetid"))
                    or re.match(r"^(source|dataset|cohort)\s*[:=/]", evidence, re.I)):
                raise ValueError("identity_evidence must cite an identity audit, not a raw-source namespace or placeholder")
        clean.setdefault("stratum", None)
        rows.append(clean)
    return sorted(rows, key=lambda row: row["record_id"])


class _Union:
    def __init__(self, keys):
        self.parents = {key: key for key in keys}

    def root(self, key):
        parent = self.parents
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def _id(prefix, values):
    return prefix + canonical_sha256(sorted(values))[:24]


def _structure(rows):
    """Global patient/isolation DSU; unknown sources and connected studies lock."""
    union = _Union([r["record_id"] for r in rows])
    patients, isolation, sources = {}, {}, defaultdict(list)
    for row in rows:
        rid = row["record_id"]
        sources[row["source_id"]].append(row)
        for key, seen in ((row["patient_key"], patients), (row["isolation_key"], isolation)):
            if key is not None:
                if key in seen:
                    union.join(rid, seen[key])
                else:
                    seen[key] = rid
    for source_rows in sources.values():
        if any(row["patient_key"] is None for row in source_rows):
            for row in source_rows[1:]:
                union.join(source_rows[0]["record_id"], row["record_id"])
    source_union = _Union(sources)
    source_by_root = {}
    for row in rows:
        root = union.root(row["record_id"])
        if root in source_by_root:
            source_union.join(row["source_id"], source_by_root[root])
        else:
            source_by_root[root] = row["source_id"]
    studies = defaultdict(list)
    for row in rows:
        studies[source_union.root(row["source_id"])].append(row)
    # With unknown identity anywhere in a connected study, even known-only pieces
    # are not independent of its unidentified subjects. Lock the whole study.
    for study in studies.values():
        if any(r["patient_key"] is None for r in study):
            for row in study[1:]:
                union.join(study[0]["record_id"], row["record_id"])
    members = defaultdict(list)
    for row in rows:
        members[union.root(row["record_id"])].append(row)
    groups, record_group = [], {}
    for member_rows in members.values():
        ids = sorted(r["record_id"] for r in member_rows)
        gid = _id("group_", ids)
        strata = defaultdict(set)
        for row in member_rows:
            strata[row["source_id"]].add(row["stratum"])
            record_group[row["record_id"]] = gid
        ordered_strata = {s: sorted(labels, key=lambda v: (v is not None, v or "")) for s, labels in sorted(strata.items())}
        groups.append({"group_id": gid, "record_ids": ids,
                       "source_ids": sorted({r["source_id"] for r in member_rows}),
                       "patient_keys": sorted({r["patient_key"] for r in member_rows if r["patient_key"] is not None}),
                       "identity_status": "known" if all(r["patient_key"] is not None for r in member_rows) else "unknown",
                       "strata": ordered_strata})
    clusters = []
    for study in studies.values():
        source_ids = sorted({r["source_id"] for r in study})
        clusters.append({"cluster_id": _id("study_", source_ids), "source_ids": source_ids,
                         "group_ids": sorted({record_group[r["record_id"]] for r in study}),
                         "sealed": any(r["source_role"] == "sealed_external" for r in study),
                         "unknown": any(r["patient_key"] is None for r in study)})
    return sorted(groups, key=lambda g: g["group_id"]), sorted(clusters, key=lambda c: c["cluster_id"]), record_group


def _priority(gid, seed, scope):
    return canonical_sha256([seed, scope, gid])


def _sizes(n):
    """Largest remainder 70/15/15, deterministic train/val/test tie order."""
    weights = (70, 15, 15)
    counts = [n * w // 100 for w in weights]
    order = sorted(range(3), key=lambda i: (-(n * weights[i] % 100), i))
    for i in order[:n - sum(counts)]:
        counts[i] += 1
    if n >= 3:
        for i in range(3):
            if counts[i] == 0:
                donor = max(range(3), key=lambda j: (counts[j], -j))
                counts[donor] -= 1
                counts[i] += 1
    return counts


def _allocate(group_ids, seed, scope, group_index, stratify=True):
    targets = _sizes(len(group_ids))
    warnings, buckets = [], defaultdict(list)
    if stratify:
        missing, conflict = False, False
        for gid in group_ids:
            strata = group_index[gid]["strata"]
            missing |= any(None in labels for labels in strata.values())
            conflict |= any(len(labels) != 1 for labels in strata.values())
            # Labels are scoped to their source; never equate cross-study labels.
            buckets[json.dumps(strata, sort_keys=True, separators=(",", ":"))].append(gid)
        if missing:
            warnings.append("missing_stratum_retained: null labels are not imputed; class coverage is not claimed for missing labels")
        possible = not conflict and all(len(ids) >= 3 for ids in buckets.values()) and min(targets) >= len(buckets)
        if not possible:
            warnings.append("stratification_unavailable: conflicting/sparse source-local strata or insufficient split capacity; class coverage cannot be guaranteed")
            buckets = {"unstratified": group_ids}
        elif all(all(labels == [None] for labels in group_index[gid]["strata"].values()) for gid in group_ids):
            warnings.append("stratification_unavailable: all labels missing; class coverage cannot be guaranteed")
    else:
        buckets = {"unstratified": group_ids}
    ordered = sorted(buckets)
    # Reserve one per stratum/split when feasible, then fill exact global quotas.
    reserve = len(ordered) > 1
    quota = {key: [1, 1, 1] if reserve else [0, 0, 0] for key in ordered}
    capacity = [targets[i] - sum(q[i] for q in quota.values()) for i in range(3)]
    for key in ordered:
        n = len(buckets[key])
        counts = quota[key]
        for _ in range(n - sum(counts)):
            chosen = max((i for i in range(3) if capacity[i]), key=lambda i: (n * (70, 15, 15)[i] - counts[i] * 100, -i))
            counts[chosen] += 1
            capacity[chosen] -= 1
    assignment = {}
    for key in ordered:
        ids = sorted(buckets[key], key=lambda gid: (_priority(gid, seed, scope), gid))
        start = 0
        for split, count in zip(_SPLITS, quota[key]):
            assignment.update((gid, split) for gid in ids[start:start + count])
            start += count
    return assignment, warnings


def _run(run_id, anchor, assignment, groups, warnings, validation_mode, anchor_group_ids=()):
    records = {split: [] for split in _SPLITS}
    counts = {"train": 0, "val": 0, "test": 0, "external": 0}
    anchor_test = []
    for group in groups:
        split = assignment[group["record_ids"][0]]
        records[split].extend(group["record_ids"])
        counts["val" if split == "validation" else split] += 1
        if group["group_id"] in anchor_group_ids and split == "test":
            anchor_test.extend(group["record_ids"])
    return {"run_id": run_id, "anchor_cluster": anchor,
            "assignments": dict(sorted(assignment.items())),
            "train": sorted(records["train"]), "val": sorted(records["validation"]),
            "test": sorted(records["test"]), "external": sorted(records["external"]),
            "counts": counts, "anchor_test": sorted(anchor_test),
            "warnings": sorted(set(warnings)), "validation_mode": validation_mode}


def _parameters(seed, large_min):
    if type(seed) is not int or not 0 <= seed <= 2**64 - 1:
        raise ValueError("seed must be an integer in [0, 2**64-1], not bool")
    if type(large_min) is not int or not 3 <= large_min <= _MAX_RECORDS:
        raise ValueError("large_min must be an integer in [3, 100000], not bool")


def propose_splits(records, *, seed=20261208, large_min=20):
    """Return a JSON plan without training, opening files, or consuming test data.

    Inputs are metadata dictionaries. Extra scalar string/null metadata is bound
    into records_sha256; aliases/source_aliases may be string lists. Validation
    raises ValueError on invalid input, unsafe identity declarations, or budgets.
    """
    _parameters(seed, large_min)
    rows = _normalize(records)
    groups, clusters, record_group = _structure(rows)
    group_index = {g["group_id"]: g for g in groups}
    warnings = ["metadata_identity_evidence_is_not_independently_verified",
                "test_and_external_are_frozen_manifests_only: initial execution may open train/validation only",
                "anchor_oof_only: repeated non-anchor test records across runs are not independent samples"]
    unknown = [c for c in clusters if c["unknown"] and not c["sealed"]]
    if unknown:
        unknown_groups = sorted(gid for c in unknown for gid in c["group_ids"])
        clusters = [c for c in clusters if c not in unknown]
        clusters.append({"cluster_id": _id("unknown_pool_", [c["cluster_id"] for c in unknown]),
                         "source_ids": sorted(s for c in unknown for s in c["source_ids"]),
                         "group_ids": unknown_groups, "sealed": False, "unknown": True,
                         "study_clusters": [{"cluster_id": c["cluster_id"], "source_ids": c["source_ids"], "group_ids": c["group_ids"]} for c in unknown]})
    clusters.sort(key=lambda c: c["cluster_id"])
    loo_count = sum(len(c["group_ids"]) for c in clusters if not c["sealed"] and not c["unknown"] and 2 <= len(c["group_ids"]) < large_min)
    # Each run duplicates a full assignment and split lists; refuse runaway plans.
    if len(rows) * (loo_count + 1) > _MAX_CELLS:
        raise ValueError("plan exceeds 2000000 record/run assignment cells; review cohort/large_min size")
    base_group, modes = {}, {}
    for cluster in clusters:
        cid, gids = cluster["cluster_id"], cluster["group_ids"]
        n, local_warnings, folds = len(gids), [], []
        if cluster["sealed"]:
            mode, valmode = "sealed_external", "external_only"
            assignment = dict.fromkeys(gids, "external")
            local_warnings.append("sealed_external_closure: entire connected study is external, including linked public records")
        elif cluster["unknown"]:
            local_warnings.append("patient_independence_unverified: unknown identities; source/study groups locked intact; exploratory only")
            local_warnings.append("unknown_sources: " + ", ".join(cluster["source_ids"]))
            if n >= 3:
                mode, valmode = "source_group_exploratory_70_15_15", "source_group_validation_exploratory"
                assignment, _ = _allocate(gids, seed, cid, group_index, stratify=False)
            else:
                mode, valmode = "train_only_exploratory", "fixed_hyperparameters"
                assignment = dict.fromkeys(gids, "train")
                local_warnings.append("fewer_than_three_unknown_study_groups: train only; no independent test claim")
        elif n >= large_min:
            mode, valmode = "group_70_15_15", "held_out_validation"
            assignment, extra = _allocate(gids, seed, cid, group_index)
            local_warnings.extend(extra)
        elif n >= 2:
            mode = "leave_one_group_out"
            valmode = "pre_fixed_inner_validation" if n >= 4 else "fixed_hyperparameters"
            priority = sorted(gids, key=lambda gid: (_priority(gid, seed, cid), gid))
            nval = min(n - 2, max(1, ((n - 1) * 15 + 50) // 100)) if n >= 4 else 0
            for i, test_gid in enumerate(priority):
                val_gids = [gid for gid in priority if gid != test_gid][:nval]
                fold_assignment = {gid: "test" if gid == test_gid else "validation" if gid in val_gids else "train" for gid in gids}
                folds.append({"fold_id": i, "test_group": test_gid, "validation_groups": val_gids,
                              "group_assignments": fold_assignment, "validation_mode": valmode})
            assignment = folds[0]["group_assignments"]
            local_warnings.append("loo_class_coverage_not_guaranteed: one held-out independent group; no test-based tuning")
            if n < 4:
                local_warnings.append("no_inner_validation: hyperparameters and stopping schedule must be fixed before any test access")
        else:
            mode, valmode = "train_only_exploratory", "fixed_hyperparameters"
            assignment = dict.fromkeys(gids, "train")
            local_warnings.append("single_independent_group: train only; no test or generalization claim")
        cluster.update(mode=mode, validation_mode=valmode, folds=folds, warnings=local_warnings)
        base_group.update(assignment)
        modes[cid] = valmode
        warnings.extend(cid + ": " + warning for warning in local_warnings)
    base_assignments = {rid: base_group[gid] for rid, gid in sorted(record_group.items())}
    base_mode = {"by_cluster": modes.copy(), "tuning_policy": "anchor-specific; fixed_hyperparameters clusters cannot tune on any test"}
    base = _run("base", None, base_assignments, groups, warnings, base_mode)
    runs = []
    for cluster in clusters:
        for fold in cluster["folds"]:
            assignments = dict(base_assignments)
            for gid, split in fold["group_assignments"].items():
                for rid in group_index[gid]["record_ids"]:
                    assignments[rid] = split
            cid = cluster["cluster_id"]
            runs.append(_run(cid + "/fold_" + str(fold["fold_id"]), cid, assignments, groups, warnings,
                             {"anchor": cluster["validation_mode"], "by_cluster": modes.copy(),
                              "tuning_policy": "no test tuning; fixed_hyperparameters anchors require predeclared hyperparameters/stopping"},
                             cluster["group_ids"]))
    result = {"schema_version": "bc_joint_splits_v1", "seed": seed, "large_min": large_min,
              "records_sha256": canonical_sha256(sorted(records, key=lambda row: row["record_id"])),
              "groups": groups, "clusters": clusters, "base_assignments": base_assignments,
              "base": base, "runs": runs, "warnings": sorted(set(warnings)),
              "execution_policy": {"initial_read_splits": ["train", "validation"],
                                   "frozen_only_splits": ["test", "external"],
                                   "automatic_test_read": False, "automatic_external_read": False,
                                   "hospital_development_allowed": False,
                                   "oof_aggregation": "aggregate each anchor_cluster's anchor_test exactly once; never pool repeated non-anchor tests",
                                   "digest_is_signature": False}}
    result["plan_sha256"] = canonical_sha256(result)
    return result


def validate_assignments(records, assignments):
    """Validate exact coverage, global groups, external closure; return True."""
    rows = _normalize(records)
    groups, clusters, _ = _structure(rows)
    if type(assignments) is not dict or set(assignments) != {r["record_id"] for r in rows}:
        raise ValueError("assignments must cover every record_id exactly once, with no extra IDs")
    if any(type(value) is not str or value not in _SPLITS for value in assignments.values()):
        raise ValueError("assignment split must be train, validation, test, or external")
    for group in groups:
        if len({assignments[rid] for rid in group["record_ids"]}) != 1:
            raise ValueError("global patient/isolation/unknown-source group split across partitions")
    index = {g["group_id"]: g for g in groups}
    for cluster in clusters:
        if cluster["sealed"]:
            if any(assignments[rid] != "external" for gid in cluster["group_ids"] for rid in index[gid]["record_ids"]):
                raise ValueError("sealed_external/hospital connected study cannot enter development or test")
    return True


def validate_plan(records, plan):
    """Validate full generated contract, all folds, metadata/content bindings.

    Deterministic regeneration checks quotas, fold completeness, run immutability,
    exact ID lists/counts, warnings/policies and digests. A modified custom plan is
    not accepted; validate_assignments is the narrower safety validator.
    """
    if type(plan) is not dict or "seed" not in plan or "large_min" not in plan:
        raise ValueError("plan requires seed and large_min")
    expected = propose_splits(records, seed=plan["seed"], large_min=plan["large_min"])
    if canonical_sha256(plan) != canonical_sha256(expected):
        raise ValueError("plan differs from deterministic proposal or content binding; regenerate before execution")
    return True
