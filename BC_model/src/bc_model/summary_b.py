"""Patient-summary longitudinal regression; NOT the original cell-level BC B.

No import-time I/O or fitting. The CLI is metadata-only. Real fits require an
explicit Authorization and an isolated train-only CSV; arrays are synthetic-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

ALPHAS = (0.1, 1.0, 10.0)
TECHNICAL = frozenset(("Au", "Fe", "Noodle"))
CANDIDATES = tuple("10 14 17 18 19 21 23 26 34 37 40 44 50 58 61 62 77 91 93 94 95 98 110".split())
PROTECTED = tuple("8 11 16 30 35 43 55 59 68 69 74 79 89 102 104".split())
HOLD = tuple("1 2 7 29 41 42 48 53 54 56 64 78 83 92 101 105".split())
LOCKED_HASHES = {
    "plan.json": "2e26f363cc2545d9b60d12aa3ae5e32603dcc19f822a795e78960e47bb5c826f",
    "cv_group_plan.json": "735036a0cba98bb41ab72d1619b33ebc57cd488cf4b716eac2556f65b7655640",
    "patient_roles.csv": "639e927b551313d7d3a64e0b81cd013ae42c1c5b774e0de6f79b52039ca6f679",
}
REAL_STATEMENT = "I explicitly authorize fitting the 23 locked TONIC train candidates only; no protected test or hold; nested development CV only."
SYNTHETIC_STATEMENT = "I authorize synthetic-only summary regression tests."
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class ContractError(ValueError):
    """Invalid input, unapproved scope, or unsafe path (never includes values)."""


def _require(ok, message):
    if not ok:
        raise ContractError(message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _safe_path(path, *, file=True):
    p = Path(path).absolute()
    _require(not any(x.is_symlink() for x in (p, *p.parents)), "Symlink paths are not accepted")
    if file:
        _require(p.is_file(), "Expected an existing regular input file")
    return p.resolve()


def _safe_training_path(path):
    # This scope never permits hospital/clinical/outcome sources, even when a
    # caller supplies a candidate fit grant. Check names before opening a file.
    parts = [part.casefold() for part in Path(path).absolute().parts]
    forbidden = ("hospital", "clinical", "outcome", "医院", "结局")
    _require(not any(token in part for part in parts for token in forbidden),
             "Hospital/clinical/outcome input paths are outside the approved scope")
    return _safe_path(path)


def _ids(values):
    _require(isinstance(values, (list, tuple)), "Patient IDs must be an explicit sequence")
    _require(all(isinstance(v, str) and v and v == v.strip() for v in values), "Patient IDs must be exact nonempty strings")
    _require(len(values) == len(set(values)), "Duplicate patient IDs")
    return tuple(values)


def validate_cv(cv, patients):
    """Validate partitions without consulting expression, labels or outcomes."""
    universe = set(_ids(patients))

    def check(folds, allowed, count):
        _require(isinstance(folds, list) and len(folds) == count, "Locked fold count mismatch")
        seen, numbers = [], []
        for fold in folds:
            train = set(_ids(fold["train_patient_ids"]))
            valid = set(_ids(fold["validation_patient_ids"]))
            _require(bool(train) and bool(valid), "Empty fold")
            _require(not train & valid, "Patient fold crossing")
            _require(train | valid == allowed, "Unknown, protected or omitted fold patients")
            seen.extend(valid)
            numbers.append(fold["fold"])
        _require(len(seen) == len(allowed) and set(seen) == allowed, "Every patient must validate exactly once")
        _require(sorted(numbers) == list(range(1, count + 1)), "Fold numbering mismatch")

    check(cv["outer_folds"], universe, 5)
    for outer in cv["outer_folds"]:
        check(outer["inner_folds"], set(outer["train_patient_ids"]), 3)
    _require(tuple(cv["ridge_alpha_grid"]) == ALPHAS, "Alpha grid is frozen")
    groups = cv.get("final_refit_inner_validation_groups")
    if groups is not None:
        _require(len(groups) == 3, "Final inner fold count mismatch")
        flat = [v for group in groups for v in _ids(group)]
        _require(len(flat) == len(universe) and set(flat) == universe, "Invalid final inner partition")


@dataclass(frozen=True)
class Metadata:
    cohort: str
    patient_ids: tuple[str, ...]
    cv_json: str
    allowed_channels: tuple[str, ...]
    files: tuple[tuple[str, str], ...] = ()
    source_hashes: tuple[tuple[str, str], ...] = ()

    @property
    def digest(self):
        return _sha(_json(self.__dict__).encode())


def load_metadata(plan_dir) -> Metadata:
    """Read ONLY the three pinned, non-expression plan/role/fold files."""
    contents = {}
    for name, expected in LOCKED_HASHES.items():
        data = _safe_path(Path(plan_dir) / name).read_bytes()
        _require(_sha(data) == expected, "Locked metadata hash mismatch: " + name)
        contents[name] = data.decode("utf-8")
    plan = json.loads(contents["plan.json"])
    cv = json.loads(contents["cv_group_plan.json"])
    _require(tuple(plan["candidate_patient_ids"]) == CANDIDATES, "Candidate list changed")
    rows = list(csv.DictReader(io.StringIO(contents["patient_roles.csv"])))
    _ids([r["Patient_ID"] for r in rows])
    expected_roles = {**dict.fromkeys(CANDIDATES, "train_candidate_not_authorized"),
                      **dict.fromkeys(PROTECTED, "test_protected"), **dict.fromkeys(HOLD, "conflict_hold")}
    _require({r["Patient_ID"]: r["role"] for r in rows} == expected_roles, "23/15/16 crosswalk changed")
    for r in rows:
        a, b = r["earlier_tonic_split"], r["fusion_base_split"]
        expected = "test_protected" if "test" in (a, b) else ("train_candidate_not_authorized" if a == b == "train" else "conflict_hold")
        _require(r["role"] == expected, "Historical split role mismatch")
    validate_cv(cv, CANDIDATES)
    _require(sorted(len(f["validation_patient_ids"]) for f in cv["outer_folds"]) == [4, 4, 5, 5, 5], "Outer sizes changed")
    return Metadata("TONIC", CANDIDATES, _json(cv), tuple(plan["provisional_primary_channels"]) + ("ChyTr",),
                    tuple(sorted(LOCKED_HASHES.items())), tuple(sorted(plan["source_sha256"].items())))


def synthetic_metadata(patient_ids, channels, cv) -> Metadata:
    ids = _ids(patient_ids)
    _require(all(v.startswith("synthetic:") for v in ids), "Synthetic IDs must use synthetic: namespace")
    validate_cv(cv, ids)
    return Metadata("synthetic", ids, _json(cv), tuple(channels))


def _check_metadata(meta):
    _ids(meta.patient_ids)
    validate_cv(json.loads(meta.cv_json), meta.patient_ids)
    if meta.cohort == "TONIC":
        _require(meta.patient_ids == CANDIDATES and dict(meta.files) == LOCKED_HASHES, "Unpinned TONIC metadata")
    else:
        _require(meta.cohort == "synthetic" and all(p.startswith("synthetic:") for p in meta.patient_ids), "Invalid synthetic scope")


@dataclass(frozen=True)
class Panel:
    channels: tuple[str, ...]
    confirmed_by: str
    annotation_statement: str
    qc_policy: str
    chytr_confirmed: bool = False
    scale: str = "original"


def _check_panel(panel, meta):
    _require(isinstance(panel.channels, tuple) and len(panel.channels) > 0, "Explicit frozen main panel required")
    _ids(panel.channels)
    _require(bool(panel.confirmed_by.strip()) and bool(panel.annotation_statement.strip()) and bool(panel.qc_policy.strip()), "Panel annotation and QC confirmation required")
    _require(panel.scale == "original", "Only original-scale summary means are supported")
    _require(not set(panel.channels) & TECHNICAL, "Technical channels excluded from main panel")
    _require("ChyTr" not in panel.channels or panel.chytr_confirmed, "ChyTr annotation is unconfirmed")
    _require(set(panel.channels) <= set(meta.allowed_channels), "Unknown panel channel")


def preflight(plan_dir, panel: Panel | None = None):
    """Metadata-only check. Never accepts/opens a summary input, never fits."""
    meta = load_metadata(plan_dir)
    if panel is not None:
        _check_panel(panel, meta)
    return {"status": "metadata_valid_fit_not_authorized", "fit_performed": False,
            "independent_unit": "patient", "task": "regression", "counts": {"train_candidates": 23, "protected_test": 15, "conflict_hold": 16},
            "outer_folds": 5, "inner_folds": 3, "metadata_sha256": meta.digest,
            "files_sha256": dict(meta.files), "code_sha256": _sha(Path(__file__).read_bytes()),
            "panel_confirmed": panel is not None, "ready_for_fit": False,
            "blockers": (["Explicit main panel confirmation required"] if panel is None else []) + ["Explicit candidate fit authorization and isolated training input required"],
            "scope": "nested development CV; not independent test; not original cell-level BC B"}


@dataclass(frozen=True)
class Authorization:
    statement: str
    approved_by: str
    patient_ids: tuple[str, ...]
    metadata_sha256: str
    panel_sha256: str
    data_sha256: str
    code_sha256: str


def panel_digest(panel):
    return _sha(_json(panel.__dict__).encode())


def _authorize(auth, meta, panel, data_sha):
    _check_metadata(meta)
    _check_panel(panel, meta)
    _require(isinstance(auth, Authorization), "Explicit Authorization object required; file booleans do not authorize fit")
    expected = REAL_STATEMENT if meta.cohort == "TONIC" else SYNTHETIC_STATEMENT
    _require(auth.statement == expected and bool(auth.approved_by.strip()), "Explicit scope statement and approver required")
    _require(auth.patient_ids == meta.patient_ids, "Authorization patient scope mismatch")
    _require(auth.metadata_sha256 == meta.digest and auth.panel_sha256 == panel_digest(panel), "Metadata/panel authorization binding mismatch")
    _require(auth.data_sha256 == data_sha and auth.code_sha256 == _sha(Path(__file__).read_bytes()), "Data/code authorization binding mismatch")


@dataclass(frozen=True)
class PatientSummary:
    patient_ids: tuple[str, ...]
    channels: tuple[str, ...]
    baseline: np.ndarray
    on_nivo: np.ndarray
    baseline_mask: np.ndarray
    target_mask: np.ndarray
    data_sha256: str
    provenance_json: str


def _make_summary(meta, panel, ids, baseline, on_nivo, baseline_mask=None, target_mask=None, provenance=None, data_sha=None):
    ids = _ids(ids)
    _require(set(ids) == set(meta.patient_ids), "Unknown, protected, held or missing summary patient")
    _check_panel(panel, meta)
    shape = (len(ids), len(panel.channels))
    # IDs are validated before numeric conversion, including array-like objects.
    x, y = np.array(baseline, dtype=float, copy=True), np.array(on_nivo, dtype=float, copy=True)
    _require(x.shape == y.shape == shape, "Expected patient-by-channel arrays")
    xm = np.isfinite(x) if baseline_mask is None else np.array(baseline_mask, copy=True)
    ym = np.isfinite(y) if target_mask is None else np.array(target_mask, copy=True)
    _require(xm.dtype == ym.dtype == bool and xm.shape == ym.shape == shape, "Masks must be boolean patient-by-channel arrays")
    _require(np.isfinite(x[xm]).all() and np.isfinite(y[ym]).all(), "Observed means must be finite")
    x[~xm], y[~ym] = np.nan, np.nan
    digest = _sha(_json({"ids": ids, "channels": panel.channels}).encode() + x.tobytes() + y.tobytes() + xm.tobytes() + ym.tobytes())
    for a in (x, y, xm, ym):
        a.setflags(write=False)
    return PatientSummary(ids, panel.channels, x, y, xm, ym, data_sha or digest, _json(provenance or {"kind": "synthetic_arrays"}))


def synthetic_summary(meta, panel, ids, baseline, on_nivo, baseline_mask=None, target_mask=None):
    _require(meta.cohort == "synthetic", "Real arrays are disallowed: use isolated train-only file")
    return _make_summary(meta, panel, ids, baseline, on_nivo, baseline_mask, target_mask)


def _read_train_file(path, meta, panel, isolation):
    """Two-pass strict reader: validate ALL IDs/splits before ANY float parsing.

    No shared CSV extraction here. Isolation is a separately prepared artifact.
    The manifest records the approved shared-source hash, never opens that source.
    """
    _require(meta.cohort == "TONIC", "Training-file entry is TONIC-only")
    p = _safe_training_path(path)
    _require(p.name != "protein_summary.csv", "Shared protein_summary is not an isolated training input")
    _require(isolation.get("training_only") is True and isolation.get("unit") == "patient_timepoint", "Explicit isolated patient-summary provenance required")
    _require(isolation.get("source_sha256") == dict(meta.source_hashes).get("protein_summary.csv"), "Original source hash mismatch")
    _require(bool(isolation.get("isolation_statement", "").strip()), "Isolation provenance statement required")
    raw = p.read_bytes()
    _require(_sha(raw) == isolation.get("isolated_sha256"), "Isolated input hash mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    required = {"patient_id", "timepoint", "channel", "mean", "observed", "split", "unit"}
    _require(bool(rows) and set(rows[0]) == required, "Isolated CSV schema mismatch; no clinical/cell/variance columns allowed")
    seen = set()
    for r in rows:
        _require(r["patient_id"] in meta.patient_ids and r["split"] == "train", "Non-allowed patient/split: rejected before numeric conversion")
        _require(r["unit"] == "patient_timepoint" and r["timepoint"] in ("baseline", "on_nivo"), "Invalid summary unit/timepoint")
        _require(r["channel"] in panel.channels and r["observed"] in ("true", "false"), "Unapproved channel or invalid mask")
        key = (r["patient_id"], r["timepoint"], r["channel"])
        _require(key not in seen, "Duplicate patient/timepoint/channel summary")
        seen.add(key)
    _require(len(seen) == len(meta.patient_ids) * 2 * len(panel.channels), "Incomplete summary grid: missing values must have explicit false masks")
    shape = (len(meta.patient_ids), len(panel.channels))
    x, y = np.full(shape, np.nan), np.full(shape, np.nan)
    xm, ym = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    pi, ci = {p: i for i, p in enumerate(meta.patient_ids)}, {c: i for i, c in enumerate(panel.channels)}
    for r in rows:
        if r["observed"] == "false":
            continue  # unknown numeric strings are never converted, targets never filled
        values, mask = (x, xm) if r["timepoint"] == "baseline" else (y, ym)
        try:
            values[pi[r["patient_id"]], ci[r["channel"]]] = float(r["mean"])
        except (ValueError, TypeError):
            raise ContractError("Invalid allowed observed mean") from None
        mask[pi[r["patient_id"]], ci[r["channel"]]] = True
    provenance = {"kind": "isolated_train_file", "path": str(p), **isolation}
    return _make_summary(meta, panel, meta.patient_ids, x, y, xm, ym, provenance, _sha(raw))


@dataclass(frozen=True)
class FoldTransform:
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x):
        _require(np.isfinite(x).any(axis=0).all(), "Fold training baseline channel entirely missing")
        median = np.nanmedian(x, axis=0)
        filled = np.where(np.isfinite(x), x, median)
        mean, scale = filled.mean(axis=0), filled.std(axis=0, ddof=0)
        # Decimal constants can produce a tiny nonzero np.std through rounding.
        # Exact equality of all training values is the scientific constant case.
        scale[(scale == 0) | (np.ptp(filled, axis=0) == 0)] = 1.0
        return cls(median, mean, scale)

    def fill(self, x):
        return np.where(np.isfinite(x), x, self.median)

    def design(self, x):
        # Presence masks are always included (zero columns for complete channels).
        return np.column_stack(((self.fill(x) - self.mean) / self.scale, (~np.isfinite(x)).astype(float)))


def _fit_predict(train_x, train_y, train_mask, valid_x, transform, alpha=None):
    """Masked channel-wise regression; intercept is never penalized."""
    valid_delta = np.empty_like(valid_x)
    delta = (train_y - train_x) / transform.scale
    z, zv = transform.design(train_x), transform.design(valid_x)
    for j in range(train_y.shape[1]):
        observed = train_mask[:, j] & np.isfinite(train_x[:, j])
        _require(observed.any(), "Fold training target channel has no observed delta")
        target = delta[observed, j]
        if alpha is None:
            valid_delta[:, j] = target.mean()
        else:
            zz = z[observed]
            center, intercept = zz.mean(axis=0), target.mean()
            centered = zz - center
            coef = np.linalg.solve(centered.T @ centered + alpha * np.eye(z.shape[1]), centered.T @ (target - intercept))
            valid_delta[:, j] = (zv - center) @ coef + intercept
    # A missing baseline cannot define observed delta: still predict followup from
    # fold median, but the same baseline+target mask excludes it from all scoring.
    return transform.fill(valid_x) + valid_delta * transform.scale


def _patient_errors(y, pred, mask, scale):
    count = mask.sum(axis=1)
    _require((count > 0).all(), "A scored patient has no observed paired main channel")
    error = np.where(mask, np.abs(y - pred) / scale, 0.0)
    _require(np.isfinite(error).all(), "Nonfinite observed prediction error")
    return error.sum(axis=1) / count


def choose_alpha(scores):
    _require(set(scores) == set(ALPHAS) and all(np.isfinite(v) for v in scores.values()), "Invalid frozen-grid scores")
    return min(ALPHAS, key=lambda a: (scores[a], -a))


def _nested(summary, meta, panel):
    # Environment is explicit; no global environment mutation and no hidden pools.
    _require(all(os.environ.get(k) == "1" for k in THREAD_VARS), "Set all documented thread environment variables to 1 before Python starts")
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise ContractError("threadpoolctl required for enforced single-thread fitting; do not auto-install") from exc
    index = {p: i for i, p in enumerate(summary.patient_ids)}
    x, y = summary.baseline, summary.on_nivo
    paired = summary.baseline_mask & summary.target_mask
    names = ("identity", "train_mean_delta", "ridge_delta")
    predictions = {n: np.full_like(y, np.nan) for n in names}
    scales = np.full_like(x, np.nan)
    fold_rows, trace = [], []

    def positions(ids):
        return np.array([index[p] for p in ids], dtype=int)

    with threadpool_limits(limits=1):
        for outer in json.loads(meta.cv_json)["outer_folds"]:
            tr, va = positions(outer["train_patient_ids"]), positions(outer["validation_patient_ids"])
            scores = {a: [] for a in ALPHAS}
            for inner in outer["inner_folds"]:
                it, iv = positions(inner["train_patient_ids"]), positions(inner["validation_patient_ids"])
                tf = FoldTransform.fit(x[it])
                trace.append({"stage": "inner", "outer": outer["fold"], "inner": inner["fold"], "fit_patient_ids": inner["train_patient_ids"], "validation_patient_ids": inner["validation_patient_ids"]})
                for a in ALPHAS:
                    pred = _fit_predict(x[it], y[it], paired[it], x[iv], tf, a)
                    scores[a].extend(_patient_errors(y[iv], pred, paired[iv], tf.scale).tolist())
            score_means = {a: float(np.mean(v)) for a, v in scores.items()}
            selected = choose_alpha(score_means)
            tf = FoldTransform.fit(x[tr])
            trace.append({"stage": "outer_refit", "outer": outer["fold"], "fit_patient_ids": outer["train_patient_ids"], "validation_patient_ids": outer["validation_patient_ids"]})
            predictions["identity"][va] = tf.fill(x[va])
            predictions["train_mean_delta"][va] = _fit_predict(x[tr], y[tr], paired[tr], x[va], tf)
            predictions["ridge_delta"][va] = _fit_predict(x[tr], y[tr], paired[tr], x[va], tf, selected)
            scales[va] = tf.scale
            fold_rows.append({"outer": outer["fold"], "selected_alpha": selected, "inner_scores": score_means})
    metrics, errors = {}, {}
    for name, pred in predictions.items():
        per_patient = _patient_errors(y, pred, paired, scales)
        errors[name] = per_patient
        e = y - pred
        channel_metrics = {}
        standardized_rmse = []
        for j, channel in enumerate(panel.channels):
            keep = paired[:, j]
            _require(keep.any(), "Main channel has no scored observations")
            channel_metrics[channel] = {"mae": float(np.mean(np.abs(e[keep, j]))), "rmse": float(np.sqrt(np.mean(e[keep, j] ** 2))), "n_patients": int(keep.sum())}
            standardized_rmse.append(float(np.sqrt(np.mean((e[keep, j] / scales[keep, j]) ** 2))))
        metrics[name] = {"patient_equal_channel_equal_standardized_mae": float(per_patient.mean()), "macro_standardized_rmse": float(np.mean(standardized_rmse)), "original_unit_per_channel": channel_metrics}
    oof = []
    for i, pid in enumerate(summary.patient_ids):
        for j, channel in enumerate(panel.channels):
            row = {"patient_id": pid, "channel": channel, "baseline_observed": bool(summary.baseline_mask[i, j]), "target_observed": bool(summary.target_mask[i, j]), "scored": bool(paired[i, j]), "baseline_sd": float(scales[i, j]), "on_nivo_observed": float(y[i, j]) if summary.target_mask[i, j] else None}
            for name, pred in predictions.items():
                row[name + "_on_nivo"] = float(pred[i, j])
                row[name + "_delta"] = float(pred[i, j] - x[i, j]) if summary.baseline_mask[i, j] else None
            oof.append(row)
    return {"schema_version": "summary_b_v1", "cohort": meta.cohort, "task": "regression", "independent_unit": "patient", "scope": "nested development CV only; not independent test; not causal; not original cell-level BC B", "panel": panel.__dict__, "metadata_sha256": meta.digest, "data_sha256": summary.data_sha256, "code_sha256": _sha(Path(__file__).read_bytes()), "provenance": json.loads(summary.provenance_json), "metrics": metrics, "folds": fold_rows, "fit_trace": trace, "ridge_fit_count": 50, "mean_delta_fit_count": 5, "identity_fit_count": 0, "oof": oof, "paired_oof_mae_difference": {n: (errors["ridge_delta"] - errors[n]).tolist() for n in ("identity", "train_mean_delta")}, "patient_order": list(summary.patient_ids), "population_variance": "not consumed; not predictive uncertainty", "final_model_refit": False}


def _new_output(output_dir, inputs=()):
    p = _safe_path(output_dir, file=False)
    _require(not p.exists(), "Output must be a new directory; overwrite forbidden")
    _require(p.parent.is_dir(), "Output parent must already exist")
    for source in inputs:
        source = _safe_path(source)
        _require(p != source and p not in source.parents, "Output overlaps input")
    # Reserve before fit to prevent concurrent overwrite; leave empty on failure.
    p.mkdir(exist_ok=False)
    return p


def fit_synthetic(summary, meta, panel, authorization, *, output_dir=None):
    _require(meta.cohort == "synthetic", "Array fitting is synthetic-only")
    _authorize(authorization, meta, panel, summary.data_sha256)
    # Rebuild to validate masks, IDs, channels and detect mutation of frozen arrays.
    _require(summary.channels == panel.channels, "Summary panel mismatch")
    rebuilt = synthetic_summary(meta, panel, summary.patient_ids, summary.baseline, summary.on_nivo, summary.baseline_mask, summary.target_mask)
    _require(rebuilt.data_sha256 == summary.data_sha256, "Summary mutated after authorization")
    out = _new_output(output_dir) if output_dir is not None else None
    result = _nested(rebuilt, meta, panel)
    if out is not None:
        with (out / "summary_b_result.json").open("x", encoding="utf-8") as handle:
            handle.write(_json(result) + "\n")
    return result


def fit_train_file(*, plan_dir, train_csv, isolation, panel, authorization, output_dir):
    """Future authorized real entry. Current task does NOT authorize calling it.

    authorization is a caller-supplied explicit statement, not a JSON true flag.
    No final all-candidate refit, no protected evaluation, no panel search.
    """
    meta = load_metadata(plan_dir)
    # All grants checked before opening the expression file.
    _authorize(authorization, meta, panel, isolation.get("isolated_sha256"))
    _safe_training_path(train_csv)
    out = _new_output(output_dir, [train_csv, *[Path(plan_dir) / n for n in LOCKED_HASHES]])
    summary = _read_train_file(train_csv, meta, panel, isolation)
    result = _nested(summary, meta, panel)
    result["authorization"] = authorization.__dict__
    with (out / "summary_b_result.json").open("x", encoding="utf-8") as handle:
        handle.write(_json(result) + "\n")
    return result


def _isolate_source_rows(rows, meta, panel):
    """Filter metadata BEFORE converting allowed means; never inspect variance.

    Private pure helper for synthetic shared-table fixtures. Production callers
    must use export_train_input, which verifies the pinned original source hash.
    """
    _check_panel(panel, meta)
    seen, allowed = set(), {}
    for row in rows:
        # Keep this short-circuit boundary above all numeric reads/conversions.
        if row.get("Patient_ID") not in meta.patient_ids:
            continue
        if row.get("level") != "patient_timepoint" or row.get("Timepoint") not in ("baseline", "on_nivo"):
            continue
        if row.get("feature") not in panel.channels:
            continue
        key = (row["Patient_ID"], row["Timepoint"], row["feature"])
        _require(key not in seen, "Duplicate allowed source patient/timepoint/channel")
        seen.add(key)
        try:
            observed_count = int(row["n_observed"])
        except (KeyError, TypeError, ValueError):
            raise ContractError("Invalid allowed source observed count") from None
        _require(observed_count >= 0, "Negative allowed source observed count")
        observed, value = observed_count > 0, ""
        if observed:
            try:
                mean = float(row["mean"])
            except (KeyError, TypeError, ValueError):
                raise ContractError("Invalid allowed source mean") from None
            _require(np.isfinite(mean), "Nonfinite observed source mean")
            value = repr(mean)
        allowed[key] = {"patient_id": key[0], "timepoint": key[1], "channel": key[2],
                        "mean": value, "observed": "true" if observed else "false",
                        "split": "train", "unit": "patient_timepoint"}
    expected = [(pid, timepoint, channel) for pid in meta.patient_ids
                for timepoint in ("baseline", "on_nivo") for channel in panel.channels]
    _require(set(expected) == seen, "Incomplete allowed source grid")
    return [allowed[key] for key in expected]


def export_train_input(*, plan_dir, source_summary_csv, panel, output_dir,
                       explicit_prepare_authorization=False):
    """Explicitly authorized DATA PREPARATION ONLY; never fits or authorizes fit.

    Do not call on real source data under the current implementation-only request.
    Test/hold rows are inspected only for filtering metadata; their numeric fields
    are never converted, exported, summarized or included in returned messages.
    """
    _require(explicit_prepare_authorization is True,
             "Explicit train-only preparation authorization required (not fit authorization)")
    meta = load_metadata(plan_dir)
    _check_panel(panel, meta)
    source = _safe_training_path(source_summary_csv)
    # A single immutable byte snapshot binds parsing to the whole-source hash.
    # Bytes are used only for provenance until the approved-ID filter below.
    raw = source.read_bytes()
    source_sha = _sha(raw)
    _require(source_sha == dict(meta.source_hashes)["protein_summary.csv"], "Original source hash mismatch")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    _require({"Patient_ID", "Timepoint", "feature", "level", "mean", "n_observed"} <= set(reader.fieldnames or ()), "Source summary schema mismatch")
    rows = _isolate_source_rows(reader, meta, panel)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=("patient_id", "timepoint", "channel", "mean", "observed", "split", "unit"), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    isolation = {"training_only": True, "unit": "patient_timepoint", "source_sha256": source_sha,
                 "source_path": str(source), "isolated_sha256": _sha(text.encode("utf-8")),
                 "isolation_statement": "Explicitly authorized preparation: locked candidate IDs, patient_timepoint baseline/on_nivo, confirmed panel; metadata filter before numeric conversion.",
                 "metadata_sha256": meta.digest, "panel_sha256": panel_digest(panel),
                 "code_sha256": _sha(Path(__file__).read_bytes()), "preparation_authorized": True,
                 "fit_authorized": False, "fit_performed": False,
                 "patient_count": len(meta.patient_ids), "channel_count": len(panel.channels),
                 "row_count": len(rows)}
    out = _new_output(output_dir, [source, *[Path(plan_dir) / n for n in LOCKED_HASHES]])
    dedicated = out / "isolated_train_summary.csv"
    with dedicated.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)
    with (out / "isolation_provenance.json").open("x", encoding="utf-8") as handle:
        handle.write(_json(isolation) + "\n")
    return {"train_csv": str(dedicated), "isolation": isolation,
            "fit_performed": False, "fit_authorized": False}


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="Summary-only metadata preflight; no fit CLI")
    parser.add_argument("--plan-dir", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(preflight(args.plan_dir), indent=2))


if __name__ == "__main__":
    main()
