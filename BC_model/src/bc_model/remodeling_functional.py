"""Explicit, research-only RNA expression summaries for individual cells.

No signature, gene-symbol conversion, HLA-I/II member list, cell activation
threshold, or clinical interpretation is inferred. These scores are arithmetic
means on the caller's expression scale, not measured protein abundance or an
assay of cell function. The caller must map selected genes into the same RNA
identifier namespace as ``feature_ids`` before calling.

The candidate *symbols* below are suggestions for explicit caller review, not
canonical IDs and not defaults. In particular, callers defining antigen
presentation must select their own HLA-I/II members; TAP1 and TAP2 may also be
considered, but all selections must be mapped to the input RNA namespace.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral, Real
from typing import TypedDict

import numpy as np

from .spatial_analysis import score_pathways


CYTOTOXICITY_CANDIDATE_SYMBOLS = ("GZMB", "GZMA", "NKG7", "PRF1", "GNLY")
EXHAUSTION_CANDIDATE_SYMBOLS = ("PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX")


class CellFunctionScores(TypedDict):
    """Fixed per-gene-set output schema; all lists follow input cell order."""

    scores: list[float | None]
    available_mask: list[bool]
    coverage: list[float]
    matched_feature_ids: list[str | int]
    gene_set_feature_ids: list[str | int]
    gene_set_size: int
    min_gene_coverage: float


class ActiveMasks(TypedDict):
    """A classification is meaningful only where ``available_mask`` is true."""

    active: list[bool | None]
    available_mask: list[bool]


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _reject_masked_array(value, name):
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} cannot be a NumPy masked array; supply an explicit mask")


def _identifier(value, name):
    _reject_masked_array(value, name)
    # A canonical identifier can be a string or an integer (e.g. an Entrez ID).
    # Reject booleans/floats to avoid implicit 1 == True == 1.0 aliasing.
    if hasattr(value, "detach") and hasattr(value, "device"):
        try:
            value = np.asarray(value)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{name} must contain detached CPU identifiers") from exc
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise ValueError(f"{name} must contain scalar identifiers")
        value = value.item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise ValueError(f"{name} identifiers must be nonempty strings or integers, not booleans")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} identifiers must be nonempty strings or integers")
        return value
    return int(value)


def _identifiers(values, name):
    _reject_masked_array(values, name)
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be an iterable of identifiers, not a string")
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of identifiers") from exc
    return [_identifier(value, name) for value in iterator]


def score_cell_functions(
    expression,
    feature_ids,
    gene_sets,
    *,
    feature_mask=None,
    min_gene_coverage=1.0,
) -> dict[str, CellFunctionScores]:
    """Score caller-defined gene sets independently for each input cell.

    ``expression`` is a nonempty [N, F] real numeric array (or detached CPU
    tensor) in the caller's chosen expression scale. Strings and booleans are
    not expression values. ``None`` placeholders require a false feature mask.
    Values are converted to float64; a nonfinite result from an overflowing
    reduction is rejected rather than returned as an available score.
    ``feature_ids`` contains F unique string or integer canonical IDs, and
    ``gene_sets`` maps explicit, nonempty
    string names to iterables of canonical IDs. Names such as ``cytotoxicity``,
    ``exhaustion`` and ``antigen_presentation`` have no implicit members or
    special handling; any other explicit names are also accepted. Membership
    uses exact identifier equality, with no symbol-to-ID or namespace mapping.

    ``feature_mask`` is [F] or [N, F], where true means actually measured;
    a measured zero is valid. No mask means all values were measured. The mask
    is applied before checking numeric finiteness, so masked NaNs are ignored,
    but any measured NaN or infinity is an error, even outside a gene set.
    ``min_gene_coverage`` is finite and in [0, 1]; the conservative default is
    1.0 (complete coverage), not a validated universal standard. For each cell, coverage is the number of
    measured, matching, *unique* set members divided by the total number of
    unique supplied members, including unmatched members. An empty set has
    coverage 0. The threshold is inclusive; no measured members is always
    unavailable, including when the threshold is zero. NumPy masked arrays are
    rejected rather than silently losing their embedded masks; supply a plain
    numeric array and an explicit ``feature_mask`` instead.

    Return a dict keyed by the caller's gene-set names. Every value has exactly:
    ``scores``: list[float | None], length N, arithmetic means or unavailable;
    ``available_mask``: list[bool], length N; ``coverage``: list[float], length N;
    ``gene_set_feature_ids``: all unique supplied IDs in first-supplied order,
    including unmatched ones; ``matched_feature_ids``: the subset matching the
    input feature IDs (not a promise of per-cell measurement); ``gene_set_size``:
    the total unique supplied members; and ``min_gene_coverage``: the applied
    threshold. The result uses Python values and ``None`` rather than public NaNs,
    and is JSON compatible. An empty gene-set mapping yields an empty result.
    """
    cutoff = _finite_real(min_gene_coverage, "min_gene_coverage")
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("min_gene_coverage must be in [0, 1]")
    features = _identifiers(feature_ids, "feature_ids")
    if not features or len(set(features)) != len(features):
        raise ValueError("feature_ids must be nonempty and unique")
    if not isinstance(gene_sets, Mapping):
        raise ValueError("gene_sets must be a caller-supplied mapping")
    sets = {}
    for name, members in gene_sets.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("gene set names must be nonempty strings")
        sets[name] = list(dict.fromkeys(_identifiers(members, f"gene set {name!r}")))
    _reject_masked_array(expression, "expression")
    _reject_masked_array(feature_mask, "feature_mask")
    try:
        array = np.asarray(expression)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError("expression must be a numeric array or detached CPU tensor") from exc
    # NumPy otherwise silently converts strings and booleans to numeric RNA
    # values. For Python sequences inspect the original scalar types before
    # NumPy's common-dtype coercion can hide mixed booleans or strings.
    if array.dtype.kind not in "iufO":
        raise ValueError("expression must contain real numeric values, not strings or booleans")
    check = np.asarray(expression, dtype=object) if isinstance(expression, (list, tuple)) else array
    if check.dtype.kind == "O":
        for value in check.flat:
            if value is not None and (isinstance(value, (bool, np.bool_))
                                      or not isinstance(value, (Real, np.integer, np.floating))):
                raise ValueError("expression must contain real numeric values, not strings or booleans")
    # score_pathways checks the mask before validating measured finiteness and
    # retains unmatched supplied IDs in the coverage denominator.
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = score_pathways(array, features, sets, mask=feature_mask)
    except OverflowError as exc:
        raise ValueError("expression values must be representable as floating-point numbers") from exc
    result: dict[str, CellFunctionScores] = {}
    for name, entry in raw.items():
        observed = entry["available_gene_count"] > 0
        if np.any(observed & ~np.isfinite(entry["scores"])):
            raise ValueError(f"computed score for gene set {name!r} is nonfinite; expression may overflow")
        available = observed & (entry["coverage"] >= cutoff)
        result[name] = {
            "scores": [float(value) if valid else None for value, valid in zip(entry["scores"], available)],
            "available_mask": [bool(value) for value in available],
            "coverage": [float(value) for value in entry["coverage"]],
            "matched_feature_ids": list(entry["matched_feature_ids"]),
            "gene_set_feature_ids": list(sets[name]),
            "gene_set_size": int(entry["gene_set_size"]),
            "min_gene_coverage": cutoff,
        }
    return result


def _score_series(entry, name):
    if not isinstance(entry, Mapping) or "scores" not in entry or "available_mask" not in entry:
        raise ValueError(f"gene set {name!r} must contain scores and available_mask")
    _reject_masked_array(entry["scores"], f"gene set {name!r} scores")
    _reject_masked_array(entry["available_mask"], f"gene set {name!r} available_mask")
    try:
        values = np.asarray(entry["scores"], dtype=object)
        mask = np.asarray(entry["available_mask"])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"gene set {name!r} scores and available_mask must be 1-D sequences") from exc
    if values.ndim != 1 or mask.shape != values.shape:
        raise ValueError(f"gene set {name!r} scores and available_mask must be aligned 1-D sequences")
    if mask.dtype.kind == "b":
        available = mask.astype(bool, copy=True)
    elif mask.dtype.kind in "iuf" and np.isfinite(mask).all() and np.isin(mask, [0, 1]).all():
        available = mask.astype(bool)
    else:
        raise ValueError(f"gene set {name!r} available_mask must contain only boolean or numeric 0/1 values")
    numeric = np.full(values.shape, np.nan, dtype=float)
    for i in np.flatnonzero(available):
        value = values[i]
        if value is None:
            available[i] = False
            continue
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"gene set {name!r} contains an invalid available score")
        try:
            number = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"gene set {name!r} contains an invalid available score") from exc
        if math.isnan(number):
            available[i] = False
        elif not math.isfinite(number):
            raise ValueError(f"gene set {name!r} contains a nonfinite available score")
        else:
            numeric[i] = number
    return numeric, available


def derive_active_masks(
    scores,
    *,
    cytotoxic_threshold=None,
    exhaustion_threshold=None,
) -> ActiveMasks:
    """Derive a caller-thresholded, research-only RNA score classification.

    ``scores`` is the full dict returned by :func:`score_cell_functions`.
    Records must describe the same cells in the same order; lengths are checked,
    but this function cannot establish cell identities or detect a same-length
    permutation. An empty mapping raises ValueError because cell count cannot be
    inferred. Both thresholds must be supplied and finite. Missing either one,
    either named gene set, or a cell's score yields ``active=None`` with
    ``available_mask=False`` for that cell. NaN/None incoming scores are missing,
    not inactive. Masked scores are ignored before finiteness is checked.

    For valid cells, ``active`` is true exactly when cytotoxicity is >= its
    threshold *and* exhaustion is < its threshold. Return exactly ``active``
    (list[bool | None]) and ``available_mask`` (list[bool]), in input order.
    These caller-selected cutoffs are not clinical boundaries or direct
    measurements of cell activity, protein abundance, or function.
    """
    cyt_cutoff = None if cytotoxic_threshold is None else _finite_real(cytotoxic_threshold, "cytotoxic_threshold")
    exh_cutoff = None if exhaustion_threshold is None else _finite_real(exhaustion_threshold, "exhaustion_threshold")
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a nonempty mapping; otherwise cell count cannot be inferred")
    series = {}
    n_cells = None
    for name, entry in scores.items():
        values, available = _score_series(entry, name)
        if n_cells is None:
            n_cells = len(values)
        elif len(values) != n_cells:
            raise ValueError("all gene set scores must be aligned to the same number of cells")
        series[name] = (values, available)
    active: list[bool | None] = [None] * n_cells
    valid = np.zeros(n_cells, dtype=bool)
    if (cyt_cutoff is not None and exh_cutoff is not None
            and "cytotoxicity" in series and "exhaustion" in series):
        cyt, cyt_valid = series["cytotoxicity"]
        exh, exh_valid = series["exhaustion"]
        valid = cyt_valid & exh_valid
        for i in np.flatnonzero(valid):
            active[i] = bool(cyt[i] >= cyt_cutoff and exh[i] < exh_cutoff)
    return {"active": active, "available_mask": [bool(value) for value in valid]}
