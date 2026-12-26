"""Evidence-gated ECM predictions and sparse spatial interaction *scores*.

Inputs are supplied by the caller, including feature pairs, point/cell
registration and sparse directed edges.  There is no built-in LR database,
protein inference, mechanistic claim, or measured communication in this
module.  In particular RNA expression is neither protein abundance nor a
mechanical measurement.  Interaction scores are products of nonnegative
caller-provided measurements and exp(-distance / interaction_scale).
For numerical stability the weight is exactly zero when distance / scale is
at least 80 (float32) or 700 (float64). Positions and the scale must use the
same units.

Each input edge column is retained in order (including duplicates); counts
therefore count supplied edge/pair observations, not unique biological
interactions. Unavailable scores are NaN, never a measured zero. Summaries
are per pair and use only available entries. A positive score is called
"active" solely as a numerical convention, not evidence of signaling.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Hard limits cannot be increased via the per-call, optionally stricter limits.
_MAX_EDGES = 1_000_000
_MAX_PAIR_EDGES = 5_000_000
_MAX_PAIRS = 100_000
_MAX_INPUT_ELEMENTS = 20_000_000
_MAX_HEAD_ELEMENTS = 5_000_000
_MAX_HEAD_PARAMETERS = 10_000_000
_FLOAT_DTYPES = (torch.float32, torch.float64)
_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _positive_int(value: Any, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    if value > maximum:
        raise ValueError(f"{name} exceeds the hard limit of {maximum}")
    return value


def _require_tensor(value: Any, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must be a dense strided tensor")
    if value.numel() > _MAX_INPUT_ELEMENTS:
        raise ValueError(f"{name} exceeds the input element limit")
    return value


def _float_tensor(value: Any, name: str, ndim: int, *, device=None, dtype=None) -> Tensor:
    value = _require_tensor(value, name)
    if value.ndim != ndim or value.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must be a {ndim}-D float32 or float64 tensor")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on the same device")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} must have the same floating-point dtype")
    return value


def _mask_tensor(value: Any, name: str, shape: torch.Size, device: torch.device) -> Tensor:
    value = _require_tensor(value, name)
    if value.dtype != torch.bool or value.shape != shape or value.device != device:
        raise ValueError(f"{name} must be a boolean tensor with the matching shape and device")
    return value


def _group_tensor(value: Any, name: str, length: int, device: torch.device) -> Tensor:
    value = _require_tensor(value, name)
    if value.ndim != 1 or value.shape[0] != length or value.dtype not in _INTEGER_DTYPES or value.device != device:
        raise ValueError(f"{name} must be a same-device integer tensor of shape [{length}]")
    return value


def _finite(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _clean_measurements(value: Tensor, mask: Tensor, name: str, *, nonnegative: bool) -> Tensor:
    # Sanitise BEFORE multiplication/indexing so even masked NaNs do not leak
    # into values or gradients. Observed zeros remain observed.
    clean = torch.where(mask, value, torch.zeros_like(value))
    _finite(clean, f"observed {name}")
    if nonnegative and bool((clean < 0).any()):
        raise ValueError(f"observed {name} must be nonnegative for product scores")
    return clean


def _indexable(values: Any) -> bool:
    # Also admit NumPy arrays and pandas Index objects without importing either.
    return not isinstance(values, (str, bytes, dict, Tensor)) and hasattr(values, "__len__") and hasattr(values, "__getitem__")


def _canonical_id(value: Any, name: str) -> str | int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must contain nonempty strings or integer IDs")
    if isinstance(value, str) and value:
        return str(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    raise ValueError(f"{name} must contain nonempty strings or integer IDs")


def _ids(values: Any, name: str, expected: int) -> tuple:
    if not _indexable(values):
        raise TypeError(f"{name} must be an indexable sequence of unique IDs")
    if len(values) != expected:
        raise ValueError(f"{name} length must match its measurement columns")
    result = tuple(_canonical_id(x, name) for x in values)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _pairs(values: Any) -> tuple:
    if not _indexable(values):
        raise TypeError("pairs must be an indexable sequence of (source_id, receptor_id) pairs")
    if len(values) > _MAX_PAIRS:
        raise ValueError("pairs exceeds the hard pair limit")
    result = []
    for pair in values:
        if not _indexable(pair) or len(pair) != 2:
            raise ValueError("each pair must have exactly two IDs")
        left, right = pair
        result.append((_canonical_id(left, "pair IDs"), _canonical_id(right, "pair IDs")))
    if len(set(result)) != len(result):
        raise ValueError("pairs must be unique")
    return tuple(result)


def _positions(value: Any, name: str, rows: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    value = _float_tensor(value, name, 2, device=device, dtype=dtype)
    if value.shape[0] != rows or not 1 <= value.shape[1] <= 16:
        raise ValueError(f"{name} must have shape [{rows}, spatial_dimensions] with 1..16 dimensions")
    _finite(value, name)
    return value


def _edges(value: Any, left_rows: int, right_rows: int, device: torch.device,
           pair_count: int, max_edges: int, max_pair_edges: int) -> Tensor:
    _positive_int(max_edges, "max_edges", _MAX_EDGES)
    _positive_int(max_pair_edges, "max_pair_edges", _MAX_PAIR_EDGES)
    value = _require_tensor(value, "edge_index")
    if value.ndim != 2 or value.shape[0] != 2 or value.dtype != torch.int64 or value.device != device:
        raise ValueError("edge_index must be a same-device int64 tensor of shape [2, E]")
    count = value.shape[1]
    if count > max_edges or count * pair_count > max_pair_edges:
        raise ValueError("edge or pair-edge resource limit exceeded")
    if count and (bool((value[0] < 0).any()) or bool((value[0] >= left_rows).any()) or
                  bool((value[1] < 0).any()) or bool((value[1] >= right_rows).any())):
        raise ValueError("edge_index contains an out-of-range node index")
    return value


def _scale(value: Any, dtype: torch.dtype) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError("interaction_scale must be a real scalar")
    value = float(value)
    if not math.isfinite(value) or value < torch.finfo(dtype).tiny or value > torch.finfo(dtype).max:
        raise ValueError("interaction_scale must be finite, positive and representable in the input dtype")
    return value


class ECMHead(nn.Module):
    """Predict changes to *observed* ECM channels at registered ECM points.

    Both latent tensors have shape [M, d_model] and must already have been
    mapped by the caller to the same registered ECM points. Measurements and
    the boolean mask have shape [M, n_ecm_features]. A shared readout makes
    equal latent states yield zero change. ``values`` equals measured baseline
    plus the predicted change. ``uncertainty`` is a nonnegative learned model
    output, not a calibrated interval. All three outputs are NaN outside the
    returned mask. Without registration, a conditional state, or any measured
    entries the head returns None; unregistered data are not inspected.
    """

    def __init__(self, d_model: int, n_ecm_features: int) -> None:
        super().__init__()
        d = _positive_int(d_model, "d_model", _MAX_HEAD_PARAMETERS)
        c = _positive_int(n_ecm_features, "n_ecm_features", _MAX_HEAD_PARAMETERS)
        # Two separate MLPs, each d->d->c.
        if 2 * (d * d + d + d * c + c) > _MAX_HEAD_PARAMETERS:
            raise ValueError("ECMHead exceeds the parameter resource limit")
        self.d_model, self.n_ecm_features = d, c
        self.change_readout = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, c))
        self.uncertainty_readout = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, c))

    def forward(self, base_latent: Tensor, conditional_latent: Tensor | None,
                ecm_values: Tensor | None, ecm_mask: Tensor | None, *, registered: bool = False) -> dict | None:
        if not isinstance(registered, bool):
            raise TypeError("registered must be a bool")
        if not registered or conditional_latent is None or ecm_values is None or ecm_mask is None:
            return None
        base_latent = _float_tensor(base_latent, "base_latent", 2)
        conditional_latent = _float_tensor(conditional_latent, "conditional_latent", 2, device=base_latent.device, dtype=base_latent.dtype)
        ecm_values = _float_tensor(ecm_values, "ecm_values", 2, device=base_latent.device, dtype=base_latent.dtype)
        if base_latent.shape != conditional_latent.shape or base_latent.shape[1] != self.d_model:
            raise ValueError("latent tensors must both have shape [M, d_model]")
        if ecm_values.shape != (base_latent.shape[0], self.n_ecm_features):
            raise ValueError("ecm_values must have shape [M, n_ecm_features]")
        if base_latent.numel() > _MAX_HEAD_ELEMENTS or ecm_values.numel() > _MAX_HEAD_ELEMENTS:
            raise ValueError("ECMHead input resource limit exceeded")
        ecm_mask = _mask_tensor(ecm_mask, "ecm_mask", ecm_values.shape, ecm_values.device)
        if not bool(ecm_mask.any()):
            return None
        param = next(self.parameters())
        if base_latent.dtype != param.dtype or base_latent.device != param.device:
            raise ValueError("latent tensors and ECMHead parameters must share dtype and device")
        _finite(base_latent, "base_latent")
        _finite(conditional_latent, "conditional_latent")
        clean = _clean_measurements(ecm_values, ecm_mask, "ecm_values", nonnegative=False)
        change = self.change_readout(conditional_latent) - self.change_readout(base_latent)
        values = clean + change
        uncertainty = F.softplus(self.uncertainty_readout(conditional_latent))
        # Even discarded rows must be numerically safe for backward passes:
        # zero upstream gradients can otherwise multiply NaN intermediates.
        result = {"values": values, "change": change, "uncertainty": uncertainty}
        for name, tensor in result.items():
            _finite(tensor, name)
            result[name] = torch.where(ecm_mask, tensor, torch.full_like(tensor, float("nan")))
        result["mask"] = ecm_mask.clone()
        return result


def _sparse_scores(left: Tensor, left_ids: tuple, left_mask: Tensor, left_pos: Tensor, left_group: Tensor,
                   right: Tensor, right_ids: tuple, right_mask: Tensor, right_pos: Tensor, right_group: Tensor,
                   edge_index: Tensor, pairs: tuple, interaction_scale: float, *, same_nodes: bool, kind: str) -> dict:
    src, dst = edge_index[0], edge_index[1]
    valid_edge = left_group[src] == right_group[dst]
    if same_nodes:
        valid_edge = valid_edge & (src != dst)
    # Use double precision for geometry. A distant/invalid edge gets exactly
    # zero weight; pre-clamping avoids inf*0 gradients for tiny scales.
    a = torch.where(valid_edge[:, None], left_pos[src], torch.zeros_like(left_pos[src])).to(torch.float64)
    b = torch.where(valid_edge[:, None], right_pos[dst], torch.zeros_like(right_pos[dst])).to(torch.float64)
    distance = torch.linalg.vector_norm(a - b, dim=1)
    _finite(distance, "edge distances")
    cutoff = 80.0 if left.dtype == torch.float32 else 700.0
    max_distance = cutoff * interaction_scale
    if math.isfinite(max_distance):
        ratio = distance.clamp(max=max_distance) / interaction_scale
        weight64 = torch.where(distance < max_distance, torch.exp(-ratio), torch.zeros_like(distance))
    else:
        weight64 = torch.exp(-distance / interaction_scale)
    weight = torch.where(valid_edge, weight64.to(left.dtype), torch.zeros_like(weight64, dtype=left.dtype))

    li, ri = {x: i for i, x in enumerate(left_ids)}, {x: i for i, x in enumerate(right_ids)}
    left_index = torch.tensor([li.get(pair[0], -1) for pair in pairs], dtype=torch.int64, device=left.device)
    right_index = torch.tensor([ri.get(pair[1], -1) for pair in pairs], dtype=torch.int64, device=left.device)
    found = (left_index >= 0) & (right_index >= 0)
    shape = (edge_index.shape[1], len(pairs))
    if left.shape[1] and right.shape[1] and len(pairs):
        lv = left[src[:, None], left_index.clamp(min=0)[None, :]]
        rv = right[dst[:, None], right_index.clamp(min=0)[None, :]]
        lm = left_mask[src[:, None], left_index.clamp(min=0)[None, :]]
        rm = right_mask[dst[:, None], right_index.clamp(min=0)[None, :]]
        available = valid_edge[:, None] & found[None, :] & lm & rm
        # Unavailable entries are zeroed before multiplication to avoid
        # overflow from unrelated but individually finite measurements.
        lv = torch.where(available, lv, torch.zeros_like(lv))
        rv = torch.where(available, rv, torch.zeros_like(rv))
        score = lv * rv * weight[:, None]
    else:
        available = torch.zeros(shape, dtype=torch.bool, device=left.device)
        score = torch.zeros(shape, dtype=left.dtype, device=left.device)
    _finite(score, "interaction scores")
    count = available.sum(dim=0)
    active = ((score > 0) & available).sum(dim=0)
    total = score.sum(dim=0)
    _finite(total, "total interaction scores")
    has_evidence = count > 0
    nan = torch.full_like(total, float("nan"))
    mean = torch.where(has_evidence, total / count.clamp(min=1).to(total.dtype), nan)
    total = torch.where(has_evidence, total, nan)
    public_scores = torch.where(available, score, torch.full_like(score, float("nan")))
    return {
        "kind": kind,
        "pairs": pairs,
        "edge_index": edge_index.detach().clone(),
        "edge_scores": public_scores,
        "edge_available": available,
        "edge_weight": weight,
        "edge_valid": valid_edge,
        "available_count": count,
        "active_count": active,
        "total_strength": total,
        "mean_strength": mean,
        # Detached snapshots support strict alignment checks; the explicit
        # matched_nodes declaration remains essential to assert identities.
        "node_positions": (left_pos.detach().clone(),) if same_nodes else (left_pos.detach().clone(), right_pos.detach().clone()),
        "node_group_ids": (left_group.detach().clone(),) if same_nodes else (left_group.detach().clone(), right_group.detach().clone()),
    }


def spatial_lr_communication(expression: Tensor, feature_ids: Sequence, mask: Tensor,
                             positions: Tensor, edge_index: Tensor, group_ids: Tensor,
                             pairs: Sequence, *, interaction_scale: float,
                             max_edges: int = _MAX_EDGES, max_pair_edges: int = _MAX_PAIR_EDGES) -> dict:
    """Score directed source-ligand -> destination-receptor sparse edges.

    ``expression``/``mask`` are [N,F]; ``positions`` is [N,D], group IDs
    [N], and int64 ``edge_index`` [2,E]. Same-group, distinct-cell edges only
    can be available. Pair IDs absent from ``feature_ids`` are unavailable,
    not zero. No N-by-N matrix is created. Caller-provided expression must be
    nonnegative on observed entries and is not interpreted as protein.

    Results contain [E,P] ``edge_scores`` and boolean ``edge_available``,
    [E] ``edge_valid`` and ``edge_weight``, plus [P] ``available_count``,
    ``active_count`` (score > 0), ``total_strength`` and ``mean_strength``.
    Totals/means without evidence are NaN. These are model scores only.
    """
    expression = _float_tensor(expression, "expression", 2)
    mask = _mask_tensor(mask, "mask", expression.shape, expression.device)
    feature_ids = _ids(feature_ids, "feature_ids", expression.shape[1])
    pairs = _pairs(pairs)
    positions = _positions(positions, "positions", expression.shape[0], expression.device, expression.dtype)
    group_ids = _group_tensor(group_ids, "group_ids", expression.shape[0], expression.device)
    edge_index = _edges(edge_index, expression.shape[0], expression.shape[0], expression.device, len(pairs), max_edges, max_pair_edges)
    interaction_scale = _scale(interaction_scale, expression.dtype)
    clean = _clean_measurements(expression, mask, "expression", nonnegative=True)
    return _sparse_scores(clean, feature_ids, mask, positions, group_ids, clean, feature_ids, mask,
                          positions, group_ids, edge_index, pairs, interaction_scale, same_nodes=True, kind="lr")


def spatial_ecm_communication(ecm_values: Tensor, ecm_channel_ids: Sequence, ecm_mask: Tensor,
                              ecm_positions: Tensor, ecm_group_ids: Tensor,
                              expression: Tensor, feature_ids: Sequence, expression_mask: Tensor,
                              cell_positions: Tensor, cell_group_ids: Tensor, edge_index: Tensor,
                              pairs: Sequence, *, registered: bool = False, interaction_scale: float,
                              max_edges: int = _MAX_EDGES, max_pair_edges: int = _MAX_PAIR_EDGES) -> dict | None:
    """Score registered ECM-point -> receiving-cell edges, or None if unregistered.

    Edge row 0 indexes ECM points and row 1 indexes cells. Inputs/return values
    otherwise follow :func:`spatial_lr_communication`; source IDs refer to
    measured ECM channels and receptor IDs to caller-supplied expression.
    ECM points and cells are distinct domains, so equal integer row indices
    are not considered self-loops. Only same-group edges are available.
    """
    if not isinstance(registered, bool):
        raise TypeError("registered must be a bool")
    if not registered:
        return None
    ecm_values = _float_tensor(ecm_values, "ecm_values", 2)
    expression = _float_tensor(expression, "expression", 2, device=ecm_values.device, dtype=ecm_values.dtype)
    ecm_mask = _mask_tensor(ecm_mask, "ecm_mask", ecm_values.shape, ecm_values.device)
    expression_mask = _mask_tensor(expression_mask, "expression_mask", expression.shape, expression.device)
    ecm_channel_ids = _ids(ecm_channel_ids, "ecm_channel_ids", ecm_values.shape[1])
    feature_ids = _ids(feature_ids, "feature_ids", expression.shape[1])
    pairs = _pairs(pairs)
    ecm_positions = _positions(ecm_positions, "ecm_positions", ecm_values.shape[0], ecm_values.device, ecm_values.dtype)
    cell_positions = _positions(cell_positions, "cell_positions", expression.shape[0], expression.device, expression.dtype)
    if ecm_positions.shape[1] != cell_positions.shape[1]:
        raise ValueError("ECM and cell positions must share spatial dimensions")
    ecm_group_ids = _group_tensor(ecm_group_ids, "ecm_group_ids", ecm_values.shape[0], ecm_values.device)
    cell_group_ids = _group_tensor(cell_group_ids, "cell_group_ids", expression.shape[0], expression.device)
    edge_index = _edges(edge_index, ecm_values.shape[0], expression.shape[0], ecm_values.device, len(pairs), max_edges, max_pair_edges)
    interaction_scale = _scale(interaction_scale, expression.dtype)
    left = _clean_measurements(ecm_values, ecm_mask, "ecm_values", nonnegative=True)
    right = _clean_measurements(expression, expression_mask, "expression", nonnegative=True)
    return _sparse_scores(left, ecm_channel_ids, ecm_mask, ecm_positions, ecm_group_ids,
                          right, feature_ids, expression_mask, cell_positions, cell_group_ids,
                          edge_index, pairs, interaction_scale, same_nodes=False, kind="ecm")


def _validate_result(result: Any, name: str) -> None:
    """Reject inconsistent or mutated results instead of inventing evidence."""
    if not isinstance(result, dict):
        raise TypeError(f"{name} must be a communication result dictionary")
    required = {"kind", "pairs", "edge_index", "edge_scores", "edge_available", "available_count", "active_count", "total_strength", "mean_strength", "node_positions", "node_group_ids"}
    if not required.issubset(result) or result["kind"] not in ("lr", "ecm"):
        raise ValueError(f"{name} is not a complete communication result")
    pair_ids = _pairs(result["pairs"])
    score = _float_tensor(result["edge_scores"], f"{name}.edge_scores", 2)
    p = len(pair_ids)
    if score.shape[1] != p or score.numel() > _MAX_PAIR_EDGES:
        raise ValueError(f"{name} has inconsistent or oversized pair scores")
    available = _mask_tensor(result["edge_available"], f"{name}.edge_available", score.shape, score.device)
    n_domains = 1 if result["kind"] == "lr" else 2
    positions, groups = result["node_positions"], result["node_group_ids"]
    if not isinstance(positions, (tuple, list)) or not isinstance(groups, (tuple, list)) or len(positions) != n_domains or len(groups) != n_domains:
        raise ValueError(f"{name} has an inconsistent node domain count")
    for pos, group in zip(positions, groups):
        pos = _float_tensor(pos, f"{name}.node_positions", 2, device=score.device, dtype=score.dtype)
        _positions(pos, f"{name}.node_positions", pos.shape[0], score.device, score.dtype)
        _group_tensor(group, f"{name}.node_group_ids", pos.shape[0], score.device)
    if n_domains == 2 and positions[0].shape[1] != positions[1].shape[1]:
        raise ValueError(f"{name} node domains have incompatible positions")
    right_domain = 0 if n_domains == 1 else 1
    edge = _edges(result["edge_index"], positions[0].shape[0], positions[right_domain].shape[0],
                  score.device, p, _MAX_EDGES, _MAX_PAIR_EDGES)
    if edge.shape[1] != score.shape[0]:
        raise ValueError(f"{name} has inconsistent edge_index")
    for key in ("available_count", "active_count", "total_strength", "mean_strength"):
        t = _require_tensor(result[key], f"{name}.{key}")
        expected_dtype = torch.int64 if key.endswith("count") else score.dtype
        if t.shape != (p,) or t.device != score.device or t.dtype != expected_dtype:
            raise ValueError(f"{name}.{key} has an inconsistent shape, dtype or device")
    with torch.no_grad():
        valid = groups[0][edge[0]] == groups[right_domain][edge[1]]
        if n_domains == 1:
            valid = valid & (edge[0] != edge[1])
        if bool((available & ~valid[:, None]).any()):
            raise ValueError(f"{name} marks invalid edges as available")
        if not bool(torch.isnan(score[~available]).all()):
            raise ValueError(f"{name} must mark unavailable scores as NaN")
        clean = torch.where(available, score, torch.zeros_like(score))
        _finite(clean, f"{name}.edge_scores")
        if bool((clean < 0).any()):
            raise ValueError(f"{name} contains negative scores")
        count = available.sum(dim=0)
        active = ((clean > 0) & available).sum(dim=0)
        if not torch.equal(result["available_count"], count) or not torch.equal(result["active_count"], active):
            raise ValueError(f"{name} counts disagree with the edge evidence")
        summed = clean.sum(dim=0)
        _finite(summed, f"{name} total scores")
        has_evidence = count > 0
        missing = torch.full_like(summed, float("nan"))
        total = torch.where(has_evidence, summed, missing)
        mean = torch.where(has_evidence, summed / count.clamp(min=1).to(score.dtype), missing)
        tolerance = 1e-6 if score.dtype == torch.float32 else 1e-12
        if not torch.allclose(result["total_strength"], total, rtol=tolerance, atol=0, equal_nan=True) or not torch.allclose(result["mean_strength"], mean, rtol=tolerance, atol=0, equal_nan=True):
            raise ValueError(f"{name} summaries disagree with the edge evidence")


def compare_communications(before: dict | None, after: dict | None, *, matched_nodes: bool = False) -> dict | None:
    """Compare same-kind per-pair summaries, with opt-in strict edge matching.

    Returns None if either result is unavailable. Aligns aggregate summaries by
    pair IDs; deltas are NaN unless that pair has evidence in *both* inputs.
    Positive-score (``active``) count, observed (``available``) count, mean
    and total deltas are separate; differing observation coverage can confound
    a comparison. Per-edge deltas exist only if matched_nodes=True AND all node
    position/group snapshots, directed edge columns and ordered pairs agree
    exactly. Even then each edge/pair also needs evidence in both inputs. The
    boolean declaration asserts biological identities; coordinates alone do
    not establish them. These score differences do not establish causation.
    """
    if not isinstance(matched_nodes, bool):
        raise TypeError("matched_nodes must be a bool")
    if before is None or after is None:
        return None
    _validate_result(before, "before")
    _validate_result(after, "after")
    if before["kind"] != after["kind"]:
        raise ValueError("cannot compare different communication kinds")
    bscore, ascore = before["edge_scores"], after["edge_scores"]
    if bscore.device != ascore.device or bscore.dtype != ascore.dtype:
        raise ValueError("communication results must share dtype and device")
    bp, ap = _pairs(before["pairs"]), _pairs(after["pairs"])
    before_pairs = set(bp)
    union = bp + tuple(pair for pair in ap if pair not in before_pairs)
    bi, ai = {p: i for i, p in enumerate(bp)}, {p: i for i, p in enumerate(ap)}
    bindex = torch.tensor([bi.get(pair, -1) for pair in union], dtype=torch.int64, device=bscore.device)
    aindex = torch.tensor([ai.get(pair, -1) for pair in union], dtype=torch.int64, device=ascore.device)
    keys = ("available_count", "active_count", "total_strength", "mean_strength")
    before_aligned, after_aligned = {}, {}
    for key in keys:
        for source, index, target in ((before[key], bindex, before_aligned), (after[key], aindex, after_aligned)):
            # Batch gathers avoid one GPU kernel per pair. A missing pair has
            # NaN in every aligned field, including counts.
            if source.numel() == 0:
                aligned = bscore.new_full((len(union),), float("nan"))
            else:
                aligned = torch.where(index >= 0, source[index.clamp(min=0)].to(bscore.dtype),
                                      bscore.new_full((len(union),), float("nan")))
            target[key] = aligned
    evidence = (before_aligned["available_count"] > 0) & (after_aligned["available_count"] > 0)
    deltas = {}
    for key in keys:
        diff = after_aligned[key] - before_aligned[key]
        deltas[key] = torch.where(evidence, diff, torch.full_like(diff, float("nan")))
    edge_aligned = bool(matched_nodes and bp == ap and torch.equal(before["edge_index"], after["edge_index"]) and
                        all(torch.equal(a, b) for a, b in zip(before["node_positions"], after["node_positions"])) and
                        all(torch.equal(a, b) for a, b in zip(before["node_group_ids"], after["node_group_ids"])))
    edge_delta, edge_available = None, None
    if edge_aligned:
        edge_available = before["edge_available"] & after["edge_available"]
        # Replace unavailable NaNs first to keep backward gradients finite.
        b = torch.where(edge_available, bscore, torch.zeros_like(bscore))
        a = torch.where(edge_available, ascore, torch.zeros_like(ascore))
        delta = a - b
        _finite(delta, "edge score changes")
        edge_delta = torch.where(edge_available, delta, torch.full_like(delta, float("nan")))
    return {"kind": before["kind"], "pairs": union, "before": before_aligned, "after": after_aligned,
            "summary_available": evidence, "delta": deltas, "edge_aligned": edge_aligned,
            "edge_delta": edge_delta, "edge_available": edge_available}
