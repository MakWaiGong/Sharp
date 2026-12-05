"""Masked, evidence-gated objectives for the frozen v0.1 interface.

All returned components are unweighted scalars. Positive-weight supervised
components are averaged by the number of active tasks, then the weighted
spatial regularizers are added. No label is inferred from an input prior.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Mapping, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from .heads import communication_evidence_mask

if TYPE_CHECKING:
    from .schemas import ObservationBlock


_TARGET_OUTPUTS = {
    "region_labels": "region_probs",
    "phenotype": "phenotype_logits",
    "composition_base": "composition_base",
    "post_composition": "post_composition",
    "post_density": "post_density",
    "post_counts": "post_counts",
    "post_programs": "post_programs",
    "post_distribution": "post_distribution",
    "post_spatial": "post_spatial",
    "response": "response_logit",
    "communication_delta": "communication_delta",
}
_REGULARIZER_WEIGHTS = {
    "region_smooth": 0.1,
    "region_entropy": 0.01,
    "region_occupancy": 0.05,
}


def _zero_from_outputs(pred: Mapping) -> Tensor:
    """Use empty slices so even an ignored NaN cannot poison the zero.

    This retains a zero-gradient path through every differentiable flat
    prediction and stage representation. Only a completely nondifferentiable
    caller (e.g. constant test fixtures) needs a standalone differentiable zero.
    """
    tensors = []
    for value in pred.values():
        if isinstance(value, Tensor):
            tensors.append(value)
    for name in ("baseline", "conditional"):
        stage = pred.get(name)
        if stage is not None:
            tensors.extend(
                value for value in (getattr(stage, "z", None), getattr(stage, "pooled", None),
                                    getattr(stage, "s", None), getattr(stage, "h", None))
                if isinstance(value, Tensor)
            )
    floating = [t for t in tensors if t.is_floating_point()]
    differentiable = [t for t in floating if t.requires_grad]
    if differentiable:
        zero = differentiable[0].reshape(-1)[:0].sum()
        for value in differentiable[1:]:
            zero = zero + value.reshape(-1)[:0].sum()
        return zero
    if floating:
        return floating[0].new_zeros((), requires_grad=True)
    return torch.zeros((), requires_grad=True)


def _expanded_mask(raw_mask, shape, device) -> Tensor:
    """Broadcast scalar/row/dimension masks, preferring rows for ambiguous [N].

    For an [N,K] target, use [1,K] to unambiguously mask columns when N == K.
    """
    mask = torch.as_tensor(raw_mask, dtype=torch.bool, device=device)
    if len(shape) == 0 and mask.numel() == 1:
        return mask.reshape(())
    if len(shape) > 1 and mask.ndim == 1 and mask.shape[0] == shape[0]:
        mask = mask.reshape((shape[0],) + (1,) * (len(shape) - 1))
    try:
        return torch.broadcast_to(mask, shape)
    except RuntimeError as exc:
        raise ValueError(f"target mask shape {tuple(mask.shape)} cannot broadcast to {tuple(shape)}") from exc


def _finite_selected(values: Tensor, name: str) -> None:
    if not bool(torch.isfinite(values).all()):
        raise ValueError(f"unmasked target {name} contains nonfinite values")


def _integer_selected(values: Tensor, name: str) -> None:
    _finite_selected(values, name)
    if values.is_floating_point() and not bool((values == values.round()).all()):
        raise ValueError(f"unmasked target {name} must contain integer labels")


def _groups(block: "ObservationBlock", device) -> Tensor:
    if block.group_ids is None:
        return torch.zeros(block.x.shape[0], dtype=torch.long, device=device)
    return block.group_ids.to(device=device)


def _is_enabled(name: str, pred: Mapping, block: "ObservationBlock") -> bool:
    if name.startswith("post_") or name == "communication_delta":
        if "conditional" in pred and pred["conditional"] is None:
            return False
    if name in ("post_density", "post_counts") and not block.density_enabled:
        return False
    if name == "post_counts" and block.target_area is None:
        return False
    if name in ("post_spatial", "region_labels") and block.pos is None:
        return False
    if name == "communication_delta" and not bool(communication_evidence_mask(block).any()):
        return False
    return True


def _validate_numeric_target(name: str, target: Tensor, mask: Tensor) -> Tensor:
    """Check effective observations before any lower-precision cast.

    Nonnegativity is strict: even -1e-8 is rejected, not clipped. Only the
    probability mass has tolerance (atol=rtol=1e-4 against 1, i.e. 2e-4).
    """
    selected = target[mask]
    if selected.is_complex():
        raise ValueError(f"unmasked target {name} must be real-valued")
    _finite_selected(selected, name)
    if name in ("composition_base", "post_composition", "post_density", "post_counts"):
        if bool((selected < 0).any()):
            raise ValueError(f"unmasked target {name} must be nonnegative")
    if name in ("composition_base", "post_composition"):
        width = target.shape[-1]
        rows = target.reshape(-1, width)
        row_mask = mask.reshape(-1, width)
        # Zero-fill is only for this lower-bound-on-mass check, not an imputed
        # target or regression value. torch.where selects away masked NaNs
        # before any arithmetic; excluded prior rows have no observed mass.
        observed_mass = torch.where(row_mask, rows, torch.zeros_like(rows)).to(torch.float64).sum(dim=-1)
        if bool((observed_mass > 1.0 + 2e-4).any()):
            raise ValueError(f"observed target {name} mass cannot exceed one")
        complete = row_mask.all(dim=-1)
        if bool(complete.any()):
            # Same atol/rtol as the input pi simplex validation. A partial
            # target need not sum to one; its unobserved mass remains unknown.
            totals = observed_mass[complete]
            if not torch.allclose(totals, torch.ones_like(totals), atol=1e-4, rtol=1e-4):
                raise ValueError(f"fully observed target {name} rows must sum to one")
    return selected


def _numeric_loss(name: str, output: Tensor, target: Tensor, mask: Tensor,
                  block: "ObservationBlock") -> Optional[Tensor]:
    if output.shape != target.shape:
        raise ValueError(f"target {name} shape {tuple(target.shape)} != prediction {tuple(output.shape)}")
    if name in ("composition_base", "post_composition"):
        expected_ndim = 2 if name == "composition_base" else 1
        if target.ndim != expected_ndim:
            raise ValueError(f"target {name} has the wrong composition dimensions")
    if name == "composition_base" and block.pi_prior is not None:
        # Conservatively exclude every input-valid prior row, even if the
        # target happens to differ: there is no independent-label provenance
        # proof here. This remains conservative when use_pi_branch=False: the
        # loss API receives no config/provenance proof that this prior was not
        # used elsewhere. No/invalid-prior rows remain eligible; do NOT infer
        # that h=None licenses copying the input pi into a supervised target.
        prior_rows = block.pi_valid
        if prior_rows is None:
            prior_rows = torch.ones(output.shape[0], dtype=torch.bool, device=output.device)
        else:
            prior_rows = prior_rows.to(device=output.device, dtype=torch.bool)
        mask = mask & ~prior_rows[:, None]
    if not bool(mask.any()):
        return None
    selected_target = _validate_numeric_target(name, target, mask).to(dtype=output.dtype)
    _finite_selected(selected_target, name)
    return F.mse_loss(output[mask], selected_target)


def _phenotype_loss(output: Tensor, target: Tensor, mask: Tensor) -> Optional[Tensor]:
    if output.ndim != 2 or target.shape != output.shape[:1]:
        raise ValueError("phenotype requires logits [N,C] and labels [N]")
    if not bool(mask.any()):
        return None
    labels = target[mask]
    _integer_selected(labels, "phenotype")
    labels = labels.long()
    if bool(((labels < 0) | (labels >= output.shape[1])).any()):
        raise ValueError("unmasked phenotype class is outside the prediction vocabulary")
    return F.cross_entropy(output[mask], labels)


def _partition_loss(output: Tensor, target: Tensor, mask: Tensor,
                    groups: Tensor) -> Optional[Tensor]:
    """BCE on distinct same-group pairs; invariant to slot/label permutations."""
    if output.ndim != 2 or target.shape != output.shape[:1]:
        raise ValueError("region_labels requires region_probs [N,R] and labels [N]")
    valid = mask & (target != -1)
    if not bool(valid.any()):
        return None
    _integer_selected(target[valid], "region_labels")
    total = output.reshape(-1)[:0].sum()
    count = 0
    # Bounded row chunks avoid allocating an N-by-N matrix for large slides.
    for group in torch.unique(groups[valid]):
        take = valid & (groups == group)
        probabilities, labels = output[take], target[take]
        n = probabilities.shape[0]
        if n < 2:
            continue
        columns = torch.arange(n, device=output.device)
        for start in range(0, n, 256):
            stop = min(start + 256, n)
            rows = torch.arange(start, stop, device=output.device)
            upper = rows[:, None] < columns[None, :]
            co_membership = (probabilities[start:stop] @ probabilities.T)[upper]
            same = (labels[start:stop, None] == labels[None, :])[upper].to(output.dtype)
            total = total + F.binary_cross_entropy(
                co_membership.clamp(1e-6, 1.0 - 1e-6), same, reduction="sum"
            )
            count += same.numel()
    return None if count == 0 else total / count


def _kernel_mean(x: Tensor, y: Tensor) -> Tensor:
    """Multiscale RBF mean using float64 direct differences and accumulation.

    Avoid cdist's matrix-multiplication distance identity: in float32, its
    subtraction of large squared norms loses translation invariance, and a
    finite distance can overflow on squaring. Direct float64 differences also
    avoid a needless square-root derivative at equal points. All finite
    float32 inputs fit this distance calculation. Extreme float64 values above
    sqrt(float64_max / (16 * D)) are explicitly refused, not allowed to create
    Inf distances followed by NaN gradients. Working memory remains chunked.
    """
    if x.is_complex() or y.is_complex():
        raise ValueError("post_distribution descriptors must be real-valued")
    x, y = x.to(torch.float64), y.to(torch.float64)
    limit = math.sqrt(torch.finfo(torch.float64).max / (16.0 * x.shape[1]))
    for values in (x, y):
        if not bool(torch.isfinite(values).all()):
            raise ValueError("unmasked post_distribution descriptors must be finite")
        if bool((values.abs() > limit).any()):
            raise ValueError("post_distribution magnitude exceeds the safe float64 squared-distance range")
    total = x.reshape(-1)[:0].sum()
    for i in range(0, x.shape[0], 256):
        for j in range(0, y.shape[0], 256):
            difference = x[i:i + 256, None, :] - y[None, j:j + 256, :]
            distance = difference.square().sum(dim=-1) / x.shape[1]
            kernel = (torch.exp(-distance / 0.5) + torch.exp(-distance / 2.0)
                      + torch.exp(-distance / 8.0)) / 3.0
            total = total + kernel.sum()
    return total / (x.shape[0] * y.shape[0])


def _distribution_loss(output: Tensor, target: Tensor, mask: Tensor) -> Optional[Tensor]:
    """Biased nonnegative MMD; singleton empirical samples are supported.

    Rows with identical observed-dimension masks define independent subspace
    MMDs, averaged by their row counts. Missing dimensions are never filled in
    as observations. Thus a row mask, column mask, or full [M,P] mask is legal.
    This is a distribution of programs, not a reconstructed coordinate map.
    """
    if output.ndim != 2 or target.ndim != 2 or output.shape[1] != target.shape[1]:
        raise ValueError("post_distribution requires [Q,P] predictions and [M,P] targets")
    rows = mask.any(dim=1)
    if not bool(rows.any()):
        return None
    if output.shape[0] == 0 or output.shape[1] == 0:
        raise ValueError("post_distribution prediction must be nonempty")
    _finite_selected(target[mask], "post_distribution")
    masks = mask[rows]
    values = target[rows]
    patterns, membership = torch.unique(masks, dim=0, return_inverse=True)
    total = output.reshape(-1)[:0].sum()
    for index, dimensions in enumerate(patterns):
        selected = membership == index
        x = output[:, dimensions]
        y = values[selected][:, dimensions]
        mmd = _kernel_mean(x, x) + _kernel_mean(y, y) - 2.0 * _kernel_mean(x, y)
        total = total + mmd.clamp_min(0) * selected.sum()
    return (total / rows.sum()).to(dtype=output.dtype)


def _response_loss(output: Tensor, target: Tensor, mask: Tensor) -> Optional[Tensor]:
    if output.numel() != 1 or target.numel() != 1:
        raise ValueError("response is one scalar binary label per patient/endpoint, not per unit")
    if not bool(mask.any()):
        return None
    target = target.reshape(()).to(dtype=output.dtype)
    _finite_selected(target, "response")
    if not bool((target == 0) | (target == 1)):
        raise ValueError("response must be the binary label 0 or 1 for its endpoint")
    return F.binary_cross_entropy_with_logits(output.reshape(()), target)


def _region_regularizers(pred: Mapping, block: "ObservationBlock", weights: Mapping) -> dict:
    """Only baseline physical-space assignments receive automatic penalties."""
    s = pred.get("region_probs")
    base = pred.get("baseline")
    if s is None or block.pos is None or (base is not None and not base.spatial_enabled):
        return {}
    if s.ndim != 2 or s.shape[0] != block.x.shape[0] or s.shape[1] == 0:
        raise ValueError("region_probs must have shape [N,R]")
    groups = _groups(block, s.device)
    result = {}
    if weights["region_smooth"] > 0 and base is not None:
        edges = base.edge_index.to(device=s.device)
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("baseline edge_index must have shape [2,E]")
        if edges.numel():
            if bool(((edges < 0) | (edges >= s.shape[0])).any()):
                raise ValueError("baseline edge_index contains invalid observation indices")
            source, destination = edges[0], edges[1]
            valid = (source != destination) & (groups[source] == groups[destination])
            if bool(valid.any()):
                result["region_smooth"] = (
                    s[source[valid]] - s[destination[valid]]
                ).square().sum(dim=-1).mean()
    if weights["region_entropy"] > 0:
        result["region_entropy"] = -(s * s.clamp_min(1e-8).log()).sum(dim=-1).mean()
    if weights["region_occupancy"] > 0:
        penalties = []
        for group in torch.unique(groups):
            occupancy = s[groups == group].mean(dim=0)
            penalties.append((s.shape[1] * occupancy - 1.0).square().mean())
        if penalties:
            result["region_occupancy"] = torch.stack(penalties).mean()
    return result


def compute_losses(pred: Mapping, block: "ObservationBlock", weights: Optional[Mapping] = None) -> dict:
    """Return total, raw components and names of actual positive-weight tasks.

    Absence and explicit false masks disable supervision. Invalid values are
    allowed outside masks, but invalid unmasked labels are reported rather
    than silently converted to pseudo-labels. Target presence never overrides
    evidence, geometry, conditional-state, or anti-copy gates. Patient callers
    must apply response exactly once to their pooled patient prediction.
    """
    resolved_weights = {name: 1.0 for name in _TARGET_OUTPUTS}
    resolved_weights.update(_REGULARIZER_WEIGHTS)
    if weights is not None:
        unknown = set(weights) - set(resolved_weights)
        if unknown:
            raise ValueError(f"unknown loss weight keys: {sorted(unknown)}")
        for name, value in weights.items():
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"loss weight {name} must be finite and nonnegative")
            resolved_weights[name] = value
    total = _zero_from_outputs(pred)
    components = {}
    active_supervised = []
    for name, output_key in _TARGET_OUTPUTS.items():
        output = pred.get(output_key)
        if (name not in block.targets or output is None or resolved_weights[name] == 0
                or not _is_enabled(name, pred, block)):
            continue
        raw_mask = block.target_masks.get(name, True)
        # An explicit all-false mask even overrides an otherwise malformed or
        # NaN-filled target: no loss is computed from unavailable evidence.
        if not bool(torch.as_tensor(raw_mask, dtype=torch.bool).any()):
            continue
        target = block.targets[name].to(device=output.device)
        mask = _expanded_mask(raw_mask, target.shape, output.device)
        if name == "region_labels":
            loss = _partition_loss(output, target, mask, _groups(block, output.device))
        elif name == "phenotype":
            loss = _phenotype_loss(output, target, mask)
        elif name == "post_distribution":
            loss = _distribution_loss(output, target, mask)
        elif name == "response":
            loss = _response_loss(output, target, mask)
        else:
            loss = _numeric_loss(name, output, target, mask, block)
        if loss is not None:
            components[name] = loss
            active_supervised.append(name)
    if active_supervised:
        total = total + sum(
            resolved_weights[name] * components[name] for name in active_supervised
        ) / len(active_supervised)
    regularizers = _region_regularizers(pred, block, resolved_weights)
    components.update(regularizers)
    for name, value in regularizers.items():
        total = total + resolved_weights[name] * value
    return {"total": total, "components": components, "active_tasks": list(components)}
