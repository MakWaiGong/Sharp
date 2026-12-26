"""Prediction-only adapters for TME-JEPA v0.2, sections 6–9.

``z0`` is baseline evidence, ``z1_pred`` comes from the shared predictor (never
the follow-up encoder), and ``c`` encodes a plan/window known at baseline. The
caller controls provenance, task eligibility and training splits. Only the loss
below accepts target observations; it is not a benchmark scoring function.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .heads import _readout


def _positive_sizes(*sizes: int) -> None:
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("model dimensions and slot counts must be positive integers")


def _pooled(d_model: int, first: Tensor, *others: Tensor) -> None:
    if (first.ndim != 2 or first.shape[0] == 0 or first.shape[1] != d_model
            or any(z.shape != first.shape for z in others)):
        raise ValueError("pooled states and conditions must have matching shape [B, d_model]")


def _scalar_batch(values: Tensor, batch: int, name: str) -> None:
    if (values.shape != (batch,) or not values.is_floating_point()
            or not torch.isfinite(values).all()):
        raise ValueError(f"{name} must be a finite floating tensor [B]")


class DensityResidualHead(nn.Module):
    """Predict absolute core density and its signed change, both [B] (eq. 29).

    Use only where observed baseline core density is permitted. Unlike the v0.1
    readout, this accepts no future area and does not clip negative predictions.
    """

    def __init__(self, d_model: int, bottleneck: int = 4) -> None:
        super().__init__()
        _positive_sizes(d_model, bottleneck)
        self.d_model = d_model
        self.base = nn.Linear(d_model, bottleneck, bias=False)
        self.future = nn.Linear(d_model, bottleneck, bias=False)
        self.residual = nn.Linear(2 * bottleneck + d_model, 1)

    def forward(self, z0: Tensor, z1_pred: Tensor, c: Tensor,
                baseline_core: Tensor) -> tuple[Tensor, Tensor]:
        _pooled(self.d_model, z0, z1_pred, c)
        _scalar_batch(baseline_core, z0.shape[0], "baseline_core")
        if (baseline_core < 0).any():
            raise ValueError("observed baseline_core must be nonnegative")
        features = torch.cat((F.silu(self.base(z0)), F.silu(self.future(z1_pred)), c), dim=-1)
        absolute = baseline_core + self.residual(features).squeeze(-1)
        return absolute, absolute - baseline_core


class Protein38Head(nn.Module):
    """Patient-level protein means, not a cell distribution or density (eq. 39)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        _positive_sizes(d_model)
        self.d_model = d_model
        self.regression = nn.Linear(2 * d_model, 38)

    def forward(self, z0: Tensor, z1_pred: Tensor) -> Tensor:
        _pooled(self.d_model, z0, z1_pred)
        return self.regression(torch.cat((z0, z1_pred), dim=-1))


class ResponseHead(nn.Module):
    """One variant per instance, one binary logit per row for a named endpoint.

    Static and aux differ in upstream training only; neither consumes predictions.
    Explicit uses fixed baseline features and a frozen scalar prediction. Its
    bool [B] flag is the caller's attestation of inner-held-out training rows or
    outer-held-out test rows (eq. 50), NOT a check of nested fitting or exposure.
    Use an independent frozen remodeling pipeline and the same fixed features
    for the matching static control. Apply sigmoid to logits for probabilities.
    """

    def __init__(self, d_model: int, endpoints: Sequence[str], mode: str = "static") -> None:
        super().__init__()
        _positive_sizes(d_model)
        if (isinstance(endpoints, str) or not endpoints
                or any(not isinstance(e, str) or not e.strip() or "." in e for e in endpoints)
                or len(set(endpoints)) != len(endpoints)):
            raise ValueError("endpoints must be unique nonempty names without dots")
        widths = {"static": 2 * d_model, "aux": 2 * d_model,
                  "latent": 3 * d_model, "explicit": 2 * d_model + 1}
        if mode not in widths:
            raise ValueError("mode must be static, aux, latent or explicit")
        self.d_model = d_model
        self.mode = mode
        self.heads = nn.ModuleDict({e: nn.Linear(widths[mode], 1) for e in endpoints})

    def forward(self, z0: Tensor, c: Tensor, *, endpoint: str,
                z1_pred: Tensor | None = None, oof_density: Tensor | None = None,
                oof_valid: Tensor | None = None) -> Tensor:
        if endpoint not in self.heads:
            raise ValueError("unknown response endpoint")
        if (self.mode == "latent") != (z1_pred is not None):
            raise ValueError("z1_pred is required for latent mode and forbidden otherwise")
        _pooled(self.d_model, z0, c)
        if self.mode == "explicit":
            if (oof_density is None or not isinstance(oof_valid, Tensor)
                    or oof_valid.dtype != torch.bool or oof_valid.shape != (z0.shape[0],)
                    or not oof_valid.all()):
                raise ValueError("explicit mode requires OOF density and valid bool flags for all rows")
            _scalar_batch(oof_density, z0.shape[0], "oof_density")
            # Block the indirect route through a shared trainable encoder too.
            parts = (z0.detach(), c.detach(), oof_density.detach().unsqueeze(-1))
        elif oof_density is not None or oof_valid is not None:
            raise ValueError("OOF inputs are reserved for explicit mode")
        elif z1_pred is not None:
            _pooled(self.d_model, z0, z1_pred)
            parts = (z0, z1_pred, c)
        else:
            parts = (z0, c)
        return self.heads[endpoint](torch.cat(parts, dim=-1)).squeeze(-1)


class ConditionalSetDecoder(nn.Module):
    """Fixed K learned queries over unpadded baseline and predicted slots (eq. 40).

    States may be [B,D] or [B,S,D] with different slot counts; c is [B,D].
    Outputs are expression [B,K,F], xy [B,K,2], and normalized mass [B,K].
    Neither K nor the mass represents an observed follow-up cell count.
    """

    def __init__(self, d_model: int, k: int, expression_dim: int = 50) -> None:
        super().__init__()
        _positive_sizes(d_model, k, expression_dim)
        self.d_model = d_model
        self.expression_dim = expression_dim
        self.queries = nn.Parameter(torch.randn(k, d_model) / math.sqrt(d_model))
        self.future_tag = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.output = _readout(d_model, expression_dim + 3)

    def forward(self, z0: Tensor, z1_pred: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        _pooled(self.d_model, c)
        base = z0.unsqueeze(1) if z0.ndim == 2 else z0
        future = z1_pred.unsqueeze(1) if z1_pred.ndim == 2 else z1_pred
        for slots in (base, future):
            if slots.ndim != 3 or slots.shape[1] == 0 or slots.shape[::2] != c.shape:
                raise ValueError("states must be [B,D] or nonempty [B,S,D] matching c")
        context = torch.cat((base, future + self.future_tag), dim=1)
        queries = self.queries + c.unsqueeze(1)
        decoded = self.output(queries + F.scaled_dot_product_attention(queries, context, context))
        expression, xy, logits = decoded.split((self.expression_dim, 2, 1), dim=-1)
        return expression, xy, logits.squeeze(-1).softmax(dim=1)


def _mass(points: Tensor, weights: Tensor | None) -> Tensor:
    if weights is None:
        return points.new_full(points.shape[:2], 1 / points.shape[1])
    if weights.shape != points.shape[:2] or weights.is_complex() or weights.device != points.device:
        raise ValueError("weights must be real [B,N] on the points' device")
    weights = weights.double()
    total = weights.sum(dim=1, keepdim=True)
    if not torch.isfinite(total).all() or (total <= 0).any() or (weights < 0).any():
        raise ValueError("weights must be finite, nonnegative, with positive mass per row")
    return weights / total


def weighted_mmd2(pred: Tensor, target: Tensor, pred_weights: Tensor | None = None,
                  target_weights: Tensor | None = None, *, bandwidth: float = 1.0) -> Tensor:
    """Mean per-example squared RBF MMD, including diagonals (eq. 43).

    Use finite [B,K,F] and [B,M,F] point sets with optional [B,K]/[B,M] masses.
    Supply expression alone unless geometry is comparable; never silently match
    absolute xy across unregistered sections. Freeze bandwidth, feature scaling
    and sample budgets on training folds. Pairwise kernels use quadratic space.
    """
    if (pred.ndim != 3 or target.ndim != 3 or pred.shape[::2] != target.shape[::2]
            or min(*pred.shape, target.shape[1]) < 1 or pred.device != target.device
            or not pred.is_floating_point() or not target.is_floating_point()):
        raise ValueError("expected nonempty floating [B,K,F] and [B,M,F] on one device")
    if isinstance(bandwidth, bool) or not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    x, y = pred.double() / bandwidth, target.double() / bandwidth
    limit = math.sqrt(torch.finfo(torch.float64).max / (16 * x.shape[-1]))
    if not (x.abs() <= limit).all() or not (y.abs() <= limit).all():
        raise ValueError("points must be finite and within safe squared-distance range")
    a, b = _mass(x, pred_weights), _mass(y, target_weights)

    def kernel_mean(u: Tensor, v: Tensor, p: Tensor, q: Tensor) -> Tensor:
        # Direct distances avoid cancellation between large, similar squared norms.
        distance = torch.cdist(u, v, compute_mode="donot_use_mm_for_euclid_dist")
        kernel = torch.exp(-0.5 * distance.square())
        return (p.unsqueeze(-1) * kernel * q.unsqueeze(1)).sum(dim=(1, 2))

    mmd2 = kernel_mean(x, x, a, a) + kernel_mean(y, y, b, b) - 2 * kernel_mean(x, y, a, b)
    return mmd2.clamp_min(0).mean().to(pred.dtype)
