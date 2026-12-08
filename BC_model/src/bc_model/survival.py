"""Patient-level discrete-time survival predictions and likelihood.

The inputs to the head must be representations available at prediction time;
observed survival times, event indicators, and other subsequent patient
outcomes belong in the loss only and must never be included in these inputs.
Conditional-versus-baseline differences are predictive associations, not
causal treatment effects. Each valid patient/endpoint pair contributes one
likelihood term, regardless of how many spatial observations were pooled.
"""
from __future__ import annotations

from numbers import Integral
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _real_float64(value, name: str, *, device=None, allow_bool: bool = False) -> Tensor:
    """Parse Python numbers directly as float64, not via default float32.

    Existing lower-precision tensors cannot have their lost precision restored.
    The preliminary conversion is used only to detect complex and bool input;
    all numerical comparisons use the independently parsed float64 values.
    """
    try:
        original = torch.as_tensor(value)
        if original.is_complex() or (original.dtype == torch.bool and not allow_bool):
            raise ValueError(f"{name} must contain real numerical values")
        return torch.as_tensor(value, dtype=torch.float64, device=device)
    except (TypeError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numerical values") from exc


def _parse_time_edges(time_edges, *, device=None) -> Tensor:
    edges = _real_float64(time_edges, "time_edges", device=device)
    if edges.ndim != 1 or edges.numel() < 2:
        raise ValueError("time_edges must be a one-dimensional sequence of at least two values")
    if not bool(torch.isfinite(edges).all()):
        raise ValueError("time_edges must be finite")
    if edges[0].item() != 0.0:
        raise ValueError("time_edges must start at zero")
    if not bool((edges[1:] > edges[:-1]).all()):
        raise ValueError("time_edges must be strictly increasing")
    return edges


def _survival_log_prefix(values: Tensor) -> Tensor:
    # CUDA cumsum is rejected by strict deterministic mode in PyTorch 2.5.
    # Parallel prefix addition preserves the log-survival definition and gradients.
    if values.device.type != "cuda":
        return values.cumsum(dim=-1)
    result = values
    shift = 1
    while shift < values.shape[-1]:
        result = torch.cat((result[..., :shift],
                            result[..., shift:] + result[..., :-shift]), dim=-1)
        shift *= 2
    return result


class PatientSurvivalHead(nn.Module):
    """Separate baseline and conditional patient-level hazard readouts.

    ``baseline_pooled`` is [D] or [B,D]. For ``stage='conditional'``,
    ``conditional_pooled`` must have exactly the same shape and contain only
    prediction-time features; the readout sees baseline, conditional, and
    their difference. The baseline readout does not consume conditional input.

    Outputs are dictionaries with ``hazard_logits``, ``hazards`` and
    ``survival`` at bin upper edges, each [E,K] or [B,E,K]. An optional scalar
    ``endpoint_id`` selects an endpoint while retaining its size-one E axis.
    """

    def __init__(self, d_model: int, time_edges, n_endpoints: int = 2) -> None:
        super().__init__()
        self.d_model = _positive_integer(d_model, "d_model")
        self.n_endpoints = _positive_integer(n_endpoints, "n_endpoints")
        edges = _parse_time_edges(time_edges)
        # Store the IEEE-754 bits in an integer buffer. Module.float()/half()
        # otherwise silently rounds floating buffers, losing boundary precision.
        self.register_buffer("_time_edges_bits", edges.detach().clone().contiguous().view(torch.int64))
        self.n_bins = int(edges.numel() - 1)
        self.baseline_head = nn.Linear(self.d_model, self.n_endpoints * self.n_bins)
        self.conditional_head = nn.Linear(3 * self.d_model, self.n_endpoints * self.n_bins)

    @property
    def time_edges(self) -> Tensor:
        """Configured float64 edges, preserved across model dtype conversions."""
        return self._time_edges_bits.view(torch.float64)

    def forward(
        self,
        baseline_pooled: Tensor,
        conditional_pooled: Optional[Tensor] = None,
        *,
        stage: str,
        endpoint_id: Optional[int] = None,
    ) -> dict[str, Tensor]:
        if stage not in ("baseline", "conditional"):
            raise ValueError("stage must be 'baseline' or 'conditional'")
        if not isinstance(baseline_pooled, Tensor) or not baseline_pooled.is_floating_point():
            raise ValueError("baseline_pooled must be a real floating-point tensor")
        if baseline_pooled.ndim not in (1, 2) or baseline_pooled.shape[-1] != self.d_model:
            raise ValueError("baseline_pooled must have shape [d_model] or [B,d_model]")
        if not bool(torch.isfinite(baseline_pooled).all()):
            raise ValueError("baseline_pooled must be finite")
        if endpoint_id is not None:
            if (isinstance(endpoint_id, bool) or not isinstance(endpoint_id, Integral)
                    or not 0 <= endpoint_id < self.n_endpoints):
                raise ValueError("endpoint_id must be an integer in the configured endpoint range")
            endpoint_id = int(endpoint_id)

        if stage == "baseline":
            logits = self.baseline_head(baseline_pooled)
        else:
            if (not isinstance(conditional_pooled, Tensor)
                    or not conditional_pooled.is_floating_point()
                    or conditional_pooled.shape != baseline_pooled.shape):
                raise ValueError("conditional_pooled must be a floating-point tensor with the same shape as baseline_pooled")
            if (conditional_pooled.device != baseline_pooled.device
                    or conditional_pooled.dtype != baseline_pooled.dtype):
                raise ValueError("pooled tensors must have the same device and dtype")
            if not bool(torch.isfinite(conditional_pooled).all()):
                raise ValueError("conditional_pooled must be finite")
            features = torch.cat(
                (baseline_pooled, conditional_pooled, conditional_pooled - baseline_pooled), dim=-1
            )
            logits = self.conditional_head(features)
        logits = logits.reshape(*baseline_pooled.shape[:-1], self.n_endpoints, self.n_bins)
        if endpoint_id is not None:
            logits = logits[..., endpoint_id:endpoint_id + 1, :]
        return {
            "hazard_logits": logits,
            "hazards": logits.sigmoid(),
            "survival": torch.exp(_survival_log_prefix(F.logsigmoid(-logits))),
        }


def discrete_time_survival_nll(
    hazard_logits: Tensor,
    times,
    events,
    time_edges,
    mask=None,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Negative log-likelihood for independent patient/endpoint observations.

    Logits are [E,K] or [B,E,K], with labels and optional *boolean* mask of
    exactly [E] or [B,E]. Masked entries may be NaN and are never used in the
    likelihood. Event bins are [left,right), except the final right edge is
    included; an event on an internal boundary is assigned to the right bin.
    A censor contributes only survival terms for fully elapsed bins whose upper
    edges are <= its observation time. Times outside the configured interval
    and unmasked nonbinary events are rejected.

    ``mean`` averages over valid patient/endpoint pairs; ``sum`` adds them;
    ``none`` returns a label-shaped tensor with zeros for masked pairs. When
    no pair is valid, the zero remains connected to the predictions for backward.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    if not isinstance(hazard_logits, Tensor) or not hazard_logits.is_floating_point():
        raise ValueError("hazard_logits must be a real floating-point tensor")
    if hazard_logits.ndim not in (2, 3) or hazard_logits.shape[-2] < 1 or hazard_logits.shape[-1] < 1:
        raise ValueError("hazard_logits must have shape [E,K] or [B,E,K] with E,K positive")
    edges = _parse_time_edges(time_edges, device=hazard_logits.device)
    if edges.numel() != hazard_logits.shape[-1] + 1:
        raise ValueError("time_edges must contain K+1 values")
    observed_times = _real_float64(times, "times", device=hazard_logits.device)
    observed_events = _real_float64(events, "events", device=hazard_logits.device, allow_bool=True)
    shape = hazard_logits.shape[:-1]
    if observed_times.shape != shape or observed_events.shape != shape:
        raise ValueError("times and events must match the patient/endpoint dimensions")
    if mask is None:
        valid = torch.ones(shape, dtype=torch.bool, device=hazard_logits.device)
    else:
        try:
            valid = torch.as_tensor(mask, device=hazard_logits.device)
        except (TypeError, RuntimeError, OverflowError) as exc:
            raise ValueError("mask must be a boolean tensor matching the label shape") from exc
        if valid.dtype != torch.bool or valid.shape != shape:
            raise ValueError("mask must be boolean and match the label shape exactly")

    # An empty view provides a differentiable zero without inspecting possibly
    # nonfinite masked predictions. No masked label is used in arithmetic.
    zero = hazard_logits.reshape(-1)[:0].sum()
    result = hazard_logits.new_zeros(shape) + zero
    if not bool(valid.any()):
        return result if reduction == "none" else zero

    selected_times = observed_times[valid]
    selected_events = observed_events[valid]
    selected_logits = hazard_logits[valid]
    if not bool(torch.isfinite(selected_times).all()):
        raise ValueError("unmasked times must be finite")
    if bool(((selected_times < edges[0]) | (selected_times > edges[-1])).any()):
        raise ValueError("unmasked times must lie within time_edges")
    if not bool(torch.isfinite(selected_events).all()) or not bool(
        ((selected_events == 0) | (selected_events == 1)).all()
    ):
        raise ValueError("unmasked events must be binary (0 or 1)")
    if not bool(torch.isfinite(selected_logits).all()):
        raise ValueError("unmasked hazard_logits must be finite")

    event_bins = torch.bucketize(selected_times.contiguous(), edges[1:-1].contiguous(), right=True)
    bins = torch.arange(hazard_logits.shape[-1], device=hazard_logits.device)
    is_event = selected_events == 1
    survive_bins = torch.where(
        is_event[:, None],
        bins[None, :] < event_bins[:, None],
        edges[None, 1:] <= selected_times[:, None],
    )
    event_bin = is_event[:, None] & (bins[None, :] == event_bins[:, None])
    log_likelihood = (
        F.logsigmoid(-selected_logits).masked_fill(~survive_bins, 0).sum(dim=-1)
        + F.logsigmoid(selected_logits).masked_fill(~event_bin, 0).sum(dim=-1)
    )
    losses = -log_likelihood
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    return result.masked_scatter(valid, losses)
