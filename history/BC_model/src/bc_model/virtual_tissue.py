"""A masked virtual-tissue proposal head, not a biological measurement.

Expression is a residual in the caller's *input* scale: this module neither
normalizes nor reverses a transform.  Geometry is opt-in and is only proposed
for explicitly cell-level, real coordinates.  Even then, the outputs are
unvalidated model proposals, not measured cells or evidence of real survival,
birth, death, or migration.  Training without matching geometry targets cannot
establish that the model has learned true geometry.

Feature readouts use matrix multiplication rather than materializing an
[N, F, d_model] feature-token tensor.  The caller must provide globally
canonical feature IDs and maintain consistent units/transforms between inputs.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_GEOMETRY_KEYS = (
    "predicted_position", "position_delta", "birth_displacement",
    "presence_logit", "birth_logit",
)


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _tensor(name: str, value: object) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a tensor")
    return value


def _finite(name: str, value: Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _readout(width: int, output: int) -> nn.Sequential:
    # No dropout: identical inputs must yield exactly identical scores in both
    # training and evaluation mode.
    return nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, output))


class VirtualTissueHead(nn.Module):
    """Produce masked expression changes and optionally cell-level proposals.

    Args:
        d_model: Latent width D.
        n_features: Size of the global canonical feature vocabulary.
        n_cell_types: Number of output type logits K.

    Inputs use the model parameter device and floating dtype. ``x`` is [N,F],
    states are [N,D], IDs are unique long [F] in [0,n_features), and the bool
    mask is [F] or [N,F]. N and F may be zero. All latent values, measured x,
    and any supplied position must be finite; masked x may contain NaN/Inf.
    A supplied ``pos`` must be real floating [N,2], on the same dtype/device;
    provenance as actual cell coordinates is the caller's responsibility.

    ``expression`` and ``expression_delta`` are zero outside the returned
    [N,F] boolean ``expression_mask``. ``expression_std`` is strictly positive
    everywhere; its masked entries are positive sentinel values, not valid
    uncertainties.  For equal baseline and conditional states, expression and
    position deltas are exactly zero. Expression can be negative; no invented
    count domain or normalization is imposed.  Type predictions are logits.

    Geometry outputs are all None unless pos is provided, ``spatial_unit`` is
    exactly ``'cell'``, and ``allow_geometry`` is True. Coordinates and offsets
    share the input position units. The caller must verify coordinates actually
    describe cells; this method cannot infer provenance from numeric tensors.
    """

    def __init__(self, d_model: int, n_features: int, n_cell_types: int) -> None:
        super().__init__()
        _positive_int("d_model", d_model)
        _positive_int("n_features", n_features)
        _positive_int("n_cell_types", n_cell_types)
        self.d_model = d_model
        self.n_features = n_features
        self.n_cell_types = n_cell_types
        self.feature_embedding = nn.Embedding(n_features, d_model)
        self.std_feature_embedding = nn.Embedding(n_features, d_model)
        self.expression_state = _readout(d_model, d_model)
        self.std_state = _readout(d_model, d_model)
        self.type_head = _readout(d_model, n_cell_types)
        self.position_score = _readout(d_model, 2)
        self.birth_offset_head = _readout(d_model, 2)
        self.presence_head = _readout(d_model, 1)
        self.birth_head = _readout(d_model, 1)
        self._feature_scale = 1.0 / math.sqrt(d_model)

    def forward(
        self,
        z_base: Tensor,
        z_cond: Tensor,
        x: Tensor,
        feature_ids: Tensor,
        feature_mask: Tensor,
        pos: Optional[Tensor] = None,
        *,
        spatial_unit: str = "unknown",
        allow_geometry: bool = False,
    ) -> Dict[str, Optional[Tensor]]:
        x = _tensor("x", x)
        z_base = _tensor("z_base", z_base)
        z_cond = _tensor("z_cond", z_cond)
        feature_ids = _tensor("feature_ids", feature_ids)
        feature_mask = _tensor("feature_mask", feature_mask)
        if x.ndim != 2:
            raise ValueError("x must have shape [N,F]")
        n, f = x.shape
        if tuple(z_base.shape) != (n, self.d_model) or tuple(z_cond.shape) != (n, self.d_model):
            raise ValueError("z_base and z_cond must have shape [N,d_model]")
        device = self.feature_embedding.weight.device
        dtype = self.feature_embedding.weight.dtype
        for name, tensor in (("x", x), ("z_base", z_base), ("z_cond", z_cond)):
            if not tensor.is_floating_point() or tensor.dtype != dtype:
                raise ValueError(f"{name} must use the model's floating dtype {dtype}")
            if tensor.device != device:
                raise ValueError(f"{name} must be on the model device {device}")
        if feature_ids.dtype != torch.long or tuple(feature_ids.shape) != (f,):
            raise ValueError("feature_ids must be long [F]")
        if feature_ids.device != device:
            raise ValueError("feature_ids must be on the model device")
        if bool(((feature_ids < 0) | (feature_ids >= self.n_features)).any()):
            raise ValueError("feature_ids contain an ID outside the configured vocabulary")
        if torch.unique(feature_ids).numel() != f:
            raise ValueError("feature_ids must be globally canonical and unique within the panel")
        if feature_mask.dtype != torch.bool or tuple(feature_mask.shape) not in ((f,), (n, f)):
            raise ValueError("feature_mask must be bool [F] or [N,F]")
        if feature_mask.device != device:
            raise ValueError("feature_mask must be on the model device")
        if not isinstance(spatial_unit, str) or not spatial_unit:
            raise ValueError("spatial_unit must be a nonempty string")
        if not isinstance(allow_geometry, bool):
            raise ValueError("allow_geometry must be bool")
        if pos is not None:
            pos = _tensor("pos", pos)
            if tuple(pos.shape) != (n, 2) or not pos.is_floating_point():
                raise ValueError("pos must be floating [N,2]")
            if pos.device != device or pos.dtype != dtype:
                raise ValueError("pos must use the model device and floating dtype")
            _finite("pos", pos)
        _finite("z_base", z_base)
        _finite("z_cond", z_cond)
        mask = feature_mask.expand(n, f) if feature_mask.ndim == 1 else feature_mask
        # Apply the mask *before* any arithmetic, including if x stores NaN/Inf.
        clean_x = torch.where(mask, x, torch.zeros_like(x))
        _finite("measured x", clean_x)

        # Each score is [N,D] @ [D,F]. No [N,F,D] activation is allocated.
        state_delta = self.expression_state(z_cond) - self.expression_state(z_base)
        # Autocast may execute the projections/matmul at reduced precision;
        # restore the declared input/model dtype on every public output.
        delta_raw = ((state_delta @ self.feature_embedding(feature_ids).T)
                     * self._feature_scale).to(dtype=dtype)
        std_raw = ((self.std_state(z_cond) @ self.std_feature_embedding(feature_ids).T)
                   * self._feature_scale).to(dtype=dtype)
        _finite("expression score", delta_raw)
        _finite("standard-deviation score", std_raw)
        delta = torch.where(mask, delta_raw, torch.zeros_like(delta_raw))
        expression = clean_x + delta
        eps = torch.finfo(dtype).eps
        std = torch.where(mask, F.softplus(std_raw) + eps, torch.full_like(std_raw, eps))
        type_logits = self.type_head(z_cond).to(dtype=dtype)
        _finite("expression", expression)
        _finite("expression_std", std)
        _finite("type_logits", type_logits)
        result: Dict[str, Optional[Tensor]] = {
            "expression": expression,
            "expression_delta": delta,
            "expression_std": std,
            "expression_mask": mask,
            "type_logits": type_logits,
            **{key: None for key in _GEOMETRY_KEYS},
        }
        if pos is not None and spatial_unit == "cell" and allow_geometry:
            position_delta = (self.position_score(z_cond) - self.position_score(z_base)).to(dtype=dtype)
            predicted_position = pos + position_delta
            birth_displacement = self.birth_offset_head(z_cond).to(dtype=dtype)
            presence_logit = self.presence_head(z_cond).squeeze(-1).to(dtype=dtype)
            birth_logit = self.birth_head(z_cond).squeeze(-1).to(dtype=dtype)
            for name, value in (
                ("position_delta", position_delta),
                ("predicted_position", predicted_position),
                ("birth_displacement", birth_displacement),
                ("presence_logit", presence_logit),
                ("birth_logit", birth_logit),
            ):
                _finite(name, value)
                result[name] = value
        return result


def sample_virtual_cells(
    outputs: Mapping[str, Optional[Tensor]],
    *,
    generator: Optional[torch.Generator] = None,
    group_ids: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Sample a cell-level proposal; this does not reconstruct real cells.

    Independently draw retained baseline positions and at most one candidate
    offspring per baseline node, using sigmoid(presence_logit) and
    sigmoid(birth_logit), respectively. Birth draws do not require retention.
    Retained positions are emitted first, then candidate positions
    ``predicted_position + birth_displacement``. Each output records its source
    row and inherits that row's group; omitted groups default to zero. No edges
    or cross-group connections are created. Position selection remains
    differentiable, but the discrete Bernoulli choices are not.

    Disabled/missing geometry is an error, not an empty prediction. Pass a
    device-matched ``torch.Generator`` for reproducible draws. Empty input and
    zero selected nodes produce correctly typed empty tensors.
    """
    if not isinstance(outputs, Mapping):
        raise ValueError("outputs must be a mapping containing enabled geometry")
    required = ("predicted_position", "birth_displacement", "presence_logit", "birth_logit")
    if any(key not in outputs or outputs[key] is None for key in required):
        raise ValueError("sampling requires enabled cell-level geometry outputs")
    pos = _tensor("predicted_position", outputs["predicted_position"])
    displacement = _tensor("birth_displacement", outputs["birth_displacement"])
    presence = _tensor("presence_logit", outputs["presence_logit"])
    birth = _tensor("birth_logit", outputs["birth_logit"])
    if pos.ndim != 2 or pos.shape[1] != 2 or not pos.is_floating_point():
        raise ValueError("predicted_position must be floating [N,2]")
    n = pos.shape[0]
    for name, value, shape in (
        ("birth_displacement", displacement, (n, 2)),
        ("presence_logit", presence, (n,)),
        ("birth_logit", birth, (n,)),
    ):
        if tuple(value.shape) != shape or value.dtype != pos.dtype or value.device != pos.device:
            raise ValueError(f"{name} must have shape {shape} and match position dtype/device")
    for name, value in (("predicted_position", pos), ("birth_displacement", displacement),
                        ("presence_logit", presence), ("birth_logit", birth)):
        _finite(name, value)
    candidate_pos = pos + displacement
    _finite("candidate positions", candidate_pos)
    if group_ids is None:
        group_ids = torch.zeros(n, dtype=torch.long, device=pos.device)
    else:
        group_ids = _tensor("group_ids", group_ids)
        if group_ids.dtype != torch.long or tuple(group_ids.shape) != (n,) or group_ids.device != pos.device:
            raise ValueError("group_ids must be long [N] on the position device")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise ValueError("generator must be a torch.Generator")
        gen_device = torch.device(generator.device)
        if gen_device.type != pos.device.type or (
            gen_device.index is not None and pos.device.index is not None
            and gen_device.index != pos.device.index
        ):
            raise ValueError("generator device must match the position device")
    # At least float32 avoids the coarse uniform grid and prematurely rounded
    # sigmoid probabilities of float16/bfloat16, especially for rare events.
    probability_dtype = torch.float64 if pos.dtype == torch.float64 else torch.float32
    presence_probability = torch.sigmoid(presence.to(dtype=probability_dtype))
    birth_probability = torch.sigmoid(birth.to(dtype=probability_dtype))
    retained = (torch.rand(n, device=pos.device, dtype=probability_dtype, generator=generator)
                < presence_probability)
    born = (torch.rand(n, device=pos.device, dtype=probability_dtype, generator=generator)
            < birth_probability)
    retained_index = torch.nonzero(retained, as_tuple=True)[0]
    birth_index = torch.nonzero(born, as_tuple=True)[0]
    source = torch.cat((retained_index, birth_index))
    return {
        "positions": torch.cat((pos[retained_index], candidate_pos[birth_index]), dim=0),
        "source_indices": source,
        "is_birth": torch.cat((torch.zeros_like(retained_index, dtype=torch.bool),
                              torch.ones_like(birth_index, dtype=torch.bool))),
        "group_ids": group_ids[source],
    }
