"""Task readouts for the v0.1 research prototype.

These are computational predictions, not validated biological measurements.
In particular, distribution points live in program-descriptor space, response
has endpoint-specific parameters, and communication_delta is only a score
change. No readout consumes observed post-treatment values or any targets.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .schemas import ModelConfig, ObservationBlock, StageOutput


def communication_evidence_mask(block: "ObservationBlock") -> Tensor:
    """Rows with both usable pi and at least one measured LR entry.

    A measured LR value of zero is still evidence; absent or masked LR is not.
    The two kinds of evidence must occur on the same row. Invalid prior rows
    (which are permitted to contain NaNs) never contribute to this gate.
    """
    n = block.x.shape[0]
    device = block.x.device
    pi = block.pi_prior
    lr = block.lr_prior
    if pi is None or lr is None:
        return torch.zeros(n, dtype=torch.bool, device=device)
    pi_rows = torch.ones(n, dtype=torch.bool, device=device)
    if block.pi_valid is not None:
        pi_rows = block.pi_valid.to(device=device, dtype=torch.bool)
    pi_rows = pi_rows & torch.isfinite(pi).all(dim=-1)
    pi_rows = pi_rows & (pi >= 0).all(dim=-1) & (pi.sum(dim=-1) > 0)
    lr_entries = torch.isfinite(lr)
    if block.lr_valid is not None:
        valid = block.lr_valid.to(device=device, dtype=torch.bool)
        if valid.ndim == 1:
            valid = valid[:, None, None]
        lr_entries = lr_entries & valid
    return pi_rows & lr_entries.flatten(start_dim=1).any(dim=1)


def _readout(width: int, outputs: int) -> nn.Module:
    return nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))


class TaskHeads(nn.Module):
    """Exact CONTRACT.md readout API, with explicit evidence/geometry gates."""

    def __init__(self, config: "ModelConfig") -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.phenotype = _readout(d, config.n_phenotypes)
        self.composition = _readout(d, config.n_cell_types)
        self.post_composition_head = _readout(d, config.n_cell_types)
        self.density = _readout(d, config.n_cell_types)
        self.programs = _readout(d, config.n_programs)
        self.distribution = _readout(d, config.n_distribution_points * config.n_programs)
        self.spatial = _readout(d, config.n_spatial_stats)
        self.communication_score = _readout(d, config.n_comm)
        # Different endpoints never share their final response model. The
        # baseline fallback is explicit and does not silently encode unknown
        # treatment as category 0 / control.
        self.response_conditional = nn.ModuleList(
            [_readout(3 * d, 1) for _ in range(config.n_response_endpoints)]
        )
        self.response_baseline = nn.ModuleList(
            [_readout(d, 1) for _ in range(config.n_response_endpoints)]
        )

    def response_from_pooled(
        self,
        base_pooled: Tensor,
        conditional_pooled: Optional[Tensor],
        block: "ObservationBlock",
    ) -> Tensor:
        """One binary logit for one patient and its named endpoint.

        Callers combining multiple baseline blocks must pool first, then call
        this method once; clinical responses are not independent unit labels.
        A missing conditional state selects the separate baseline-only model.
        """
        endpoint = int(block.endpoint_id)
        if endpoint != block.endpoint_id or not 0 <= endpoint < self.config.n_response_endpoints:
            raise ValueError("endpoint_id is outside the configured response endpoints")
        if base_pooled.shape != (self.config.d_model,):
            raise ValueError("base_pooled must have shape [d_model]")
        if conditional_pooled is None:
            return self.response_baseline[endpoint](base_pooled).reshape(())
        if conditional_pooled.shape != base_pooled.shape:
            raise ValueError("conditional_pooled must have shape [d_model]")
        features = torch.cat(
            (base_pooled, conditional_pooled, conditional_pooled - base_pooled), dim=-1
        )
        return self.response_conditional[endpoint](features).reshape(())

    def forward(
        self,
        base: "StageOutput",
        conditional: Optional["StageOutput"],
        block: "ObservationBlock",
    ) -> Dict[str, Optional[Tensor]]:
        conditional_pool = None if conditional is None else conditional.pooled
        result = {
            "region_probs": base.s,
            "phenotype_logits": self.phenotype(base.z),
            "composition_base": self.composition(base.z).softmax(dim=-1),
            "post_composition": None,
            "post_density": None,
            "post_counts": None,
            "post_programs": None,
            "post_distribution": None,
            "post_spatial": None,
            "response_logit": self.response_from_pooled(base.pooled, conditional_pool, block),
            "communication_delta": None,
        }
        if conditional is None:
            return result
        result["post_composition"] = self.post_composition_head(conditional_pool).softmax(dim=-1)
        result["post_programs"] = self.programs(conditional_pool)
        result["post_distribution"] = self.distribution(conditional_pool).reshape(
            self.config.n_distribution_points, self.config.n_programs
        )
        if block.density_enabled:
            result["post_density"] = F.softplus(self.density(conditional_pool))
            if block.target_area is not None:
                area = float(block.target_area)
                if not math.isfinite(area) or area <= 0:
                    raise ValueError("target_area must be finite and positive for ROI counts")
                result["post_counts"] = result["post_density"] * area
        if block.pos is not None and conditional.spatial_enabled:
            result["post_spatial"] = self.spatial(conditional_pool)
        if bool(communication_evidence_mask(block).any()):
            # A shared scoring map makes equal states produce exactly zero
            # change. This is not a ligand/receptor flux or causal effect.
            result["communication_delta"] = (
                self.communication_score(conditional_pool)
                - self.communication_score(base.pooled)
            )
        return result
