"""Masked, canonical-feature encoding without an N x F x D activation.

Inputs are already transformed according to their provenance.  In particular,
this module does not guess a normalization, create type proportions, or inspect
clinical targets.  The scalar value networks deliberately precede matrix
aggregation: a feature chunk only creates N x chunk x 8 scalar-network work,
not N x chunk x d_model feature tokens.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .schemas import ModelConfig, ObservationBlock


class FeatureEncoder(nn.Module):
    """Encode measured canonical features, with separate modality value maps.

    A measured feature contributes both a learned presence vector and its
    value-weighted identity vector.  Thus measured zero is not the absence of a
    measurement.  Missing values are replaced *before* nonlinear operations,
    including when their stored values are NaN or infinite.
    """

    MODALITIES = ("rna", "protein", "image_embedding")

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        if config.feature_chunk_size < 1:
            raise ValueError("feature_chunk_size must be positive")
        self.feature_embedding = nn.Embedding(config.n_features, config.d_model)
        self.measured_embedding = nn.Embedding(config.n_features, config.d_model)
        self.value_encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(1, 8), nn.SiLU(), nn.Linear(8, 1))
            for name in self.MODALITIES
        })
        self.assay_embedding = nn.Embedding(config.n_assays, config.d_model)
        self.unit_embedding = nn.Embedding(config.n_unit_types, config.d_model)
        self.modality_embedding = nn.Embedding(len(self.MODALITIES), config.d_model)
        self.project = nn.Linear(config.d_model, config.d_model)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, block: ObservationBlock) -> Tensor:
        x = block.x
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("x must be a nonempty [N,F] tensor")
        ids = block.feature_ids
        if ids.ndim != 1 or ids.numel() != x.shape[1] or ids.dtype != torch.long:
            raise ValueError("feature_ids must be long [F]")
        if ids.device != x.device:
            raise ValueError("feature_ids and x must share a device")
        if (ids < 0).any() or (ids >= self.config.n_features).any():
            raise ValueError("canonical feature ID outside configured vocabulary")
        if torch.unique(ids).numel() != ids.numel():
            raise ValueError("canonical feature IDs must be unique within a block")
        mask = block.feature_mask
        if mask.dtype != torch.bool or mask.device != x.device:
            raise ValueError("feature_mask must be boolean and on the x device")
        if tuple(mask.shape) not in ((x.shape[1],), tuple(x.shape)):
            raise ValueError("feature_mask must have shape [F] or [N,F]")
        if block.modality not in self.value_encoders:
            raise ValueError("unsupported modality: " + str(block.modality))
        if not 0 <= block.assay_id < self.config.n_assays:
            raise ValueError("assay_id outside configured vocabulary")
        if not 0 <= block.unit_id < self.config.n_unit_types:
            raise ValueError("unit_id outside configured vocabulary")

        # Canonical ordering also removes floating-point summation differences
        # caused by presenting the same features in a different column order.
        order = torch.argsort(ids)
        dtype = self.feature_embedding.weight.dtype
        total = torch.zeros(x.shape[0], self.config.d_model, device=x.device, dtype=dtype)
        measured_count = torch.zeros(x.shape[0], 1, device=x.device, dtype=dtype)
        value_encoder = self.value_encoders[block.modality]
        chunk_size = self.config.feature_chunk_size
        for start in range(0, ids.numel(), chunk_size):
            columns = order[start:start + chunk_size]
            chunk_ids = ids.index_select(0, columns)
            values = x.index_select(1, columns).to(dtype=dtype)
            measured = (mask.index_select(0, columns).unsqueeze(0).expand_as(values)
                        if mask.ndim == 1 else mask.index_select(1, columns))
            values = torch.where(measured, values, torch.zeros_like(values))
            if not torch.isfinite(values).all():
                raise ValueError("measured feature values must be finite")
            observed = measured.to(dtype=dtype)
            weights = value_encoder(values.unsqueeze(-1)).squeeze(-1) * observed
            total = total + weights @ self.feature_embedding(chunk_ids)
            total = total + observed @ self.measured_embedding(chunk_ids)
            measured_count = measured_count + observed.sum(dim=1, keepdim=True)
        if (measured_count == 0).any():
            raise ValueError("each observation must have at least one measured feature")
        encoded = self.project(total / measured_count)
        # Direct indexing produces one D-vector, not repeated N x F tokens.
        encoded = encoded + self.assay_embedding.weight[block.assay_id]
        encoded = encoded + self.unit_embedding.weight[block.unit_id]
        encoded = encoded + self.modality_embedding.weight[self.MODALITIES.index(block.modality)]
        return self.dropout(self.norm(encoded))
