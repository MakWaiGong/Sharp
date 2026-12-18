"""Frozen tensor contracts for the first BC research prototype.

This module validates structure, not clinical truth. Metadata must retain label,
coordinate, treatment and prior provenance. None never means biological zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from typing import Any, Optional
import math
import re
import torch
from torch import Tensor

SCHEMA_VERSION = "bc-model-v0.1"


@dataclass
class ModelConfig:
    n_features: int = 2048
    feature_registry_sha256: Optional[str] = None
    n_cell_types: int = 5
    n_phenotypes: int = 4
    d_model: int = 32
    n_regions: int = 4
    n_layers_base: int = 2
    n_layers_transition: int = 2
    n_conditions: int = 3
    n_programs: int = 4
    n_spatial_stats: int = 3
    n_response_endpoints: int = 2
    n_comm: int = 6
    n_distribution_points: int = 16
    n_assays: int = 16
    n_unit_types: int = 4
    u_dim: int = 8
    k_neighbors: int = 4
    max_distance: Optional[float] = None
    tau: float = 1.0
    dropout: float = 0.0
    use_pi_branch: bool = True
    feature_chunk_size: int = 512
    # Optional independent single-drug contract; never the legacy condition vocabulary.
    drug_vocabulary_version: Optional[str] = None
    drug_vocabulary_sha256: Optional[str] = None
    drug_vocabulary_names: Optional[list[str]] = None

    def validate(self) -> "ModelConfig":
        for key in ("n_features", "n_cell_types", "n_phenotypes", "d_model", "n_regions",
                    "n_layers_base", "n_layers_transition", "n_conditions", "n_programs",
                    "n_spatial_stats", "n_response_endpoints", "n_comm", "n_distribution_points",
                    "n_assays", "n_unit_types", "feature_chunk_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.feature_registry_sha256 is not None and (
            not isinstance(self.feature_registry_sha256,str)
            or re.fullmatch(r'[0-9a-f]{64}',self.feature_registry_sha256) is None
        ):
            raise ValueError('feature_registry_sha256 must be a lowercase 64-character SHA256 or None')
        drug_fields = (self.drug_vocabulary_version, self.drug_vocabulary_sha256, self.drug_vocabulary_names)
        if any(value is not None for value in drug_fields):
            from .drug_encoding import MAX_DRUGS, supported_vocabulary
            if (not isinstance(self.drug_vocabulary_version, str) or not self.drug_vocabulary_version.strip()
                    or self.drug_vocabulary_version != self.drug_vocabulary_version.strip()
                    or not isinstance(self.drug_vocabulary_sha256, str)
                    or re.fullmatch(r'[0-9a-f]{64}', self.drug_vocabulary_sha256) is None
                    or not isinstance(self.drug_vocabulary_names, list)
                    or not 1 <= len(self.drug_vocabulary_names) <= MAX_DRUGS
                    or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in self.drug_vocabulary_names)
                    or len({v.casefold() for v in self.drug_vocabulary_names}) != len(self.drug_vocabulary_names)):
                raise ValueError('drug vocabulary requires a version, SHA256 and unique ordered names together')
            if not supported_vocabulary(self.drug_vocabulary_version, self.drug_vocabulary_sha256,
                                        self.drug_vocabulary_names):
                raise ValueError('unsupported or modified frozen drug vocabulary binding')
        if self.u_dim < 0 or self.k_neighbors < 0:
            raise ValueError("u_dim and k_neighbors must be nonnegative")
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        if not (0 <= self.dropout < 1):
            raise ValueError("dropout must be in [0,1)")
        if self.max_distance is not None and (not math.isfinite(self.max_distance) or self.max_distance <= 0):
            raise ValueError("max_distance must be positive when supplied")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_checkpoint_config(value: dict) -> dict:
    """Upgrade only the three absent optional fields of pre-drug legacy configs."""
    if not isinstance(value, dict):
        raise ValueError('checkpoint config must be a dictionary')
    data = dict(value)
    drug_fields = {'drug_vocabulary_version', 'drug_vocabulary_sha256', 'drug_vocabulary_names'}
    present = drug_fields & data.keys()
    if not present:
        data.update({key: None for key in drug_fields})
    elif present != drug_fields:
        raise ValueError('checkpoint has a partial drug vocabulary contract')
    return data


def _move(value: Any, device: Any) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_move(v, device) for v in value)
    return value


@dataclass
class ObservationBlock:
    x: Tensor
    feature_ids: Tensor
    feature_mask: Tensor
    pos: Optional[Tensor] = None
    group_ids: Optional[Tensor] = None
    sample_id: str = "sample"
    patient_id: str = "patient"
    assay_id: int = 0
    unit_id: int = 0
    modality: str = "rna"
    pi_prior: Optional[Tensor] = None
    pi_valid: Optional[Tensor] = None
    pi_confidence: Optional[Tensor] = None
    pi_source: str = "unavailable"
    pi_kind: str = "unavailable"
    u: Optional[Tensor] = None
    lr_prior: Optional[Tensor] = None
    lr_valid: Optional[Tensor] = None
    condition_id: int = -1
    horizon: float = 0.0
    horizon_known: bool = False
    transition_mode: str = "disabled"
    endpoint_id: int = 0
    density_enabled: bool = False
    target_area: Optional[float] = None
    targets: dict[str, Tensor] = field(default_factory=dict)
    target_masks: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    regimen: Optional[dict[str, Any]] = None

    @property
    def n_obs(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.x.shape[1])

    @property
    def expanded_feature_mask(self) -> Tensor:
        return self.feature_mask.expand_as(self.x) if self.feature_mask.ndim == 1 else self.feature_mask

    @property
    def effective_group_ids(self) -> Tensor:
        return self.group_ids if self.group_ids is not None else torch.zeros(self.n_obs, dtype=torch.long, device=self.x.device)

    @property
    def effective_pi_mask(self) -> Tensor:
        if self.pi_prior is None:
            return torch.zeros(self.n_obs, dtype=torch.bool, device=self.x.device)
        return self.pi_valid if self.pi_valid is not None else torch.ones(self.n_obs, dtype=torch.bool, device=self.x.device)

    def to(self, device: Any) -> "ObservationBlock":
        fields = {key: _move(getattr(self, key), device) for key in self.__dataclass_fields__}
        return ObservationBlock(**fields)

    def validate(self, config: Optional[ModelConfig] = None) -> "ObservationBlock":
        if config is not None:
            config.validate()
        if not isinstance(self.x, Tensor) or self.x.ndim != 2 or min(self.x.shape) <= 0:
            raise ValueError("x must have nonempty shape [N,F]")
        if not self.x.is_floating_point():
            raise ValueError("x must be floating-point expression after an explicit transform")
        n, f = self.x.shape
        if not isinstance(self.feature_ids, Tensor) or self.feature_ids.dtype != torch.long or tuple(self.feature_ids.shape) != (f,):
            raise ValueError("feature_ids must be long [F]")
        if len(torch.unique(self.feature_ids)) != f or torch.any(self.feature_ids < 0):
            raise ValueError("feature_ids must be unique nonnegative canonical IDs")
        if config is not None and torch.any(self.feature_ids >= config.n_features):
            raise ValueError("feature ID outside configured vocabulary")
        if not isinstance(self.feature_mask, Tensor) or self.feature_mask.dtype != torch.bool:
            raise ValueError("feature_mask must be bool")
        if tuple(self.feature_mask.shape) not in ((f,), (n, f)):
            raise ValueError("feature_mask must have shape [F] or [N,F]")
        mask = self.expanded_feature_mask
        if torch.any(~mask.any(dim=1)):
            raise ValueError("all-missing observations are invalid; drop them or use another measured modality")
        if not torch.isfinite(self.x[mask]).all():
            raise ValueError("measured expression values must be finite")
        if self.pos is not None:
            if not isinstance(self.pos, Tensor) or tuple(self.pos.shape) != (n, 2) or not self.pos.is_floating_point():
                raise ValueError("pos must be floating [N,2] real spatial coordinates")
            if not torch.isfinite(self.pos).all():
                raise ValueError("pos contains nonfinite coordinates")
        if self.group_ids is not None:
            if self.group_ids.dtype != torch.long or tuple(self.group_ids.shape) != (n,):
                raise ValueError("group_ids must be long [N]")
        if self.modality not in ("rna", "probe", "protein", "image_embedding"):
            raise ValueError("unsupported modality; raw pixels require a separate validated image pipeline")
        if self.assay_id < 0 or self.unit_id < 0:
            raise ValueError("assay_id/unit_id must be nonnegative")
        if config is not None and (self.assay_id >= config.n_assays or self.unit_id >= config.n_unit_types):
            raise ValueError("assay_id/unit_id outside configured vocabulary")
        if self.pi_prior is None:
            if self.pi_valid is not None or self.pi_confidence is not None:
                raise ValueError("pi validity/confidence supplied without a pi prior")
        else:
            if self.pi_prior.ndim != 2 or self.pi_prior.shape[0] != n or not self.pi_prior.is_floating_point():
                raise ValueError("pi_prior must be floating [N,K]")
            if config is not None and self.pi_prior.shape[1] != config.n_cell_types:
                raise ValueError("pi_prior cell-type vocabulary differs from model K")
            if self.pi_valid is not None and (self.pi_valid.dtype != torch.bool or tuple(self.pi_valid.shape) != (n,)):
                raise ValueError("pi_valid must be bool [N]")
            q = self.pi_prior[self.effective_pi_mask]
            if q.numel() and (not torch.isfinite(q).all() or torch.any(q < 0) or not torch.allclose(q.sum(1), torch.ones(q.shape[0], device=q.device, dtype=q.dtype), atol=1e-4, rtol=1e-4)):
                raise ValueError("valid pi rows must be finite, nonnegative and sum to one")
            if self.pi_confidence is not None:
                c = self.pi_confidence
                if tuple(c.shape) != (n,) or not torch.isfinite(c).all() or torch.any((c < 0) | (c > 1)):
                    raise ValueError("pi_confidence must be finite [N] in [0,1]")
        if self.u is not None:
            if self.u.ndim != 2 or self.u.shape[0] != n or not torch.isfinite(self.u).all():
                raise ValueError("u must have finite shape [N,U]")
            if config is not None and self.u.shape[1] != config.u_dim:
                raise ValueError("u dimension differs from config")
        if self.lr_prior is None:
            if self.lr_valid is not None:
                raise ValueError("lr_valid supplied without lr_prior")
        else:
            if self.pi_prior is None:
                raise ValueError("typed LR prior requires compatible type slots/pi; pi alone never creates LR")
            k = self.pi_prior.shape[1]
            if tuple(self.lr_prior.shape) != (n, k, k):
                raise ValueError("lr_prior must have shape [N,K,K]")
            if self.lr_valid is None:
                lm = torch.ones_like(self.lr_prior, dtype=torch.bool)
            else:
                if self.lr_valid.dtype != torch.bool or tuple(self.lr_valid.shape) not in ((n,), (n,k,k)):
                    raise ValueError("lr_valid must be bool [N] or [N,K,K]")
                lm = self.lr_valid[:,None,None].expand_as(self.lr_prior) if self.lr_valid.ndim == 1 else self.lr_valid
            lm = lm & self.effective_pi_mask[:,None,None]
            v = self.lr_prior[lm]
            if v.numel() and (not torch.isfinite(v).all() or torch.any(v < 0)):
                raise ValueError("valid LR prior entries must be finite/nonnegative")
        if self.transition_mode not in ("disabled", "cohort", "drug", "regimen"):
            raise ValueError("transition_mode must be disabled/cohort/drug/regimen")
        if type(self.condition_id) is not int or self.condition_id < -1 or (config is not None and self.condition_id >= config.n_conditions):
            raise ValueError("invalid condition_id; -1 means unavailable, not untreated")
        if self.transition_mode == "drug" and self.condition_id == -1:
            raise ValueError("drug-conditioned prediction requires a known legacy condition")
        from .drug_encoding import normalize_regimen
        if self.regimen is not None or self.transition_mode == 'regimen':
            normalize_regimen(self.regimen, config, require_complete=self.transition_mode == 'regimen')
            if self.condition_id != -1:
                raise ValueError('new regimen declarations cannot be combined with legacy condition_id')
            if self.transition_mode not in ('regimen', 'disabled'):
                raise ValueError('regimen declarations cannot be combined with a legacy conditional mode')
        if not math.isfinite(float(self.horizon)) or (self.horizon_known and self.horizon < 0):
            raise ValueError("known horizon must be finite and nonnegative")
        if self.endpoint_id < 0 or (config is not None and self.endpoint_id >= config.n_response_endpoints):
            raise ValueError("endpoint_id outside vocabulary")
        if self.target_area is not None and (not math.isfinite(float(self.target_area)) or self.target_area <= 0):
            raise ValueError("target_area must be a positive calibrated sampled area")
        if not isinstance(self.targets, dict) or not isinstance(self.target_masks, dict):
            raise ValueError("targets and target_masks must be dictionaries")
        for key, target in self.targets.items():
            if not isinstance(target, Tensor):
                raise ValueError(f"target {key} must be a Tensor")
        for key, mask_value in self.target_masks.items():
            if not isinstance(mask_value, bool) and not (isinstance(mask_value, Tensor) and mask_value.dtype == torch.bool):
                raise ValueError(f"target mask {key} must be bool or bool Tensor")
        for name in ("feature_ids", "feature_mask", "pos", "group_ids", "pi_prior", "pi_valid", "pi_confidence", "u", "lr_prior", "lr_valid"):
            t = getattr(self, name)
            if isinstance(t, Tensor) and t.device != self.x.device:
                raise ValueError(f"{name} device differs from x; call block.to(device)")
        return self


@dataclass
class StageOutput:
    z: Tensor
    pooled: Tensor
    edge_index: Tensor
    group_values: Tensor
    h: Optional[Tensor] = None
    s: Optional[Tensor] = None
    region_tokens: Optional[Tensor] = None
    region_mass: Optional[Tensor] = None
    region_graph: Optional[Tensor] = None
    layer_assignments: list[Tensor] = field(default_factory=list)
    spatial_enabled: bool = False
