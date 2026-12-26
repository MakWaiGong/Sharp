"""Explicitly opt-in probe-aware BC model; legacy BCModel stays unchanged.

Probe keys remain PROBE namespace. No source files, labels, or fitted
statistics are loaded here. A new probe encoder is untrained at construction.
"""
from __future__ import annotations

import copy
import torch
from torch import nn

from .encoders import FeatureEncoder
from .model import BCModel
from .joint_model import JointBCModel


class ProbeFeatureEncoder(FeatureEncoder):
    """The legacy RNA/protein/image paths plus an independent probe value map."""

    def __init__(self, config):
        super().__init__(config)
        self.probe_value_encoder = nn.Sequential(nn.Linear(1, 8), nn.SiLU(), nn.Linear(8, 1))
        self.probe_modality_embedding = nn.Parameter(torch.empty(config.d_model))
        nn.init.normal_(self.probe_modality_embedding)

    def forward(self, block):
        if block.modality != 'probe':
            return super().forward(block)
        x, ids, mask = block.x, block.feature_ids, block.feature_mask
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError('x must be a nonempty [N,F] tensor')
        if ids.ndim != 1 or ids.numel() != x.shape[1] or ids.dtype != torch.long or ids.device != x.device:
            raise ValueError('feature_ids must be long [F] on x device')
        if bool((ids < 0).any()) or bool((ids >= self.config.n_features).any()) or torch.unique(ids).numel() != ids.numel():
            raise ValueError('probe feature IDs must be unique and in vocabulary')
        if mask.dtype != torch.bool or mask.device != x.device or tuple(mask.shape) not in ((x.shape[1],), tuple(x.shape)):
            raise ValueError('feature_mask must be boolean [F] or [N,F] on x device')
        if not 0 <= block.assay_id < self.config.n_assays or not 0 <= block.unit_id < self.config.n_unit_types:
            raise ValueError('assay_id/unit_id outside configured vocabulary')
        order = torch.argsort(ids)
        dtype = self.feature_embedding.weight.dtype
        total = torch.zeros(x.shape[0], self.config.d_model, device=x.device, dtype=dtype)
        measured_count = torch.zeros(x.shape[0], 1, device=x.device, dtype=dtype)
        for start in range(0, ids.numel(), self.config.feature_chunk_size):
            cols = order[start:start + self.config.feature_chunk_size]
            chunk_ids = ids.index_select(0, cols)
            values = x.index_select(1, cols).to(dtype=dtype)
            measured = (mask.index_select(0, cols).unsqueeze(0).expand_as(values)
                        if mask.ndim == 1 else mask.index_select(1, cols))
            values = torch.where(measured, values, torch.zeros_like(values))
            if not bool(torch.isfinite(values).all()):
                raise ValueError('observed probe values must be finite')
            observed = measured.to(dtype=dtype)
            weights = self.probe_value_encoder(values.unsqueeze(-1)).squeeze(-1) * observed
            total = total + weights @ self.feature_embedding(chunk_ids)
            total = total + observed @ self.measured_embedding(chunk_ids)
            measured_count = measured_count + observed.sum(dim=1, keepdim=True)
        if bool((measured_count == 0).any()):
            raise ValueError('each observation requires a measured probe')
        encoded = self.project(total / measured_count)
        encoded = encoded + self.assay_embedding.weight[block.assay_id]
        encoded = encoded + self.unit_embedding.weight[block.unit_id]
        encoded = encoded + self.probe_modality_embedding
        return self.dropout(self.norm(encoded))


class ProbeBCModel(BCModel):
    """Separate, opt-in checkpoint architecture with explicit probe encoding.

    Existing BCModel and JointBCModel instances keep their original parameters,
    checkpoint format and default behavior. This class requires a registry and
    never treats PROBE feature IDs as RNA. It does not enable STAIG fusion.
    """

    def __init__(self, config, registry):
        if registry is None:
            raise ValueError('probe-aware model requires a frozen feature registry')
        super().__init__(config, registry=registry)
        self.backbone.encoder = ProbeFeatureEncoder(config)

    def get_extra_state(self):
        return {'format': 'bc-probe-model-v1', 'probe_namespace': 'PROBE',
                'probe_encoder': 'independent-value-map-v1',
                'registry_sha256': self.registry.sha256}

    def set_extra_state(self, value):
        if value != self.get_extra_state():
            raise RuntimeError('probe model checkpoint contract mismatch')

    def forward(self, block, *, unit_context=None):
        namespaces = {'probe': 'PROBE:', 'rna': 'RNA:', 'protein': 'PROTEIN:',
                      'image_embedding': 'IMAGE_EMBEDDING:'}
        if block.modality not in namespaces:
            raise ValueError('unsupported modality')
        ids = block.feature_ids.detach().cpu().tolist()
        if any(type(i) is not int or i < 0 or i >= self.registry.n_features for i in ids):
            raise ValueError('feature IDs outside registry')
        if any(not self.registry.keys[i].startswith(namespaces[block.modality]) for i in ids):
            raise ValueError(f'{block.modality} block must contain only {namespaces[block.modality][:-1]} keys')
        return super().forward(block, unit_context=unit_context)

    @classmethod
    def from_legacy(cls, legacy):
        """Copy legacy BC weights into a new instance; probe weights stay untrained.

        Does not alter the legacy object. It does not transfer or claim to train
        a STAIG adapter, nor does it allow changing the frozen registry.
        """
        if type(legacy) is not BCModel or legacy.registry is None:
            raise TypeError('expected a registry-bound legacy BCModel')
        model = cls(copy.deepcopy(legacy.config), legacy.registry)
        param = next(legacy.parameters())
        model.to(device=param.device, dtype=param.dtype)
        result = model.load_state_dict(legacy.state_dict(), strict=False)
        expected = {'_extra_state', 'backbone.encoder.probe_modality_embedding',
                    'backbone.encoder.probe_value_encoder.0.weight',
                    'backbone.encoder.probe_value_encoder.0.bias',
                    'backbone.encoder.probe_value_encoder.2.weight',
                    'backbone.encoder.probe_value_encoder.2.bias'}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise RuntimeError('legacy model state is not the expected BC contract')
        model.train(legacy.training)
        return model


class ProbeJointBCModel(JointBCModel):
    """Opt-in joint architecture with PROBE encoding and optional STAIG.

    Its checkpoint contract is intentionally distinct from legacy joint
    checkpoints. STAIG receives only eligible RNA; probes fall back without
    being mislabeled. New probe-specific weights start untrained.
    """
    FORMAT = 'bc-joint-probe-v1'

    def __init__(self, config, registry, *, condition_names, response_endpoint_names, staig_adapter=None):
        super().__init__(config, registry, condition_names=condition_names,
                         response_endpoint_names=response_endpoint_names, staig_adapter=staig_adapter)
        self.virtual.core = ProbeBCModel.from_legacy(self.virtual.core)

    def get_extra_state(self):
        state = super().get_extra_state()
        state['probe_model_format'] = self.FORMAT
        return state
