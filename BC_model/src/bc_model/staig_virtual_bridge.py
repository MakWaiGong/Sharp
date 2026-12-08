"""Opt-in bridge for externally computed, provenance-verified baseline STAIG context.

The caller must independently verify baseline-only provenance, patient/sample and
unit ordering, coordinate registration, and absence of outcome/treatment leakage.
Shape checks cannot establish these claims. This module never computes STAIG or
creates coordinates. Checkpoints retain the parent model's exact contract.
"""
from contextvars import ContextVar
from typing import Iterable, Mapping, Optional

import torch
from torch import Tensor

from .schemas import ObservationBlock
from .virtual_pipeline import VirtualBCModel


_active_contexts = ContextVar('bc_staig_virtual_bridge_contexts', default=None)


class STAIGVirtualBCModel(VirtualBCModel):
    """VirtualBCModel accepting one prevalidated baseline context per block.

    ``unit_context`` / ``unit_contexts`` are floating tensors [N,d_model],
    aligned to block rows and produced using measured baseline coordinates. The
    caller is responsible for verifying provenance; this bridge cannot do so.
    None retains the parent behavior exactly. No trainable layers are added.
    """

    def _augment_ecm(self, block: ObservationBlock, ecm: Optional[Mapping]):
        enriched, clean, existing = super()._augment_ecm(block, ecm)
        active = _active_contexts.get()
        if active is None or active[0] is not self:
            return enriched, clean, existing
        context = next(active[1])
        if context is None:
            return enriched, clean, existing
        if block.pos is None:
            raise ValueError('STAIG unit_context requires physical baseline positions')
        reference = self.virtual_head.feature_embedding.weight
        if not isinstance(context, Tensor) or not context.is_floating_point():
            raise ValueError('STAIG unit_context must be a floating tensor [N,d_model]')
        if tuple(context.shape) != (block.x.shape[0], self.config.d_model):
            raise ValueError('STAIG unit_context must have shape [N,d_model]')
        if context.dtype != reference.dtype or context.device != reference.device:
            raise ValueError('STAIG unit_context must use the model floating dtype and device')
        if not bool(torch.isfinite(context).all()):
            raise ValueError('STAIG unit_context must be finite')
        combined = context if existing is None else existing + context
        return enriched, clean, combined

    def forward(self, block: ObservationBlock, *, ecm: Optional[Mapping] = None,
                unit_context: Optional[Tensor] = None) -> dict:
        token = _active_contexts.set(None if unit_context is None else
                                     (self, iter((unit_context,))))
        try:
            return super().forward(block, ecm=ecm)
        finally:
            _active_contexts.reset(token)

    def forward_patient(self, blocks: Iterable[ObservationBlock], *,
                        ecms: Optional[Iterable[Optional[Mapping]]] = None,
                        unit_contexts: Optional[Iterable[Optional[Tensor]]] = None) -> dict:
        if unit_contexts is None:
            token = _active_contexts.set(None)
            try:
                return super().forward_patient(blocks, ecms=ecms)
            finally:
                _active_contexts.reset(token)
        blocks = list(blocks)
        contexts = list(unit_contexts)
        if len(contexts) != len(blocks):
            raise ValueError('unit_contexts must correspond one-to-one with baseline blocks')
        token = _active_contexts.set((self, iter(contexts)))
        try:
            return super().forward_patient(blocks, ecms=ecms)
        finally:
            _active_contexts.reset(token)
