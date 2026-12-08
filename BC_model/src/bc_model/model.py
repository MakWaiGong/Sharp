"""Integrated first-generation model with explicit patient-level aggregation."""
from __future__ import annotations
from typing import Iterable
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .schemas import ModelConfig, ObservationBlock
from .backbone import HierarchicalBackbone
from .heads import TaskHeads


class BCModel(nn.Module):
    """Research prototype; untrained outputs are not clinical predictions."""
    def __init__(self, config: ModelConfig, registry=None):
        super().__init__()
        self.config=config.validate()
        self.registry=registry
        if config.feature_registry_sha256 is not None:
            if registry is None:
                raise ValueError('A model bound to a feature registry requires the actual registry object')
            if registry.sha256!=config.feature_registry_sha256 or registry.n_features!=config.n_features:
                raise ValueError('Feature registry hash or vocabulary size differs from model config')
        elif registry is not None:
            raise ValueError('Set ModelConfig.feature_registry_sha256 to bind this registry')
        self.backbone=HierarchicalBackbone(config)
        self.heads=TaskHeads(config)

    def forward(self, block: ObservationBlock, *, unit_context: Tensor | None = None) -> dict:
        """Predict from a block and optional independently verified baseline context."""
        block.validate(self.config)
        scope=block.metadata.get('feature_index_scope')
        if self.registry is None and scope=='frozen_train_registry':
            raise ValueError('Frozen-registry input requires a model bound to that exact registry')
        if self.registry is not None:
            if scope!='frozen_train_registry' or block.metadata.get('registry_sha256')!=self.registry.sha256:
                raise ValueError('Input feature registry fingerprint differs from model registry')
            if block.metadata.get('registry_n_features')!=self.config.n_features:
                raise ValueError('Input vocabulary length differs from model configuration')
            keys=block.metadata.get('selected_canonical_keys')
            if keys is None or len(keys)!=block.n_features:
                raise ValueError('Registry-bound input requires selected canonical keys')
            ids=torch.as_tensor(self.registry.encode(keys),device=block.feature_ids.device,dtype=torch.long)
            if not torch.equal(ids,block.feature_ids):
                raise ValueError('Input feature IDs do not agree with its selected canonical keys')
        stages=(self.backbone(block) if unit_context is None else
                self.backbone(block, unit_context=unit_context))
        out=self.heads(stages['baseline'],stages['conditional'],block)
        out['baseline']=stages['baseline'];out['conditional']=stages['conditional']
        return out

    def forward_patient(self, blocks: Iterable[ObservationBlock], *,
                        unit_contexts: Iterable[Tensor | None] | None = None) -> dict:
        """Aggregate verified baseline blocks once per patient and endpoint.

        input_phase is caller-provided provenance; this gate prevents explicitly
        unknown/post blocks, but cannot independently prove provenance is true.
        Targets are never read here. Representation/normalization/pretraining
        provenance must also be checked upstream to avoid follow-up leakage.
        """
        blocks=list(blocks)
        if not blocks:raise ValueError('At least one baseline block is required')
        unit_contexts = [None] * len(blocks) if unit_contexts is None else list(unit_contexts)
        if len(unit_contexts) != len(blocks):
            raise ValueError('unit_contexts must correspond one-to-one with baseline blocks')
        if len(blocks)>1 and self.registry is None and any(
            b.metadata.get('feature_index_scope')=='local_smoke_only' for b in blocks
        ):
            raise ValueError('Multiple local-smoke blocks require one shared frozen feature registry')
        first=blocks[0]
        patient=str(first.patient_id).strip()
        if patient.lower() in ('','unknown','none','nan','na'):
            raise ValueError('Patient-level aggregation requires a known patient ID')
        from .drug_encoding import regimen_declaration_key
        first.validate(self.config)
        expected=(first.endpoint_id,first.condition_id,first.transition_mode,regimen_declaration_key(first.regimen),
                  first.horizon_known,first.horizon if first.horizon_known else None)
        seen=set()
        for b in blocks:
            b.validate(self.config)
            if str(b.patient_id).strip()!=patient:raise ValueError('Blocks must share a patient ID')
            if b.metadata.get('input_phase')!='baseline':
                raise ValueError('Patient prediction requires explicitly designated baseline blocks')
            got=(b.endpoint_id,b.condition_id,b.transition_mode,regimen_declaration_key(b.regimen),
                 b.horizon_known,b.horizon if b.horizon_known else None)
            if got!=expected:raise ValueError('Patient blocks disagree on endpoint/condition/transition/horizon')
            if not str(b.sample_id).strip() or b.sample_id in seen:
                raise ValueError('Patient block sample_id must be nonempty and unique')
            seen.add(b.sample_id)
        outputs=[self.forward(b) if context is None else self.forward(b, unit_context=context)
                 for b, context in zip(blocks, unit_contexts)]
        pooled=torch.stack([o['baseline'].pooled for o in outputs]).mean(0)
        cond_stages=[o['conditional'] for o in outputs]
        conditional=None if cond_stages[0] is None else torch.stack([s.pooled for s in cond_stages]).mean(0)
        logit=self.heads.response_from_pooled(pooled,conditional,first)
        return {'blocks':outputs,'response_logit':logit,'patient_id':patient,
                'endpoint_id':int(first.endpoint_id),'aggregation':'equal_block_mean'}


def compute_patient_response_loss(patient_output: dict, target: Tensor | None,
                                  mask: bool = True) -> Tensor:
    """One response term per patient; never duplicate the outcome per spot."""
    logit=patient_output['response_logit']
    if not mask or target is None:return logit*0.0
    if not isinstance(target,Tensor):target=torch.as_tensor(target,device=logit.device,dtype=logit.dtype)
    target=target.to(device=logit.device,dtype=logit.dtype)
    if target.numel()!=1 or not torch.isfinite(target).all() or not bool(((target==0)|(target==1)).all()):
        raise ValueError('Patient response target must be a finite binary scalar')
    return F.binary_cross_entropy_with_logits(logit,target.reshape(()))
