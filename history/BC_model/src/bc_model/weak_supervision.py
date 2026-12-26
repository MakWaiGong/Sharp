"""Patient-level baseline weak supervision, research use only.

A bag contains distinct baseline blocks of one patient.  Each block is encoded
by the existing BCModel and the pooled block representations are averaged.
This module does not perform patient splitting, provenance verification or MIL.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .model import BCModel
from .schemas import ObservationBlock


def _known(value, name):
    if not isinstance(value, str) or value != value.strip() or value.casefold() in {'', 'unknown', 'none', 'nan', 'na'}:
        raise ValueError(f'{name} must be a known, trimmed string')
    return value


def sample_patient_bag(blocks, *, max_blocks, seed=0):
    """Validate one patient and select at most max_blocks independently of labels.

    IDs must uniquely identify blocks within the bag, not merely a shared slide.
    Returns a stable sample-ID-sorted tuple, invariant to input ordering. Sampling
    is by SHA-256 of seed, patient ID and sample ID, not Python's randomized hash.
    """
    if isinstance(max_blocks, bool) or not isinstance(max_blocks, int) or max_blocks < 1:
        raise ValueError('max_blocks must be a positive integer')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer')
    blocks = tuple(blocks)
    if not blocks:
        raise ValueError('patient bag must not be empty')
    if not all(isinstance(b, ObservationBlock) for b in blocks):
        raise TypeError('all blocks must be ObservationBlock instances')
    patient = _known(blocks[0].patient_id, 'patient_id')
    seen = set()
    for block in blocks:
        if _known(block.patient_id, 'patient_id') != patient:
            raise ValueError('patient bag mixes patient IDs')
        sample = _known(block.sample_id, 'sample_id')
        if sample in seen:
            raise ValueError('duplicate sample_id in patient bag')
        seen.add(sample)
        if block.metadata.get('input_phase') != 'baseline':
            raise ValueError('all inputs must explicitly be baseline')
    def rank(block):
        # Length prefixes avoid ambiguous concatenations.
        fields = (str(seed), patient, block.sample_id)
        value = ''.join(f'{len(s)}:{s}' for s in fields).encode('utf-8')
        return hashlib.sha256(value).digest(), block.sample_id
    return tuple(sorted(sorted(blocks, key=rank)[:max_blocks], key=lambda b: b.sample_id))


class PatientWeakSupervisor(nn.Module):
    """BC baseline encoder plus one linear head per explicit (source, endpoint).

    Construct with a BCModel (or JointBCModel.core). Freezing modifies that
    supplied module in place, so callers must not share it with a trainable task.
    """
    def __init__(self, encoder: BCModel, endpoint_keys, *, freeze_encoder=True):
        super().__init__()
        if not isinstance(encoder, BCModel):
            raise TypeError('encoder must be a BCModel; use JointBCModel.core')
        if not isinstance(freeze_encoder, bool):
            raise TypeError('freeze_encoder must be bool')
        keys = tuple(tuple(k) if isinstance(k, (tuple, list)) else () for k in endpoint_keys)
        if not keys or any(len(k) != 2 for k in keys):
            raise ValueError('endpoint_keys must contain (source, endpoint) pairs')
        for source, endpoint in keys:
            _known(source, 'source'); _known(endpoint, 'endpoint')
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate endpoint key')
        self.encoder = encoder
        self.endpoint_keys = keys
        self.freeze_encoder = freeze_encoder
        self.heads = nn.ModuleList(nn.Linear(encoder.config.d_model, 1) for _ in keys)
        self.register_load_state_dict_pre_hook(self._check_load_contract)
        if freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def get_extra_state(self):
        return {'format': 'patient-weak-supervision-v1',
                'endpoint_keys': [list(k) for k in self.endpoint_keys],
                'freeze_encoder': self.freeze_encoder, 'aggregation': 'equal_block_mean'}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError('weak supervision checkpoint contract mismatch')

    def _check_load_contract(self, module, state_dict, prefix, *args):
        if state_dict.get(prefix + '_extra_state') != self.get_extra_state():
            raise RuntimeError('weak supervision checkpoint contract mismatch')

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, blocks, *, source, endpoint, max_blocks, seed=0):
        key = (_known(source, 'source'), _known(endpoint, 'endpoint'))
        if key not in self.endpoint_keys:
            raise ValueError('unregistered source/endpoint pair')
        bag = sample_patient_bag(blocks, max_blocks=max_blocks, seed=seed)
        if len(bag) > 1 and self.encoder.registry is None and any(
            b.metadata.get('feature_index_scope') == 'local_smoke_only' for b in bag
        ):
            raise ValueError('multiple local-smoke blocks require a shared frozen registry')
        pooled = []
        for block in bag:
            # Neither targets nor outcome/transition-related priors enter the encoder.
            clean = replace(block, targets={}, target_masks={}, pi_prior=None,
                            pi_valid=None, pi_confidence=None, lr_prior=None,
                            lr_valid=None, u=None, regimen=None, condition_id=-1,
                            transition_mode='disabled', endpoint_id=0,
                            horizon_known=False, horizon=0., density_enabled=False,
                            target_area=None)
            if self.freeze_encoder:
                with torch.no_grad():
                    representation = self.encoder(clean)['baseline'].pooled
            else:
                representation = self.encoder(clean)['baseline'].pooled
            pooled.append(representation)
        representation = torch.stack(pooled, dim=0).mean(dim=0)
        logit = self.heads[self.endpoint_keys.index(key)](representation).reshape(())
        return {'logit': logit, 'representation': representation,
                'patient_id': bag[0].patient_id, 'sample_ids': tuple(b.sample_id for b in bag),
                'source': source, 'endpoint': endpoint, 'aggregation': 'equal_block_mean'}


def patient_binary_loss(outputs, targets, masks):
    """Mean BCE across labeled patients of ONE registered source/endpoint.

    outputs: sequence of forward result dicts; targets/masks: same-length
    sequences. Missing targets are ignored only when mask is False. Repeated
    patient IDs are rejected even if their label is masked. An all-missing batch
    yields a differentiable zero and should be skipped by the training loop.
    """
    outputs, targets, masks = list(outputs), list(targets), list(masks)
    if not outputs or len(outputs) != len(targets) or len(outputs) != len(masks):
        raise ValueError('outputs, targets and masks must have equal nonzero length')
    if any(not isinstance(o, Mapping) for o in outputs):
        raise TypeError('outputs must be forward result mappings')
    keys = [(o['source'], o['endpoint']) for o in outputs]
    if any(k != keys[0] for k in keys):
        raise ValueError('loss batch must contain exactly one source/endpoint')
    ids = [_known(o['patient_id'], 'patient_id') for o in outputs]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate patient in loss batch')
    logits = torch.stack([o['logit'].reshape(()) for o in outputs])
    if not torch.isfinite(logits).all():
        raise ValueError('logits must be finite')
    active_logits, active_targets = [], []
    for logit, target, mask in zip(logits.unbind(), targets, masks):
        if not isinstance(mask, bool):
            raise TypeError('masks must be Python bool values')
        if not mask:
            continue
        if target is None:
            raise ValueError('a labeled patient requires a binary target')
        value = torch.as_tensor(target, device=logit.device, dtype=logit.dtype)
        if value.numel() != 1 or not torch.isfinite(value).all() or not bool(((value == 0) | (value == 1)).all()):
            raise ValueError('target must be a finite binary scalar')
        active_logits.append(logit)
        active_targets.append(value.reshape(()))
    if not active_logits:
        return logits[:0].sum()
    return F.binary_cross_entropy_with_logits(torch.stack(active_logits), torch.stack(active_targets))
