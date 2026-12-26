"""Opt-in patient-level weak loss for a checked *training* joint bundle.

No data loader, split creation, backward pass, optimizer or training happens
here. Clinical identity, label semantics and split provenance remain caller
responsibilities; declarations are not independent evidence. Do not use with
hospital, test, external or unapproved validation data.
"""
from __future__ import annotations

from collections import defaultdict
import torch

from .joint_model import JointBCModel
from .joint_training import _check_bundle, _device_block
from .weak_supervision import PatientWeakSupervisor, patient_binary_loss


def joint_weak_loss(joint, supervisor, train_data, *, max_blocks, seed=0,
                    allow_shared_frozen_core=False):
    """Return differentiable per-source/endpoint losses from a checked bundle.

    Each source/endpoint must have BOTH binary classes across the complete
    supplied training bundle; a single-class head is returned unavailable.
    This preflight is *not* evidence of adequate sample size. Labels are the
    explicitly declared native binary endpoint; no RECIST/pCR mapping is made.
    No optimizer is constructed or run. Return ``loss=None`` when no head is
    eligible; callers must skip optimizer updates in that case.

    The supervisor must reference this exact joint core so registry, trained
    parameters and input contracts are consistent. ``freeze_encoder=True``
    freezes that shared core in place at supervisor construction; the caller
    must explicitly acknowledge this for an independent frozen-C experiment.
    Never use that shared frozen model for simultaneous trainable A/B tasks.
    """
    if not isinstance(joint, JointBCModel) or not isinstance(supervisor, PatientWeakSupervisor):
        raise TypeError('expected JointBCModel and PatientWeakSupervisor')
    if supervisor.encoder is not joint.core:
        raise ValueError('supervisor must refer to this exact joint core')
    if joint.staig_adapter is not None:
        raise ValueError('weak supervision does not yet apply STAIG context; use an explicit BC-only joint model')
    if type(allow_shared_frozen_core) is not bool:
        raise TypeError('allow_shared_frozen_core must be bool')
    if supervisor.freeze_encoder and not allow_shared_frozen_core:
        raise ValueError('shared core is frozen; explicit acknowledgement required')
    if type(max_blocks) is not int or max_blocks < 1 or type(seed) is not int:
        raise ValueError('max_blocks must be positive and seed an integer')
    # Weak C is restricted to a baseline-only training bundle; otherwise
    # shared-core statistics could silently include follow-up observations.
    if not isinstance(train_data, dict) or any(not isinstance(obs, dict) or obs.get('phase') != 'baseline'
                                             for obs in train_data.get('observations', [])):
        raise ValueError('weak C training bundle must contain baseline observations only')
    # Fail closed on unapproved splits, hospital identities, mismatched patients,
    # missing evidence, duplicate endpoints, post-baseline inputs and registry.
    by_id = _check_bundle(joint, train_data, 'train')
    groups = defaultdict(list)
    routes = defaultdict(set)
    for item in train_data['endpoints']:
        if item['transition_mode'] != 'disabled':
            raise ValueError('weak C currently supports baseline-only inputs, not treatment-conditioned response')
        key = (item['source_id'], item['endpoint_name'])
        if key not in supervisor.endpoint_keys:
            raise ValueError('source/endpoint not registered in weak supervisor')
        item_routes = {(by_id[rid]['modality'], by_id[rid]['unit']) for rid in item['baseline_ids']}
        if len(item_routes) != 1:
            raise ValueError('weak C patient bags require one modality and unit')
        routes[key].update(item_routes)
        groups[key].append(item)
    if any(len(values) != 1 for values in routes.values()):
        raise ValueError('standalone weak loss requires one modality and unit per source/endpoint')
    result, active_losses = {}, []
    for key in sorted(groups):
        entries = groups[key]
        if {item['response'] for item in entries} != {0, 1}:
            result[key] = {'status': 'unavailable', 'reason': 'training_fold_requires_both_classes',
                           'n_patients': len(entries), 'loss': None, 'outputs': ()}
            continue
        outputs, labels = [], []
        for item in entries:
            blocks = [_device_block(joint, by_id[rid]) for rid in item['baseline_ids']]
            out = supervisor(blocks, source=key[0], endpoint=key[1],
                             max_blocks=max_blocks, seed=seed)
            if out['patient_id'] != item['patient_key']:
                raise ValueError('weak patient identity differs from checked endpoint')
            outputs.append(out)
            labels.append(item['response'])
        loss = patient_binary_loss(outputs, labels, [True] * len(outputs))
        active_losses.append(loss)
        result[key] = {'status': 'available', 'reason': None,
                       'n_patients': len(entries), 'loss': loss, 'outputs': tuple(outputs)}
    return {'loss': torch.stack(active_losses).mean() if active_losses else None,
            'by_endpoint': result, 'split': 'train',
            'notice': 'research only; declared identities/labels are not independently verified'}
