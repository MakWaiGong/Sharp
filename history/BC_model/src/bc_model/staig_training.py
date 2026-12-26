"""Synthetic/research patient-level STAIG joint steps; not clinical validation.

STAIG features are taken *only* from each baseline block's x and transformed in
the STAIG branch by an explicitly supplied training-fitted preprocessor.
Metadata ``staig_input_layer`` identifies x's input layer. ``selected_canonical_keys`` must name x's columns;
the adapter's feature_names select them in its required order. All selected values
must be observed. Metadata ``unit_ids`` must supply actual unique, nonempty string
identifiers in block row order, not generated row numbers. Positions are the block's
measured baseline coordinates; group_ids, if present, isolate slices. Caller must audit
identity, real coordinate registration, feature provenance and preprocessing:
metadata declarations and shape checks cannot establish these facts. Never put
outcomes, follow-up or treatment-derived values into those baseline fields.
No coordinate means no context, not an invented graph. No fitting is done here.
"""
from __future__ import annotations

import json
import torch

from .staig_preprocessing import STAIGPreprocessor
from .staig_context import STAIGContext
from .staig_virtual_bridge import STAIGVirtualBCModel
from .virtual_losses import compute_virtual_block_losses, compute_virtual_patient_losses
from .virtual_training import _input_block, _patient_groups, _labels, _finite_gradients


def _contexts(adapter, preprocessor, blocks, *, training):
    result = []
    for block in blocks:
        if block.pos is None:
            result.append(None)
            continue
        keys = block.metadata.get('selected_canonical_keys')
        if (not isinstance(keys, (list, tuple)) or len(keys) != block.n_features
                or any(not isinstance(k, str) or not k for k in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError('baseline selected_canonical_keys must uniquely identify x columns')
        if block.metadata.get('staig_input_layer') != preprocessor.layer:
            raise ValueError('baseline STAIG input layer mismatch')
        try:
            columns = [keys.index(k) for k in adapter.feature_names]
        except ValueError as exc:
            raise ValueError('baseline missing STAIG feature') from exc
        if not bool(block.expanded_feature_mask[:, columns].all()):
            raise ValueError('STAIG baseline features must all be observed')
        x = block.x[:, columns].detach().cpu().numpy()
        coords = block.pos.detach().cpu().numpy()
        ids = block.metadata.get('unit_ids')
        if (not isinstance(ids, (tuple, list)) or len(ids) != block.n_obs
                or any(not isinstance(v, str) or not v.strip() for v in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('baseline unit_ids must be unique nonempty strings in block row order')
        ids = tuple(ids)
        global_ids = [json.dumps([block.patient_id, block.sample_id, unit], ensure_ascii=False,
                                 separators=(',', ':')) for unit in ids]
        x = preprocessor.transform(x, feature_names=adapter.feature_names, sample_ids=global_ids,
                                   group_ids=[block.patient_id] * block.n_obs,
                                   layer=block.metadata['staig_input_layer'],
                                   split='train' if training else 'validation')
        batches = None if block.group_ids is None else block.group_ids.detach().cpu().tolist()
        args = (x, coords, ids, ids, adapter.feature_names, adapter.preprocessing_id, batches)
        result.append(adapter.training_context(*args) if training else adapter.infer(*args))
    return result


def _objective(model, adapter, preprocessor, records, endpoint_keys, time_edges, *, training):
    group = list(records)
    if not group:
        raise ValueError('a step requires exactly one patient')
    patient = group[0].patient_id
    if not isinstance(patient, str) or not patient.strip():
        raise ValueError('patient identity is required')
    seen = set()
    for record in group:
        if (record.patient_id != patient or record.baseline.patient_id != patient
                or not isinstance(record.sample_id, str) or not record.sample_id.strip()
                or record.sample_id != record.baseline.sample_id or record.sample_id in seen):
            raise ValueError('patient and sample identities must match unique baseline blocks')
        seen.add(record.sample_id)
    # Preserve caller block ordering, and keep targets away from the forward path.
    blocks = [_input_block(r.baseline) for r in group]
    contexts = _contexts(adapter, preprocessor, blocks, training=training)
    output = model.forward_patient(blocks, ecms=[r.ecm for r in group], unit_contexts=contexts)
    if output.get('patient_id') != group[0].patient_id or len(output['blocks']) != len(group):
        raise ValueError('model returned inconsistent patient identity or block count')
    # Validate outcome consistency only after the baseline-only forward.
    _patient_groups(group)
    block_terms, active = [], []
    for prediction, block, record in zip(output['blocks'], blocks, group):
        losses = compute_virtual_block_losses(prediction, block, followup=record.followup,
                                             ecm_followup=getattr(record, 'ecm_followup', None))
        if losses['active_tasks']:
            block_terms.append(losses['total'])
            active.extend('block:' + str(name) for name in losses['active_tasks'])
    response, times, events, mask = _labels(group[0], endpoint_keys, time_edges)
    clinical = compute_virtual_patient_losses(output, response=response, survival_times=times,
                                               survival_events=events, survival_mask=mask,
                                               time_edges=time_edges)
    if clinical['active_tasks']:
        active.extend('patient:' + str(name) for name in clinical['active_tasks'])
    terms = [torch.stack(block_terms).mean()] if block_terms else []
    if clinical['active_tasks']:
        terms.append(clinical['total'])
    if not terms:
        raise ValueError('patient has no supervised objective')
    loss = torch.stack(terms).mean()
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('nonfinite patient loss')
    return output, loss, tuple(sorted(set(active))), any(c is not None for c in contexts)


def _check_types(model, adapter, preprocessor):
    if not isinstance(model, STAIGVirtualBCModel) or not isinstance(adapter, STAIGContext) or not isinstance(preprocessor, STAIGPreprocessor):
        raise TypeError('expected STAIGVirtualBCModel, STAIGContext and STAIGPreprocessor')
    if preprocessor.preprocessing_id != adapter.preprocessing_id or preprocessor.feature_names != adapter.feature_names:
        raise ValueError('STAIG preprocessing contract mismatch')


def train_patient_step(model, adapter, preprocessor, records, optimizer, *, endpoint_keys=(), time_edges=None):
    """One joint optimizer step. Caller owns splits, optimizer and fitted STAIG net.

    Both modules enter train mode. If coordinates are absent, only the virtual
    model can receive gradients. The returned loss is detached; output is from
    before the step. Adapter trained attestation is set only after a connected step.
    """
    _check_types(model, adapter, preprocessor)
    parameters = {id(p) for g in optimizer.param_groups for p in g['params']}
    for module in (model, adapter):
        if not all(id(p) in parameters for p in module.parameters() if p.requires_grad):
            raise ValueError('optimizer must contain all trainable parameters of both models')
    model.train()
    adapter.train()
    optimizer.zero_grad(set_to_none=True)
    output, loss, tasks, spatial = _objective(model, adapter, preprocessor, records, endpoint_keys, time_edges, training=True)
    loss.backward()
    _finite_gradients(model)
    if spatial:
        _finite_gradients(adapter)
        if adapter.projection.weight.grad is None:
            raise RuntimeError('loss is not connected to the STAIG projection')
    optimizer.step()
    if spatial:
        adapter.mark_trained()
    return {'output': output, 'loss': loss.detach(), 'active_tasks': tasks}


def validate_patient_step(model, adapter, preprocessor, records, *, endpoint_keys=(), time_edges=None):
    """Run eval/no_grad only; preserve all submodule modes and never optimize or fit."""
    _check_types(model, adapter, preprocessor)
    modes = [(m, m.training) for root in (model, adapter) for m in root.modules()]
    try:
        model.eval()
        adapter.eval()
        with torch.no_grad():
            output, loss, tasks, _ = _objective(model, adapter, preprocessor, records, endpoint_keys, time_edges, training=False)
            return {'output': output, 'loss': loss.detach(), 'active_tasks': tasks}
    finally:
        for module, mode in modes:
            module.training = mode
