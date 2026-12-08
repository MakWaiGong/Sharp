"""Restricted regimen/response research experiment; not clinical validation.

Only x, feature mask/IDs, real positions, unit IDs and optional group IDs are
accepted. Other model input channels are refused, not discarded. Source, layer,
authorization, identities and responses are caller declarations, not authenticated.
Run only in a trusted private output directory without concurrent writers: hashes
provide integrity, not signatures or an atomic snapshot of all source files.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import os
from pathlib import Path

import numpy as np
import torch

from . import virtual_data
from .staig_checkpoint import save_joint_checkpoint
from .staig_context import STAIGContext
from .staig_preprocessing import STAIGPreprocessor
from .staig_regimen_coverage import check_regimen_response_coverage
from . import staig_snapshot as snapshot_io
from .staig_snapshot import create_snapshot, load_snapshot
from .staig_training import train_patient_step, validate_patient_step
from .staig_virtual_bridge import STAIGVirtualBCModel


class _Discard:
    def write(self, data):
        return len(data)


def _check_source_unchanged(snapshot):
    # Source files are checked individually; this is not a set-wide atomic proof.
    ledger = json.loads((snapshot / 'snapshot.json').read_text(encoding='utf-8'))
    manifest = Path(ledger['source_manifest_path'])
    parent_fd = snapshot_io._open_dir(manifest.parent)
    try:
        digest, _ = snapshot_io._read_path(parent_fd, manifest.name, virtual_data.MAX_MANIFEST_BYTES)
        if digest != ledger['original_manifest_sha256']:
            raise ValueError('source manifest changed since snapshot')
        original = json.loads((snapshot / 'original-manifest.json').read_text(encoding='utf-8'))
        rows = [r for r in original['records'] if r['split'] in ('train', 'validation')]
        for row, entry in zip(rows, ledger['files']):
            name = row['baseline']['path']
            fd = snapshot_io._open_relative(parent_fd, name)
            try:
                digest, _ = snapshot_io._read_checked(fd, virtual_data.MAX_NPZ_BYTES, _Discard())
                check_fd = snapshot_io._open_relative(parent_fd, name)
                try:
                    if snapshot_io._identity(os.fstat(fd)) != snapshot_io._identity(os.fstat(check_fd)):
                        raise ValueError('source path changed during verification')
                finally:
                    os.close(check_fd)
            finally:
                os.close(fd)
            if digest != entry['sha256']:
                raise ValueError('source baseline changed since snapshot')
    finally:
        os.close(parent_fd)


def _group(records):
    result = {}
    for record in records:
        result.setdefault(record.patient_id, []).append(record)
    return result


def _preflight(records, names, layer):
    arrays, units, groups = [], [], []
    for r in records:
        b = r.baseline
        for field in ('pi_prior', 'pi_valid', 'pi_confidence', 'lr_prior', 'lr_valid', 'u'):
            if getattr(b, field) is not None:
                raise ValueError('unsupported optional input: ' + field)
        if b.density_enabled or b.target_area is not None or b.horizon_known or b.horizon != 0:
            raise ValueError('density, target area and horizon are unsupported')
        if b.pos is None:
            raise ValueError('real baseline coordinates are required')
        ids = b.metadata.get('unit_ids')
        if not isinstance(ids, (list, tuple)) or len(ids) != b.n_obs or any(not isinstance(v, str) or not v.strip() for v in ids) or len(set(ids)) != len(ids):
            raise ValueError('real unique baseline unit IDs are required')
        if b.metadata.get('staig_input_layer') != layer:
            raise ValueError('baseline layer differs from declared layer')
        keys = b.metadata['selected_canonical_keys']
        try:
            cols = [keys.index(name) for name in names]
        except ValueError as exc:
            raise ValueError('missing STAIG feature') from exc
        if not bool(b.expanded_feature_mask[:, cols].all()):
            raise ValueError('STAIG features must be observed on every unit')
        arrays.append(b.x[:, cols].detach().cpu().numpy())
        units.extend(json.dumps([b.patient_id, b.sample_id, unit], ensure_ascii=False, separators=(',', ':')) for unit in ids)
        groups.extend([b.patient_id] * b.n_obs)
    return arrays, units, groups


def _state_hash(model, adapter):
    digest = hashlib.sha256()
    for prefix, module in (('model', model), ('adapter', adapter)):
        for kind, values in (('parameter', module.named_parameters()), ('buffer', module.named_buffers())):
            for name, tensor in values:
                value = tensor.detach().cpu().contiguous()
                digest.update(json.dumps([prefix, kind, name, str(value.dtype), list(value.shape)], separators=(',', ':')).encode())
                digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _check_config(config, model, expected):
    config.validate()
    model.config.validate()
    if config.to_dict() != expected or model.config.to_dict() != expected:
        raise ValueError('configuration changed after initial binding')


def _updated(module, before):
    changed_with_gradient = False
    for p, old in zip(module.parameters(), before):
        if p.grad is not None:
            if not bool(torch.isfinite(p.grad).all()):
                raise ValueError('nonfinite gradient')
            if bool(torch.count_nonzero(p.grad)) and not torch.equal(p.detach(), old):
                changed_with_gradient = True
        if not bool(torch.isfinite(p).all()):
            raise ValueError('nonfinite parameter')
    return changed_with_gradient


def run_staig_regimen_experiment(manifest_path, registry, config, model_factory, *,
                                 output_dir, seed, epochs, architecture_id,
                                 staig_feature_names, input_layer):
    """Create a private snapshot, train and validate a restricted joint model.

    model_factory(preprocessor) must construct and return (model, adapter, optimizer).
    The seed is set immediately before the factory; caller must not return previously
    constructed models and must control any other randomness in the factory. The
    snapshot and output must not be modified concurrently. Failures leave an incomplete
    exclusive output directory and never write report.json; no overwrite is allowed.
    """
    if type(seed) is not int or not 0 <= seed < 2**32 or type(epochs) is not int or epochs < 1:
        raise ValueError('invalid seed or epochs')
    if not isinstance(architecture_id, str) or not architecture_id.strip() or not isinstance(input_layer, str) or not input_layer.strip():
        raise ValueError('architecture_id and input_layer are required')
    if not isinstance(staig_feature_names, (list, tuple)) or not staig_feature_names or any(not isinstance(n, str) or not n.strip() for n in staig_feature_names) or len(set(staig_feature_names)) != len(staig_feature_names):
        raise ValueError('unique STAIG feature names are required')
    names = tuple(staig_feature_names)
    config.validate()
    initial_config = copy.deepcopy(config.to_dict())
    path = Path(output_dir)
    path.mkdir(exist_ok=False, parents=False, mode=0o700)
    snapshot = create_snapshot(manifest_path, path / 'snapshot', registry, config)
    # The loader checks train authorization. Validation is a distinct declared use.
    document = json.loads((snapshot / 'original-manifest.json').read_text(encoding='utf-8'))
    for row in document['records']:
        if row['split'] == 'validation':
            virtual_data._validate_training_authorization(row)
    train = load_snapshot(snapshot, registry, config, split='train')
    validation = load_snapshot(snapshot, registry, config, split='validation')
    _check_source_unchanged(snapshot)
    candidate = check_regimen_response_coverage(train, validation, config=config, staig_feature_names=names)
    arrays, unit_ids, patient_ids = _preflight(train, names, input_layer)
    _preflight(validation, names, input_layer)
    pre = STAIGPreprocessor.fit_train(np.concatenate(arrays), feature_names=names,
                                     sample_ids=unit_ids, group_ids=patient_ids, layer=input_layer)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model, adapter, optimizer = model_factory(pre)
    if not isinstance(model, STAIGVirtualBCModel) or not isinstance(adapter, STAIGContext) or not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError('factory must return STAIGVirtualBCModel, STAIGContext, optimizer')
    _check_config(config, model, initial_config)
    if adapter.feature_names != names or adapter.preprocessing_id != pre.preprocessing_id:
        raise ValueError('factory preprocessing binding mismatch')
    if bool(adapter._trained):
        raise ValueError('factory must return an untrained adapter')
    initial_state_sha256 = _state_hash(model, adapter)
    training = _group(train)
    validation_groups = _group(validation)
    history = []
    ledger_hash = hashlib.sha256((snapshot / 'snapshot.json').read_bytes()).hexdigest()
    for epoch in range(1, epochs + 1):
        _check_config(config, model, initial_config)
        trained = set()
        train_summary = []
        for patient in sorted(training):
            m_before = [p.detach().clone() for p in model.parameters()]
            a_before = [p.detach().clone() for p in adapter.parameters()]
            result = train_patient_step(model, adapter, pre, training[patient], optimizer)
            if (set(result['active_tasks']) != {'patient:response'} or result['output'].get('patient_id') != patient or
                    not math.isfinite(float(result['loss'])) or not _updated(model, m_before) or not _updated(adapter, a_before)):
                raise ValueError('patient response did not produce a finite joint gradient update')
            trained.add(patient)
            train_summary.append({'patient_id': patient, 'loss': float(result['loss'])})
        _check_config(config, model, initial_config)
        if trained != set(training):
            raise ValueError('not all candidate patients were trained')
        # Check all candidate contributors have successfully updated before validation.
        if any(not set(c['training_patient_ids']) <= trained for c in candidate['checks']):
            raise ValueError('validation coverage lacks successful training updates')
        if hashlib.sha256((snapshot / 'snapshot.json').read_bytes()).hexdigest() != ledger_hash:
            raise ValueError('snapshot ledger changed')
        load_snapshot(snapshot, registry, config, split='train')
        load_snapshot(snapshot, registry, config, split='validation')
        _check_source_unchanged(snapshot)
        _check_config(config, model, initial_config)
        val_summary = []
        before_validation = _state_hash(model, adapter)
        with torch.no_grad():
            for patient in sorted(validation_groups):
                result = validate_patient_step(model, adapter, pre, validation_groups[patient])
                if (set(result['active_tasks']) != {'patient:response'} or result['output'].get('patient_id') != patient or
                        result['loss'].requires_grad or not math.isfinite(float(result['loss']))):
                    raise ValueError('invalid validation response or gradient')
                val_summary.append({'patient_id': patient, 'loss': float(result['loss'])})
        _check_config(config, model, initial_config)
        if _state_hash(model, adapter) != before_validation:
            raise ValueError('model state changed during validation')
        history.append({'epoch': epoch, 'train': train_summary, 'validation': val_summary})
    _check_source_unchanged(snapshot)
    load_snapshot(snapshot, registry, config, split='train')
    load_snapshot(snapshot, registry, config, split='validation')
    if hashlib.sha256((snapshot / 'snapshot.json').read_bytes()).hexdigest() != ledger_hash:
        raise ValueError('snapshot ledger changed')
    _check_config(config, model, initial_config)
    save_joint_checkpoint(path / 'staig_checkpoint.pt', model, adapter, optimizer,
                          architecture_id=architecture_id, preprocessing_id=pre.preprocessing_id,
                          seed=seed, epoch=epochs)
    pre.save(path / 'preprocessor.json')
    report = {'status': 'completed', 'seed': seed, 'epochs': epochs, 'architecture_id': architecture_id,
              'preprocessing_id': pre.preprocessing_id, 'snapshot_ledger_sha256': ledger_hash,
              'initial_config': initial_config,
              'initial_model_adapter_state_sha256': initial_state_sha256,
              'candidate_coverage': candidate, 'history': history,
              'limitations': 'Restricted response-only research: no pi, LR, u, ECM, followup, survival or other targets. Every sample requires real coordinates and unit IDs; current HNSCC data lacking coordinates are unsupported and coordinates must never be fabricated. The full real-data training objective is not completed. Authorization, provenance, layer, identity and labels are caller declarations and not authenticated. Source files are checked individually, not atomically. Private snapshot requires no concurrent writers. The seed precedes factory construction; the caller must not supply preconstructed models or hide external randomness. Candidate coverage denotes observed input presence, not evidence that individual features are effective, learned, or independently contributed gradients. No baseline comparison or clinical validity claim.'}
    with (path / 'report.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return report
