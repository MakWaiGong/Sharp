"""Frozen-preprocessing, label-free PUBLIC DEVELOPMENT inference inputs.

This is not a hospital/external evaluation loader. Held-out test/external records
remain sealed. Metadata and the checkpoint-bound access ledger are checked BEFORE
root/payload resolution, hashing or reads. No vocabulary/statistics are fitted.
The ledger authenticates consistency with supplied metadata, not biological identity.
"""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from .artifact_paths import resolve_artifact_path

import numpy as np
import torch

from .joint_data import digest, _read_observation
from .schemas import ObservationBlock

VERSION = 'bc_joint_public_prediction_v1'
FIELDS = ('record_id', 'source_id', 'patient_key', 'identity_evidence', 'isolation_key',
          'source_role', 'sample_id', 'phase', 'modality', 'unit', 'path', 'file_sha256',
          'value_transform', 'coordinate_unit', 'coordinate_evidence', 'split')
_LEDGER_FIELDS = {'record_id', 'source_id', 'split', 'purpose', 'path', 'sha256',
                  'selected_unit_ids', 'selected_feature_keys', 'shape'}
_PLACEHOLDERS = {'', 'unknown', 'unk', 'patient', 'none', 'nan', 'na', 'n/a', 'n.a.',
                 'null', '<na>', 'unavailable', 'missing', 'unassigned', 'not available',
                 'not applicable', 'placeholder', 'tbd', '-', '?', '未知', '未填写'}


def _text(value, name):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or any(ord(c) < 32 for c in value)):
        raise ValueError(name + ' must be nonempty trimmed text')
    return value


def _patient(value):
    _text(value, 'patient_key')
    if value.casefold() in _PLACEHOLDERS:
        raise ValueError('a source-supported patient key is required')
    return value


def _hospital(value):
    text = str(value).replace('\\', '/').lower()
    return 'tnbc_hospital_40' in text or 'hospital_tnbc_40' in text


def _sha(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(name + ' must be a lowercase SHA256')


def _axis(value, name):
    if (not isinstance(value, list) or not value or
            any(not isinstance(v, str) or not v.strip() for v in value) or len(set(value)) != len(value)):
        raise ValueError(name + ' must be a nonempty unique string axis')


def project_public_baselines(development_manifest, assignments, patient_key):
    """Whitelist-only baseline projection; never copy labels, strata or blobs.

    This function performs no filesystem operation. Nonbaseline records are not
    selected; labels/stratum/provenance present in the development document never
    enter the returned descriptor. The loader independently validates it again.
    """
    _patient(patient_key)
    if not isinstance(development_manifest, dict) or not isinstance(assignments, dict):
        raise ValueError('development manifest and assignments must be mappings')
    if development_manifest.get('assignments_sha256') != digest(assignments):
        raise ValueError('development manifest does not match the frozen assignments')
    source_rows = development_manifest.get('observations')
    if not isinstance(source_rows, list):
        raise ValueError('development observations must be a list')
    rows = []
    for row in source_rows:
        if not isinstance(row, dict):
            raise ValueError('development observation must be a mapping')
        if row.get('patient_key') != patient_key or row.get('phase') != 'baseline':
            continue
        if (row.get('split') not in ('train', 'validation') or row.get('source_role') != 'public'
                or assignments.get(row.get('record_id')) != row['split']
                or any(_hospital(row.get(k, '')) for k in ('source_id', 'record_id', 'path', 'patient_key', 'sample_id', 'isolation_key'))):
            raise ValueError('requested baseline is not authorized public development data')
        rows.append({key: row.get(key) for key in FIELDS})
    if not rows:
        raise ValueError('no authorized baseline observations for this patient')
    if _hospital(development_manifest.get('data_root')):
        raise ValueError('hospital data root is not authorized')
    return {'version': VERSION, 'scope': 'public_development_only',
            'data_root': development_manifest.get('data_root'),
            'assignments_sha256': digest(assignments), 'observations': rows}


def _frozen_ledger(access_ledger, bindings, budget):
    # digest binds the ENTIRE original log, including entries not requested now.
    if not isinstance(access_ledger, list) or not access_ledger:
        raise ValueError('the frozen access_ledger must be a nonempty list')
    if digest(access_ledger) != bindings.get('payload_access_ledger_sha256'):
        raise ValueError('access_ledger differs from checkpoint payload_access_ledger_sha256')
    indexed = {}
    for entry in access_ledger:
        if not isinstance(entry, dict) or set(entry) != _LEDGER_FIELDS:
            raise ValueError('frozen access ledger contains labels or unsupported fields')
        for field in ('record_id', 'source_id', 'path', 'purpose'):
            _text(entry[field], 'ledger ' + field)
        if entry['record_id'] in indexed:
            raise ValueError('frozen access ledger must have one unique entry per record_id')
        if entry['split'] not in ('train', 'validation') or any(_hospital(entry[k]) for k in ('source_id', 'record_id', 'path')):
            raise ValueError('frozen access ledger is not public development data')
        _sha(entry['sha256'], 'ledger sha256')
        if not os.path.isabs(entry['path']) or os.path.normpath(entry['path']) != entry['path']:
            raise ValueError('frozen ledger path must be a normalized absolute path')
        _axis(entry['selected_unit_ids'], 'ledger selected_unit_ids')
        _axis(entry['selected_feature_keys'], 'ledger selected_feature_keys')
        shape = entry['shape']
        if (not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
                or shape != [len(entry['selected_unit_ids']), len(entry['selected_feature_keys'])]
                or shape[0] > budget['max_units_per_record'] or shape[1] > budget['max_features_per_record']):
            raise ValueError('frozen ledger axes/shape differ from selected input budget')
        indexed[entry['record_id']] = entry
    return indexed


def _metadata(input_manifest, model, training_metadata, preprocessing, assignments, access_ledger, patient_key, max_units):
    """No IO: validate every declaration before even resolving data_root."""
    _patient(patient_key)
    if (not isinstance(input_manifest, dict)
            or set(input_manifest) != {'version', 'scope', 'data_root', 'assignments_sha256', 'observations'}
            or input_manifest['version'] != VERSION or input_manifest['scope'] != 'public_development_only'):
        raise ValueError('only the label-free public development inference contract is supported')
    if not isinstance(training_metadata, dict) or not isinstance(training_metadata.get('plan'), dict):
        raise ValueError('training metadata requires a frozen plan')
    plan = training_metadata['plan']
    if digest(plan) != training_metadata.get('contract_sha256'):
        raise ValueError('training contract checksum mismatch')
    if plan.get('model_contract') != model.get_extra_state():
        raise ValueError('training metadata and loaded model contract disagree')
    bindings = plan.get('bindings')
    if not isinstance(bindings, dict) or bindings.get('registry_sha256') != model.registry.sha256:
        raise ValueError('checkpoint registry binding differs from model')
    if not isinstance(assignments, dict):
        raise ValueError('frozen assignments must be a mapping')
    assignment_hash = digest(assignments)
    if input_manifest['assignments_sha256'] != assignment_hash or bindings.get('assignments_sha256') != assignment_hash:
        raise ValueError('inference assignments differ from the checkpoint')
    if not isinstance(preprocessing, dict) or digest(preprocessing) != bindings.get('preprocessing_sha256'):
        raise ValueError('inference preprocessing differs from the frozen checkpoint binding')
    if preprocessing.get('version') != 'train_feature_standardized_v1':
        raise ValueError('unsupported frozen preprocessing version')
    if preprocessing.get('keys') != list(model.registry.keys):
        raise ValueError('frozen preprocessing feature order differs from model registry')
    for field in ('means', 'scales'):
        values = preprocessing.get(field)
        if (not isinstance(values, list) or len(values) != model.registry.n_features or
                any(type(v) not in (float, int) for v in values)):
            raise ValueError('invalid frozen ' + field)
    means = np.asarray(preprocessing['means'], dtype=np.float64)
    scales = np.asarray(preprocessing['scales'], dtype=np.float64)
    if not np.isfinite(means).all() or not np.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError('invalid frozen means/scales')
    transforms = preprocessing.get('source_transforms')
    if not isinstance(transforms, list) or not transforms or any(not isinstance(t, str) or not t.strip() for t in transforms):
        raise ValueError('frozen preprocessing must declare adapter source_transforms')
    budget = bindings.get('selected_input_budget', {})
    if (not isinstance(budget, dict) or any(type(budget.get(k)) is not int or not 2 <= budget[k] <= 2048
            for k in ('max_units_per_record', 'max_features_per_record'))):
        raise ValueError('invalid frozen development input budget')
    limit = budget['max_units_per_record'] if max_units is None else max_units
    if type(limit) is not int or not 1 <= limit <= budget['max_units_per_record']:
        raise ValueError('inference may only use a fixed prefix within the frozen unit budget')
    indexed = _frozen_ledger(access_ledger, bindings, budget)
    kinds = bindings.get('assay_kind_ids')
    if not isinstance(kinds, list) or not kinds:
        raise ValueError('frozen assay kind IDs are required')
    kind_ids = {}
    for kind in kinds:
        if (not isinstance(kind, dict) or set(kind) != {'modality', 'unit', 'id'} or
                kind['modality'] not in ('rna', 'probe', 'protein', 'image_embedding') or kind['unit'] not in ('cell', 'spot', 'roi', 'aoi', 'fov') or
                type(kind['id']) is not int or not 0 <= kind['id'] < model.config.n_assays or
                (kind['modality'], kind['unit']) in kind_ids or kind['id'] in kind_ids.values()):
            raise ValueError('invalid/duplicate frozen assay kind ID')
        kind_ids[kind['modality'], kind['unit']] = kind['id']
    root_text = _text(input_manifest['data_root'], 'data_root')
    if not os.path.isabs(root_text) or _hospital(root_text):
        raise ValueError('only an absolute public development data root is authorized')
    rows = input_manifest['observations']
    if not isinstance(rows, list) or not rows or len(rows) > 1000:
        raise ValueError('one bounded nonempty patient baseline collection is required')
    seen_records, seen_samples, seen_paths = set(), set(), set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(FIELDS):
            raise ValueError('inference observation contains a label, target, or unsupported field')
        for field in ('record_id', 'source_id', 'sample_id', 'identity_evidence', 'path', 'value_transform'):
            _text(row[field], field)
        if row['sample_id'].casefold() in _PLACEHOLDERS | {'sample'}:
            raise ValueError('a non-placeholder sample ID is required')
        if row['isolation_key'] is not None:
            _text(row['isolation_key'], 'isolation_key')
        if row['patient_key'] != patient_key or row['phase'] != 'baseline':
            raise ValueError('all inference inputs must be the same known baseline patient')
        if (row['source_role'] != 'public' or row['split'] not in ('train', 'validation')
                or assignments.get(row['record_id']) != row['split']
                or any(_hospital(row[k]) for k in ('source_id', 'record_id', 'path', 'patient_key', 'sample_id', 'isolation_key'))):
            raise ValueError('test/hospital/external inference is not authorized by this entrypoint')
        if row['record_id'] in seen_records or row['sample_id'] in seen_samples:
            raise ValueError('duplicate inference record or biological sample')
        seen_records.add(row['record_id']); seen_samples.add(row['sample_id'])
        if (row['modality'], row['unit']) not in kind_ids:
            raise ValueError('input modality/unit absent from the frozen training contract')
        if row['value_transform'] not in transforms:
            raise ValueError('input value_transform is not declared by frozen preprocessing')
        for field in ('coordinate_unit', 'coordinate_evidence'):
            if row[field] is not None:
                _text(row[field], field)
        relative = PurePosixPath(row['path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in row['path']:
            raise ValueError('payload path must be a contained POSIX relative path')
        # Lexical comparison only: no resolve/stat/hash/open before all rows pass.
        intended_path = os.path.normpath(os.path.join(root_text, row['path']))
        if intended_path in seen_paths:
            raise ValueError('duplicate inference payload path')
        seen_paths.add(intended_path)
        frozen = indexed.get(row['record_id'])
        _sha(row['file_sha256'], 'file_sha256')
        if frozen is None or any(row[a] != frozen[b] for a, b in
                (('source_id', 'source_id'), ('split', 'split'), ('file_sha256', 'sha256'))):
            raise ValueError('record/source/split/file_sha256 differs from unique frozen access ledger entry')
        if resolve_artifact_path(intended_path) != resolve_artifact_path(frozen['path']):
            raise ValueError('inference payload path differs from frozen access ledger')
    return rows, indexed, means, scales, limit, budget['max_features_per_record'], kind_ids


def load_public_prediction_inputs(input_manifest, *, model, training_metadata,
                                  preprocessing, assignments, access_ledger, patient_key, max_units=None):
    """Load one public baseline patient using checkpoint-bound inputs and scale.

    ``access_ledger`` is the COMPLETE original loader log, not a selected subset;
    its digest must equal plan.bindings.payload_access_ledger_sha256. All requested
    records are checked against it before IO. max_units can only select an exact
    prefix of the original frozen selected-unit axis. The feature axis is exact.
    """
    rows, frozen_by_id, means, scales, limit, feature_limit, kind_ids = _metadata(
        input_manifest, model, training_metadata, preprocessing, assignments, access_ledger, patient_key, max_units)
    # All metadata/scope checks, for every row, completed before this first resolve.
    root = resolve_artifact_path(input_manifest['data_root']).resolve(strict=True)
    if _hospital(str(root)):
        raise ValueError('resolved hospital data root is not authorized')
    # Resolve/verify ALL payload identities before reading even the first payload.
    for row in rows:
        path = (root / row['path']).resolve(strict=True)
        if not path.is_relative_to(root) or path != resolve_artifact_path(frozen_by_id[row['record_id']]['path']).resolve(strict=True) or _hospital(str(path)):
            raise ValueError('resolved payload differs from frozen access ledger or authorized root')
    ledger, observations, feature_coverage = [], [], []
    known = set(model.registry.keys)
    preprocessing_hash = digest(preprocessing)
    for row in rows:
        frozen = frozen_by_id[row['record_id']]
        before = len(ledger)
        raw = _read_observation(row, root, max_units=limit, max_features=feature_limit, ledger=ledger)
        expected_units = frozen['selected_unit_ids'][:limit]
        expected_keys = frozen['selected_feature_keys']
        if (raw['unit_ids'].tolist() != expected_units or raw['keys'].tolist() != expected_keys or
                list(raw['x'].shape) != [len(expected_units), len(expected_keys)]):
            raise ValueError('read payload unit/feature axes differ from frozen ledger (only fixed unit prefix allowed)')
        if len(ledger) != before + 1 or any(ledger[-1].get(k) != frozen[k] for k in ('record_id', 'source_id', 'split', 'sha256')):
            raise ValueError('payload read receipt differs from frozen ledger')
        if resolve_artifact_path(ledger[-1]['path']) != resolve_artifact_path(frozen['path']):
            raise ValueError('payload read receipt differs from relocated frozen path')
        if ledger[-1].get('selected_unit_ids') != expected_units or ledger[-1].get('selected_feature_keys') != expected_keys:
            raise ValueError('payload read receipt axes differ from frozen ledger')
        columns = np.asarray([i for i, key in enumerate(raw['keys']) if key in known], dtype=np.int64)
        if len(columns) < 2:
            raise ValueError('requested baseline has fewer than two known features; no silent patient shrinking')
        keys = raw['keys'][columns].tolist()
        feature_ids = np.asarray(model.registry.encode(keys))
        mask = raw['mask'][:, columns]
        if not mask.any(axis=1).all():
            raise ValueError('some requested baseline units have no known measured features; no silent unit shrinking')
        x = np.where(mask, (raw['x'][:, columns] - means[feature_ids]) / scales[feature_ids], 0.).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite frozen-transform values')
        meta = {'input_phase': 'baseline', 'spatial_unit': row['unit'],
                'coordinate_unit': row['coordinate_unit'], 'unit_ids': raw['unit_ids'].tolist(),
                'feature_index_scope': 'frozen_train_registry', 'registry_sha256': model.registry.sha256,
                'registry_n_features': model.registry.n_features, 'selected_canonical_keys': keys,
                'condition_names': list(model.virtual.condition_names),
                'response_endpoint_names': list(model.virtual.response_endpoint_names),
                'preprocessing_sha256': preprocessing_hash, 'staig_preprocessing_sha256': preprocessing_hash,
                'value_transform': row['value_transform']}
        # Source IDs come ONLY from actual source_feature_keys in the raw payload.
        # Canonical keys must never be relabelled as purported original source IDs.
        if raw.get('source_feature_keys') is not None:
            source_keys = np.asarray(raw['source_feature_keys'])
            if (source_keys.shape != raw['keys'].shape or source_keys.dtype.kind not in ('U', 'S') or
                    any(not str(v).strip() for v in source_keys)):
                raise ValueError('source_feature_keys must be an aligned explicit string axis')
            meta['staig_source_feature_keys'] = source_keys.astype(str)[columns].tolist()
        block = ObservationBlock(x=torch.tensor(x), feature_ids=torch.tensor(feature_ids, dtype=torch.long),
            feature_mask=torch.tensor(mask, dtype=torch.bool),
            pos=None if raw['pos'] is None else torch.tensor(raw['pos']),
            group_ids=torch.tensor(raw['groups'], dtype=torch.long), patient_id=patient_key,
            sample_id=row['sample_id'], assay_id=kind_ids[row['modality'], row['unit']],
            unit_id={'cell': 0, 'spot': 1, 'roi': 2, 'aoi': 3, 'fov': 4}[row['unit']], modality=row['modality'],
            metadata=meta, targets={}, target_masks={}, pi_prior=None, lr_prior=None, u=None).validate(model.config)
        observations.append({key: row[key] for key in ('record_id', 'source_id', 'patient_key', 'sample_id',
            'phase', 'split', 'modality', 'unit')} | {'isolation_key': row['isolation_key'] or 'patient:' + patient_key,
                'block': block, 'source_sha256': row['file_sha256'], 'metric_scale': 'train_feature_standardized_v1'})
        feature_coverage.append({'record_id': row['record_id'], 'selected_features': len(raw['keys']),
            'known_features': len(keys), 'unknown_features': len(raw['keys']) - len(keys),
            'selected_feature_keys': raw['keys'].tolist(), 'model_feature_keys': keys,
            'frozen_selected_units': len(frozen['selected_unit_ids']), 'loaded_units': len(expected_units),
            'unit_selection': 'fixed_prefix_of_frozen_ledger_axis'})
        ledger[-1]['purpose'] = 'frozen_baseline_inference_no_fit_no_labels'
    return {'observations': observations, 'access_ledger': ledger, 'feature_coverage': feature_coverage,
            'preprocessing_sha256': preprocessing_hash, 'frozen_access_ledger_sha256': digest(access_ledger),
            'statistical_fit_performed': False,
            'notice': 'Public development inference only; access-log consistency is not biological identity authentication or clinical validation.'}
