"""Audited development-only data projection for the opt-in joint trainer.

The full metadata manifest may be used for prespecified stratification. Its test
and external labels/paths are NOT passed to the trainer. Every payload read below
is checked before resolving, hashing, or opening that payload. Declarations are
not independent clinical/identity authentication.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from .artifact_paths import resolve_artifact_path
from .feature_registry import FeatureRegistry
from .schemas import ModelConfig, ObservationBlock

VERSION = 'bc_joint_manifest_v1'
PHASES = {'baseline', 'on_treatment', 'post', 'unknown'}
SPLITS = {'train', 'validation', 'test', 'external'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path):
    def invalid(value):
        raise ValueError('nonfinite JSON value: ' + value)
    with resolve_artifact_path(path).open(encoding='utf-8') as handle:
        return json.load(handle, object_pairs_hook=_pairs, parse_constant=invalid)


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 2048:
        raise ValueError(field + ' must be a nonempty trimmed string')
    if any(ord(c) < 32 for c in value):
        raise ValueError(field + ' contains a control character')
    return value


def _hospital(value):
    if not isinstance(value, str):
        return False
    parts = value.replace('\\', '/').lower().split('/')
    return any(p in {'tnbc_hospital_40', 'hospital_tnbc_40'} for p in parts)


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get('version') != VERSION:
        raise ValueError('unsupported joint manifest')
    _text(manifest.get('data_root'), 'data_root')
    observations = manifest.get('observations')
    if not isinstance(observations, list) or not observations or len(observations) > 10000:
        raise ValueError('observations must contain 1..10000 records')
    by_id = {}
    for row in observations:
        for key in ('record_id', 'source_id', 'sample_id', 'path', 'file_sha256', 'value_transform'):
            _text(row.get(key), key)
        rid = row['record_id']
        if rid in by_id:
            raise ValueError('duplicate record_id')
        by_id[rid] = row
        if row.get('phase') not in PHASES or row.get('unit') not in ('cell', 'spot', 'roi', 'aoi', 'fov'):
            raise ValueError('invalid phase or observation unit')
        if row.get('modality') not in ('rna', 'probe', 'protein', 'image_embedding'):
            raise ValueError('invalid modality')
        if row.get('source_role') not in ('public', 'sealed_external'):
            raise ValueError('invalid source role')
        if (_hospital(row['source_id']) or _hospital(row['path'])) and row['source_role'] != 'sealed_external':
            raise ValueError('hospital may not be renamed a public source')
        patient = row.get('patient_key')
        if patient is not None:
            _text(patient, 'patient_key')
            _text(row.get('identity_evidence'), 'identity_evidence')
            if patient.lower() in ('unknown', 'patient', 'none', 'na', 'missing'):
                raise ValueError('placeholder patient identity')
        elif row.get('isolation_key') is None:
            raise ValueError('unknown patient requires an explicit isolation_key')
        if row.get('isolation_key') is not None:
            _text(row['isolation_key'], 'isolation_key')
        if len(row['file_sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['file_sha256']):
            raise ValueError('payload needs a lowercase SHA256')
    distribution_ids, clinical_keys = set(), set()
    for group in manifest.get('distribution_groups', []):
        gid = _text(group.get('distribution_id'), 'distribution_id')
        if gid in distribution_ids:
            raise ValueError('duplicate distribution group')
        distribution_ids.add(gid)
        _text(group.get('pair_evidence'), 'pair_evidence')
        organ = _text(group.get('same_organ_evidence'), 'same_organ_evidence')
        if organ.lower() in ('unknown', 'unavailable', 'none'):
            raise ValueError('primary B requires organ-comparability evidence')
        if group.get('aggregation') != 'pooled_units':
            raise ValueError('only explicit pooled_units distribution aggregation is implemented')
        _validate_group_ids(group, by_id, clinical=False)
    for endpoint in manifest.get('clinical_endpoints', []):
        _text(endpoint.get('endpoint_key'), 'endpoint_key')
        name = _text(endpoint.get('endpoint_name'), 'endpoint_name')
        _text(endpoint.get('label_evidence'), 'label_evidence')
        value = endpoint.get('response')
        if type(value) not in (int, float) or value not in (0, 1):
            raise ValueError('clinical response must be an explicit binary label, not a proxy')
        key = (endpoint.get('patient_key'), name)
        if key in clinical_keys:
            raise ValueError('duplicate patient/endpoint supervision')
        clinical_keys.add(key)
        _validate_group_ids(endpoint, by_id, clinical=True)
    return by_id


def _validate_group_ids(group, by_id, *, clinical):
    patient = _text(group.get('patient_key'), 'group patient_key')
    base = group.get('baseline_record_ids')
    post = [] if clinical else group.get('post_record_ids')
    for values in (base, post):
        if not isinstance(values, list) or (values is base and not values) or len(values) != len(set(values)):
            raise ValueError('group record IDs must be unique lists')
    if not clinical and not post:
        raise ValueError('B requires observed followup targets')
    if set(base) & set(post):
        raise ValueError('baseline and followup cannot be the same observation')
    if any(rid not in by_id for rid in base + post):
        raise ValueError('group refers to unknown observation')
    rows = [by_id[rid] for rid in base + post]
    if any(r.get('patient_key') != patient for r in rows):
        raise ValueError('group must belong to one audited patient')
    if any(by_id[rid]['phase'] != 'baseline' for rid in base):
        raise ValueError('B/C prediction input must be baseline')
    if any(by_id[rid]['phase'] not in ('post', 'on_treatment') for rid in post):
        raise ValueError('B followup must have a later source-declared phase')
    if not clinical and len({(r['modality'], r['unit']) for r in rows}) != 1:
        raise ValueError('B cannot mix modality or observation scales')
    if any(r['source_id'] != group.get('source_id') for r in rows):
        raise ValueError('initial B/C group must have one explicit source')
    mode = group.get('transition_mode', 'disabled' if clinical else 'cohort')
    if mode not in ('disabled', 'cohort', 'drug') or (not clinical and mode == 'disabled'):
        raise ValueError('invalid treatment context')
    name = group.get('condition_name')
    if name is not None:
        _text(name, 'condition_name')
    if mode == 'drug' and name is None:
        raise ValueError('drug mode needs an evidenced condition name')
    if mode == 'disabled' and name is not None:
        raise ValueError('disabled condition may not carry a hidden condition name')


def split_records(manifest):
    """Project only the split contract, retaining full provenance in the manifest."""
    fields = ('record_id', 'source_id', 'patient_key', 'identity_evidence',
              'isolation_key', 'source_role', 'stratum', 'phase', 'path')
    return [{key: row.get(key) for key in fields} for row in manifest['observations']]


def project_development(manifest, assignments, *, task_mode='joint'):
    """Strip withheld payload paths and labels before constructing loader input."""
    by_id = validate_manifest(manifest)
    if task_mode not in ('joint', 'A', 'B', 'C'):
        raise ValueError('invalid task mode')
    if set(assignments) != set(by_id) or any(s not in SPLITS for s in assignments.values()):
        raise ValueError('assignments must exactly cover the observation universe')
    from .joint_split import validate_assignments
    validate_assignments(split_records(manifest), assignments)
    keep_ids = set(by_id) if task_mode in ('joint', 'A') else set()
    dist = manifest.get('distribution_groups', []) if task_mode in ('joint', 'B') else []
    endpoints = manifest.get('clinical_endpoints', []) if task_mode in ('joint', 'C') else []
    for group in dist:
        keep_ids.update(group['baseline_record_ids'] + group['post_record_ids'])
    for group in endpoints:
        keep_ids.update(group['baseline_record_ids'])
    allowed = {rid for rid in keep_ids if assignments[rid] in ('train', 'validation')}
    for rid in allowed:
        row = by_id[rid]
        if row['source_role'] != 'public' or _hospital(row['source_id']) or _hospital(row['path']):
            raise ValueError('hospital/external payload access prohibited in development')
    def groups(items, clinical=False):
        result = []
        for item in items:
            ids = item['baseline_record_ids'] + ([] if clinical else item['post_record_ids'])
            splits = {assignments[rid] for rid in ids}
            if len(splits) != 1:
                raise ValueError('patient target/input group crosses splits')
            if set(ids) <= allowed:
                result.append(dict(item, split=next(iter(splits))))
        return result
    return {'version': VERSION, 'data_root': manifest['data_root'], 'task_mode': task_mode,
            'observations': [dict(by_id[rid], split=assignments[rid]) for rid in sorted(allowed)],
            'distribution_groups': groups(dist), 'clinical_endpoints': groups(endpoints, True),
            'full_manifest_sha256': digest(manifest), 'assignments_sha256': digest(assignments),
            'withheld_record_count': sum(s in ('test', 'external') for s in assignments.values()),
            'excluded_by_task_budget_count': len(by_id) - len(keep_ids)}


def _read_observation(row, root, *, max_units, max_features, ledger):
    # Authorization precedes even path resolution, stat, hash and array reads.
    if row.get('split') not in ('train', 'validation') or row.get('source_role') != 'public':
        raise ValueError('payload read outside authorized development scope')
    if _hospital(row.get('source_id')) or _hospital(row.get('path')):
        raise ValueError('sealed hospital payload access denied')
    relative = Path(row['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('payload must use a contained relative path')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or _hospital(str(path)):
        raise ValueError('payload path escapes approved root')
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('prepared NPZ exceeds bounded development input limit')
    with zipfile.ZipFile(path) as archive:
        if sum(i.file_size for i in archive.infolist()) > 128 * 1024 * 1024:
            raise ValueError('uncompressed NPZ exceeds development bound')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != row['file_sha256']:
        raise ValueError('prepared payload changed: ' + row['record_id'])
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data['x'])
        keys = np.asarray(data['feature_keys']).astype(str)
        mask = np.asarray(data['feature_mask'])
        if x.ndim != 2 or not min(x.shape) or keys.shape != (x.shape[1],) or len(set(keys)) != len(keys):
            raise ValueError('invalid expression or feature axis')
        if row.get('modality') == 'probe' and any(not key.startswith('PROBE:') for key in keys):
            raise ValueError('probe observations require exclusively PROBE namespace keys')
        if x.size > 4000000 or mask.dtype != np.bool_ or mask.shape not in ((x.shape[1],), x.shape):
            raise ValueError('invalid measurement mask or oversized prepared matrix')
        source_feature_keys = None
        if 'source_feature_keys' in data:
            source_axis = np.asarray(data['source_feature_keys']).astype(str)
            if (source_axis.shape != keys.shape or len(set(source_axis)) != len(source_axis)
                    or any(not value.strip() for value in source_axis)):
                raise ValueError('source feature identity axis must be unique and match the measured columns')
            source_feature_keys = source_axis[:max_features]
        mask = np.broadcast_to(mask, x.shape)[:max_units, :max_features].copy()
        x = np.asarray(x[:max_units, :max_features], dtype=np.float64)
        keys = keys[:max_features]
        if not mask.any(axis=1).all() or not np.isfinite(x[mask]).all():
            raise ValueError('observed measurements must be finite and nonempty per unit')
        pos = None if 'pos' not in data else np.asarray(data['pos'][:len(x)], dtype=np.float32)
        groups = np.zeros(len(x), dtype=np.int64) if 'group_ids' not in data else np.asarray(data['group_ids'][:len(x)])
        if groups.shape != (len(x),) or not np.issubdtype(groups.dtype, np.integer):
            raise ValueError('invalid physical group IDs')
        if pos is not None:
            if pos.shape != (len(x), 2) or not np.isfinite(pos).all():
                raise ValueError('actual positions must be finite [N,2]')
            _text(row.get('coordinate_unit'), 'coordinate_unit')
            _text(row.get('coordinate_evidence'), 'coordinate_evidence')
        unit_ids = np.asarray(data['unit_ids']).astype(str)[:len(x)]
        if unit_ids.shape != (len(x),) or len(set(unit_ids)) != len(unit_ids):
            raise ValueError('observation unit IDs must be unique')
    ledger.append({'record_id': row['record_id'], 'source_id': row['source_id'], 'split': row['split'],
                   'purpose': 'train_preprocessing_and_fit' if row['split'] == 'train' else 'validation_transform_only',
                   'path': str(path), 'sha256': actual, 'selected_unit_ids': unit_ids.tolist(),
                   'selected_feature_keys': keys.tolist(), 'shape': list(x.shape)})
    return {'row': row, 'x': x, 'mask': mask, 'keys': keys, 'pos': pos,
            'groups': groups.astype(np.int64), 'unit_ids': unit_ids,
            'source_feature_keys': source_feature_keys}


def prepare_development_data(manifest, assignments, *, task_mode='joint', max_units=128, max_features=128):
    """Return train/validation bundles plus frozen train-only vocabulary/statistics.

    Adapter transforms are declared upstream. This stage fits means/scales only
    on authorized train observations (including train followup used by A in joint
    mode); scale is floored at 1 to avoid amplifying constant sparse channels.
    Task-matched C never opens extra A data or post-treatment arrays.
    """
    if type(max_units) is not int or not 2 <= max_units <= 2048 or type(max_features) is not int or not 2 <= max_features <= 2048:
        raise ValueError('development bounds must be integer values in [2,2048]')
    dev = project_development(manifest, assignments, task_mode=task_mode)
    root = resolve_artifact_path(dev['data_root']).resolve(strict=True)
    if _hospital(str(root)):
        raise ValueError('sealed external data root')
    ledger = []
    train_rows = [r for r in dev['observations'] if r['split'] == 'train']
    val_rows = [r for r in dev['observations'] if r['split'] == 'validation']
    if not train_rows:
        raise ValueError('no training records in the selected task budget')
    raw_train = [_read_observation(r, root, max_units=max_units, max_features=max_features, ledger=ledger) for r in train_rows]
    if sum(d['x'].size for d in raw_train) > 50000000:
        raise ValueError('total selected training matrix exceeds pilot bound')
    registry = FeatureRegistry.from_training_keys([str(k) for d in raw_train
        for k, measured in zip(d['keys'], d['mask'].any(axis=0)) if measured],
        reference_version='joint-source-keys-v1-no-alias-inference')
    sums = np.zeros(registry.n_features); squares = sums.copy(); counts = sums.copy()
    for data in raw_train:
        observed_columns = data['mask'].any(axis=0)
        ids = np.asarray(registry.encode(data['keys'][observed_columns].tolist()))
        selected_mask = data['mask'][:, observed_columns]
        safe = np.where(selected_mask, data['x'][:, observed_columns], 0.)
        sums[ids] += safe.sum(0); squares[ids] += np.square(safe).sum(0); counts[ids] += selected_mask.sum(0)
    means = sums / np.maximum(counts, 1)
    scales = np.maximum(np.sqrt(np.maximum(squares / np.maximum(counts, 1) - means ** 2, 0)), 1.)
    preprocessing = {'version': 'train_feature_standardized_v1', 'keys': list(registry.keys),
                     'means': means.tolist(), 'scales': scales.tolist(), 'measured_counts': counts.tolist(),
                     'fit_record_ids': [r['record_id'] for r in train_rows],
                     'scope': 'train observations in the declared task budget only',
                     'scale_floor': 1.0, 'source_transforms': sorted({r['value_transform'] for r in train_rows})}
    train_dist = [g for g in dev['distribution_groups'] if g['split'] == 'train']
    train_ep = [g for g in dev['clinical_endpoints'] if g['split'] == 'train']
    condition_names = sorted({g['condition_name'] for g in train_dist + train_ep if g.get('condition_name') is not None}) or ['__no_trained_condition__']
    endpoint_names = sorted({g['endpoint_name'] for g in train_ep}) or ['__no_supervised_endpoint__']
    kinds = sorted({(r['modality'], r['unit']) for r in train_rows})
    kind_ids = {kind: i for i, kind in enumerate(kinds)}
    config = ModelConfig(n_features=registry.n_features, feature_registry_sha256=registry.sha256,
        d_model=16, n_regions=4, n_layers_base=1, n_layers_transition=1,
        n_conditions=len(condition_names), n_response_endpoints=len(endpoint_names),
        n_assays=len(kinds), n_unit_types=5 if any(k[1] == 'fov' for k in kinds) else 4,
        use_pi_branch=False, k_neighbors=4, dropout=0.0).validate()
    known_keys = set(registry.keys)
    bundles = {split: {'observations': [], 'distributions': [], 'endpoints': [], 'unavailable': []} for split in ('train', 'validation')}
    raw_val = [_read_observation(r, root, max_units=max_units, max_features=max_features, ledger=ledger) for r in val_rows]
    for data in raw_train + raw_val:
        row = data['row']; split = row['split']; bundle = bundles[split]
        keep = np.asarray([i for i, key in enumerate(data['keys']) if key in known_keys], dtype=np.int64)
        reason = None
        if len(keep) < 2:
            reason = 'fewer than two features overlap the frozen training registry'
        elif (row['modality'], row['unit']) not in kind_ids:
            reason = 'observation modality/unit was not seen during training'
        if reason:
            bundle['unavailable'].append({'record_id': row['record_id'], 'source_id': row['source_id'], 'task': 'A', 'reason': reason})
            continue
        keys = data['keys'][keep].tolist(); ids = np.asarray(registry.encode(keys))
        mask = data['mask'][:, keep]; valid_rows = mask.any(1)
        if not valid_rows.any():
            bundle['unavailable'].append({'record_id': row['record_id'], 'source_id': row['source_id'], 'task': 'A', 'reason': 'no measured overlapping features'})
            continue
        x = (data['x'][:, keep][valid_rows] - means[ids]) / scales[ids]
        mask = mask[valid_rows]; x = np.where(mask, x, 0.).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite transformed input')
        metadata = {'input_phase': row['phase'], 'spatial_unit': row['unit'],
                    'coordinate_unit': row.get('coordinate_unit'),
                    'feature_index_scope': 'frozen_train_registry', 'registry_sha256': registry.sha256,
                    'registry_n_features': registry.n_features, 'selected_canonical_keys': keys,
                    'condition_names': condition_names, 'response_endpoint_names': endpoint_names,
                    'unit_ids': data['unit_ids'][valid_rows].tolist(),
                    'preprocessing_sha256': digest(preprocessing), 'value_transform': row['value_transform']}
        if data['source_feature_keys'] is not None:
            metadata['staig_source_feature_keys'] = data['source_feature_keys'][keep].tolist()
            metadata['staig_preprocessing_sha256'] = digest(preprocessing)
        block = ObservationBlock(x=torch.tensor(x), feature_ids=torch.tensor(ids, dtype=torch.long),
            feature_mask=torch.tensor(mask, dtype=torch.bool),
            pos=None if data['pos'] is None else torch.tensor(data['pos'][valid_rows]),
            group_ids=torch.tensor(data['groups'][valid_rows], dtype=torch.long),
            sample_id=row['sample_id'], patient_id=row.get('patient_key') or 'unknown',
            assay_id=kind_ids[row['modality'], row['unit']], unit_id={'cell': 0, 'spot': 1, 'roi': 2, 'aoi': 3, 'fov': 4}[row['unit']],
            modality=row['modality'], metadata=metadata, transition_mode='disabled', condition_id=-1,
            pi_prior=None, lr_prior=None, u=None, targets={}, target_masks={}).validate(config)
        bundle['observations'].append({**{k: row.get(k) for k in ('record_id', 'source_id', 'patient_key', 'sample_id', 'phase', 'split', 'modality', 'unit')},
            'isolation_key': row.get('isolation_key') or ('patient:' + row['patient_key']),
            'block': block, 'metric_scale': 'train_feature_standardized_v1', 'source_sha256': row['file_sha256']})
    for split, bundle in bundles.items():
        loaded_by_id = {o['record_id']: o for o in bundle['observations']}
        loaded_ids = set(loaded_by_id)
        for kind, target_name in (('distribution_groups', 'distributions'), ('clinical_endpoints', 'endpoints')):
            for group in dev[kind]:
                if group['split'] != split:
                    continue
                all_ids = group['baseline_record_ids'] + group.get('post_record_ids', [])
                reason = None
                if not set(all_ids) <= loaded_ids:
                    reason = 'one or more declared inputs/targets are unavailable; no silent group shrinking'
                if reason is None and target_name == 'distributions':
                    def measured_features(ids):
                        measured = set()
                        for rid in ids:
                            block = loaded_by_id[rid]['block']
                            valid = block.expanded_feature_mask.any(dim=0)
                            measured.update(block.feature_ids[valid].tolist())
                        return measured
                    shared = measured_features(group['baseline_record_ids']) & measured_features(group['post_record_ids'])
                    if not shared:
                        reason = 'no shared measured features for the declared expression distribution group'
                name = group.get('condition_name')
                if name is not None and name not in condition_names:
                    reason = 'treatment context absent from training vocabulary'
                if target_name == 'endpoints' and group['endpoint_name'] not in endpoint_names:
                    reason = 'endpoint absent from training supervision'
                if reason:
                    bundle['unavailable'].append({'record_id': group.get('distribution_id', group.get('endpoint_key')),
                        'source_id': group['source_id'], 'task': 'B' if target_name == 'distributions' else 'C', 'reason': reason})
                    continue
                item = dict(group)
                item['baseline_ids'] = item.pop('baseline_record_ids')
                if 'post_record_ids' in item:
                    item['post_ids'] = item.pop('post_record_ids')
                item['condition_id'] = -1 if name is None else condition_names.index(name)
                item['context_key'] = json.dumps([group.get('transition_mode', 'disabled'), name], separators=(',', ':'))
                if target_name == 'endpoints':
                    item['endpoint_id'] = endpoint_names.index(group['endpoint_name'])
                bundle[target_name].append(item)
    bindings = {'manifest_sha256': dev['full_manifest_sha256'], 'assignments_sha256': dev['assignments_sha256'],
                'development_projection_sha256': digest(dev), 'registry_sha256': registry.sha256,
                'preprocessing_sha256': digest(preprocessing), 'task_mode': task_mode,
                'resource_mode': 'joint_full_resource_development' if task_mode == 'joint' else 'task_restricted_development_budget_unverified',
                'selected_input_budget': {'max_units_per_record': max_units, 'max_features_per_record': max_features},
                'payload_access_ledger_sha256': digest(ledger), 'assay_kind_ids': [{'modality': k[0], 'unit': k[1], 'id': v} for k, v in kind_ids.items()]}
    return {'train_data': bundles['train'], 'validation_data': bundles['validation'], 'registry': registry,
            'config': config, 'condition_names': condition_names, 'endpoint_names': endpoint_names,
            'preprocessing': preprocessing, 'bindings': bindings, 'access_ledger': ledger,
            'development_manifest': dev}
