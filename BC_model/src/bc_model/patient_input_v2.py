"""Explicit, label-free patient bags. No IO, fitting, identity inference or training."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from copy import deepcopy
import hashlib
import json
from collections.abc import Mapping, Sequence

import torch

from .schemas import ObservationBlock
from .feature_registry import FeatureRegistry
from .multimodal_input import MultimodalInput, to_observation_block
from .research_access import check_development_source
from .task_protocol import ECOLOGY, task_id

_NAMESPACES = {'rna': 'RNA:', 'probe': 'PROBE:', 'protein': 'PROTEIN:',
               'image_embedding': 'IMAGE_EMBEDDING:'}
_SPLITS = {'train', 'development', 'validation', 'val'}
_PHASES = {'baseline', 'on_treatment', 'post', 'unknown'}
_UNITS = {'cell', 'spot', 'aoi', 'roi', 'fov', 'patch'}
_ROW_FIELDS = ('x', 'pos', 'group_ids', 'pi_prior', 'pi_valid', 'pi_confidence',
               'lr_prior', 'lr_valid', 'u')
_RAW_ROWS = ('record_ids', 'values', 'reasons', 'record_present', 'coordinates',
             'spatial_groups', 'reason_details')
_SAFE_METADATA = {'multimodal_input_v1', 'retained_row_indices', 'input_phase',
                  'spatial_unit', 'feature_index_scope', 'registry_sha256',
                  'registry_n_features', 'selected_canonical_keys',
                  'spatial_group_labels', 'bridge_transport_modality'}


def _text(value, name, *, known=False):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{name} must be explicit nonempty trimmed text')
    if known and value.casefold() in {'unknown', 'none', 'nan', 'na', 'patient'}:
        raise ValueError(f'{name} cannot be a placeholder')
    return value


def _label_free(value):
    if isinstance(value, Mapping):
        for key, item in value.items():
            if any(t in str(key).lower() for t in ('target', 'outcome', 'response', 'clinical', 'label')):
                raise ValueError('row metadata cannot contain labels/targets/outcomes')
            _label_free(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _label_free(item)


@dataclass(frozen=True)
class PatientBlockInput:
    """Caller assertions, not independently verified clinical identity.

    row_metadata is explicitly row-aligned; arbitrary block metadata is rejected.
    unit_ids identify observations, not the model's scalar categorical unit_id.
    """
    block: ObservationBlock
    source_id: str
    source_file: str
    transform_version: str
    patient_id: str | None
    timepoint: str | None
    input_phase: str
    split: str
    isolation_key: str
    observation_unit: str
    unit_ids: tuple[str, ...]
    row_patients: tuple[str | None, ...]
    row_timepoints: tuple[str | None, ...]
    row_sources: tuple[str, ...]
    row_metadata: Mapping[str, Sequence] = field(default_factory=dict)
    typed_labels_available: bool = False


@dataclass(frozen=True)
class PatientBags:
    patient_id: str | None
    split: str
    bags: tuple[ObservationBlock, ...]
    availability: dict


def _validate(item, registry):
    if not isinstance(item, PatientBlockInput):
        raise TypeError('expected PatientBlockInput')
    b = item.block.validate()
    for name in ('source_id', 'source_file', 'transform_version', 'isolation_key'):
        _text(getattr(item, name), name)
    _text(b.sample_id, 'sample_id')
    if item.patient_id is not None:
        _text(item.patient_id, 'patient_id', known=True)
    if item.timepoint is not None:
        _text(item.timepoint, 'timepoint', known=True)
    if b.patient_id != item.patient_id:
        raise ValueError('block patient differs from explicit patient')
    if item.split not in _SPLITS:
        raise ValueError('only train/development/val inputs are accepted; test/hold/protected are forbidden')
    if item.input_phase not in _PHASES or b.metadata.get('input_phase') != item.input_phase:
        raise ValueError('invalid or conflicting input_phase')
    if item.observation_unit not in _UNITS or b.metadata.get('spatial_unit') != item.observation_unit:
        raise ValueError('observation unit must be explicit; patient summaries are not cells')
    if item.observation_unit == 'patch' and b.modality != 'image_embedding':
        raise ValueError('patch units require image_embedding')
    if b.modality not in _NAMESPACES:
        raise ValueError('raw image and patient summary are not observation modalities')
    if not isinstance(registry, FeatureRegistry):
        raise TypeError('expected frozen FeatureRegistry')
    ids = b.feature_ids.detach().cpu().tolist()
    if any(i >= registry.n_features for i in ids):
        raise ValueError('feature IDs outside frozen registry')
    keys = [registry.keys[i] for i in ids]
    if any(not k.startswith(_NAMESPACES[b.modality]) for k in keys):
        raise ValueError('feature namespace does not match modality')
    if b.metadata.get('registry_sha256', registry.sha256) != registry.sha256:
        raise ValueError('registry mismatch')
    if b.metadata.get('selected_canonical_keys', list(keys)) != list(keys):
        raise ValueError('feature keys disagree with registry')
    if set(b.metadata) - _SAFE_METADATA:
        raise ValueError('unrecognized block metadata; declare row-aligned input metadata explicitly')
    n = b.n_obs
    if len(item.unit_ids) != n or len(set(item.unit_ids)) != n:
        raise ValueError('unit_ids must be unique and row-aligned')
    for uid in item.unit_ids:
        _text(uid, 'unit_id')
    for name, expected in [('row_patients', item.patient_id), ('row_timepoints', item.timepoint), ('row_sources', item.source_id)]:
        rows = getattr(item, name)
        if len(rows) != n or any(v != expected for v in rows):
            raise ValueError(f'{name} mixes identities or is not row-aligned')
    if not isinstance(item.row_metadata, Mapping):
        raise ValueError('row_metadata must be a mapping')
    _label_free(item.row_metadata)
    if any(not hasattr(v, '__len__') or isinstance(v, (str, bytes, Mapping)) or len(v) != n for v in item.row_metadata.values()):
        raise ValueError('row_metadata fields must have N rows')
    if type(item.typed_labels_available) is not bool:
        raise ValueError('typed_labels_available must be boolean')
    if b.pos is not None and b.group_ids is None:
        raise ValueError('coordinates require explicit spatial group IDs; refusing implicit graph')
    if b.pi_prior is not None and b.pi_valid is None:
        raise ValueError('pi_prior requires an explicit pi_valid mask')
    if b.lr_prior is not None and b.lr_valid is None:
        raise ValueError('lr_prior requires an explicit lr_valid mask')
    raw = b.metadata.get('multimodal_input_v1')
    if raw is not None:
        data = MultimodalInput.from_json(json.dumps(raw))
        if (data.source_id, data.source_file, data.transform_version, data.patient_id, data.timepoint,
            data.input_phase, data.unit, data.modality) != (item.source_id, item.source_file,
            item.transform_version, item.patient_id, item.timepoint, item.input_phase,
            item.observation_unit, b.modality):
            raise ValueError('bridge provenance disagrees with declaration')
        retained = b.metadata.get('retained_row_indices')
        if not isinstance(retained, list) or len(retained) != n or len(set(retained)) != n or any(type(i) is not int or not 0 <= i < len(data.record_ids) for i in retained):
            raise ValueError('invalid bridge retained_row_indices')
        if tuple(data.record_ids[i] for i in retained) != tuple(item.unit_ids):
            raise ValueError('unit_ids disagree with bridge rows')
    return replace(item, split='validation') if item.split == 'val' else item


def validate_split_isolation(inputs: Sequence[PatientBlockInput]) -> None:
    """Reject patient OR isolation-key overlap across explicitly declared splits.

    Supply the complete train/validation declarations; omitted identities cannot
    be checked. This does not open data, verify identity, or generate partitions.
    """
    patients, isolation = {}, {}
    for item in inputs:
        if item.split not in _SPLITS:
            raise ValueError('forbidden split')
        _text(item.isolation_key, 'isolation_key')
        split = 'validation' if item.split == 'val' else item.split
        for value, seen in ((item.patient_id, patients), (item.isolation_key, isolation)):
            if value is None:
                continue
            if value in seen and seen[value] != split:
                raise ValueError('patient/isolation overlap across splits')
            seen[value] = split


def from_multimodal(data: MultimodalInput, registry: FeatureRegistry, *, sample_id: str,
                    assay_id: int, unit_id: int, split: str, isolation_key: str,
                    dtype=torch.float32) -> PatientBlockInput:
    """Reuse prepare_input/to_observation_block, including dropped-row identity map."""
    check_development_source(data.source_id, data.source_file, isolation_key)
    block = to_observation_block(data, registry, sample_id=sample_id,
                                 assay_id=assay_id, unit_id=unit_id, dtype=dtype)
    if block is None:
        raise ValueError('no usable observations remain')
    retained = block.metadata['retained_row_indices']
    ids = tuple(data.record_ids[i] for i in retained)
    n = len(ids)
    item = PatientBlockInput(block, data.source_id, data.source_file,
        data.transform_version, data.patient_id, data.timepoint, data.input_phase,
        split, isolation_key, data.unit, ids, (data.patient_id,) * n,
        (data.timepoint,) * n, (data.source_id,) * n)
    return _validate(item, registry)


def _slice(item, indices, bag_index):
    original = item.block
    # Deepcopy tensors individually also supports non-leaf tensors; no aliasing.
    values = {}
    for name in original.__dataclass_fields__:
        value = getattr(original, name)
        values[name] = value.clone() if isinstance(value, torch.Tensor) else deepcopy(value)
    for name in _ROW_FIELDS:
        value = getattr(original, name)
        if value is not None:
            values[name] = value.index_select(0, torch.tensor(indices, device=value.device)).clone()
    values['feature_mask'] = original.expanded_feature_mask[indices].clone()
    metadata = values['metadata']
    raw = metadata.get('multimodal_input_v1')
    if raw is not None:
        rows = [metadata['retained_row_indices'][i] for i in indices]
        for name in _RAW_ROWS:
            if raw.get(name) is not None:
                raw[name] = [raw[name][i] for i in rows]
        metadata['retained_row_indices'] = list(range(len(rows)))
        metadata['original_row_indices'] = rows
    metadata['patient_input_v2'] = {
        'source_id': item.source_id, 'source_file': item.source_file,
        'transform_version': item.transform_version, 'timepoint': item.timepoint,
        'split': item.split, 'isolation_key': item.isolation_key,
        'parent_sample_id': original.sample_id, 'original_sample_id': original.sample_id,
        'selected_indices': list(indices),
        'unit_ids': [item.unit_ids[i] for i in indices],
        'row_patients': [item.row_patients[i] for i in indices],
        'row_timepoints': [item.row_timepoints[i] for i in indices],
        'row_sources': [item.row_sources[i] for i in indices],
        'row_metadata': {k: [deepcopy(v[i]) for i in indices] for k, v in item.row_metadata.items()}}
    # Supervision and outcome-conditioned settings never enter the bags.
    values.update(targets={}, target_masks={}, regimen=None, condition_id=-1,
                  transition_mode='disabled', endpoint_id=0, horizon_known=False,
                  horizon=0., density_enabled=False, target_area=None,
                  sample_id=json.dumps([item.source_id, original.sample_id, bag_index], ensure_ascii=False))
    return ObservationBlock(**values).validate()


def _bag_indices(item, *, bag_size, n_bags, seed, preserve_fields):
    if preserve_fields:
        # Never rebuild neighborhoods from a truncated or interleaved cell sample.
        groups = {}
        metadata = item.block.metadata
        raw = metadata.get('multimodal_input_v1')
        labels = metadata.get('spatial_group_labels')
        for row, group in enumerate(item.block.group_ids.detach().cpu().tolist()):
            if raw is not None:
                original = metadata['retained_row_indices'][row]
                if (not raw.get('spatial_groups') or not labels or not 0 <= group < len(labels)
                        or labels[group] != raw['spatial_groups'][original]):
                    raise ValueError('spatial group disagrees with original field of view')
            groups.setdefault(group, []).append(row)
        if len(groups) > n_bags or any(len(rows) > bag_size for rows in groups.values()):
            raise ValueError('intact spatial groups exceed bag capacity; do not truncate fields')
        for group in sorted(groups):
            yield groups[group]
        return

    def rank(i):
        fields = [seed, item.patient_id, item.isolation_key, item.source_id,
                  item.block.sample_id, item.unit_ids[i]]
        return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).digest(), item.unit_ids[i]
    order = sorted(range(item.block.n_obs), key=rank)[:bag_size * n_bags]
    for offset in range(0, len(order), bag_size):
        yield order[offset:offset + bag_size]


def build_patient_bags(inputs: Sequence[PatientBlockInput], registry: FeatureRegistry, *,
                       bag_size: int, n_bags: int, seed: int = 0, task: str | None = None) -> PatientBags:
    """Return at most n_bags disjoint chunks PER input block; never pad/repeat.

    With a research task, require a known patient at baseline and keep each
    spatial group intact. None is generic sampling, not a scientific task.
    Group completeness before ingestion remains a caller assertion.
    """
    for name, value in [('bag_size', bag_size), ('n_bags', n_bags)]:
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    # A legacy task code must never silently select the random-chunk path.
    research = task is not None
    if research:
        task = task_id(task)
    if type(seed) is not int:
        raise ValueError('invalid seed')
    items = tuple(inputs)
    for item in items:
        if isinstance(item, PatientBlockInput):
            check_development_source(item.source_id, item.source_file, item.isolation_key)
    items = tuple(_validate(item, registry) for item in items)
    if not items:
        raise ValueError('patient inputs cannot be empty')
    validate_split_isolation(items)
    first = items[0]
    seen_samples, seen_units, seen_fields = set(), set(), set()
    for item in items:
        if item.patient_id != first.patient_id or item.split != first.split:
            raise ValueError('patient bag mixes patients or splits')
        if first.patient_id is None and item.isolation_key != first.isolation_key:
            raise ValueError('unknown patients require a shared explicit isolation key')
        if research:
            if item.patient_id is None or item.timepoint is None:
                raise ValueError('baseline prediction requires known patient and timepoint')
            if item.input_phase != 'baseline':
                raise ValueError('research tasks accept baseline inputs only')
        if task == ECOLOGY and item.block.pos is None:
            raise ValueError('spatial ecology requires coordinates and spatial groups')
        if research and item.block.pos is not None:
            # Source-global field names, not block-local tensor codes, identify a split FOV.
            labels = item.block.metadata.get('spatial_group_labels')
            if labels is not None:
                codes = set(item.block.group_ids.detach().cpu().tolist())
                if not isinstance(labels, (tuple, list)) or not all(0 <= i < len(labels) for i in codes):
                    raise ValueError('inconsistent spatial group labels')
                fields = {(item.source_id, item.block.modality, _text(labels[i], 'field name')) for i in codes}
                if len(fields) != len(codes) or seen_fields.intersection(fields):
                    raise ValueError('one field of view cannot be split across blocks or group codes')
                seen_fields.update(fields)
            elif len(items) > 1:
                raise ValueError('multiple spatial blocks require source-global field names')
        if len(items) > 1 and (item.timepoint is None or item.timepoint != first.timepoint
                               or item.input_phase != first.input_phase):
            raise ValueError('multiple blocks require the same explicit timepoint and phase')
        sample = (item.source_id, item.block.sample_id)
        if sample in seen_samples:
            raise ValueError('duplicate source/sample ID')
        seen_samples.add(sample)
        # Same physical unit may be represented in different modalities, but not
        # counted twice within a modality/source. IDs must be source-global.
        units = {(item.source_id, item.block.modality, uid) for uid in item.unit_ids}
        if seen_units & units:
            raise ValueError('duplicate observation IDs across blocks')
        seen_units.update(units)
    bags, typed, lr, spatial = [], [], [], []
    for item in sorted(items, key=lambda i: (i.source_id, i.block.sample_id)):
        chunks = _bag_indices(item, bag_size=bag_size, n_bags=n_bags, seed=seed,
                              preserve_fields=research and item.block.pos is not None)
        for bag_index, indices in enumerate(chunks):
            b = _slice(item, indices, bag_index)
            b.metadata.update(feature_index_scope='frozen_train_registry',
                              registry_sha256=registry.sha256,
                              registry_n_features=registry.n_features,
                              selected_canonical_keys=[registry.keys[i] for i in b.feature_ids.detach().cpu().tolist()],
                              bridge_transport_modality=b.modality)
            bags.append(b)
            spatial.append(b.pos is not None and b.group_ids is not None)
            typed.append(item.typed_labels_available and b.pi_prior is not None and bool(b.pi_valid.any()))
            lr_mask = None if b.lr_valid is None else b.lr_valid.reshape(b.n_obs, -1).any(dim=1)
            lr.append(typed[-1] and spatial[-1] and b.lr_prior is not None
                      and bool((lr_mask & b.pi_valid).any()))
    report = {'bag_count': len(bags), 'row_counts': [b.n_obs for b in bags],
              'spatial_input_available': spatial, 'typed_input_available': typed,
              'lr_input_available': lr, 'trained_capability': False,
              'note': 'Input availability only; no training, label inference, pairing or clinical validation performed.'}
    report['research_task_declared'] = research
    if research:
        report.update(task=task, sampling=['intact_input_group' if s else 'nonspatial_sample' for s in spatial])
    return PatientBags(first.patient_id, first.split, tuple(bags), report)
