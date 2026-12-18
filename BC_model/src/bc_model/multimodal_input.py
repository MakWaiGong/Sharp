"""Pure, source-independent multimodal input contract; no file IO or fitting.

The caller supplies already parsed values and explicit provenance. Nothing in this
module establishes biological identity, patient linkage, split membership, or a
valid spatial graph. See docs/MULTIMODAL_INPUT_IMPLEMENTATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import json
import math
import numbers

import torch
import numpy as np

from .feature_registry import FeatureRegistry, _validate_key
from .schemas import ObservationBlock

_REASONS = frozenset({'observed', 'unknown', 'not_assayed', 'missing_value', 'qc_failed'})
_UNITS = frozenset({'spot', 'cell', 'aoi', 'roi', 'fov'})
_NAMESPACES = {'rna': 'RNA', 'probe': 'PROBE', 'protein': 'PROTEIN'}


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{name} must be a nonempty, explicitly supplied string')
    return value


@dataclass(frozen=True)
class Feature:
    """Exact frozen-registry key and source identity; mappings are annotations only."""
    key: str
    original_id: str
    channel_kind: str = 'biological'
    gene_ids: tuple[str, ...] = ()

    def __post_init__(self):
        _validate_key(self.key)
        _text(self.original_id, 'original feature id')
        if self.channel_kind not in ('biological', 'control', 'unknown'):
            raise ValueError('channel_kind must be biological, control or unknown')
        if not isinstance(self.gene_ids, tuple):
            raise ValueError('gene_ids must be a tuple of exact identifiers')
        for v in self.gene_ids:
            _text(v, 'gene id')


@dataclass(frozen=True)
class MultimodalInput:
    source_id: str
    source_file: str
    transform_version: str
    modality: str
    unit: str
    scale: str
    record_ids: tuple[str, ...]
    features: tuple[Feature, ...]
    values: tuple[tuple[Optional[float], ...], ...]
    reasons: tuple[tuple[str, ...], ...]
    record_present: tuple[tuple[bool, ...], ...]
    coordinates: Optional[tuple[tuple[float, float], ...]] = None
    coordinate_unit: Optional[str] = None
    spatial_groups: Optional[tuple[str, ...]] = None
    patient_id: Optional[str] = None
    timepoint: Optional[str] = None
    reason_details: Optional[tuple[tuple[Optional[str], ...], ...]] = None
    input_phase: str = 'unknown'

    @property
    def feature_mask(self):
        return tuple(tuple(self.record_present[i][j] and reason == 'observed'
                           and self.features[j].channel_kind == 'biological'
                           for j, reason in enumerate(row))
                     for i, row in enumerate(self.reasons))

    @property
    def spatial_ready(self):
        return self.coordinates is not None and self.spatial_groups is not None

    def to_dict(self):
        """Return JSON-safe data, including raw values and all masks/reasons."""
        return {'version': 1, 'source_id': self.source_id, 'source_file': self.source_file,
                'transform_version': self.transform_version, 'modality': self.modality,
                'unit': self.unit, 'scale': self.scale, 'record_ids': list(self.record_ids),
                'features': [{'key': f.key, 'original_id': f.original_id,
                              'channel_kind': f.channel_kind, 'gene_ids': list(f.gene_ids)} for f in self.features],
                'values': [list(r) for r in self.values], 'reasons': [list(r) for r in self.reasons],
                'record_present': [list(r) for r in self.record_present],
                'coordinates': None if self.coordinates is None else [list(r) for r in self.coordinates],
                'coordinate_unit': self.coordinate_unit,
                'spatial_groups': None if self.spatial_groups is None else list(self.spatial_groups),
                'patient_id': self.patient_id, 'timepoint': self.timepoint,
                'reason_details': None if self.reason_details is None else [list(r) for r in self.reason_details],
                'input_phase': self.input_phase}

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, text):
        def reject(s):
            raise ValueError('nonfinite JSON: ' + s)
        data = json.loads(text, parse_constant=reject)
        if not isinstance(data, dict) or data.pop('version', None) != 1:
            raise ValueError('unsupported input version')
        data['features'] = [Feature(key=f['key'], original_id=f['original_id'],
                                    channel_kind=f['channel_kind'], gene_ids=tuple(f['gene_ids']))
                            for f in data['features']]
        return prepare_input(**data)


def prepare_input(*, source_id: str, source_file: str, transform_version: str,
                  modality: str, unit: str, scale: str, record_ids: Sequence[str],
                  features: Sequence[Feature], values: Sequence[Sequence[Optional[float]]],
                  reasons: Sequence[Sequence[str]], record_present: Sequence[Sequence[bool]],
                  coordinates=None, coordinate_unit=None, spatial_groups=None,
                  patient_id=None, timepoint=None, reason_details=None, input_phase='unknown') -> MultimodalInput:
    """Adapt a parsed N×F matrix without IO, statistics, imputation or alignment.

    Each cell explicitly declares record existence and reason. An absent record
    requires value None; reason may preserve an explicitly evidenced absence type.
    Observed requires a present record and a finite numeric value.
    Other reasons may retain finite raw values (e.g. QC failures).
    """
    for name, value in [('source_id', source_id), ('source_file', source_file),
                        ('transform_version', transform_version), ('scale', scale)]:
        _text(value, name)
    if modality not in _NAMESPACES or unit not in _UNITS:
        raise ValueError('unsupported modality or observation unit')
    if input_phase not in ('baseline', 'on_treatment', 'post', 'unknown'):
        raise ValueError('input_phase must be baseline, on_treatment, post or unknown')
    if patient_id is not None: _text(patient_id, 'patient_id')
    if timepoint is not None: _text(timepoint, 'timepoint')
    records, fs = tuple(record_ids), tuple(features)
    if not records or len(set(records)) != len(records):
        raise ValueError('record_ids must be nonempty and unique')
    for r in records: _text(r, 'record_id')
    if not fs or any(not isinstance(f, Feature) for f in fs):
        raise ValueError('features must be a nonempty Feature sequence')
    if len({f.key for f in fs}) != len(fs):
        raise ValueError('duplicate feature keys')
    if any(not f.key.startswith(_NAMESPACES[modality] + ':') for f in fs):
        raise ValueError('feature namespace does not match modality')
    if modality == 'rna' and any(f.channel_kind != 'biological' for f in fs):
        raise ValueError('RNA gene features cannot be declared probe/protein controls')
    n, p = len(records), len(fs)
    def matrix(v, name):
        rows = tuple(tuple(r) for r in v)
        if len(rows) != n or any(len(r) != p for r in rows):
            raise ValueError(f'{name} must have shape [N,F]')
        return rows
    vals, why, present = matrix(values, 'values'), matrix(reasons, 'reasons'), matrix(record_present, 'record_present')
    details = None if reason_details is None else matrix(reason_details, 'reason_details')
    if details is not None and any(v is not None and not isinstance(v, str) for row in details for v in row):
        raise ValueError('reason_details must contain strings or None')
    if any(not isinstance(v, (bool, np.bool_)) for row in present for v in row):
        raise ValueError('record_present must contain booleans')
    present = tuple(tuple(bool(v) for v in row) for row in present)
    for i in range(n):
        for j in range(p):
            v, reason, seen = vals[i][j], why[i][j], present[i][j]
            if type(seen) is not bool or reason not in _REASONS:
                raise ValueError('invalid record_present or reason')
            if v is not None and (isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v))):
                raise ValueError('values must be finite numbers or None')
            if reason == 'observed' and (not seen or v is None):
                raise ValueError('observed requires a present finite value')
            if not seen and v is not None:
                raise ValueError('absent record cannot have a value')
    coords = None
    if coordinates is not None:
        coords = tuple(tuple(row) for row in coordinates)
        if len(coords) != n or any(len(row) != 2 for row in coords):
            raise ValueError('coordinates must have shape [N,2]')
        if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)) for row in coords for v in row):
            raise ValueError('coordinates must be finite')
    if coordinate_unit is not None:
        _text(coordinate_unit, 'coordinate_unit')
        if coords is None: raise ValueError('coordinate_unit requires coordinates')
    groups = None if spatial_groups is None else tuple(spatial_groups)
    if groups is not None:
        if len(groups) != n: raise ValueError('spatial_groups must have length N')
        for group in groups: _text(group, 'spatial group')
    # Convert numeric scalars for portable JSON without changing their values.
    vals = tuple(tuple(None if v is None else int(v) if isinstance(v, numbers.Integral) else float(v) for v in row) for row in vals)
    if coords is not None: coords = tuple(tuple(float(v) for v in row) for row in coords)
    return MultimodalInput(source_id, source_file, transform_version, modality, unit, scale,
                           records, fs, vals, why, present, coords, coordinate_unit, groups, patient_id, timepoint, details, input_phase)


def to_observation_block(data: MultimodalInput, registry: FeatureRegistry, *, sample_id: str,
                         assay_id: int, unit_id: int, dtype=torch.float64):
    """Return a validated block, or None when no rows have usable measurements.

    Probe blocks preserve their probe modality and require an opt-in
    probe-capable model; legacy BCModel rejects them. Missing-value placeholders
    are transport-only; original values remain in metadata and masks are mandatory.
    """
    if not isinstance(data, MultimodalInput) or not isinstance(registry, FeatureRegistry):
        raise TypeError('expected MultimodalInput and frozen FeatureRegistry')
    _text(sample_id, 'sample_id')
    if dtype not in (torch.float32, torch.float64):
        raise ValueError('dtype must be torch.float32 or torch.float64')
    # Revalidate even if a caller constructed the frozen dataclass directly.
    data = MultimodalInput.from_json(data.to_json())
    if any(isinstance(v, int) and abs(v) > 2**53 for row in data.values for v in row if v is not None):
        raise ValueError('integer cannot be represented exactly in bridge float64')
    ids = registry.encode([f.key for f in data.features])
    mask = data.feature_mask
    keep = [i for i, row in enumerate(mask) if any(row)]
    if not keep: return None
    # Nonfinite placeholders are deliberately avoided, since downstream code may
    # multiply rather than index masks; raw values are preserved separately.
    x = torch.tensor([[data.values[i][j] if data.values[i][j] is not None else 0.0 for j in range(len(ids))] for i in keep], dtype=dtype)
    if not torch.isfinite(x).all():
        raise ValueError('values overflow requested bridge dtype')
    fm = torch.tensor([mask[i] for i in keep], dtype=torch.bool)
    pos, group_ids = None, None
    group_map = None
    if data.spatial_ready:
        pos = torch.tensor([data.coordinates[i] for i in keep], dtype=dtype)
        groups = [data.spatial_groups[i] for i in keep]
        group_map = list(dict.fromkeys(groups))
        group_ids = torch.tensor([group_map.index(g) for g in groups], dtype=torch.long)
    metadata = {'multimodal_input_v1': data.to_dict(), 'retained_row_indices': keep,
                'input_phase': data.input_phase, 'spatial_unit': data.unit,
                'feature_index_scope': 'frozen_train_registry',
                'registry_sha256': registry.sha256, 'registry_n_features': registry.n_features,
                'selected_canonical_keys': [f.key for f in data.features], 'spatial_group_labels': group_map,
                'bridge_transport_modality': data.modality}
    return ObservationBlock(x=x, feature_ids=torch.tensor(ids, dtype=torch.long), feature_mask=fm,
                            pos=pos, group_ids=group_ids, sample_id=sample_id,
                            patient_id=data.patient_id, assay_id=assay_id, unit_id=unit_id,
                            modality=data.modality,
                            metadata=metadata).validate()
