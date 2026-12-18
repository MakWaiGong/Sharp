"""Bounded adapters for already-loaded public research data; never opens files.

Authorization inputs are caller assertions, not identity verification. Do not
load clinical/test data before independent eligibility and identity review.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from typing import Sequence

import numpy as np
from scipy import sparse

from .multimodal_input import Feature, MultimodalInput, prepare_input

# A hard ceiling in addition to a mandatory caller-supplied budget. Python
# tuples/objects have substantially more overhead than the numeric matrix.
HARD_MAX_CELLS = 100_000


@dataclass(frozen=True)
class PreparedBatch:
    data: MultimodalInput
    sample_id: str
    split: str
    qc: dict
    isolation_key: str | None = None


def _text(v, name):
    if not isinstance(v, str) or not v or v != v.strip():
        raise ValueError(f'{name} must be an explicit nonempty string')
    return v


def _indices(indices, size, name):
    if not isinstance(indices, (list, tuple, np.ndarray)) or len(indices) == 0:
        raise ValueError(f'{name} must be an explicit nonempty index sequence')
    result = []
    for i in indices:
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or not 0 <= i < size:
            raise ValueError(f'{name} contains invalid index')
        result.append(int(i))
    if len(set(result)) != len(result):
        raise ValueError(f'{name} contains duplicate indices')
    return tuple(result)


def _validate(*, shape, row_indices, feature_indices, max_cells, source_id,
              source_file, transform_version, sample_id, patient_id, timepoint,
              input_phase, scale, split, approved_sources, approved_patients,
              record_ids, row_samples, row_patients, row_timepoints, features,
              isolation_key=None, approved_isolation_keys=None):
    # Validate caller declarations before accessing matrix values; the caller's
    # assertion is not independent authorization or proof of patient identity.
    for name, val in [('source_id', source_id), ('source_file', source_file),
                      ('transform_version', transform_version), ('sample_id', sample_id),
                      ('scale', scale)]:
        _text(val, name)
    if any(v in (source_id + '/' + source_file).replace('\\\\', '/').lower()
           for v in ('tnbc_hospital_40', 'hospital_tnbc_40')):
        raise PermissionError('hospital source is sealed')
    if patient_id is not None:
        _text(patient_id, 'patient_id')
        if patient_id.casefold() in ('unknown', 'none', 'nan', 'na', 'patient'):
            raise ValueError('unknown patient must use None and an approved isolation key')
    if timepoint is not None:
        _text(timepoint, 'timepoint')
    if split != 'train':
        raise ValueError('only an explicitly preapproved train split is accepted')
    if input_phase not in ('baseline', 'on_treatment', 'post', 'unknown'):
        raise ValueError('invalid input_phase')
    if isinstance(approved_sources, str) or isinstance(approved_patients, str) or isinstance(approved_isolation_keys, str):
        raise ValueError('approved lists must be collections, not strings')
    if source_id not in approved_sources:
        raise ValueError('source not in approved list')
    if patient_id is None:
        _text(isolation_key, 'isolation_key')
        if approved_isolation_keys is None or isolation_key not in approved_isolation_keys:
            raise ValueError('unknown patient requires an approved isolation key')
    elif approved_patients is None or patient_id not in approved_patients:
        raise ValueError('patient not in approved list')
    if len(shape) != 2:
        raise ValueError('matrix must be two-dimensional')
    if isinstance(max_cells, bool) or not isinstance(max_cells, Integral) or not 0 < max_cells <= HARD_MAX_CELLS:
        raise ValueError('max_cells must be positive and no larger than HARD_MAX_CELLS')
    if not isinstance(row_indices, (list, tuple, np.ndarray)) or not isinstance(feature_indices, (list, tuple, np.ndarray)):
        raise ValueError('indices must be explicit index sequences')
    if len(row_indices) * len(feature_indices) > max_cells:
        raise ValueError('selected matrix exceeds max_cells')
    ri = _indices(row_indices, shape[0], 'row_indices')
    fi = _indices(feature_indices, shape[1], 'feature_indices')
    for name, seq in [('record_ids', record_ids), ('row_samples', row_samples),
                      ('row_patients', row_patients), ('row_timepoints', row_timepoints)]:
        if len(seq) != shape[0]:
            raise ValueError(f'{name} length must match matrix rows')
    if len(features) != shape[1]:
        raise ValueError('features length must match matrix columns')
    ids = tuple(record_ids[i] for i in ri)
    if any(not isinstance(x, str) or not x or x != x.strip() for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('selected record IDs must be nonempty and unique')
    for i in ri:
        if row_samples[i] != sample_id or row_patients[i] != patient_id or row_timepoints[i] != timepoint:
            raise ValueError('selected rows must belong to the declared sample, patient and timepoint')
    fs = tuple(features[j] for j in fi)
    if any(not isinstance(f, Feature) for f in fs) or len({f.key for f in fs}) != len(fs):
        raise ValueError('selected features must be unique Feature objects')
    return ri, fi, ids, fs


def _shape(matrix, shape, name):
    if getattr(matrix, 'shape', None) != shape:
        raise ValueError(f'{name} must match values shape')


def _finish(*, vals, present, reasons, details, ri, fi, ids, fs, source_id,
            source_file, transform_version, sample_id, patient_id, timepoint,
            input_phase, scale, split, modality, unit, isolation_key):
    data = prepare_input(source_id=source_id, source_file=source_file,
                         transform_version=transform_version, modality=modality,
                         unit=unit, scale=scale, record_ids=ids, features=fs,
                         values=vals, reasons=reasons, record_present=present,
                         reason_details=details, patient_id=patient_id,
                         timepoint=timepoint, input_phase=input_phase)
    counts = Counter(reason for row in data.reasons for reason in row)
    qc = {'selected_rows': len(ri), 'selected_features': len(fi),
          'selected_cells': len(ri) * len(fi),
          'records_present': sum(sum(row) for row in data.record_present),
          'usable_cells': sum(sum(row) for row in data.feature_mask),
          'reason_counts': dict(sorted(counts.items())),
          'channel_counts': dict(sorted(Counter(f.channel_kind for f in fs).items()))}
    return PreparedBatch(data=data, sample_id=sample_id, split=split, qc=qc,
                         isolation_key=isolation_key)


def _adapt(values, record_present, *, modality, sparse_counts, reasons=None,
           reason_details=None, unit, source_id, source_file, transform_version,
           sample_id, patient_id, timepoint, input_phase, scale, split,
           approved_sources, approved_patients, record_ids, row_samples,
           row_patients, row_timepoints, features, row_indices, feature_indices,
           max_cells, isolation_key=None, approved_isolation_keys=None):
    shape = getattr(values, 'shape', None)
    if shape is None:
        raise ValueError('values must be an already-parsed two-dimensional array')
    ri, fi, ids, fs = _validate(shape=shape, row_indices=row_indices,
        feature_indices=feature_indices, max_cells=max_cells, source_id=source_id,
        source_file=source_file, transform_version=transform_version, sample_id=sample_id,
        patient_id=patient_id, timepoint=timepoint, input_phase=input_phase, scale=scale,
        split=split, approved_sources=approved_sources, approved_patients=approved_patients,
        record_ids=record_ids, row_samples=row_samples, row_patients=row_patients,
        row_timepoints=row_timepoints, features=features,
        isolation_key=isolation_key, approved_isolation_keys=approved_isolation_keys)
    if sparse_counts:
        if not sparse.isspmatrix_csr(values):
            raise ValueError('counts must be scipy CSR matrix')
        if not values.has_canonical_format:
            raise ValueError('counts CSR must not contain duplicate indices')
    elif not isinstance(values, np.ndarray) or values.ndim != 2:
        raise ValueError('values must be a parsed numpy 2D array')
    _shape(record_present, shape, 'record_present')
    if sparse.issparse(record_present):
        if not sparse.isspmatrix_csr(record_present) or not record_present.has_canonical_format:
            raise ValueError('sparse record_present must be canonical CSR')
    elif not isinstance(record_present, np.ndarray):
        raise ValueError('record_present must be a numpy array or CSR matrix')
    if record_present.dtype != np.dtype(bool):
        raise ValueError('record_present must have boolean dtype')
    for matrix, name in [(reasons, 'reasons'), (reason_details, 'reason_details')]:
        if matrix is not None:
            if not isinstance(matrix, np.ndarray):
                raise ValueError(f'{name} must be a parsed numpy array')
            _shape(matrix, shape, name)
    vals, present, why, details = [], [], [], []
    for i in ri:
        vr, pr, rr, dr = [], [], [], []
        for j in fi:
            seen = bool(record_present[i, j])
            raw = values[i, j]
            # CSR implicit zero is meaningful only when a record is present.
            if not seen:
                if sparse_counts and raw != 0:
                    raise ValueError('nonzero count at absent record')
                if not sparse_counts and raw is not None:
                    raise ValueError('absent record must have value None')
                raw = None
            reason = reasons[i, j] if reasons is not None else ('observed' if seen and raw is not None else 'unknown')
            vr.append(raw); pr.append(seen); rr.append(reason)
            dr.append(None if reason_details is None else reason_details[i, j])
        vals.append(vr); present.append(pr); why.append(rr); details.append(dr)
    return _finish(vals=vals, present=present, reasons=why, details=details if reason_details is not None else None,
        ri=ri, fi=fi, ids=ids, fs=fs, source_id=source_id, source_file=source_file,
        transform_version=transform_version, sample_id=sample_id, patient_id=patient_id,
        timepoint=timepoint, input_phase=input_phase, scale=scale, split=split,
        modality=modality, unit=unit, isolation_key=isolation_key)


def from_gse338696_csr(counts, record_present, **kwargs):
    """Adapt a selected row-by-probe CSR counts matrix and explicit presence mask."""
    return _adapt(counts, record_present, modality='probe', sparse_counts=True, **kwargs)


def from_tonic_protein(values, record_present, **kwargs):
    """Adapt already-parsed row-by-protein summaries (not a patient-level unit)."""
    return _adapt(values, record_present, modality='protein', sparse_counts=False, **kwargs)


def from_smart_matrix(values, record_present, *, modality, **kwargs):
    """Adapt a bounded already-parsed SMART dense block with explicit modality."""
    if modality not in ('rna', 'probe'):
        raise ValueError('SMART expression requires probe or explicitly mapped RNA modality')
    return _adapt(values, record_present, modality=modality, sparse_counts=False, **kwargs)
