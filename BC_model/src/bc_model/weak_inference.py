"""Validation-only patient weak-C inference, without data access or fitting.

The caller supplies preloaded, baseline, label-free validation observations and
an authentic checkpoint coverage ledger. Declarations and ledger integrity are
not independently proven. Test/external/hospital evaluation remains out of scope.
"""
from __future__ import annotations

from .joint_inference import _validate, _inference
from .joint_training import _weak_key
from .weak_joint_model import WeakJointBCModel


def predict_weak_validation_patient(model, observations, *, coverage, endpoint_name):
    """Return a probability only for an actually covered source/unit/endpoint.

    Both training labels must have been consumed for this exact coverage key.
    No hidden optimizer, standardization, threshold or calibration occurs.
    The model is restored to its original per-module modes and RNG afterward.
    """
    if not isinstance(model, WeakJointBCModel):
        raise TypeError('expected WeakJointBCModel')
    if not isinstance(endpoint_name, str) or not endpoint_name.strip() or endpoint_name != endpoint_name.strip():
        raise ValueError('endpoint_name must be explicitly supplied')
    if not isinstance(observations, list) or not observations:
        raise ValueError('validation observations must be a nonempty list')
    for obs in observations:
        if not isinstance(obs, dict) or obs.get('split') != 'validation':
            raise PermissionError('weak inference only accepts explicit validation observations')
        source = str(obs.get('source_id', '')).casefold()
        if 'tnbc_hospital_40' in source or 'hospital_tnbc_40' in source:
            raise PermissionError('hospital source is sealed')
    # Existing contract rejects targets/labels and requires baseline, exact
    # frozen registry, same patient, CPU finite values and configured vocabularies.
    _validate(model, observations, coverage)
    source = observations[0]['source_id']
    if any(obs['source_id'] != source for obs in observations):
        raise ValueError('weak C bag must not mix sources')
    if len({(obs['modality'], obs['unit']) for obs in observations}) != 1:
        raise ValueError('weak C bag must use one modality and unit')
    if len({obs.get('isolation_key') for obs in observations}) != 1 or not observations[0].get('isolation_key'):
        raise ValueError('weak C bag must have one known isolation key')
    key = (source, endpoint_name)
    if key not in model.weak_supervisor.endpoint_keys:
        raise ValueError('source/endpoint is not registered in weak model')
    coverage_key = _weak_key({'source_id': source, 'endpoint_name': endpoint_name}, observations[0])
    entry = coverage['C'].get(coverage_key, {})
    counts = entry.get('train_label_exposure_counts', {})
    if (type(coverage.get('successful_optimizer_steps')) is not int or coverage['successful_optimizer_steps'] <= 0
            or type(entry.get('updates')) is not int or entry['updates'] <= 0
            or entry.get('stage') != 'weak_baseline'
            or entry.get('endpoint_name') != endpoint_name
            or not all(type(counts.get(label)) is int and counts[label] > 0 for label in ('0', '1'))):
        return {'status': 'unavailable', 'reason': 'both training classes not consumed for exact source/endpoint/modality/unit',
                'source_id': source, 'endpoint_name': endpoint_name, 'coverage_key': coverage_key}
    with _inference(model):
        out = model.weak_forward([obs['block'] for obs in observations], source=source, endpoint=endpoint_name)
        value = float(out['logit'].sigmoid())
    return {'status': 'available', 'source_id': source, 'endpoint_name': endpoint_name,
            'patient_id': out['patient_id'], 'sample_ids': list(out['sample_ids']),
            'coverage_key': coverage_key, 'probability': value, 'calibrated': False,
            'semantics': 'research-only uncalibrated probability; not clinical advice'}
