"""Fail-closed entry point for a patient-split STAIG research experiment.

This entry point cannot yet establish condition-, endpoint-, input platform/feature-,
pi/LR/u-, target feature-, or ECM-channel-level training coverage. Consequently it
must not run validation or report a successful experiment for any task. In
particular a shared active-task name does not establish coverage. Drug-vocabulary
models additionally lack a trustworthy authorization binding at this entry point.
This module does not implement a CLI, data loading, preprocessing fitting, or any
baseline comparison. Inputs and declared identifiers are not verified provenance;
none of these research components are intended for clinical use.
"""
from __future__ import annotations

import hashlib

from .staig_preprocessing import STAIGPreprocessor, _canonical, _hash_id


def _groups(records, split):
    groups = {}
    for record in records:
        patient = record.patient_id
        if not isinstance(patient, str) or not patient.strip():
            raise ValueError(f'{split} patient ID must be a nonempty string')
        groups.setdefault(patient, []).append(record)
    if not groups:
        raise ValueError(f'{split} patients must not be empty')
    return groups


def run_staig_experiment(model, adapter, preprocessor, train_records, validation_records,
                         optimizer, *, output_dir, seed, epochs, architecture_id,
                         endpoint_keys=(), time_edges=None):
    """Reject unsupported validation before model, RNG, or filesystem mutation.

    An externally fitted training-only preprocessor is mandatory; its group hashes
    are checked even if no coordinates are present, but cannot establish the true
    source or absence of leakage. The loop is intentionally disabled until actual
    supervised coverage and all applicable input contracts can be established.
    No checkpoint or success report is produced. No baseline is compared.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if type(epochs) is not int or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    if not isinstance(architecture_id, str) or not architecture_id.strip():
        raise ValueError('architecture_id is required')
    if model.config.drug_vocabulary_names is not None:
        raise ValueError('drug-regimen validation is not supported: task and feature coverage is not regimen-gated')
    train, validation = _groups(train_records, 'train'), _groups(validation_records, 'validation')
    if set(train) & set(validation):
        raise ValueError('train and validation patients overlap')
    if not isinstance(preprocessor, STAIGPreprocessor):
        raise TypeError('externally training-fitted STAIGPreprocessor required')
    payload = preprocessor._validate_payload(preprocessor._payload)
    if (hashlib.sha256(_canonical(payload)).hexdigest() != preprocessor.preprocessing_id
            or tuple(payload['feature_names']) != preprocessor.feature_names
            or payload['layer'] != preprocessor.layer):
        raise ValueError('preprocessor state was modified')
    fitted = set(payload['training_group_hashes'])
    train_hashes = {_hash_id(p, 'group') for p in train}
    validation_hashes = {_hash_id(p, 'group') for p in validation}
    if not fitted <= train_hashes or fitted & validation_hashes:
        raise ValueError('preprocessor fitted groups must belong only to train patients')
    if preprocessor.preprocessing_id != adapter.preprocessing_id or preprocessor.feature_names != adapter.feature_names:
        raise ValueError('STAIG preprocessing contract mismatch')
    raise ValueError('validation disabled: task, condition, endpoint, input and target coverage cannot be established')
