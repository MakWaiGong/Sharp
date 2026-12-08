"""Fail-closed, declarative regimen/response baseline coverage inspection.

This is a pure preflight over records the caller says actually participated in
training, not a training gate or evidence of participation, provenance, clinical
truth, or biological performance. The caller must externally audit those claims,
canonical IDs, assay/unit vocabularies, coordinates and split identities. No
baseline comparison is performed. Audit results contain potentially identifying IDs.
"""
from collections import defaultdict

import torch

from .drug_encoding import normalize_regimen, regimen_key, regimen_declaration_key
from .schemas import ModelConfig, ObservationBlock
from .virtual_data import VirtualRecord, _id


def check_regimen_response_coverage(train_records, validation_records, *, config, staig_feature_names):
    """Check measured-feature coverage under regimen, endpoint and platform.

    Both arguments must be the actual complete patient-group records for the
    respective split. ``staig_feature_names`` is the actual ordered adapter feature
    vocabulary. Only patient response is supported, including no ECM input.
    Raises ValueError on any unsupported, inconsistent or uncovered declaration.
    Returns candidate auditable matching keys and declared patient IDs/counts.
    A controlled training loop must independently establish successful patient:response
    gradient updates for every corresponding patient before calling these trained
    coverage. This function does not attest that any update occurred.
    """
    if not isinstance(config, ModelConfig):
        raise TypeError('config must be ModelConfig')
    config.validate()
    if not isinstance(staig_feature_names, (tuple, list)) or not staig_feature_names:
        raise ValueError('explicit nonempty STAIG feature names are required')
    names = tuple(_id(k, 'STAIG feature') for k in staig_feature_names)
    if len(set(names)) != len(names):
        raise ValueError('duplicate STAIG features')
    by_id, by_key = {}, {}
    samples = set()
    endpoint_vocab = None

    def records_by_patient(records, split):
        nonlocal endpoint_vocab
        records = list(records)
        if not records:
            raise ValueError(split + ' records must not be empty')
        groups = defaultdict(list)
        for r in records:
            if not isinstance(r, VirtualRecord) or not isinstance(r.baseline, ObservationBlock):
                raise TypeError('expected VirtualRecord with ObservationBlock')
            b = r.baseline
            if r.split != split:
                raise ValueError('record split mismatch')
            _id(r.patient_id, 'patient ID'); _id(r.sample_id, 'sample ID'); _id(r.dataset_id, 'dataset ID')
            if (r.patient_id != b.patient_id or r.sample_id != b.sample_id or r.sample_id in samples):
                raise ValueError('sample/patient identity mismatch or repeated sample ID')
            samples.add(r.sample_id)
            if r.followup is not None or r.ecm is not None or r.ecm_followup is not None or r.survival is not None:
                raise ValueError('only response supervision without followup, ECM or survival is supported')
            if type(r.response) not in (int, float) or r.response not in (0, 1):
                raise ValueError('every patient requires a complete binary response')
            if b.targets or b.target_masks:
                raise ValueError('other baseline targets are unsupported')
            b.validate(config)
            if b.transition_mode != 'regimen' or b.condition_id != -1:
                raise ValueError('only regimen mode is supported')
            norm = normalize_regimen(b.regimen, config, require_complete=True)
            meta = b.metadata
            if not isinstance(meta, dict) or meta.get('input_phase') != 'baseline':
                raise ValueError('explicit baseline phase is required')
            unit = meta.get('spatial_unit')
            if unit not in ('cell', 'spot'):
                raise ValueError('explicit cell/spot unit is required')
            vocab = meta.get('response_endpoint_names')
            if not isinstance(vocab, (list, tuple)) or len(vocab) != config.n_response_endpoints:
                raise ValueError('explicit complete response endpoint vocabulary is required')
            vocab = tuple(_id(x, 'response endpoint') for x in vocab)
            if len(set(vocab)) != len(vocab) or (endpoint_vocab is not None and vocab != endpoint_vocab):
                raise ValueError('inconsistent response endpoint vocabulary')
            endpoint_vocab = vocab
            if type(b.endpoint_id) is not int or not 0 <= b.endpoint_id < len(vocab):
                raise ValueError('invalid response endpoint')
            if type(b.assay_id) is not int or type(b.unit_id) is not int:
                raise ValueError('invalid assay/unit ID')
            keys = meta.get('selected_canonical_keys')
            if not isinstance(keys, (list, tuple)) or len(keys) != b.n_features:
                raise ValueError('canonical keys must identify all baseline columns')
            keys = tuple(_id(k, 'canonical feature') for k in keys)
            if len(set(keys)) != len(keys):
                raise ValueError('duplicate canonical features')
            for k, i in zip(keys, b.feature_ids.tolist()):
                if (i in by_id and by_id[i] != k) or (k in by_key and by_key[k] != i):
                    raise ValueError('inconsistent canonical feature mapping')
                by_id[i] = k; by_key[k] = i
            measured = {k for k, m in zip(keys, b.expanded_feature_mask.any(dim=0).tolist()) if m}
            spatial = set()
            layer = None
            if b.pos is not None:
                layer = _id(meta.get('staig_input_layer'), 'STAIG input layer')
                ids = meta.get('unit_ids')
                if (not isinstance(ids, (list, tuple)) or len(ids) != b.n_obs
                        or len(set(_id(x, 'unit ID') for x in ids)) != len(ids)):
                    raise ValueError('spatial unit IDs must be unique and complete')
                if any(k not in keys for k in names):
                    raise ValueError('missing STAIG feature')
                columns = [keys.index(k) for k in names]
                if not bool(b.expanded_feature_mask[:, columns].all()):
                    raise ValueError('STAIG features must be observed in every row')
                spatial = set(names)
            platform = (b.modality, b.assay_id, b.unit_id, unit)
            joint = (regimen_key(norm), (b.endpoint_id, vocab[b.endpoint_id]))
            groups[r.patient_id].append((r, joint, regimen_declaration_key(norm), platform, measured, spatial, layer))
        for patient, group in groups.items():
            first = group[0]
            for row in group[1:]:
                if (row[0].dataset_id != first[0].dataset_id or row[0].response != first[0].response
                        or row[1] != first[1] or row[2] != first[2]):
                    raise ValueError('inconsistent patient group response, endpoint, regimen or dataset')
        return groups

    train = records_by_patient(train_records, 'train')
    validation = records_by_patient(validation_records, 'validation')
    if set(train) & set(validation):
        raise ValueError('train and validation patients overlap')
    coverage = defaultdict(set)
    for patient, rows in train.items():
        for _, joint, _, platform, measured, spatial, layer in rows:
            for feature in measured:
                coverage[(joint, platform, 'baseline', feature, None)].add(patient)
            for feature in spatial:
                coverage[(joint, platform, 'staig', feature, layer)].add(patient)
    checks = []
    for patient in sorted(validation):
        for r, joint, _, platform, measured, spatial, layer in validation[patient]:
            for kind, features, feature_layer in (('baseline', measured, None), ('staig', spatial, layer)):
                for feature in sorted(features):
                    key = (joint, platform, kind, feature, feature_layer)
                    patients = sorted(coverage.get(key, ()))
                    if not patients:
                        raise ValueError('uncovered validation key: ' + repr(key))
                    checks.append({'patient_id': patient, 'sample_id': r.sample_id,
                                   'regimen_key': joint[0], 'response_endpoint': joint[1],
                                   'platform': platform, 'kind': kind, 'feature': feature,
                                   'staig_input_layer': feature_layer,
                                   'training_patient_count': len(patients), 'training_patient_ids': patients})
    return {'status': 'candidate_only_no_training_verified',
            'training_patient_count': len(train), 'validation_patient_count': len(validation),
            'checks': checks, 'disclaimer': 'Counts are declarations only. A controlled training loop must independently verify successful patient:response gradient updates for each patient before asserting training coverage. Provenance is not verified; no biological performance or baseline comparison is asserted.'}
