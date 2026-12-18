"""Relocation changes paths, not data identity, model semantics or permissions."""
import copy
import json
from pathlib import Path

import pytest
import torch

from bc_model import artifact_paths as ap
from bc_model.joint_data import prepare_development_data, read_json, split_records, digest
from bc_model.joint_model import JointBCModel
from bc_model.joint_prediction_data import project_public_baselines, load_public_prediction_inputs
from bc_model.joint_split import propose_splits
from test_joint_entrypoint import fixture_manifest


def test_prefix_is_component_bounded_and_lexical(tmp_path):
    old, new = tmp_path / 'old', tmp_path / 'new'
    rules = [{'old_root': str(old), 'new_root': str(new)}]
    assert ap.resolve_artifact_path(old / 'x/a.json', rules=rules) == new / 'x/a.json'
    assert ap.resolve_artifact_path(tmp_path / 'old_other/x', rules=rules) == tmp_path / 'old_other/x'
    assert not old.exists() and not new.exists()


@pytest.mark.parametrize('mappings', [
    [{'old_root': '/', 'new_root': '/target'}],
    [{'old_root': '/old', 'new_root': '/old'}],
    [{'old_root': '/old', 'new_root': '/old/nested'}],
    [{'old_root': '/old', 'new_root': '/new'}, {'old_root': '/new', 'new_root': '/third'}],
    [{'old_root': '/old', 'new_root': '/new'}, {'old_root': '/old', 'new_root': '/other'}],
    [{'old_root': 'relative', 'new_root': '/new'}],
])
def test_invalid_or_ambiguous_relocations_rejected(mappings):
    with pytest.raises(ValueError):
        ap.validate_relocations({'version': ap.VERSION, 'mappings': mappings})


def test_legacy_frozen_manifest_and_ledger_work_without_old_directory(tmp_path, monkeypatch):
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    manifest_path = fixture_manifest(old / 'source')
    manifest = read_json(manifest_path)
    assignments = propose_splits(split_records(manifest))['base_assignments']
    prepared = prepare_development_data(manifest, assignments)
    model = JointBCModel(prepared['config'], prepared['registry'],
        condition_names=prepared['condition_names'], response_endpoint_names=prepared['endpoint_names'])
    plan = {'bindings': prepared['bindings'], 'model_contract': model.get_extra_state()}
    metadata = {'plan': plan, 'contract_sha256': digest(plan)}
    patient = sorted({o['patient_key'] for o in prepared['validation_data']['observations'] if o['phase'] == 'baseline'})[0]
    descriptor = project_public_baselines(prepared['development_manifest'], assignments, patient)
    frozen_ledger = copy.deepcopy(prepared['access_ledger'])
    expected = next(o['block'].x.clone() for o in prepared['validation_data']['observations']
                    if o['patient_key'] == patient and o['phase'] == 'baseline')
    # These are verified, exclusively owned test fixture paths, not user data.
    assert old.resolve() == old and new.resolve() == new and old.parent == tmp_path and not new.exists()
    old.rename(new)
    monkeypatch.setattr(ap, '_RULES', ap.validate_relocations({'version': ap.VERSION,
        'mappings': [{'old_root': str(old), 'new_root': str(new)}]}))
    assert read_json(manifest_path) == manifest
    loaded = load_public_prediction_inputs(descriptor, model=model, training_metadata=metadata,
        preprocessing=prepared['preprocessing'], assignments=assignments,
        access_ledger=frozen_ledger, patient_key=patient)
    assert torch.equal(loaded['observations'][0]['block'].x, expected)
    assert prepared['access_ledger'] == frozen_ledger
    assert all(Path(row['path']).is_relative_to(new) for row in loaded['access_ledger'])
    assert not old.exists()
    again = prepare_development_data(manifest, assignments)
    assert again['preprocessing'] == prepared['preprocessing']
    assert again['registry'].sha256 == prepared['registry'].sha256
    bad = copy.deepcopy(descriptor)
    bad['observations'][0]['file_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='file_sha256'):
        load_public_prediction_inputs(bad, model=model, training_metadata=metadata,
            preprocessing=prepared['preprocessing'], assignments=assignments,
            access_ledger=frozen_ledger, patient_key=patient)
