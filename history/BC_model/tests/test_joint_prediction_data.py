"""Synthetic temporary-NPZ tests; no real train/test/hospital payload or optimizer."""
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

import bc_model.joint_prediction_data as loader
from bc_model.feature_registry import FeatureRegistry
from bc_model.joint_data import _read_observation, digest
from test_joint_inference import model, bounded_threads


def make_case(tmp_path, model, *, source_ids=False, unknown_feature=False):
    path = tmp_path / 'baseline.npz'
    keys = ['RNA:A', 'RNA:X' if unknown_feature else 'RNA:B', 'RNA:C']
    x = np.asarray([[10., 20., 30.], [12., 23., 34.], [14., 26., 38.],
                    [16., 29., 42.], [18., 32., 46.]], dtype=np.float64)
    mask = np.ones_like(x, dtype=bool)
    mask[0, 1] = False
    arrays = {'x': x, 'feature_keys': np.asarray(keys), 'feature_mask': mask,
        'unit_ids': np.asarray(['u0', 'u1', 'u2', 'u3', 'u4']),
        'pos': np.arange(10, dtype=np.float32).reshape(5, 2), 'group_ids': np.zeros(5, dtype=np.int64)}
    if source_ids:
        arrays['source_feature_keys'] = np.asarray(['original-A', 'original-B-or-X', 'original-C'])
    np.savez(path, **arrays)
    row = {'record_id': 'synthetic-baseline', 'source_id': 'synthetic-public', 'patient_key': 'known-patient',
        'identity_evidence': 'synthetic identity declaration', 'isolation_key': 'patient:known-patient',
        'source_role': 'public', 'sample_id': 'sample-baseline', 'phase': 'baseline', 'modality': 'rna',
        'unit': 'cell', 'path': path.name, 'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'value_transform': 'synthetic_adapter_log1p', 'coordinate_unit': 'micrometre',
        'coordinate_evidence': 'synthetic measured-coordinate fixture', 'split': 'train'}
    assignments = {row['record_id']: 'train', 'metadata-only-withheld-no-payload': 'test'}
    development = {'data_root': str(tmp_path), 'assignments_sha256': digest(assignments),
        'observations': [{**row, 'stratum': 'must-not-copy', 'response': 1,
                          'provenance': {'response': 1, 'private': 'must-not-copy'}}],
        'clinical_endpoints': [{'response': 1}], 'distribution_groups': [{'post_record_ids': ['not-copied']}]}
    manifest = loader.project_public_baselines(development, assignments, 'known-patient')
    frozen = []
    raw = _read_observation(row, tmp_path, max_units=4, max_features=3, ledger=frozen)
    preprocessing = {'version': 'train_feature_standardized_v1', 'keys': list(model.registry.keys),
        'means': [10., 20., 30., 40.], 'scales': [2., 3., 4., 5.],
        'source_transforms': ['synthetic_adapter_log1p'], 'fit_record_ids': ['frozen-synthetic-train-only'],
        'scope': 'fabricated frozen test fixture; no fitting occurs in these tests'}
    plan = {'model_contract': model.get_extra_state(), 'bindings': {
        'registry_sha256': model.registry.sha256, 'assignments_sha256': digest(assignments),
        'preprocessing_sha256': digest(preprocessing), 'payload_access_ledger_sha256': digest(frozen),
        'selected_input_budget': {'max_units_per_record': 4, 'max_features_per_record': 3},
        'assay_kind_ids': [{'modality': 'rna', 'unit': 'cell', 'id': 0}]}}
    return {'input_manifest': manifest, 'model': model,
        'training_metadata': {'plan': plan, 'contract_sha256': digest(plan)},
        'preprocessing': preprocessing, 'assignments': assignments, 'access_ledger': frozen,
        'patient_key': 'known-patient', '_raw': raw, '_development': development, '_path': path, '_arrays': arrays}


@pytest.fixture
def case(tmp_path, model):
    return make_case(tmp_path, model)


def run(case, **overrides):
    values = {k: v for k, v in case.items() if not k.startswith('_')}
    values.update(overrides)
    return loader.load_public_prediction_inputs(**values)


def rebind(case):
    """Synthetic fixture metadata only, NOT an authenticated checkpoint edit."""
    bindings = case['training_metadata']['plan']['bindings']
    bindings['payload_access_ledger_sha256'] = digest(case['access_ledger'])
    bindings['preprocessing_sha256'] = digest(case['preprocessing'])
    case['training_metadata']['contract_sha256'] = digest(case['training_metadata']['plan'])


def prohibit_io(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('metadata rejection must precede any resolve/read')
    monkeypatch.setattr(Path, 'resolve', forbidden)
    monkeypatch.setattr(loader, '_read_observation', forbidden)


def test_projection_whitelist_never_copies_labels_or_followups(case, monkeypatch):
    prohibit_io(monkeypatch)
    result = loader.project_public_baselines(case['_development'], case['assignments'], 'known-patient')
    assert set(result) == {'version', 'scope', 'data_root', 'assignments_sha256', 'observations'}
    assert set(result['observations'][0]) == set(loader.FIELDS)
    assert {'response', 'stratum', 'provenance', 'clinical_endpoints', 'distribution_groups'}.isdisjoint(result)
    assert {'response', 'stratum', 'provenance'}.isdisjoint(result['observations'][0])


def test_frozen_transform_same_training_formula_and_no_fit(case, monkeypatch):
    before_preprocess, before_ledger = copy.deepcopy(case['preprocessing']), copy.deepcopy(case['access_ledger'])
    raw = case['_raw']
    # Exact joint_data training transform: where(mask, (raw - frozen means)/scales, 0).astype(float32).
    expected = np.where(raw['mask'], (raw['x'] - np.asarray([10., 20., 30.])) / np.asarray([2., 3., 4.]), 0.).astype(np.float32)
    def no_fit(*args, **kwargs):
        raise AssertionError('inference must not fit a feature registry/statistic')
    monkeypatch.setattr(FeatureRegistry, 'from_training_keys', no_fit)
    monkeypatch.setattr(np, 'mean', no_fit)
    monkeypatch.setattr(np, 'std', no_fit)
    result = run(case)
    block = result['observations'][0]['block']
    np.testing.assert_array_equal(block.x.numpy(), expected)
    assert block.targets == block.target_masks == {}
    assert block.transition_mode == 'disabled' and block.condition_id == -1
    assert result['statistical_fit_performed'] is False
    assert case['preprocessing'] == before_preprocess and case['access_ledger'] == before_ledger
    assert result['frozen_access_ledger_sha256'] == digest(before_ledger)
    assert result['access_ledger'][0]['purpose'] == 'frozen_baseline_inference_no_fit_no_labels'
    assert 'staig_source_feature_keys' not in block.metadata  # absent source axis is never synthesized
    assert block.metadata['staig_preprocessing_sha256'] == digest(case['preprocessing'])
    assert block.metadata['preprocessing_sha256'] == digest(case['preprocessing'])


def test_prefix_budget_selects_exact_frozen_unit_axis(case):
    result = run(case, max_units=2)
    assert result['observations'][0]['block'].metadata['unit_ids'] == ['u0', 'u1']
    assert result['access_ledger'][0]['selected_unit_ids'] == case['access_ledger'][0]['selected_unit_ids'][:2]
    assert result['access_ledger'][0]['selected_feature_keys'] == case['access_ledger'][0]['selected_feature_keys']
    assert result['feature_coverage'][0]['frozen_selected_units'] == 4
    assert result['feature_coverage'][0]['loaded_units'] == 2
    assert run(case, max_units=1)['observations'][0]['block'].x.shape[0] == 1


@pytest.mark.parametrize('limit', [0, 5, True, 1.5])
def test_budget_invalid_before_io(case, monkeypatch, limit):
    prohibit_io(monkeypatch)
    with pytest.raises(ValueError, match='prefix'):
        run(case, max_units=limit)


@pytest.mark.parametrize('field', ['response', 'labels', 'stratum', 'provenance', 'post_record_ids', 'context_key'])
def test_any_unwhitelisted_row_field_rejected_before_io(case, monkeypatch, field):
    case['input_manifest']['observations'][0][field] = 'forbidden'
    prohibit_io(monkeypatch)
    with pytest.raises(ValueError, match='unsupported field'):
        run(case)


@pytest.mark.parametrize('mutation', ['test', 'external', 'post', 'hospital_source', 'hospital_path',
    'hospital_root', 'hospital_patient', 'different_patient', 'response_at_root', 'duplicate_sample',
    'duplicate_record', 'source_changed', 'file_hash_changed', 'unknown_record', 'path_changed'])
def test_scope_identity_and_record_binding_reject_before_io(case, monkeypatch, mutation):
    manifest = case['input_manifest']
    row = manifest['observations'][0]
    if mutation in ('test', 'external'):
        row['split'] = mutation
    elif mutation == 'post':
        row['phase'] = 'post'
    elif mutation == 'hospital_source':
        row['source_id'] = 'hospital_tnbc_40'
    elif mutation == 'hospital_path':
        row['path'] = 'hospital_tnbc_40/baseline.npz'
    elif mutation == 'hospital_root':
        manifest['data_root'] = '/sealed/hospital_tnbc_40'
    elif mutation == 'hospital_patient':
        row['patient_key'] = case['patient_key'] = 'hospital_tnbc_40'
    elif mutation == 'different_patient':
        row['patient_key'] = 'other-patient'
    elif mutation == 'response_at_root':
        manifest['response'] = 1
    elif mutation.startswith('duplicate'):
        second = copy.deepcopy(row)
        if mutation == 'duplicate_sample':
            second['record_id'] = 'another-record'
            case['assignments']['another-record'] = 'train'
            manifest['assignments_sha256'] = digest(case['assignments'])
            case['training_metadata']['plan']['bindings']['assignments_sha256'] = digest(case['assignments'])
            rebind(case)
        manifest['observations'].append(second)
    elif mutation == 'source_changed':
        row['source_id'] = 'substituted-public-source'
    elif mutation == 'file_hash_changed':
        row['file_sha256'] = 'f' * 64
    elif mutation == 'unknown_record':
        row['record_id'] = 'other-record'
    elif mutation == 'path_changed':
        row['path'] = 'copied-same-content.npz'
    prohibit_io(monkeypatch)
    with pytest.raises(ValueError):
        run(case)


@pytest.mark.parametrize('mutation', ['checksum', 'ledger_change', 'duplicate_ledger', 'ledger_labels', 'assignment',
    'preprocessing', 'contract', 'registry', 'shape', 'negative_scale', 'wrong_key_order', 'unknown_transform'])
def test_frozen_metadata_contract_rejects_before_io(case, monkeypatch, mutation):
    metadata = case['training_metadata']
    if mutation == 'checksum':
        metadata['contract_sha256'] = '0' * 64
    elif mutation == 'ledger_change':
        case['access_ledger'][0]['selected_unit_ids'].reverse()
    elif mutation == 'duplicate_ledger':
        case['access_ledger'].append(copy.deepcopy(case['access_ledger'][0])); rebind(case)
    elif mutation == 'ledger_labels':
        case['access_ledger'][0]['response'] = 1; rebind(case)
    elif mutation == 'assignment':
        case['assignments']['synthetic-baseline'] = 'validation'
    elif mutation == 'preprocessing':
        case['preprocessing']['means'][0] += 1
    elif mutation == 'contract':
        metadata['plan']['model_contract']['geometry'] = 'changed'; rebind(case)
    elif mutation == 'registry':
        metadata['plan']['bindings']['registry_sha256'] = 'bad'; rebind(case)
    elif mutation == 'shape':
        case['access_ledger'][0]['shape'] = [3, 3]; rebind(case)
    elif mutation == 'negative_scale':
        case['preprocessing']['scales'][0] = -1; rebind(case)
    elif mutation == 'wrong_key_order':
        case['preprocessing']['keys'].reverse(); rebind(case)
    elif mutation == 'unknown_transform':
        case['input_manifest']['observations'][0]['value_transform'] = 'unbound-transform'
    prohibit_io(monkeypatch)
    with pytest.raises(ValueError):
        run(case)


@pytest.mark.parametrize('axis', ['selected_unit_ids', 'selected_feature_keys'])
def test_raw_axis_must_equal_even_rebound_fixture_ledger(case, axis):
    # Metadata is internally consistent here, but raw payload axis differs.
    case['access_ledger'][0][axis].reverse()
    rebind(case)
    with pytest.raises(ValueError, match='unit/feature axes'):
        run(case)


def test_payload_file_replacement_is_detected(case):
    arrays = case['_arrays'].copy()
    arrays['x'] = arrays['x'] + 1
    np.savez(case['_path'], **arrays)
    with pytest.raises(ValueError, match='payload changed'):
        run(case)


def test_all_rows_checked_before_first_payload_read(case, monkeypatch):
    second = copy.deepcopy(case['input_manifest']['observations'][0])
    second['response'] = 1
    case['input_manifest']['observations'].append(second)
    prohibit_io(monkeypatch)
    with pytest.raises(ValueError, match='unsupported field'):
        run(case)


def test_no_silent_unit_shrinking_when_only_unknown_feature_measured(tmp_path, model):
    case = make_case(tmp_path, model, unknown_feature=True)
    arrays = case['_arrays']
    arrays['feature_mask'][1] = [False, True, False]
    np.savez(case['_path'], **arrays)
    checksum = hashlib.sha256(case['_path'].read_bytes()).hexdigest()
    case['input_manifest']['observations'][0]['file_sha256'] = checksum
    case['access_ledger'][0]['sha256'] = checksum
    rebind(case)
    with pytest.raises(ValueError, match='no silent unit shrinking'):
        run(case)


def test_true_source_axis_selected_without_fabrication(tmp_path, model):
    case = make_case(tmp_path, model, source_ids=True, unknown_feature=True)
    result = run(case)
    block = result['observations'][0]['block']
    assert block.metadata['selected_canonical_keys'] == ['RNA:A', 'RNA:C']
    assert block.metadata['staig_source_feature_keys'] == ['original-A', 'original-C']
    assert block.metadata['staig_preprocessing_sha256'] == digest(case['preprocessing'])
    assert result['feature_coverage'][0]['unknown_features'] == 1
    assert result['access_ledger'][0]['selected_feature_keys'] == ['RNA:A', 'RNA:X', 'RNA:C']


def test_invalid_source_axis_rejected_not_replaced(case, monkeypatch):
    original = loader._read_observation
    def corrupt(*args, **kwargs):
        raw = original(*args, **kwargs)
        raw['source_feature_keys'] = np.asarray(['wrong-length'])
        return raw
    monkeypatch.setattr(loader, '_read_observation', corrupt)
    with pytest.raises(ValueError, match='source_feature_keys'):
        run(case)


def test_loader_result_is_accepted_by_joint_inference(case):
    from bc_model.joint_inference import predict_joint_patient
    from bc_model.joint_training import _empty_coverage
    loaded = run(case)
    result = predict_joint_patient(case['model'], loaded['observations'], coverage=_empty_coverage(case['model']),
                                  preprocessing=case['preprocessing'])
    assert result['patient_key'] == 'known-patient'
    assert result['staig_fusion']['actual_mode'] == 'bc_only'
    assert result['response']['status'] == 'unavailable'
