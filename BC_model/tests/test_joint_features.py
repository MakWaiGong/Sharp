"""Synthetic-only tests: no hospital, source archive or model result access."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from bc_model.joint_features import (
    HNSCC_SOURCE, assert_namespace_only_arrays, assert_namespace_only_manifest,
    assert_same_assignments, correct_hnscc_namespace, corrected_probe_keys,
    file_sha256, identity_decision, parse_source_key, validate_identity_decision,
    validate_source_key,
)
from bc_model.joint_data import read_json, split_records, validate_manifest
from bc_model.joint_split import propose_splits, validate_plan


def evidence(**updates):
    result = dict(source_key='RNA:BRAF:ENSG00000250413', source_scope='archive:Visium/primary/features',
                  raw_id='ENSG00000250413', raw_name='AC005674.1',
                  mapping_status='ensembl_id_direct', raw_target_candidates=['HGNC:40636'],
                  hgnc_candidates=['HGNC:40636'], ensembl_candidates=['ENSG00000250413'],
                  reference={'mode': 'reference-declared', 'sha256': 'a' * 64,
                             'provenance': 'source manifest; snapshot bytes unavailable'})
    result.update(updates)
    return result


def test_percent_decoding_and_namespace_type_protection():
    assert parse_source_key('RNA:s:A%2FB%3Ax%2By') == ('RNA', 's', 'A/B:x+y')
    assert parse_source_key('RNA:s:x%2520y')[2] == 'x%20y'
    for bad in ['RNA:s:A+B', 'RNA:s:x%ZZ', 'RNA:s:x:y', 'OTHER:s:a', 'RNA:s:', 'RNA:s:x%2fy']:
        with pytest.raises((ValueError, UnicodeDecodeError)):
            parse_source_key(bad)
    with pytest.raises(ValueError, match='PROBE'):
        validate_source_key('RNA:HNSCC:RTS0020877')
    assert validate_source_key('PROBE:HNSCC:RTS0020877')[0] == 'PROBE'
    with pytest.raises(ValueError, match='protein'):
        validate_source_key('RNA:TONIC:PD1', feature_type='protein_marker')
    with pytest.raises(ValueError, match='source'):
        validate_source_key('RNA:s:A', expected_source='another_matrix_source')


def test_reference_declaration_is_not_verified_or_merge_permission():
    d = identity_decision(evidence())
    assert d['exact_unique_candidate'] is True
    assert d['merge_allowed'] is False and d['reference_verified'] is False
    assert d['canonical_key'] is None
    assert validate_identity_decision(d)
    absent = identity_decision(evidence(reference={'mode': 'none'}))
    assert 'reference_evidence_absent' in absent['reject_reasons']
    for reference in [{'mode': 'snapshot-verified', 'sha256': 'a' * 64},
                      {'mode': 'reference-declared', 'sha256': 'a' * 64, 'provenance': 'x', 'verified': True},
                      {'mode': 'reference-declared', 'sha256': 'not_a_hash', 'provenance': 'x'}]:
        with pytest.raises(ValueError):
            identity_decision(evidence(reference=reference))
    tampered = dict(d, merge_allowed=True)
    with pytest.raises(ValueError):
        validate_identity_decision(tampered)


def test_raw_multiple_candidates_cannot_survive_as_single_merge():
    d = identity_decision(evidence(raw_target_candidates=['HGNC:40636', 'HGNC:59109']))
    assert not d['exact_unique_candidate'] and not d['merge_allowed']
    assert 'original_target_cardinality_not_one' in d['reject_reasons']
    braf = identity_decision(evidence(hgnc_candidates=['HGNC:40636', 'HGNC:59109']))
    assert 'canonical_target_cardinality_not_one' in braf['reject_reasons']
    probe = identity_decision(evidence(source_key='PROBE:HNSCC:RTS0037299', raw_id='RTS0037299',
        feature_type='GeoMx_target_probe', mapping_status='pkc_entrez_hgnc_mapped',
        raw_target_candidates=['926', '927'], hgnc_candidates=['HGNC:1707']))
    assert not probe['merge_allowed']
    assert 'original_target_cardinality_not_one' in probe['reject_reasons']


def test_braf_symbol_fallback_cannot_replace_original_ensembl():
    d = identity_decision(evidence(source_key='RNA:BRAF:ENSG00000256374', raw_id='ENSG00000256374',
        raw_name='PPIAL4D', mapping_status='exact_approved_symbol',
        ensembl_candidates=['ENSG00000289549']))
    assert not d['id_name_concordant'] and not d['merge_allowed']
    assert 'raw_ensembl_and_symbol_mapping_conflict_or_version_unproven' in d['reject_reasons']
    with pytest.raises(ValueError, match='scope'):
        identity_decision(evidence(source_scope=''))
    with pytest.raises(ValueError, match='raw_id'):
        identity_decision(evidence(raw_id='wrong'))


@pytest.mark.parametrize('status', ['alias_unique', 'previous_symbol', 'unmapped_symbol',
    'alias_ambiguous', 'multi_target_unresolved', 'ensembl_id_preserved_no_HGNC_symbol'])
def test_nonexact_mappings_are_blocked(status):
    d = identity_decision(evidence(mapping_status=status))
    assert not d['exact_unique_candidate'] and not d['merge_allowed']


def test_array_comparison_includes_dtype_labels_masks_metadata_and_nan_bits():
    a = {'feature_keys': np.asarray(['RNA:' + HNSCC_SOURCE + ':RTS0020877']),
         'x': np.asarray([[np.nan]], dtype=np.float32), 'feature_mask': np.array([True]),
         'labels': np.asarray(['no clinical inference']), 'metadata': np.array('{"unit":"roi"}')}
    b = dict(a, feature_keys=corrected_probe_keys(a['feature_keys']))
    assert assert_namespace_only_arrays(a, b)
    for key, value in [('x', np.zeros((1, 1), dtype=np.float32)),
                       ('feature_mask', np.array([False])), ('labels', np.asarray(['changed'])),
                       ('metadata', np.array('{}'))]:
        with pytest.raises(ValueError, match='array changed'):
            assert_namespace_only_arrays(a, dict(b, **{key: value}))
    with pytest.raises(ValueError, match='inventory'):
        assert_namespace_only_arrays(a, dict(b, injected=np.array([1])))
    with pytest.raises(ValueError):
        corrected_probe_keys(np.array(['PROBE:' + HNSCC_SOURCE + ':RTS0020877']))


@pytest.fixture
def static_bundle(tmp_path):
    root = tmp_path / 'public'
    root.mkdir()
    (root / 'observations').mkdir()
    rows = []
    # Three independent synthetic patients; first has baseline/post B pair.
    for i, (patient, phase) in enumerate([('p0', 'baseline'), ('p0', 'post'),
                                         ('p1', 'baseline'), ('p2', 'baseline')]):
        path = root / 'observations' / (str(i) + '.npz')
        keys = np.asarray(['RNA:' + HNSCC_SOURCE + ':RTS0020877',
                           'RNA:' + HNSCC_SOURCE + ':RTS0037299'])
        np.savez_compressed(path, x=np.array([[1, 9]], dtype=np.float32),
            feature_keys=keys, feature_mask=np.array([True, True]),
            unit_ids=np.asarray(['u' + str(i)]), pos=np.array([[3., 4.]]),
            labels=np.array([i % 2]), label_mask=np.array([True]),
            metadata=np.array('{"unit":"roi","modality":"rna"}'))
        rows.append(dict(record_id='r' + str(i), source_id=HNSCC_SOURCE, sample_id='s' + str(i),
            patient_key=patient, identity_evidence='synthetic explicit patient table row ' + str(i),
            isolation_key=patient, source_role='public', phase=phase, unit='roi', modality='rna',
            path='observations/' + path.name, file_sha256=file_sha256(path),
            value_transform='source unchanged', stratum=None,
            provenance={'input': {'path': 'synthetic.dcc'}, 'feature_namespace': 'source_local_not_crosscanonical'}))
    manifest = dict(version='bc_joint_manifest_v1', data_root=str(root), observations=rows,
        distribution_groups=[dict(distribution_id='b0', source_id=HNSCC_SOURCE, patient_key='p0',
            baseline_record_ids=['r0'], post_record_ids=['r1'], pair_evidence='synthetic pair audit',
            same_organ_evidence='synthetic same organ', aggregation='pooled_units', transition_mode='cohort')],
        clinical_endpoints=[dict(endpoint_key='c0', endpoint_name='synthetic_response', source_id=HNSCC_SOURCE,
            patient_key='p0', baseline_record_ids=['r0'], response=1, label_evidence='synthetic endpoint audit')],
        source_coverage=[dict(source_id=HNSCC_SOURCE, source_role='public', prepared_records=4,
            feature_mapping_note='old source-local note')], preparation_policy={'global_fit': False})
    validate_manifest(manifest)
    plan = propose_splits(split_records(manifest), seed=20261208, large_min=20)
    assert len(plan['runs']) == 3
    manifest_path, plan_path = root / 'full_manifest_complete.json', tmp_path / 'split_plan_v1.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    plan_path.write_text(json.dumps(plan), encoding='utf-8')
    return manifest_path, plan_path, tmp_path / 'split_plan_probe_v2.json'


def convert(bundle):
    m, p, new_p = bundle
    return correct_hnscc_namespace(m, p, output_plan_path=new_p, expected_records=4, expected_runs=3)


def test_append_only_correction_keeps_arrays_identity_labels_B_C_and_all_splits(static_bundle):
    mpath, ppath, new_ppath = static_bundle
    before_manifest_bytes, before_plan_bytes = mpath.read_bytes(), ppath.read_bytes()
    old = read_json(mpath)
    old_payload_bytes = {r['record_id']: (mpath.parent / r['path']).read_bytes() for r in old['observations']}
    result = convert(static_bundle)
    assert result['records_corrected'] == 4 and result['features_corrected'] == 8
    new = read_json(result['manifest'])
    assert_namespace_only_manifest(old, new)
    newplan = read_json(new_ppath)
    assert_same_assignments(read_json(ppath), newplan, expected_runs=3)
    validate_plan(split_records(new), newplan)
    assert newplan['records_sha256'] != read_json(ppath)['records_sha256']
    assert new['distribution_groups'] == old['distribution_groups']
    assert new['clinical_endpoints'] == old['clinical_endpoints']
    assert mpath.read_bytes() == before_manifest_bytes and ppath.read_bytes() == before_plan_bytes
    for a, b in zip(old['observations'], new['observations']):
        assert (mpath.parent / a['path']).read_bytes() == old_payload_bytes[a['record_id']]
        with np.load(mpath.parent / a['path'], allow_pickle=False) as z:
            x = {k: z[k] for k in z.files}
        with np.load(mpath.parent / b['path'], allow_pickle=False) as z:
            y = {k: z[k] for k in z.files}
        assert_namespace_only_arrays(x, y)
        assert file_sha256(mpath.parent / b['path']) == b['file_sha256']
    audit = read_json(result['audit'])
    assert audit['all_public_payload_sha256_verified'] == 4
    assert audit['roles_identity_phase_labels_B_C_unchanged']
    assert audit['new_manifest_file_sha256'] == file_sha256(result['manifest'])
    assert audit['new_plan_file_sha256'] == file_sha256(new_ppath)
    with pytest.raises(FileExistsError):
        convert(static_bundle)


def test_existing_target_refused_before_any_data_write(static_bundle):
    root = static_bundle[0].parent
    marker = root / 'full_manifest_probe_v2.json'
    marker.write_text('do not overwrite', encoding='utf-8')
    with pytest.raises(FileExistsError):
        convert(static_bundle)
    assert marker.read_text() == 'do not overwrite'
    assert not (root / 'namespace_probe_v2').exists()


def test_old_payload_hash_mismatch_stops_before_write(static_bundle):
    mpath = static_bundle[0]
    m = read_json(mpath)
    path = mpath.parent / m['observations'][0]['path']
    with path.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        convert(static_bundle)
    assert not (mpath.parent / 'namespace_probe_v2').exists()


def test_identity_role_phase_and_task_mutations_are_rejected(static_bundle):
    old = read_json(static_bundle[0])
    new = read_json(convert(static_bundle)['manifest'])
    for key, value in [('patient_key', 'different_patient'), ('source_role', 'sealed_external'),
                       ('phase', 'unknown'), ('record_id', 'other_id'), ('source_id', 'other_source'),
                       ('isolation_key', 'different_group')]:
        changed = deepcopy(new)
        changed['observations'][0][key] = value
        with pytest.raises(ValueError):
            assert_namespace_only_manifest(old, changed)
    changed = deepcopy(new)
    changed['clinical_endpoints'][0]['response'] = 0
    with pytest.raises(ValueError):
        assert_namespace_only_manifest(old, changed)
    changed = deepcopy(new)
    changed['distribution_groups'][0]['pair_evidence'] = 'changed'
    with pytest.raises(ValueError):
        assert_namespace_only_manifest(old, changed)


def test_split_assignment_change_is_a_hard_failure(static_bundle):
    p = read_json(static_bundle[1])
    q = deepcopy(p)
    q['runs'][0]['assignments']['r0'] = 'external'
    with pytest.raises(ValueError, match='STOP'):
        assert_same_assignments(p, q, expected_runs=3)


def test_sealed_source_metadata_is_rejected_without_opening_its_payload(static_bundle):
    mpath, planpath, _ = static_bundle
    m = read_json(mpath)
    # A valid metadata-only sealed plan does not authorize its payload read.
    for row in m['observations']:
        row['source_role'] = 'sealed_external'
    mpath.write_text(json.dumps(m), encoding='utf-8')
    plan = propose_splits(split_records(m), seed=20261208, large_min=20)
    planpath.write_text(json.dumps(plan), encoding='utf-8')
    with pytest.raises(ValueError, match='public static payloads only'):
        correct_hnscc_namespace(mpath, planpath, output_plan_path=static_bundle[2], expected_records=4, expected_runs=0)
    assert not (mpath.parent / 'namespace_probe_v2').exists()


def test_path_induced_split_change_stops_before_any_write(static_bundle, monkeypatch):
    import bc_model.joint_split as splitter
    original_propose = splitter.propose_splits

    def changed_propose(records, **kwargs):
        plan = original_propose(records, **kwargs)
        if any(row.get('path', '').startswith('namespace_probe_v2/') for row in records):
            rid = records[0]['record_id']
            plan['base_assignments'][rid] = 'external'
        return plan

    monkeypatch.setattr(splitter, 'propose_splits', changed_propose)
    with pytest.raises(ValueError, match='STOP: base split'):
        convert(static_bundle)
    assert not (static_bundle[0].parent / 'namespace_probe_v2').exists()
