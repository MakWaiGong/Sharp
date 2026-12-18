"""Synthetic-only checks: no real GSE payload or checkpoint is used."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from bc_model import c_development as c


def dump(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def synthetic():
    # Do not embed pytest's test-name directories in allowed data paths.
    with tempfile.TemporaryDirectory(prefix='cdev-synthetic-') as temp:
        base = Path(temp)
        root = base / 'payloads'
        root.mkdir()
        assignments = c.frozen_assignments()
        observations, endpoints = [], []
        for i, (rid, split) in enumerate(assignments.items()):
            patient = rid.removesuffix('_Base')
            response = int(i < 13 if split == 'train' else i < 21)
            rng = np.random.default_rng(i)
            path = root / ('block_%02d.npz' % i)
            np.savez(path, x=rng.normal(size=(8, 4)).astype(np.float32),
                     feature_keys=np.array(['RNA:A', 'RNA:B', 'RNA:C', 'RNA:D']),
                     source_feature_keys=np.array(['A', 'B', 'C', 'D']),
                     feature_mask=np.ones(4, dtype=bool), unit_ids=np.array(['u%d' % n for n in range(8)]),
                     group_ids=np.zeros(8, dtype=np.int64))
            observations.append({'record_id': rid, 'source_id': c.SOURCE,
                'sample_id': rid.split('::')[1], 'patient_key': patient,
                'identity_evidence': 'synthetic fixture identity map; no real payload',
                'isolation_key': patient, 'source_role': 'public', 'phase': 'baseline',
                'modality': 'rna', 'unit': 'cell', 'path': str(path),
                'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'value_transform': 'sourceX_scale_unknown_preserved'})
            endpoints.append({'endpoint_key': patient + '::' + c.ENDPOINT,
                'endpoint_name': c.ENDPOINT, 'patient_key': patient, 'source_id': c.SOURCE,
                'baseline_record_ids': [rid], 'response': response,
                'source_R_NR': 'R' if response else 'NR',
                'label_evidence': 'synthetic labels generated for tests only', 'transition_mode': 'disabled'})
        manifest = {'version': 'bc_joint_manifest_v1', 'data_root': str(root),
            'scope': 'synthetic fixture, not clinical data', 'endpoint_semantics': c.ENDPOINT,
            'label_encoding': {'NR': 0, 'R': 1}, 'observations': observations,
            'distribution_groups': [], 'clinical_endpoints': endpoints}
        roster = [{'patient_key': c._patient(n), 'record_id': c._patient(n) + '_Base',
                   'partition': 'test', 'status': 'protected'} for n in c.PROTECTED_PATIENTS]
        paths = [base / name for name in ('development_manifest.json', 'development_assignments.json', 'protected_roster.json')]
        for path, value in zip(paths, (manifest, assignments, roster)):
            dump(path, value)
        yield {'base': base, 'root': root, 'paths': paths, 'manifest': manifest,
               'assignments': assignments, 'roster': roster}


def check(s, **kwargs):
    return c.preflight(*s['paths'], data_root=s['root'], **kwargs)


def forbidden(*args, **kwargs):
    raise AssertionError('preflight must not read payload, fit preprocessing, or train')


def test_preflight_is_metadata_only_and_preserves_split(synthetic, monkeypatch):
    from bc_model import joint_data, joint_training
    s = synthetic
    for owner, name in ((joint_data, 'prepare_development_data'), (joint_data, '_read_observation'),
                        (joint_training, 'train_joint'), (np, 'load')):
        monkeypatch.setattr(owner, name, forbidden)
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        if path.suffix == '.npz':
            forbidden()
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded_open)
    first, second = check(s), check(s)
    assert first == second
    assert first['payloads_read'] == 0 and not first['model_fitted']
    assert not first['preprocessing_fitted'] and not first['payload_hashes_verified']
    assert first['feature_axis_sha256'] is None
    assert first['active_counts'] == {'train': 18, 'validation': 4}
    assert first['class_counts'] == {'train': {'R': 13, 'NR': 5}, 'validation': {'R': 3, 'NR': 1}}
    assert first['assignments_sha256'] == c.digest(s['assignments'])
    assert first['code_hashes']['c_development.py']
    # No individual patient labels or protected identity list is returned.
    assert 'Patient' not in json.dumps(first)


@pytest.mark.parametrize('field', ['patient_key', 'isolation_key', 'record_id'])
def test_protected_intersection(synthetic, field):
    s = synthetic
    row = s['manifest']['observations'][0]
    s['roster'].append({'patient_key': 'independent_protected_identity',
        'record_id': 'independent_protected_record', 'partition': 'test', 'status': 'protected',
        'isolation_key': row[field]})
    dump(s['paths'][2], s['roster'])
    with pytest.raises(ValueError, match='intersection'):
        check(s)


@pytest.mark.parametrize('field,value', [
    ('phase', 'post'), ('phase', 'on_treatment'), ('phase', 'unknown'),
    ('source_role', 'sealed_external'), ('source_id', 'hospital_tnbc_40'),
    ('source_id', 'unapproved_public'), ('value_transform', 'log1p'),
    ('test_response', 0), ('payload', 'test.npz'), ('partition', 'test'),
    ('patient_key', 'other-patient'), ('isolation_key', 'other-group')])
def test_reject_observation_contract(synthetic, field, value):
    s = synthetic
    s['manifest']['observations'][0][field] = value
    dump(s['paths'][0], s['manifest'])
    with pytest.raises(ValueError):
        check(s)


@pytest.mark.parametrize('field,value', [
    ('endpoint_name', 'GSE246613_pCR'), ('endpoint_key', 'renamed'),
    ('source_R_NR', 'unknown'), ('source_R_NR', 'NR'), ('response', None),
    ('response', True), ('response', 0.5), ('response', 0),
    ('transition_mode', 'drug'), ('test_label', 1), ('post_record_ids', []),
    ('label_locator', '/forbidden/full_manifest.json')])
def test_reject_endpoint_timing_unknown_conflicts(synthetic, field, value):
    s = synthetic
    s['manifest']['clinical_endpoints'][0][field] = value
    dump(s['paths'][0], s['manifest'])
    with pytest.raises(ValueError):
        check(s)


@pytest.mark.parametrize('extra', ['response', 'label', 'path', 'file_sha256'])
def test_roster_is_identity_only(synthetic, extra):
    s = synthetic
    s['roster'][0][extra] = 'forbidden'
    dump(s['paths'][2], s['roster'])
    with pytest.raises(ValueError, match='unsupported fields'):
        check(s)


def test_roster_cannot_drop_frozen_protection(synthetic):
    s = synthetic
    dump(s['paths'][2], s['roster'][:-1])
    with pytest.raises(ValueError, match='omits'):
        check(s)


@pytest.mark.parametrize('path', ['../escape.npz', '/outside/escape.npz', 'nested/test/block.npz',
                                  'external/block.npz', 'hospital/block.npz', 'nested\\block.npz',
                                  'https://example.invalid/block.npz'])
def test_paths_rejected_before_any_payload(synthetic, path, monkeypatch):
    s = synthetic
    s['manifest']['observations'][0]['path'] = path
    dump(s['paths'][0], s['manifest'])
    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises(ValueError):
        check(s)


def test_symlink_escape_rejected(synthetic):
    s = synthetic
    link = s['root'] / 'escape.npz'
    link.symlink_to(s['base'] / 'outside.npz')
    s['manifest']['observations'][0]['path'] = str(link)
    dump(s['paths'][0], s['manifest'])
    with pytest.raises(ValueError, match='escapes'):
        check(s)


def test_preflight_does_not_require_payload_to_exist(synthetic):
    s = synthetic
    s['manifest']['observations'][0]['path'] = str(s['root'] / 'not_materialized.npz')
    dump(s['paths'][0], s['manifest'])
    assert check(s)['payload_hashes_verified'] is False


@pytest.mark.parametrize('partition', ['test', 'external', 'validation'])
def test_fixed_assignments_cannot_be_repartitioned(synthetic, partition):
    s = synthetic
    s['assignments'][next(iter(s['assignments']))] = partition
    dump(s['paths'][1], s['assignments'])
    with pytest.raises(ValueError, match='frozen 18'):
        check(s)


def test_both_classes_required(synthetic):
    s = synthetic
    for e in s['manifest']['clinical_endpoints']:
        if s['assignments'][e['baseline_record_ids'][0]] == 'validation':
            e.update(response=1, source_R_NR='R')
    dump(s['paths'][0], s['manifest'])
    with pytest.raises(ValueError, match='both classes'):
        check(s)


def make_inner(s):
    # Synthetic test plan only: production entry never calls this helper.
    buckets = [[], [], []]
    endpoints = [e for e in s['manifest']['clinical_endpoints']
                 if s['assignments'][e['baseline_record_ids'][0]] == 'train']
    train = {e['patient_key'] for e in endpoints}
    for label in ('R', 'NR'):
        for i, p in enumerate(sorted(e['patient_key'] for e in endpoints if e['source_R_NR'] == label)):
            buckets[i % 3].append(p)
    plan = {'status': 'planned_not_executed', 'scope': 'synthetic old train only',
            'algorithm': 'prespecified synthetic plan', 'folds': [
                {'fold_id': i, 'fit_patient_keys': sorted(train - set(val)),
                 'inner_validation_patient_keys': val} for i, val in enumerate(buckets)]}
    path = s['base'] / 'inner_plan.json'
    dump(path, plan)
    return path, plan


def test_preplanned_inner_subset_keeps_original_validation_out(synthetic):
    s = synthetic
    path, plan = make_inner(s)
    original_validation = {rid for rid, split in s['assignments'].items() if split == 'validation'}
    for idx in range(3):
        active, assignments, report = c._checked(*s['paths'], data_root=s['root'], inner_plan_path=path, fold_id=idx)
        assert not original_validation & assignments.keys()
        assert len(assignments) == 18
        assert report['original_counts'] == {'train': 18, 'validation': 4}
        assert report['active_assignments_sha256'] == c.digest(assignments)
        assert report['inner_plan_file_sha256']
        assert len(active['observations']) == 18


def test_inner_plan_cannot_include_original_validation(synthetic):
    s = synthetic
    path, plan = make_inner(s)
    plan['folds'][0]['fit_patient_keys'][0] = c._patient('04')
    dump(path, plan)
    with pytest.raises(ValueError, match='only original train'):
        check(s, inner_plan_path=path, fold_id=0)


def test_authorization_precedes_metadata_and_payload(synthetic, monkeypatch):
    s = synthetic
    monkeypatch.setattr(c, '_checked', forbidden)
    with pytest.raises(PermissionError, match='explicit'):
        c.fit(*s['paths'], data_root=s['root'], output=s['base'] / 'newrun')
    assert not (s['base'] / 'newrun').exists()


def test_budget_and_output_rejected_before_read(synthetic, monkeypatch):
    s = synthetic
    monkeypatch.setattr(c, '_checked', forbidden)
    for key in c.THREAD_VARS:
        monkeypatch.setenv(key, '1')
    with pytest.raises(ValueError, match='budget'):
        c.fit(*s['paths'], data_root=s['root'], output=s['base'] / 'newrun', authorize_training=True, max_steps=101)
    with pytest.raises(ValueError, match='new absolute'):
        c.fit(*s['paths'], data_root=s['root'], output=s['root'], authorize_training=True)


@pytest.mark.parametrize('model', ['BC', 'weakC'])
def test_synthetic_two_step_fit_save_reload(synthetic, monkeypatch, model):
    s = synthetic
    for key in c.THREAD_VARS:
        monkeypatch.setenv(key, '1')
    output = s['base'] / ('run_' + model)
    result = c.fit(*s['paths'], data_root=s['root'], output=output,
                   authorize_training=True, model=model, max_steps=2)
    assert result['actual_optimizer_steps'] == 2
    assert result['checkpoint_validation_reproduced']
    assert result['endpoint'] == c.ENDPOINT
    assert result['active_assignments_sha256'] == c.digest(s['assignments'])
    assert json.loads((output / 'active_assignments.json').read_text()) == s['assignments']
    assert result['feature_axis_sha256']
    assert result['budget']['from_scratch'] and not result['budget']['staig_enabled']
    assert result['budget']['epochs'] == 20 and result['budget']['dropout'] == 0.1
    assert result['budget']['weight_decay'] == 0.01 and result['budget']['gradient_clip_norm'] == 1.0
    access = json.loads((output / 'data_access_ledger.json').read_text())
    assert len(access) == 22 and {r['split'] for r in access} == {'train', 'validation'}
    prep = json.loads((output / 'preprocessing.json').read_text())
    assert set(prep['fit_record_ids']) == {rid for rid, split in s['assignments'].items() if split == 'train'}
    with pytest.raises(ValueError, match='new absolute'):
        c.fit(*s['paths'], data_root=s['root'], output=output, authorize_training=True, max_steps=1)


def test_synthetic_inner_one_step(synthetic, monkeypatch):
    s = synthetic
    for key in c.THREAD_VARS:
        monkeypatch.setenv(key, '1')
    path, plan = make_inner(s)
    output = s['base'] / 'inner_run'
    result = c.fit(*s['paths'], data_root=s['root'], output=output, authorize_training=True,
                   model='weakC', max_steps=1, inner_plan_path=path, fold_id=0)
    access = json.loads((output / 'data_access_ledger.json').read_text())
    assert len(access) == 18
    assert all(s['assignments'][r['record_id']] == 'train' for r in access)
    assert result['actual_optimizer_steps'] == 1 and result['checkpoint_validation_reproduced']


def test_cli_preflight_and_unauthorized_fit(synthetic, capsys):
    s = synthetic
    args = ['--manifest', str(s['paths'][0]), '--assignments', str(s['paths'][1]),
            '--protected-roster', str(s['paths'][2]), '--data-root', str(s['root'])]
    assert c.main(['preflight', *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['payloads_read'] == 0
    with pytest.raises(SystemExit) as exc:
        c.main(['fit', *args, '--output', str(s['base'] / 'never_created')])
    assert exc.value.code == 2 and not (s['base'] / 'never_created').exists()


@pytest.mark.parametrize('directory', ['hospital_tnbc_40', 'TNBC_HOSPITAL_40', '医院', 'external'])
def test_metadata_protected_path_rejected_before_stat_or_open(directory, monkeypatch):
    for name in ('open', 'read_bytes', 'exists', 'is_file', 'is_symlink', 'resolve'):
        monkeypatch.setattr(Path, name, forbidden)
    with pytest.raises(ValueError, match='prohibited before access'):
        c._metadata('/never/' + directory + '/development_manifest.json')


def test_metadata_parent_symlink_to_protected_directory_never_opens(synthetic, monkeypatch):
    s = synthetic
    protected = s['base'] / 'hospital_metadata'
    protected.mkdir()
    link = s['base'] / 'innocent_alias'
    link.symlink_to(protected, target_is_directory=True)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(Path, 'read_bytes', forbidden)
    with pytest.raises(ValueError, match='resolved metadata path'):
        c._metadata(link / 'development_manifest.json')


def test_bool_label_encoding_rejected(synthetic):
    s = synthetic
    s['manifest']['label_encoding'] = {'NR': False, 'R': True}
    dump(s['paths'][0], s['manifest'])
    with pytest.raises(ValueError, match='encoding'):
        check(s)


def test_nested_scope_metadata_rejected(synthetic):
    s = synthetic
    s['manifest']['scope'] = {'test_label': 0}
    dump(s['paths'][0], s['manifest'])
    with pytest.raises(ValueError, match='scope'):
        check(s)
