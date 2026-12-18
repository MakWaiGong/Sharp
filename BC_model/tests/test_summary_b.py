"""Synthetic-only tests. Never open TONIC expression, hospital or outcomes."""
import copy
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bc_model import summary_b as sb


def folds(ids, count, stage):
    ordered = sorted(ids, key=lambda p: hashlib.sha256((stage + ':' + p).encode()).hexdigest())
    groups = [ordered[i::count] for i in range(count)]
    return [{"fold": i + 1, "train_patient_ids": [p for p in ids if p not in group], "validation_patient_ids": group} for i, group in enumerate(groups)]


def cv_plan(ids):
    outer = folds(ids, 5, "outer")
    for f in outer:
        f["inner_folds"] = folds(f["train_patient_ids"], 3, str(f["fold"]))
    return {"outer_folds": outer, "ridge_alpha_grid": list(sb.ALPHAS)}


@pytest.fixture(autouse=True)
def single_thread(monkeypatch):
    for key in sb.THREAD_VARS:
        monkeypatch.setenv(key, "1")


@pytest.fixture
def case():
    ids = tuple('synthetic:p%02d' % i for i in range(23))
    panel = sb.Panel(("A", "B", "C"), "synthetic tester", "synthetic original means", "keep all synthetic patients")
    meta = sb.synthetic_metadata(ids, panel.channels, cv_plan(ids))
    rng = np.random.default_rng(123)
    x = rng.normal(size=(23, 3))
    x[:, 2] = 7.0  # constant baseline channel
    y = x + np.column_stack((0.2 * x[:, 1] + 0.3, np.full(23, 0.4), 0.3 * x[:, 0]))
    summary = sb.synthetic_summary(meta, panel, ids, x, y)
    return meta, panel, summary


def auth(meta, panel, summary):
    return sb.Authorization(sb.SYNTHETIC_STATEMENT, "synthetic unit test", meta.patient_ids, meta.digest, sb.panel_digest(panel), summary.data_sha256, sb._sha(Path(sb.__file__).read_bytes()))


def fit(case, **kwargs):
    meta, panel, data = case
    return sb.fit_synthetic(data, meta, panel, auth(meta, panel, data), **kwargs)


def test_nested_regression_contract(case):
    result = fit(case)
    assert result["task"] == "regression"
    assert result["independent_unit"] == "patient"
    assert result["ridge_fit_count"] == 50
    assert result["mean_delta_fit_count"] == 5
    assert result["identity_fit_count"] == 0
    assert len(result["oof"]) == 23 * 3
    assert result["final_model_refit"] is False
    assert "not predictive uncertainty" in result["population_variance"]
    assert set(result["metrics"]) == {"identity", "train_mean_delta", "ridge_delta"}
    assert all(f["selected_alpha"] in sb.ALPHAS for f in result["folds"])
    for r in result["oof"]:
        if r["channel"] == "C":
            assert r["baseline_sd"] == 1.0
        assert r["identity_delta"] == 0.0
    for trace in result["fit_trace"]:
        assert not set(trace["fit_patient_ids"]) & set(trace["validation_patient_ids"])


def test_equal_patient_channel_metric():
    y = np.array([[0.0, 0.0], [0.0, 0.0]])
    pred = np.array([[1., 3.], [6., 100.]])
    mask = np.array([[True, True], [True, False]])
    errors = sb._patient_errors(y, pred, mask, np.array([1., 1.]))
    assert errors.tolist() == [2., 6.]
    assert errors.mean() == 4.0  # not pooled cells or pooled observed entries


@pytest.mark.parametrize('kind', ['cross', 'duplicate', 'unknown', 'missing', 'inner_outer', 'alpha', 'count'])
def test_fold_guard(case, kind):
    meta, _, _ = case
    cv = json.loads(meta.cv_json)
    f = cv['outer_folds'][0]
    if kind == 'cross':
        f['validation_patient_ids'].append(f['train_patient_ids'][0])
    elif kind == 'duplicate':
        f['train_patient_ids'].append(f['train_patient_ids'][0])
    elif kind == 'unknown':
        f['train_patient_ids'][0] = 'protected:other'
    elif kind == 'missing':
        f['train_patient_ids'].pop()
    elif kind == 'inner_outer':
        f['inner_folds'][0]['train_patient_ids'][0] = f['validation_patient_ids'][0]
    elif kind == 'alpha':
        cv['ridge_alpha_grid'] = [0.1, 1., 100.]
    else:
        cv['outer_folds'].pop()
    with pytest.raises(sb.ContractError):
        sb.validate_cv(cv, meta.patient_ids)


def test_duplicate_outer_validation_across_folds(case):
    meta, _, _ = case
    cv = json.loads(meta.cv_json)
    first, second = cv['outer_folds'][:2]
    second['train_patient_ids'] = first['train_patient_ids'][:]
    second['validation_patient_ids'] = first['validation_patient_ids'][:]
    with pytest.raises(sb.ContractError, match='exactly once'):
        sb.validate_cv(cv, meta.patient_ids)


def test_duplicate_patient_and_protected_rejected_before_conversion(case):
    meta, panel, data = case
    class NumericBomb:
        def __array__(self, *args, **kwargs):
            raise AssertionError('Numeric conversion occurred before ID filtering')
    for ids in (data.patient_ids[:-1] + (data.patient_ids[0],), data.patient_ids[:-1] + ('8',)):
        with pytest.raises(sb.ContractError):
            sb.synthetic_summary(meta, panel, ids, NumericBomb(), NumericBomb())


def test_no_real_array_escape(case):
    meta, panel, data = case
    with pytest.raises(sb.ContractError, match='Real arrays'):
        sb.synthetic_summary(replace(meta, cohort='TONIC'), panel, data.patient_ids, data.baseline, data.on_nivo)
    with pytest.raises(sb.ContractError, match='synthetic:'):
        sb.synthetic_metadata(sb.CANDIDATES, panel.channels, cv_plan(sb.CANDIDATES))


def test_unknown_target_mask_never_imputed(case):
    meta, panel, data = case
    x, y = data.baseline.copy(), data.on_nivo.copy()
    mask = np.ones_like(y, dtype=bool)
    mask[0, 0] = False
    y[0, 0] = 1e100  # unobserved payload must have no effect
    one = sb.synthetic_summary(meta, panel, data.patient_ids, x, y, target_mask=mask)
    y[0, 0] = -1e100
    two = sb.synthetic_summary(meta, panel, data.patient_ids, x, y, target_mask=mask)
    assert one.data_sha256 == two.data_sha256
    result = fit((meta, panel, one))
    row = next(r for r in result['oof'] if r['patient_id'] == data.patient_ids[0] and r['channel'] == 'A')
    assert row['target_observed'] is False and row['on_nivo_observed'] is None and row['scored'] is False
    assert result['metrics']['ridge_delta']['original_unit_per_channel']['A']['n_patients'] == 22


def test_missing_baseline_imputed_from_training_only(case):
    meta, panel, data = case
    x = data.baseline.copy()
    x[0, 0] = np.nan
    summary = sb.synthetic_summary(meta, panel, data.patient_ids, x, data.on_nivo)
    result = fit((meta, panel, summary))
    row = next(r for r in result['oof'] if r['patient_id'] == data.patient_ids[0] and r['channel'] == 'A')
    assert row['ridge_delta_delta'] is None and row['scored'] is False
    tf = sb.FoldTransform.fit(np.array([[1., 5.], [3., 5.], [np.nan, 5.]]))
    assert tf.median.tolist() == [2., 5.]
    assert tf.fill(np.array([[np.nan, 1e12]]))[0, 0] == 2.
    assert tf.scale[1] == 1.
    assert tf.design(np.array([[np.nan, 7.]]))[0, 2] == 1.


def test_all_missing_training_channel_fails():
    with pytest.raises(sb.ContractError, match='entirely missing'):
        sb.FoldTransform.fit(np.array([[np.nan, 2.], [np.nan, 3.]]))


def test_empty_scoring_patient_rejected(case):
    meta, panel, data = case
    mask = data.target_mask.copy()
    mask[0, :] = False
    summary = sb.synthetic_summary(meta, panel, data.patient_ids, data.baseline, data.on_nivo, target_mask=mask)
    with pytest.raises(sb.ContractError, match='no observed paired'):
        fit((meta, panel, summary))


def test_categorical_target_not_classification(case):
    meta, panel, data = case
    with pytest.raises(ValueError):
        sb.synthetic_summary(meta, panel, data.patient_ids, data.baseline, np.full((23, 3), 'responder'))


def test_target_mask_type_and_observed_inf(case):
    meta, panel, data = case
    with pytest.raises(sb.ContractError, match='boolean'):
        sb.synthetic_summary(meta, panel, data.patient_ids, data.baseline, data.on_nivo, target_mask=np.ones((23, 3), dtype=int))
    y = data.on_nivo.copy()
    y[0, 0] = np.inf
    with pytest.raises(sb.ContractError, match='finite'):
        sb.synthetic_summary(meta, panel, data.patient_ids, data.baseline, y, target_mask=np.ones((23, 3), dtype=bool))


def test_outer_targets_cannot_select_alpha_or_predict(case):
    meta, panel, data = case
    original = fit(case)
    held = set(json.loads(meta.cv_json)['outer_folds'][0]['validation_patient_ids'])
    y = data.on_nivo.copy()
    for i, pid in enumerate(data.patient_ids):
        if pid in held:
            y[i] += 10000
    altered = sb.synthetic_summary(meta, panel, data.patient_ids, data.baseline, y)
    changed = fit((meta, panel, altered))
    assert original['folds'][0] == changed['folds'][0]
    for a, b in zip(original['oof'], changed['oof']):
        if a['patient_id'] in held:
            for name in ('identity', 'train_mean_delta', 'ridge_delta'):
                assert a[name + '_on_nivo'] == b[name + '_on_nivo']


def test_outer_baseline_cannot_change_inner_scaler_or_alpha(case, monkeypatch):
    meta, panel, data = case
    held = set(json.loads(meta.cv_json)['outer_folds'][0]['validation_patient_ids'])
    original = fit(case)
    x = data.baseline.copy()
    for i, pid in enumerate(data.patient_ids):
        if pid in held:
            x[i] += 10000
    changed = fit((meta, panel, sb.synthetic_summary(meta, panel, data.patient_ids, x, data.on_nivo)))
    assert original['folds'][0] == changed['folds'][0]
    for a, b in zip(original['oof'], changed['oof']):
        if a['patient_id'] in held:
            assert a['baseline_sd'] == b['baseline_sd']


def test_tie_prefers_larger_alpha_and_grid_frozen():
    assert sb.choose_alpha({0.1: 0., 1.: 0., 10.: 0.}) == 10.
    assert sb.choose_alpha({0.1: 0., 1.: 1., 10.: 2.}) == .1
    with pytest.raises(sb.ContractError):
        sb.choose_alpha({0.1: 0., 1.: 1., 20.: 2.})


@pytest.mark.parametrize('field,value', [('statement', ''), ('statement', True), ('approved_by', ''), ('metadata_sha256', 'wrong'), ('panel_sha256', 'wrong'), ('data_sha256', 'wrong'), ('code_sha256', 'wrong'), ('patient_ids', ('8',))])
def test_explicit_authorization_bindings(case, field, value):
    meta, panel, data = case
    with pytest.raises(sb.ContractError):
        sb.fit_synthetic(data, meta, panel, replace(auth(meta, panel, data), **{field: value}))


def test_boolean_file_is_not_authorization(case):
    meta, panel, data = case
    with pytest.raises(sb.ContractError, match='Authorization object'):
        sb.fit_synthetic(data, meta, panel, {'training_authorized': True})


def test_panel_freeze_and_technical_exclusion(case):
    meta, panel, data = case
    for channels in (('Au',), ('Fe',), ('Noodle',), ('ChyTr',), ('Unknown',), ()):
        with pytest.raises(sb.ContractError):
            sb._check_panel(replace(panel, channels=channels), meta)
    with pytest.raises(sb.ContractError):
        sb._check_panel(replace(panel, confirmed_by=''), meta)
    with pytest.raises(sb.ContractError):
        sb._check_panel(replace(panel, scale='log'), meta)
    new_panel = replace(panel, channels=('B', 'A', 'C'))
    with pytest.raises(sb.ContractError, match='panel'):
        sb.fit_synthetic(data, meta, new_panel, auth(meta, panel, data))


def test_preflight_never_fit_or_read_expression(case, monkeypatch, tmp_path):
    meta, panel, _ = case
    monkeypatch.setattr(sb, 'load_metadata', lambda path: meta)
    def bomb(*a, **k):
        raise AssertionError('No input reader or fit is permitted')
    monkeypatch.setattr(sb, '_read_train_file', bomb)
    monkeypatch.setattr(sb, '_nested', bomb)
    monkeypatch.setattr(sb.FoldTransform, 'fit', bomb)
    result = sb.preflight(tmp_path)
    assert result['fit_performed'] is False and result['ready_for_fit'] is False
    assert result['panel_confirmed'] is False
    assert sb.preflight(tmp_path, panel)['panel_confirmed'] is True


def test_pinned_metadata_tamper_rejected(tmp_path):
    (tmp_path / 'plan.json').write_text('{"training_authorized":true}')
    with pytest.raises(sb.ContractError, match='hash mismatch'):
        sb.load_metadata(tmp_path)


def test_new_directory_and_overwrite_protection(case, tmp_path):
    out = tmp_path / 'new-summary'
    fit(case, output_dir=out)
    saved = json.loads((out / 'summary_b_result.json').read_text())
    assert saved['cohort'] == 'synthetic'
    with pytest.raises(sb.ContractError, match='new directory'):
        fit(case, output_dir=out)
    with pytest.raises(sb.ContractError, match='parent'):
        fit(case, output_dir=tmp_path / 'missing-parent' / 'child')
    link = tmp_path / 'link'
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(sb.ContractError, match='Symlink'):
        fit(case, output_dir=link / 'new')


def test_single_thread_guard(case, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    with pytest.raises(sb.ContractError, match='thread'):
        fit(case)


def fake_real_metadata():
    # Entirely synthetic values/metadata; fixed role IDs only, no real expressions.
    return sb.Metadata('TONIC', sb.CANDIDATES, sb._json(cv_plan(sb.CANDIDATES)), ('A',), tuple(sorted(sb.LOCKED_HASHES.items())), (('protein_summary.csv', 'synthetic-source-hash'),))


def write_train(tmp_path, *, extra=None, unknown=False):
    path = tmp_path / 'isolated-training.csv'
    rows = []
    for pid in sb.CANDIDATES:
        for t in ('baseline', 'on_nivo'):
            rows.append(dict(patient_id=pid, timepoint=t, channel='A', mean='1.25', observed='true', split='train', unit='patient_timepoint'))
    if extra:
        rows.append(extra)
    if unknown:
        rows[0]['observed'], rows[0]['mean'] = 'false', 'DO_NOT_CONVERT'
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    manifest = dict(training_only=True, unit='patient_timepoint', source_sha256='synthetic-source-hash', isolated_sha256=sb._sha(path.read_bytes()), isolation_statement='Synthetic fixture only')
    return path, manifest


@pytest.mark.parametrize('blocked_id', [sb.PROTECTED[0], sb.HOLD[0], 'unknown'])
def test_isolated_reader_rejects_protected_before_any_numeric(tmp_path, blocked_id):
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'test', 'synthetic', 'test')
    row = dict(patient_id=blocked_id, timepoint='baseline', channel='A', mean='SECRET_DO_NOT_CONVERT', observed='true', split='test', unit='patient_timepoint')
    path, manifest = write_train(tmp_path, extra=row)
    # Even an allowed row earlier in the file must NOT be converted until ALL
    # metadata rows pass: otherwise this invalid mean would fail first.
    path.write_text(path.read_text().replace('1.25', 'INVALID_ALLOWED_MEAN', 1))
    manifest['isolated_sha256'] = sb._sha(path.read_bytes())
    with pytest.raises(sb.ContractError, match='before numeric conversion') as exc:
        sb._read_train_file(path, meta, panel, manifest)
    assert 'SECRET' not in str(exc.value)


def test_isolated_reader_unknown_mask_and_provenance(tmp_path):
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'test', 'synthetic', 'test')
    path, manifest = write_train(tmp_path, unknown=True)
    summary = sb._read_train_file(path, meta, panel, manifest)
    assert np.isnan(summary.baseline[0, 0]) and not summary.baseline_mask[0, 0]
    assert summary.data_sha256 == manifest['isolated_sha256']
    assert json.loads(summary.provenance_json)['source_sha256'] == 'synthetic-source-hash'
    with pytest.raises(sb.ContractError, match='source hash'):
        sb._read_train_file(path, meta, panel, {**manifest, 'source_sha256': 'bad'})


def test_isolated_reader_duplicate_and_shared_name(tmp_path):
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'test', 'synthetic', 'test')
    row = dict(patient_id=sb.CANDIDATES[0], timepoint='baseline', channel='A', mean='1', observed='true', split='train', unit='patient_timepoint')
    path, manifest = write_train(tmp_path, extra=row)
    with pytest.raises(sb.ContractError, match='Duplicate'):
        sb._read_train_file(path, meta, panel, manifest)
    shared = tmp_path / 'protein_summary.csv'
    shared.write_text('not opened')
    with pytest.raises(sb.ContractError, match='Shared'):
        sb._read_train_file(shared, meta, panel, manifest)


def test_real_entry_auth_checked_before_expression_open(case, tmp_path, monkeypatch):
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'test', 'synthetic', 'test')
    monkeypatch.setattr(sb, 'load_metadata', lambda path: meta)
    def bomb(*args, **kwargs):
        raise AssertionError('Expression must not be opened')
    monkeypatch.setattr(sb, '_read_train_file', bomb)
    with pytest.raises(sb.ContractError, match='Authorization object'):
        sb.fit_train_file(plan_dir=tmp_path, train_csv=tmp_path/'nonexistent.csv', isolation={}, panel=panel, authorization={'training_authorized': True}, output_dir=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_no_target_channel_observations_rejected(case):
    meta, panel, data = case
    mask = data.target_mask.copy()
    mask[:, 0] = False
    summary = sb.synthetic_summary(meta, panel, data.patient_ids, data.baseline, data.on_nivo, target_mask=mask)
    with pytest.raises(sb.ContractError, match='no observed delta'):
        fit((meta, panel, summary))


def test_masked_ridge_intercept_unpenalized_and_constant_safe():
    x = np.full((10, 2), 7.)
    y = x + 3.
    tf = sb.FoldTransform.fit(x)
    for alpha in sb.ALPHAS:
        pred = sb._fit_predict(x, y, np.ones_like(x, dtype=bool), x[:2], tf, alpha)
        np.testing.assert_allclose(pred, 10.)


def test_population_variance_not_input_or_uncertainty(case):
    result = fit(case)
    assert 'uncertainty' not in result['metrics']
    assert 'not consumed' in result['population_variance']
    assert not any('variance' in key for row in result['oof'] for key in row)


def metadata_fixture(tmp_path, monkeypatch, *, bad_role=False):
    plan = {'candidate_patient_ids': list(sb.CANDIDATES), 'provisional_primary_channels': ['A'], 'source_sha256': {'protein_summary.csv': 'synthetic-source-hash'}}
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    (tmp_path / 'cv_group_plan.json').write_text(json.dumps(cv_plan(sb.CANDIDATES)))
    rows = []
    for group, role, earlier, fusion in ((sb.CANDIDATES, 'train_candidate_not_authorized', 'train', 'train'), (sb.PROTECTED, 'test_protected', 'test', 'train'), (sb.HOLD, 'conflict_hold', 'train', 'validation')):
        rows.extend(dict(Patient_ID=p, role=role, earlier_tonic_split=earlier, fusion_base_split=fusion) for p in group)
    if bad_role:
        rows[0]['fusion_base_split'] = 'test'
    with (tmp_path / 'patient_roles.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(sb, 'LOCKED_HASHES', {name: sb._sha((tmp_path / name).read_bytes()) for name in ('plan.json', 'cv_group_plan.json', 'patient_roles.csv')})


def test_real_preflight_code_path_opens_metadata_only(tmp_path, monkeypatch):
    metadata_fixture(tmp_path, monkeypatch)
    original = Path.read_bytes
    opened = []
    allowed = {'plan.json', 'patient_roles.csv', 'cv_group_plan.json', Path(sb.__file__).name}
    def guarded(path):
        assert path.name in allowed, 'Expression/clinical file access in preflight'
        opened.append(path.name)
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', guarded)
    def nofit(*a, **k):
        raise AssertionError('Fit occurred in preflight')
    monkeypatch.setattr(sb.FoldTransform, 'fit', nofit)
    result = sb.preflight(tmp_path)
    assert set(opened) == allowed
    assert result['counts'] == {'train_candidates': 23, 'protected_test': 15, 'conflict_hold': 16}
    assert result['fit_performed'] is False and result['ready_for_fit'] is False


def test_crosswalk_test_priority_cannot_be_relabeled_train(tmp_path, monkeypatch):
    metadata_fixture(tmp_path, monkeypatch, bad_role=True)
    with pytest.raises(sb.ContractError, match='Historical split role mismatch'):
        sb.load_metadata(tmp_path)


def test_mutated_synthetic_array_rejected(case):
    meta, panel, data = case
    approval = auth(meta, panel, data)
    data.baseline.setflags(write=True)
    data.baseline[0, 0] += 1.
    with pytest.raises(sb.ContractError, match='mutated'):
        sb.fit_synthetic(data, meta, panel, approval)


def test_paired_mae_delta_and_followup_equivalence():
    x = np.array([[2., 4.], [1., 3.]])
    y = np.array([[3., 7.], [2., 5.]])
    delta = np.array([[.4, .8], [.2, .6]])
    mask = np.ones_like(x, dtype=bool)
    scale = np.array([2., 3.])
    np.testing.assert_allclose(sb._patient_errors(y, x + delta, mask, scale), sb._patient_errors(y - x, delta, mask, scale))


def test_decimal_constant_scale_is_exactly_one():
    values = np.full((18, 2), 0.1)
    tf = sb.FoldTransform.fit(values)
    np.testing.assert_array_equal(tf.scale, [1., 1.])


@pytest.mark.parametrize('forbidden', ['hospital', 'Hospital_Data', 'clinical', 'outcomes', '医院', '结局'])
def test_valid_grant_cannot_open_hospital_or_outcomes(tmp_path, monkeypatch, forbidden):
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'test', 'synthetic fixture', 'keep all')
    monkeypatch.setattr(sb, 'load_metadata', lambda path: meta)
    grant = sb.Authorization(sb.REAL_STATEMENT, 'synthetic boundary test only', meta.patient_ids, meta.digest, sb.panel_digest(panel), 'synthetic-file-hash', sb._sha(Path(sb.__file__).read_bytes()))
    def bomb(*args, **kwargs):
        raise AssertionError('Forbidden expression reader invoked')
    monkeypatch.setattr(sb, '_read_train_file', bomb)
    with pytest.raises(sb.ContractError, match='outside the approved scope'):
        sb.fit_train_file(plan_dir=tmp_path, train_csv=tmp_path/forbidden/'isolated.csv', isolation={'isolated_sha256': 'synthetic-file-hash'}, panel=panel, authorization=grant, output_dir=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def shared_rows():
    rows = []
    for pid in sb.CANDIDATES:
        for timepoint in ('baseline', 'on_nivo'):
            rows.append(dict(level='patient_timepoint', Patient_ID=pid, Timepoint=timepoint, fov='', feature='A', n_observed='2', n_missing='0', mean='1.25', variance_population='IGNORED_VARIANCE'))
    # Unknown allowed mean is not converted or exported as a number.
    rows[0]['n_observed'], rows[0]['mean'] = '0', 'UNKNOWN_DO_NOT_CONVERT'
    for overrides in ({'Patient_ID': sb.PROTECTED[0]}, {'Patient_ID': sb.HOLD[0]}, {'Patient_ID': 'unapproved'}, {'level': 'fov'}, {'Timepoint': 'other'}, {'feature': 'Au'}):
        rows.append({**rows[1], 'mean': 'NONALLOWED_SECRET', 'n_observed': 'NONALLOWED_SECRET', **overrides})
    return rows


def test_preparation_filter_before_numeric_conversion():
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'tester', 'synthetic', 'keep all')
    output = sb._isolate_source_rows(shared_rows(), meta, panel)
    assert len(output) == 46
    assert output[0]['observed'] == 'false' and output[0]['mean'] == ''
    encoded = json.dumps(output)
    assert 'NONALLOWED_SECRET' not in encoded and 'IGNORED_VARIANCE' not in encoded
    assert {row['patient_id'] for row in output} == set(sb.CANDIDATES)


@pytest.mark.parametrize('invalid', ['duplicate', 'missing', 'nonfinite', 'count'])
def test_preparation_invalid_allowed_grid(invalid):
    meta = fake_real_metadata()
    panel = sb.Panel(('A',), 'tester', 'synthetic', 'keep all')
    rows = shared_rows()
    if invalid == 'duplicate':
        rows.append(rows[1].copy())
    elif invalid == 'missing':
        rows.pop(1)
    elif invalid == 'nonfinite':
        rows[1]['mean'] = 'inf'
    else:
        rows[1]['n_observed'] = '-1'
    with pytest.raises(sb.ContractError):
        sb._isolate_source_rows(rows, meta, panel)


def test_preparation_full_synthetic_file_no_fit(tmp_path, monkeypatch):
    metadata_fixture(tmp_path, monkeypatch)
    panel = sb.Panel(('A',), 'tester', 'synthetic', 'keep all')
    source = tmp_path / 'protein_summary.csv'
    rows = shared_rows()
    with source.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = replace(sb.load_metadata(tmp_path), source_hashes=(('protein_summary.csv', sb._sha(source.read_bytes())),))
    monkeypatch.setattr(sb, 'load_metadata', lambda _: meta)
    def nofit(*a, **k):
        raise AssertionError('Preparation must not fit')
    monkeypatch.setattr(sb, '_nested', nofit)
    monkeypatch.setattr(sb.FoldTransform, 'fit', nofit)
    report = sb.export_train_input(plan_dir=tmp_path, source_summary_csv=source, panel=panel, output_dir=tmp_path/'isolated-new', explicit_prepare_authorization=True)
    assert report['fit_performed'] is False and report['fit_authorized'] is False
    exported = Path(report['train_csv'])
    assert sb._sha(exported.read_bytes()) == report['isolation']['isolated_sha256']
    assert 'NONALLOWED_SECRET' not in exported.read_text()
    parsed = sb._read_train_file(exported, meta, panel, report['isolation'])
    assert parsed.baseline.shape == (23, 1) and not parsed.baseline_mask[0, 0]
    with pytest.raises(sb.ContractError, match='new directory'):
        sb.export_train_input(plan_dir=tmp_path, source_summary_csv=source, panel=panel, output_dir=tmp_path/'isolated-new', explicit_prepare_authorization=True)
    source.write_text(source.read_text() + '\n')
    with pytest.raises(sb.ContractError, match='source hash mismatch'):
        sb.export_train_input(plan_dir=tmp_path, source_summary_csv=source, panel=panel, output_dir=tmp_path/'bad-source', explicit_prepare_authorization=True)
    assert not (tmp_path/'bad-source').exists()


def test_preparation_auth_before_any_io(tmp_path, monkeypatch):
    def noio(*args, **kwargs):
        raise AssertionError('Preparation authorization must precede I/O')
    monkeypatch.setattr(sb, 'load_metadata', noio)
    for flag in (False, 'true', 1, None):
        with pytest.raises(sb.ContractError, match='preparation authorization'):
            sb.export_train_input(plan_dir=tmp_path, source_summary_csv=tmp_path/'never.csv', panel=None, output_dir=tmp_path/'out', explicit_prepare_authorization=flag)
    assert not (tmp_path/'out').exists()


def test_preparation_panel_confirmation_before_source_io(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, 'load_metadata', lambda _: fake_real_metadata())
    def no_source(*a, **k):
        raise AssertionError('Unconfirmed panel must not open source')
    monkeypatch.setattr(Path, 'read_bytes', no_source)
    panel = sb.Panel(('A',), '', 'synthetic', 'keep all')
    with pytest.raises(sb.ContractError, match='confirmation required'):
        sb.export_train_input(plan_dir=tmp_path, source_summary_csv=tmp_path/'protein_summary.csv', panel=panel, output_dir=tmp_path/'out', explicit_prepare_authorization=True)
    assert not (tmp_path/'out').exists()
