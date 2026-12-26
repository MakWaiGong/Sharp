"""Synthetic only: weak joint training, coverage and checkpoint contracts."""
import copy
import pytest
import torch
from test_joint_training import model as legacy_model, bundle
from bc_model.weak_joint_model import WeakJointBCModel
from bc_model.joint_training import train_joint, evaluate_joint, load_joint_checkpoint, _empty_coverage


def weak(*, probe=False):
    m = legacy_model()
    return WeakJointBCModel(m.config, m.registry, condition_names=('drug_a', 'drug_b'),
        response_endpoint_names=('pCR', 'HCC_response'),
        endpoint_keys=[('synthetic_source', 'pCR'), ('other', 'pCR'),
                       ('synthetic_source', 'HCC_response')],
        max_blocks=1, seed=77, probe_encoder=probe)


def data(m, patient, response, split='train', source='synthetic_source', endpoint=0):
    d = bundle(m, patient=patient, split=split)
    d['distributions'] = []
    d['observations'] = d['observations'][:1]
    d['observations'][0]['source_id'] = source
    e = d['endpoints'][0]
    e.update(source_id=source, response=response, endpoint_id=endpoint,
             endpoint_name=('pCR', 'HCC_response')[endpoint],
             transition_mode='disabled', condition_id=-1, condition_name=None)
    return d


def combine(*ds):
    return {k: sum((d[k] for d in ds), []) for k in ds[0]}


@pytest.mark.parametrize('probe', [False, True])
def test_one_step_roundtrip_and_source_coverage(tmp_path, probe):
    torch.set_num_threads(1)
    m = weak(probe=probe)
    assert m.weak_supervisor.encoder is m.core
    keys = list(m.state_dict())
    assert not any(k.startswith('weak_supervisor.encoder.') for k in keys)
    params = list(m.parameters())
    assert len(params) == len({id(p) for p in params})
    assert all(p.requires_grad for p in m.core.parameters())
    train = combine(data(m, 'p1', 0), data(m, 'p2', 1), data(m, 'p3', 1, source='other'))
    extra = copy.deepcopy(train['observations'][0])
    from dataclasses import replace
    extra['record_id'] = extra['sample_id'] = 'p1_second'
    extra['block'] = replace(extra['block'], sample_id='p1_second')
    train['observations'].append(extra)
    train['endpoints'][0]['baseline_ids'].append('p1_second')
    val = combine(data(m, 'v1', 1, 'validation'), data(m, 'v2', 0, 'validation', 'other'),
                  data(m, 'v3', 1, 'validation', endpoint=1))
    before = [h.weight.detach().clone() for h in m.weak_supervisor.heads]
    result = train_joint(m, train, validation_data=val, output_dir=tmp_path / 'run',
                         task_mode='C', max_optimizer_steps=2, seed=9)
    assert result['actual_optimizer_steps'] == 2
    assert not torch.equal(before[0], m.weak_supervisor.heads[0].weight)
    assert torch.equal(before[1], m.weak_supervisor.heads[1].weight)
    assert torch.equal(before[2], m.weak_supervisor.heads[2].weight)
    rows = result['validation']['rows']
    assert [r['status'] for r in rows] == ['available', 'unavailable', 'unavailable']
    event = result['loss_history'][0]['sampling_events']['C']
    assert event['bag_seed'] == 77 and len(event['selected_sample_ids']) == 1
    loaded, meta = load_joint_checkpoint(result['checkpoint'], True)
    assert isinstance(loaded, WeakJointBCModel) and loaded.probe_encoder == probe
    assert evaluate_joint(loaded, val, coverage=meta['coverage'], task_mode='C') == result['validation']
    assert torch.equal(loaded.weak_supervisor.heads[0].weight, m.weak_supervisor.heads[0].weight)


def test_no_classes_duplicate_leakage_and_test_rejected(tmp_path):
    m = weak()
    one = data(m, 'p1', 1)
    before = copy.deepcopy(m.weak_supervisor.state_dict())
    result = train_joint(m, one, output_dir=tmp_path / 'empty', task_mode='C')
    assert result['actual_optimizer_steps'] == 0 and not result['coverage']['C']
    assert torch.equal(before['heads.0.weight'], m.weak_supervisor.heads[0].weight)
    dup = copy.deepcopy(one)
    dup['endpoints'].append(copy.deepcopy(dup['endpoints'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        train_joint(m, dup, output_dir=tmp_path / 'dup', task_mode='C')
    with pytest.raises(ValueError, match='leakage'):
        train_joint(m, one, validation_data=data(m, 'p1', 0, 'validation'), output_dir=tmp_path / 'leak', task_mode='C')
    with pytest.raises(PermissionError):
        evaluate_joint(m, data(m, 'test1', 0, 'test'), coverage=_empty_coverage(m), task_mode='C')
    with pytest.raises(ValueError, match='STAIG'):
        WeakJointBCModel(m.config, m.registry, condition_names=('drug_a', 'drug_b'),
            response_endpoint_names=('pCR', 'HCC_response'), endpoint_keys=[('s', 'pCR')],
            max_blocks=1, staig_adapter=object())


def test_empty_endpoints_and_strict_head_contract(tmp_path):
    m = weak()
    empty = data(m, 'p1', 0)
    empty['endpoints'] = []
    result = train_joint(m, empty, output_dir=tmp_path / 'no_labels', task_mode='C')
    assert result['actual_optimizer_steps'] == 0 and result['coverage']['C'] == {}
    state = copy.deepcopy(m.state_dict())
    state['weak_supervisor._extra_state']['endpoint_keys'].reverse()
    original = m.weak_supervisor.heads[0].weight.detach().clone()
    with pytest.raises(RuntimeError, match='contract'):
        m.load_state_dict(state)
    assert torch.equal(original, m.weak_supervisor.heads[0].weight)


def _as_spot(d):
    obs = d['observations'][0]
    obs['unit'] = 'spot'
    obs['block'].metadata['spatial_unit'] = 'spot'
    obs['block'].unit_id = 1
    return d


def test_weak_c_coverage_cannot_cross_modality_unit(tmp_path):
    m = weak()
    train = combine(data(m, 'p1', 0), data(m, 'p2', 1))
    validation = _as_spot(data(m, 'v1', 1, 'validation'))
    result = train_joint(m, train, validation_data=validation, output_dir=tmp_path / 'heldout-unit',
                         task_mode='C', max_optimizer_steps=1, seed=9)
    assert result['validation']['rows'][0]['status'] == 'unavailable'
    assert 'not trained' in result['validation']['rows'][0]['reason']


def test_both_classes_must_exist_within_each_weak_unit(tmp_path):
    m = weak()
    # Overall both classes exist, but one appears only as cell and the other as spot.
    train = combine(data(m, 'p1', 0), _as_spot(data(m, 'p2', 1)))
    result = train_joint(m, train, output_dir=tmp_path / 'confounded', task_mode='C')
    assert result['actual_optimizer_steps'] == 0
    assert not result['coverage']['C']


def test_weak_patient_bag_does_not_infer_cross_unit_pairing(tmp_path):
    m = weak()
    train = data(m, 'p1', 0)
    other = _as_spot(data(m, 'p1', 0))['observations'][0]
    other['record_id'] = other['sample_id'] = 'p1_spot'
    from dataclasses import replace
    other['block'] = replace(other['block'], sample_id='p1_spot')
    train['observations'].append(other)
    train['endpoints'][0]['baseline_ids'].append('p1_spot')
    with pytest.raises(ValueError, match='one modality and unit'):
        train_joint(m, train, output_dir=tmp_path / 'mixed', task_mode='C')


def test_weak_validation_unavailable_until_both_classes_actually_consumed(tmp_path):
    m = weak()
    train = combine(data(m, 'p1', 0), data(m, 'p2', 1))
    validation = data(m, 'v1', 1, 'validation')
    result = train_joint(m, train, validation_data=validation, output_dir=tmp_path / 'one-step',
                         task_mode='C', max_optimizer_steps=1, seed=9)
    assert result['actual_optimizer_steps'] == 1
    row = result['validation']['rows'][0]
    assert row['status'] == 'unavailable' and 'did not consume both' in row['reason']
    assert 'probability' not in row and 'y_true' not in row


def test_legacy_inference_does_not_silently_use_wrong_response_head():
    from bc_model.joint_inference import predict_joint_patient
    with pytest.raises(ValueError, match='weak C inference is not implemented'):
        predict_joint_patient(weak(), [], coverage={}, endpoint_name='pCR')


def test_known_gse_source_label_is_not_silently_called_strict_pcr():
    base = legacy_model()
    with pytest.raises(ValueError, match='not established as strict pCR'):
        WeakJointBCModel(base.config, base.registry, condition_names=('drug_a', 'drug_b'),
            response_endpoint_names=('GSE246613_pCR', 'HCC_response'),
            endpoint_keys=[('TNBC_GSE246613', 'GSE246613_pCR')], max_blocks=1)


def test_weak_c_rejects_joint_mode_and_even_unreferenced_followup(tmp_path):
    m = weak()
    train = combine(data(m, 'p1', 0), data(m, 'p2', 1))
    with pytest.raises(ValueError, match='C-only'):
        train_joint(m, train, output_dir=tmp_path/'joint', task_mode='joint')
    post = copy.deepcopy(train['observations'][0])
    post['record_id'] = post['sample_id'] = 'p1_unreferenced_post'
    from dataclasses import replace
    post['phase'] = 'post'
    post['block'] = replace(post['block'], sample_id='p1_unreferenced_post',
                            metadata={**post['block'].metadata, 'input_phase': 'post'})
    train['observations'].append(post)
    with pytest.raises(ValueError, match='baseline observations only'):
        train_joint(m, train, output_dir=tmp_path/'post', task_mode='C')
    assert not (tmp_path/'joint').exists() and not (tmp_path/'post').exists()
