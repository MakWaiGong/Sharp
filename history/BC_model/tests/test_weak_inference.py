"""Validation-only synthetic weak inference, not clinical or external evaluation."""
import copy
import pytest
import torch
from test_weak_joint_integration import weak, data, combine
from bc_model.joint_training import train_joint, load_joint_checkpoint
from bc_model.weak_inference import predict_weak_validation_patient


def test_weak_validation_inference_matches_saved_validation_and_preserves_mode(tmp_path):
    m = weak()
    training = combine(data(m, 'p1', 0), data(m, 'p2', 1))
    validation = data(m, 'v1', 1, 'validation')
    r = train_joint(m, training, validation_data=validation, output_dir=tmp_path/'run',
                    task_mode='C', max_optimizer_steps=2, seed=9)
    assert r['validation']['rows'][0]['status'] == 'available'
    loaded, meta = load_joint_checkpoint(r['checkpoint'], trust_checkpoint=True)
    loaded.train()
    rng = torch.random.get_rng_state().clone()
    actual = predict_weak_validation_patient(loaded, validation['observations'],
                                              coverage=meta['coverage'], endpoint_name='pCR')
    assert actual['status'] == 'available' and actual['calibrated'] is False
    assert actual['probability'] == pytest.approx(r['validation']['rows'][0]['probability'])
    assert loaded.training and torch.equal(rng, torch.random.get_rng_state())


def test_untrained_weak_c_is_unavailable_and_forbidden_splits_rejected(tmp_path):
    m = weak()
    training = combine(data(m, 'p1', 0), data(m, 'p2', 1))
    val = data(m, 'v1', 1, 'validation')
    r = train_joint(m, training, output_dir=tmp_path/'run', task_mode='C', max_optimizer_steps=1)
    actual = predict_weak_validation_patient(m, val['observations'], coverage=r['coverage'], endpoint_name='pCR')
    assert actual['status'] == 'unavailable' and 'probability' not in actual
    for split in ('train', 'test', 'external'):
        other = copy.deepcopy(val['observations']); other[0]['split'] = split
        with pytest.raises(PermissionError):
            predict_weak_validation_patient(m, other, coverage=r['coverage'], endpoint_name='pCR')
    hospital = copy.deepcopy(val['observations']); hospital[0]['source_id'] = 'TNBC_hospital_40'
    with pytest.raises(PermissionError):
        predict_weak_validation_patient(m, hospital, coverage=r['coverage'], endpoint_name='pCR')
