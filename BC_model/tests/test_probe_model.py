"""Opt-in probe encoder tests use synthetic tensors only."""
import copy
import io
import pytest
import torch

from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig
from bc_model.model import BCModel
from bc_model.probe_model import ProbeBCModel
from bc_model.multimodal_input import Feature, prepare_input, to_observation_block
from bc_model.weak_supervision import PatientWeakSupervisor, patient_binary_loss


def setup_models():
    torch.manual_seed(5)
    keys = ['PROBE:pkc:rts1', 'PROBE:pkc:rts2', 'PROBE:pkc:negative', 'RNA:G1', 'PROTEIN:p:X']
    reg = FeatureRegistry.from_training_keys(keys, 'synthetic-only-v1')
    cfg = ModelConfig(n_features=reg.n_features, feature_registry_sha256=reg.sha256,
                      d_model=8, n_layers_base=1, n_layers_transition=1, n_regions=2,
                      n_cell_types=2, n_conditions=1, n_response_endpoints=1,
                      n_assays=1, n_unit_types=1, u_dim=0, use_pi_branch=False, dropout=0.)
    return BCModel(cfg, reg).eval(), reg


def probe_block(reg, *, patient='p1', sample='s1', first=0., second=None, phase='baseline'):
    data = prepare_input(source_id='synthetic_source', source_file='synthetic', transform_version='none',
        modality='probe', unit='roi', scale='unknown', record_ids=['roi1'],
        features=[Feature('PROBE:pkc:rts1', 'rts1', gene_ids=('a', 'b')),
                  Feature('PROBE:pkc:rts2', 'rts2'), Feature('PROBE:pkc:negative', 'negative', channel_kind='control')],
        values=[[first, second, 999]],
        reasons=[['observed', 'unknown' if second is None else 'observed', 'observed']],
        record_present=[[True, second is not None, True]], patient_id=patient, input_phase=phase)
    return to_observation_block(data, reg, sample_id=sample, assay_id=0, unit_id=0, dtype=torch.float32)


def test_opt_in_probe_forward_and_preservation_of_missing_and_controls():
    legacy, reg = setup_models()
    model = ProbeBCModel.from_legacy(legacy).eval()
    block = probe_block(reg)
    assert block.modality == 'probe'
    assert block.feature_mask.tolist() == [[True, False, False]]
    with pytest.raises(ValueError, match='unsupported modality'):
        legacy(block)
    result = model(block)
    assert torch.isfinite(result['baseline'].z).all()
    modified = copy.deepcopy(block)
    modified.x[0, 1] = 1000000.  # unknown must not affect representation
    modified.x[0, 2] = -1000000.  # control must not affect representation
    torch.testing.assert_close(result['baseline'].z, model(modified)['baseline'].z)
    measured_zero = probe_block(reg, second=0.)
    assert measured_zero.feature_mask.tolist() == [[True, True, False]]
    assert not torch.allclose(result['baseline'].z, model(measured_zero)['baseline'].z)


def test_probe_namespace_is_not_faked_and_checkpoint_roundtrip():
    legacy, reg = setup_models()
    model = ProbeBCModel.from_legacy(legacy).eval()
    wrong = probe_block(reg)
    wrong.feature_ids[0] = reg.encode(['RNA:G1'])[0]
    with pytest.raises(ValueError, match='only PROBE'):
        model(wrong)
    stream = io.BytesIO(); torch.save(model.state_dict(), stream); stream.seek(0)
    restored = ProbeBCModel(copy.deepcopy(model.config), reg).eval()
    restored.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True), strict=True)
    a = probe_block(reg)
    torch.testing.assert_close(model(a)['baseline'].z, restored(a)['baseline'].z)
    assert set(legacy.state_dict()).isdisjoint({'_extra_state', 'backbone.encoder.probe_modality_embedding'})


def test_legacy_weights_and_rna_output_unchanged():
    legacy, reg = setup_models()
    fresh = ProbeBCModel.from_legacy(legacy).eval()
    data = prepare_input(source_id='synthetic_source', source_file='synthetic', transform_version='none',
        modality='rna', unit='cell', scale='unknown', record_ids=['c1'],
        features=[Feature('RNA:G1', 'G1')], values=[[2.]], reasons=[['observed']],
        record_present=[[True]], patient_id='p1', input_phase='baseline')
    b = to_observation_block(data, reg, sample_id='s1', assay_id=0, unit_id=0, dtype=torch.float32)
    torch.testing.assert_close(legacy(b)['baseline'].z, fresh(b)['baseline'].z, rtol=0, atol=0)


def test_probe_patient_level_weak_loss_is_differentiable():
    legacy, reg = setup_models()
    model = ProbeBCModel.from_legacy(legacy)
    weak = PatientWeakSupervisor(model, [('synthetic_source', 'native_binary')], freeze_encoder=False)
    one = weak([probe_block(reg, patient='p1', sample='s1')], source='synthetic_source', endpoint='native_binary', max_blocks=2)
    two = weak([probe_block(reg, patient='p2', sample='s2', first=2.)], source='synthetic_source', endpoint='native_binary', max_blocks=2)
    loss = patient_binary_loss([one, two], [0., 1.], [True, True])
    loss.backward()  # synthetic gradient only; no optimizer or real data
    assert weak.heads[0].weight.grad is not None
    assert model.backbone.encoder.probe_value_encoder[0].weight.grad is not None
    with pytest.raises(ValueError, match='baseline'):
        weak([probe_block(reg, phase='post')], source='synthetic_source', endpoint='native_binary', max_blocks=2)


def test_probe_joint_contract_roundtrip_with_synthetic_fit(tmp_path):
    from bc_model.probe_model import ProbeJointBCModel
    from bc_model.joint_training import train_joint, load_joint_checkpoint
    legacy, reg = setup_models()
    joint = ProbeJointBCModel(copy.deepcopy(legacy.config), reg, condition_names=('c',),
                              response_endpoint_names=('source_R_NR',))
    block = probe_block(reg, second=1.)
    block.metadata.update({'condition_names': ['c'], 'response_endpoint_names': ['source_R_NR']})
    obs = {'record_id': 'synthetic_obs', 'source_id': 'synthetic_source', 'patient_key': 'p1',
           'isolation_key': 'p1', 'sample_id': 's1', 'phase': 'baseline', 'split': 'train',
           'modality': 'probe', 'unit': 'roi', 'block': block,
           'metric_scale': 'train_feature_standardized_v1', 'source_sha256': 'a' * 64}
    data = {'observations': [obs], 'distributions': [], 'endpoints': [], 'unavailable': []}
    # A single bounded synthetic optimizer step tests persistence, not real training.
    result = train_joint(joint, data, output_dir=tmp_path / 'probe', max_optimizer_steps=1)
    restored, _ = load_joint_checkpoint(result['checkpoint'], trust_checkpoint=True)
    assert isinstance(restored, ProbeJointBCModel)
    assert restored.get_extra_state()['probe_model_format'] == ProbeJointBCModel.FORMAT
    torch.testing.assert_close(restored.core.backbone.encoder.probe_modality_embedding,
                               joint.core.backbone.encoder.probe_modality_embedding)


def test_probe_joint_checked_weak_loss_on_two_synthetic_patients():
    from bc_model.probe_model import ProbeJointBCModel
    from bc_model.joint_weak_supervision import joint_weak_loss
    legacy, reg = setup_models()
    joint = ProbeJointBCModel(copy.deepcopy(legacy.config), reg, condition_names=('c',),
                              response_endpoint_names=('source_R_NR',))
    observations, endpoints = [], []
    for i in range(2):
        patient, rid = f'p{i}', f's{i}'
        block = probe_block(reg, patient=patient, sample=rid, second=1.)
        block.metadata.update({'condition_names': ['c'], 'response_endpoint_names': ['source_R_NR']})
        observations.append({'record_id': rid, 'source_id': 'synthetic_source', 'patient_key': patient,
            'isolation_key': patient, 'sample_id': rid, 'phase': 'baseline', 'split': 'train',
            'modality': 'probe', 'unit': 'roi', 'block': block,
            'metric_scale': 'train_feature_standardized_v1', 'source_sha256': 'a' * 64})
        endpoints.append({'endpoint_key': patient + '_response', 'source_id': 'synthetic_source',
            'patient_key': patient, 'baseline_ids': [rid], 'endpoint_id': 0,
            'endpoint_name': 'source_R_NR', 'response': i, 'condition_name': None,
            'condition_id': -1, 'transition_mode': 'disabled', 'context_key': 'baseline_only',
            'label_evidence': 'synthetic only'})
    bundle = {'observations': observations, 'distributions': [], 'endpoints': endpoints, 'unavailable': []}
    weak = PatientWeakSupervisor(joint.core, [('synthetic_source', 'source_R_NR')], freeze_encoder=False)
    result = joint_weak_loss(joint, weak, bundle, max_blocks=1)
    assert result['by_endpoint'][('synthetic_source', 'source_R_NR')]['n_patients'] == 2
    result['loss'].backward()
    assert joint.core.backbone.encoder.probe_value_encoder[0].weight.grad is not None
    assert weak.heads[0].weight.grad is not None


def test_probe_never_qualifies_for_staig_rna_path():
    from bc_model.joint_staig import JointSTAIGAdapter
    _, reg = setup_models()
    block = probe_block(reg)
    # The early modality gate runs before any network/graph or preprocessing.
    columns, reason = JointSTAIGAdapter.eligibility(None, block, reg)
    assert columns is None and reason == 'non_rna'


def test_real_probe_namespace_with_opt_in_weak_joint_synthetic(tmp_path):
    from bc_model.weak_joint_model import WeakJointBCModel
    from bc_model.joint_training import train_joint, load_joint_checkpoint
    legacy, reg = setup_models()
    joint = WeakJointBCModel(copy.deepcopy(legacy.config), reg, condition_names=('c',),
            response_endpoint_names=('source_R_NR',), endpoint_keys=[('synthetic_source', 'source_R_NR')],
            max_blocks=2, seed=4, probe_encoder=True)
    def patient_data(i, split):
        patient, rid = f'p{i}', f's{i}'
        block = probe_block(reg, patient=patient, sample=rid, second=1.)
        block.metadata.update({'condition_names': ['c'], 'response_endpoint_names': ['source_R_NR']})
        obs = {'record_id': rid, 'source_id': 'synthetic_source', 'patient_key': patient,
               'isolation_key': patient, 'sample_id': rid, 'phase': 'baseline', 'split': split,
               'modality': 'probe', 'unit': 'roi', 'block': block,
               'metric_scale': 'train_feature_standardized_v1', 'source_sha256': 'a' * 64}
        ep = {'endpoint_key': patient + '_response', 'source_id': 'synthetic_source',
              'patient_key': patient, 'baseline_ids': [rid], 'endpoint_id': 0,
              'endpoint_name': 'source_R_NR', 'response': i % 2, 'condition_name': None,
              'condition_id': -1, 'transition_mode': 'disabled', 'context_key': 'baseline_only',
              'label_evidence': 'synthetic only'}
        return obs, ep
    a, ae = patient_data(0, 'train'); b, be = patient_data(1, 'train')
    v, ve = patient_data(2, 'validation')
    train = {'observations': [a, b], 'distributions': [], 'endpoints': [ae, be], 'unavailable': []}
    val = {'observations': [v], 'distributions': [], 'endpoints': [ve], 'unavailable': []}
    result = train_joint(joint, train, validation_data=val, output_dir=tmp_path/'weak-probe',
                         task_mode='C', max_optimizer_steps=2, seed=4)
    assert result['validation']['rows'][0]['status'] == 'available'
    restored, _ = load_joint_checkpoint(result['checkpoint'], trust_checkpoint=True)
    assert isinstance(restored, WeakJointBCModel) and restored.probe_encoder
    torch.testing.assert_close(joint.weak_supervisor.heads[0].weight, restored.weak_supervisor.heads[0].weight)
