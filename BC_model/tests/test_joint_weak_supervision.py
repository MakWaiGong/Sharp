"""Pure synthetic bridge tests; no training and no real patient data."""
import copy

import pytest
import torch

from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.joint_model import JointBCModel
from bc_model.weak_supervision import PatientWeakSupervisor
from bc_model.joint_weak_supervision import joint_weak_loss


def model_and_bundle():
    torch.manual_seed(1)
    registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B', 'RNA:C'], 'synthetic-v1')
    config = ModelConfig(n_features=3, feature_registry_sha256=registry.sha256,
                         d_model=8, n_regions=2, n_layers_base=1, n_layers_transition=1,
                         n_cell_types=2, n_conditions=1, n_response_endpoints=1,
                         u_dim=0, use_pi_branch=False, k_neighbors=1, dropout=0.)
    model = JointBCModel(config, registry, condition_names=('synthetic_condition',),
                         response_endpoint_names=('native_binary',))
    observations, endpoints = [], []
    for i in range(2):
        patient = f'synthetic_patient_{i}'
        rid = f'synthetic_sample_{i}'
        metadata = {'feature_index_scope': 'frozen_train_registry', 'registry_sha256': registry.sha256,
                    'registry_n_features': 3, 'selected_canonical_keys': list(registry.keys),
                    'input_phase': 'baseline', 'spatial_unit': 'cell',
                    'condition_names': ['synthetic_condition'], 'response_endpoint_names': ['native_binary']}
        block = ObservationBlock(torch.tensor([[0., float(i), 2.], [1., 3., 4.]]),
                                 torch.arange(3), torch.ones((2, 3), dtype=torch.bool),
                                 sample_id=rid, patient_id=patient, metadata=metadata)
        observations.append({'record_id': rid, 'source_id': 'synthetic_source', 'patient_key': patient,
            'isolation_key': patient, 'sample_id': rid, 'phase': 'baseline', 'split': 'train',
            'modality': 'rna', 'unit': 'cell', 'block': block,
            'metric_scale': 'train_feature_standardized_v1', 'source_sha256': 'a' * 64})
        endpoints.append({'endpoint_key': patient + '_ep', 'source_id': 'synthetic_source',
            'patient_key': patient, 'baseline_ids': [rid], 'endpoint_id': 0,
            'endpoint_name': 'native_binary', 'response': i, 'condition_name': None,
            'condition_id': -1, 'transition_mode': 'disabled', 'context_key': 'baseline_only',
            'label_evidence': 'synthetic only'})
    return model, {'observations': observations, 'distributions': [],
                   'endpoints': endpoints, 'unavailable': []}


def test_bridge_uses_checked_baseline_patient_bags_and_head_gradients():
    model, data = model_and_bundle()
    weak = PatientWeakSupervisor(model.core, [('synthetic_source', 'native_binary')], freeze_encoder=False)
    out = joint_weak_loss(model, weak, data, max_blocks=2, seed=1)
    assert out['split'] == 'train' and out['loss'].ndim == 0
    item = out['by_endpoint'][('synthetic_source', 'native_binary')]
    assert item['status'] == 'available' and item['n_patients'] == 2
    assert len({o['patient_id'] for o in item['outputs']}) == 2
    out['loss'].backward()  # synthetic gradient test only; no optimizer or training
    assert weak.heads[0].weight.grad is not None
    assert any(p.grad is not None for p in model.core.backbone.parameters())


def test_one_class_head_is_unavailable_and_has_no_loss():
    model, data = model_and_bundle()
    weak = PatientWeakSupervisor(model.core, [('synthetic_source', 'native_binary')], freeze_encoder=False)
    data['endpoints'][1]['response'] = 0
    out = joint_weak_loss(model, weak, data, max_blocks=1)
    assert out['loss'] is None
    assert out['by_endpoint'][('synthetic_source', 'native_binary')]['reason'] == 'training_fold_requires_both_classes'


@pytest.mark.parametrize('case', ['test', 'post', 'hospital', 'duplicate'])
def test_disallowed_or_misaligned_inputs_fail_before_forward(case):
    model, data = model_and_bundle()
    weak = PatientWeakSupervisor(model.core, [('synthetic_source', 'native_binary')], freeze_encoder=False)
    if case == 'test':
        data['observations'][0]['split'] = 'test'
    elif case == 'post':
        data['observations'][0]['phase'] = 'post'
        data['observations'][0]['block'].metadata['input_phase'] = 'post'
    elif case == 'hospital':
        data['observations'][0]['source_id'] = 'TNBC_hospital_40'
    else:
        item = copy.deepcopy(data['endpoints'][0]); item['endpoint_key'] = 'other_endpoint_key'
        data['endpoints'].append(item)
    with pytest.raises((ValueError, PermissionError)):
        joint_weak_loss(model, weak, data, max_blocks=2)


def test_unregistered_source_and_shared_core_freeze_are_explicit():
    model, data = model_and_bundle()
    wrong = PatientWeakSupervisor(model.core, [('different_source', 'native_binary')], freeze_encoder=False)
    with pytest.raises(ValueError, match='not registered'):
        joint_weak_loss(model, wrong, data, max_blocks=2)
    frozen = PatientWeakSupervisor(model.core, [('synthetic_source', 'native_binary')], freeze_encoder=True)
    with pytest.raises(ValueError, match='acknowledgement'):
        joint_weak_loss(model, frozen, data, max_blocks=2)
    out = joint_weak_loss(model, frozen, data, max_blocks=2, allow_shared_frozen_core=True)
    out['loss'].backward()
    assert frozen.heads[0].weight.grad is not None
    assert all(p.grad is None for p in model.core.parameters())


def test_staig_is_not_silently_ignored_by_weak_bridge():
    model, data = model_and_bundle()
    weak = PatientWeakSupervisor(model.core, [('synthetic_source', 'native_binary')], freeze_encoder=False)
    model.staig_adapter = torch.nn.Identity()
    with pytest.raises(ValueError, match='does not yet apply STAIG context'):
        joint_weak_loss(model, weak, data, max_blocks=2)


def test_standalone_weak_does_not_pool_mixed_units():
    model, data = model_and_bundle()
    weak = PatientWeakSupervisor(model.core, [('synthetic_source', 'native_binary')], freeze_encoder=False)
    other = data['observations'][1]
    other['unit'] = 'spot'
    other['block'].unit_id = 1
    other['block'].metadata['spatial_unit'] = 'spot'
    with pytest.raises(ValueError, match='one modality and unit'):
        joint_weak_loss(model, weak, data, max_blocks=2)
