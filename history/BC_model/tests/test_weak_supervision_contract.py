import io
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from bc_model.model import BCModel
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.weak_supervision import PatientWeakSupervisor, patient_binary_loss, sample_patient_bag


def block(sample='a', patient='p', phase='baseline', value=1.):
    return ObservationBlock(x=torch.full((3, 4), float(value)), feature_ids=torch.arange(4),
                            feature_mask=torch.ones(4, dtype=torch.bool), sample_id=sample,
                            patient_id=patient, metadata={'input_phase': phase})


def model(freeze=True):
    config = ModelConfig(n_features=4, d_model=8, n_regions=2, n_layers_base=1,
                         n_layers_transition=1, k_neighbors=1, dropout=0.)
    return PatientWeakSupervisor(BCModel(config), [('HCC', 'response'), ('GSE', 'R_NR')],
                                 freeze_encoder=freeze)


def forward(m, blocks, source='HCC', endpoint='response', **kw):
    return m(blocks, source=source, endpoint=endpoint, max_blocks=kw.get('max_blocks', 8), seed=kw.get('seed', 1))


def test_bag_order_sampling_and_validation():
    blocks = [block(str(i)) for i in range(20)]
    a = sample_patient_bag(blocks, max_blocks=4, seed=17)
    b = sample_patient_bag(list(reversed(blocks)), max_blocks=4, seed=17)
    assert [x.sample_id for x in a] == [x.sample_id for x in b]
    assert len(a) == 4 and len({x.sample_id for x in a}) == 4
    assert [x.sample_id for x in a] != [x.sample_id for x in sample_patient_bag(blocks, max_blocks=4, seed=18)]
    for bad in ([block(), block('b', patient='q')], [block(), block()], [block(phase='post')],
                [block(patient='unknown')], [block(sample='none')], [block(phase='unknown')]):
        with pytest.raises(ValueError): sample_patient_bag(bad, max_blocks=1)
    for n in (0, -1, True):
        with pytest.raises(ValueError): sample_patient_bag(blocks, max_blocks=n)


def test_real_bc_mean_order_and_no_target_leak():
    torch.manual_seed(12)
    m = model().eval()
    a, b = block('a', value=1), block('b', value=2)
    combined = forward(m, [b, a])
    expected = (forward(m, [a])['representation'] + forward(m, [b])['representation']) / 2
    torch.testing.assert_close(combined['representation'], expected)
    torch.testing.assert_close(combined['logit'], forward(m, [a, b])['logit'])
    labeled = replace(a, targets={'response': torch.tensor(1.)}, target_masks={'response': True},
                      horizon=99., horizon_known=True)
    torch.testing.assert_close(forward(m, [a])['logit'], forward(m, [labeled])['logit'])
    assert combined['sample_ids'] == ('a', 'b')


def test_endpoint_isolation_and_frozen_gradients():
    torch.manual_seed(2)
    m = model().train()
    assert not m.encoder.training and all(not p.requires_grad for p in m.encoder.parameters())
    out = forward(m, [block()])
    patient_binary_loss([out], [1], [True]).backward()
    assert m.heads[0].weight.grad is not None and m.heads[0].weight.grad.abs().sum() > 0
    assert m.heads[1].weight.grad is None
    assert all(p.grad is None for p in m.encoder.parameters())
    with pytest.raises(ValueError): forward(m, [block()], source='HCC', endpoint='R_NR')
    other = forward(m, [block(patient='q')], 'GSE', 'R_NR')
    with pytest.raises(ValueError): patient_binary_loss([out, other], [1, 0], [True, True])


def test_trainable_encoder_has_gradient():
    m = model(False).train()
    loss = patient_binary_loss([forward(m, [block()])], [0], [True])
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in m.encoder.parameters())


def test_mask_and_patient_reduction():
    a = {'patient_id': 'a', 'source': 's', 'endpoint': 'e', 'logit': torch.tensor(2., requires_grad=True)}
    b = {'patient_id': 'b', 'source': 's', 'endpoint': 'e', 'logit': torch.tensor(-1., requires_grad=True)}
    loss = patient_binary_loss([a, b], [1, float('nan')], [True, False])
    torch.testing.assert_close(loss, F.binary_cross_entropy_with_logits(a['logit'], torch.tensor(1.)))
    loss.backward()
    assert b['logit'].grad == 0
    z = patient_binary_loss([a, b], [None, None], [False, False])
    assert z.item() == 0 and z.requires_grad
    torch.testing.assert_close(patient_binary_loss([a, b], [1, 0], [True, True]),
                               F.binary_cross_entropy_with_logits(torch.stack([a['logit'], b['logit']]), torch.tensor([1., 0.])))
    for target in (None, float('nan'), -1, 2, [0, 1]):
        with pytest.raises(ValueError): patient_binary_loss([a], [target], [True])
    with pytest.raises(TypeError): patient_binary_loss([a], [0], [1])
    with pytest.raises(ValueError): patient_binary_loss([a, a], [1, None], [True, False])
    with pytest.raises(ValueError): patient_binary_loss([], [], [])


def test_checkpoint_weights_only_and_contract():
    m = model()
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    state = torch.load(buf, map_location='cpu', weights_only=True)
    model().load_state_dict(state)
    changed = PatientWeakSupervisor(BCModel(m.encoder.config), [('GSE', 'R_NR'), ('HCC', 'response')])
    before = {key: value.clone() for key, value in changed.named_parameters()}
    with pytest.raises(RuntimeError, match='contract mismatch'): changed.load_state_dict(state)
    for key, value in changed.named_parameters():
        torch.testing.assert_close(value, before[key])


def test_masked_features_and_registry_guard():
    m = model()
    bad = replace(block(), feature_mask=torch.zeros(4, dtype=torch.bool))
    with pytest.raises(ValueError, match='all-missing'): forward(m, [bad])
    local = lambda name: replace(block(name), metadata={'input_phase': 'baseline', 'feature_index_scope': 'local_smoke_only'})
    with pytest.raises(ValueError, match='registry'): forward(m, [local('a'), local('b')])
