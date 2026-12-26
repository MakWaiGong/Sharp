"""Synthetic invariant tests, NOTrealSTAIG integration unless native_fit selected.

Default -k 'not native_fit': actual local STAIGNet loaded from model.py without
package __init__, synthetic graph builder substituted. No fake encoder. These
checks do NOT claim native graph/pretraining or real-data training succeeded.
Explicit native_fit test requires full STAIG dependencies; it fails, never skips,
when unavailable. All observations are synthetic.
"""
import copy
import hashlib
import importlib.util
from pathlib import Path
from dataclasses import replace

import pytest
import torch

import bc_model.joint_staig as fusion
from bc_model.joint_model import JointBCModel
from bc_model.joint_training import train_joint, evaluate_joint, load_joint_checkpoint, _fusion_coverage
from test_joint_training import model, observation, bundle, bounded_threads

SOURCE = Path(__file__).resolve().parents[3] / 'third_party/STAIG-main/staig/model.py'


def synthetic_graph(x, pos, groups, k):
    """NOTrealSTAIG test graph; real positions/groups, no substituted encoder."""
    edges = []
    for group in groups.unique():
        ix = torch.where(groups == group)[0]
        if len(ix) > 1:
            dist = torch.cdist(pos[ix], pos[ix])
            dist.fill_diagonal_(float('inf'))
            for i, row in enumerate(dist):
                for j in torch.argsort(row)[:min(k, len(ix)-1)]:
                    edges.extend([(int(ix[i]), int(ix[j])), (int(ix[j]), int(ix[i]))])
    edge_index = torch.tensor(sorted(set(edges)), dtype=torch.long, device=x.device).T if edges else torch.empty((2, 0), dtype=torch.long, device=x.device)
    return None, edge_index


@pytest.fixture
def contracts(monkeypatch):
    spec = importlib.util.spec_from_file_location('_staig_actual_model_contract_test', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(fusion, '_native_model', lambda: module.STAIGNet)
    monkeypatch.setattr(fusion, '_source_contract', lambda: {'implementation': 'NOTrealSTAIG integration: real model.py only',
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()})
    monkeypatch.setattr(fusion, 'native_graph', synthetic_graph)


def enabled():
    old = model()
    adapter = fusion.JointSTAIGAdapter(old.registry.keys[:3], 'a' * 64, old.config.d_model,
                                      net_config={'hidden_dim': 5, 'proj_dim': 5}, n_neighbors=1)
    return JointBCModel(old.config, old.registry, condition_names=old.virtual.condition_names,
                        response_endpoint_names=old.virtual.response_endpoint_names, staig_adapter=adapter)


def bind(obs):
    block = obs['block']
    block.metadata.update(unit_ids=[obs['record_id'] + ':' + str(i) for i in range(len(block.x))],
                          staig_preprocessing_sha256='a' * 64,
                          staig_source_feature_keys=list(block.metadata['selected_canonical_keys']))
    return obs


def mark_fixture_fitted(m, obs):
    # NOTrealSTAIG: simulate contract state only, not successful native training.
    m.staig_adapter.fit_record = {'status': 'fitted', 'successful_steps': 1,
        'record_ids': [obs['record_id']], 'patient_ids': [obs['patient_key']],
        'isolation_keys': [obs['isolation_key']], 'unit_ids_sha256': 'b' * 64,
        'notice': 'NOTrealSTAIG synthetic invariant fixture, no native fit performed'}


def test_disabled_old_contract_and_numerical_behavior_no_import(monkeypatch, tmp_path):
    monkeypatch.setattr(fusion, '_native_model', lambda: pytest.fail('BC-only must not import STAIG'))
    m = model()
    assert set(m.get_extra_state()) == {'format', 'registry', 'virtual_contract', 'reconstruction', 'geometry'}
    assert not any('staig' in key for key in m.state_dict())
    data = bundle(m, spatial=True)
    result = train_joint(m, data, output_dir=tmp_path/'old', max_optimizer_steps=1)
    restored, _ = load_joint_checkpoint(result['checkpoint'], True)
    b = data['observations'][0]['block']
    m.eval()
    torch.testing.assert_close(m.reconstruct(b, b.x, b.expanded_feature_mask)['prediction'],
                               restored.reconstruct(b, b.x, b.expanded_feature_mask)['prediction'], rtol=0, atol=0)
    assert 'staig_fusion' not in result['coverage']


def test_mask_hidden_values_never_change_a_context(contracts, monkeypatch):
    m = enabled().eval()
    obs = bind(observation(m, 'a', 'p', spatial=True))
    mark_fixture_fitted(m, obs)
    b = obs['block']
    visible = b.expanded_feature_mask.clone()
    visible[:, 1] = False
    captured = []
    original = m.staig_adapter.net.forward
    def record(x, edges):
        captured.append(x.clone())
        return original(x, edges)
    monkeypatch.setattr(m.staig_adapter.net, 'forward', record)
    a = m.reconstruct(b, b.x, visible)
    modified = b.x.clone()
    modified[:, 1] = 1.e9
    other = replace(b, x=modified)
    c = m.reconstruct(other, other.x, visible)
    assert len(captured) == 2 and torch.equal(captured[0], captured[1])
    assert not bool(captured[0][:, 1].any())
    torch.testing.assert_close(a['prediction'], c['prediction'], rtol=0, atol=0)
    assert a['staig_fusion']['status'] == 'fused'
    assert not m.staig_adapter.net.training
    assert all(not p.requires_grad for p in m.staig_adapter.net.parameters())


def test_forward_reconstruction_masks_before_adapter(contracts, monkeypatch):
    m = enabled()
    obs = bind(observation(m, 'a', 'p', spatial=True))
    mark_fixture_fitted(m, obs)
    captured = []
    original = m.staig_adapter.context
    def record(block, registry, **kw):
        captured.append(block)
        return original(block, registry, **kw)
    monkeypatch.setattr(m.staig_adapter, 'context', record)
    output = m.forward_reconstruction(obs['block'], generator=torch.Generator().manual_seed(11))
    assert torch.equal(captured[0].expanded_feature_mask, output['visible_mask'])
    assert not bool(captured[0].x[output['target_mask']].any())


@pytest.mark.parametrize('change,reason', [('protein','non_rna'),('pos','no_coordinates'),
    ('groups','no_physical_group_ids'),('panel','panel_not_completely_measured'),('units','missing_or_duplicate_unit_ids'),
    ('sources','nonunique_or_missing_source_feature_keys')])
def test_explicit_fallback(contracts, change, reason):
    m = enabled()
    obs = bind(observation(m, 'a', 'p', spatial=True))
    b = obs['block']
    if change == 'protein': b = replace(b, modality='protein')
    if change == 'pos': b = replace(b, pos=None)
    if change == 'groups': b = replace(b, group_ids=None)
    if change == 'panel': b.feature_mask[0, 0] = False
    if change == 'units': b.metadata['unit_ids'] = ['same'] * len(b.x)
    if change == 'sources': b.metadata['staig_source_feature_keys'] = ['same'] * len(b.feature_ids)
    context, status = m.staig_adapter.context(b, m.registry)
    assert context is None and status == {'status': 'not_fused', 'reason': reason}


def test_untrained_fitted_projection_coverage(contracts, tmp_path):
    m = enabled()
    data = bundle(m, spatial=True)
    obs = bind(data['observations'][0])
    assert _fusion_coverage(m, data)['observations'][0]['reason'] == 'native_net_untrained'
    mark_fixture_fitted(m, obs)
    assert _fusion_coverage(m, data)['observations'][0]['projection_status'] == 'untrained'
    net_sha = fusion.parameter_sha(m.staig_adapter.net)
    before = m.staig_adapter.projection.weight.detach().clone()
    run = train_joint(m, data, output_dir=tmp_path/'run', max_optimizer_steps=1)
    assert run['coverage']['staig_fusion']['contract']['projection_consumed_steps'] == 1
    assert not torch.equal(before, m.staig_adapter.projection.weight)
    assert fusion.parameter_sha(m.staig_adapter.net) == net_sha
    assert m.core is m.virtual.core
    restored, meta = load_joint_checkpoint(run['checkpoint'], True)
    assert restored.get_extra_state() == m.get_extra_state()
    for key, value in m.state_dict().items():
        if isinstance(value, torch.Tensor): torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    validation = bundle(m, split='validation', patient='val', spatial=True)
    bind(validation['observations'][0])
    before = copy.deepcopy(m.state_dict())
    coverage = copy.deepcopy(run['coverage'])
    first = evaluate_joint(m, validation, coverage=coverage)
    second = evaluate_joint(m, validation, coverage=coverage)
    assert first == second and coverage == run['coverage']
    for key, value in before.items():
        if isinstance(value, torch.Tensor): assert torch.equal(value, m.state_dict()[key])
        else: assert value == m.state_dict()[key]
    with pytest.raises(FileExistsError): train_joint(m, data, output_dir=tmp_path/'run')
    assert evaluate_joint(restored, validation, coverage=meta['coverage']) == first


def test_b_c_context_order_and_baseline_guard(contracts, monkeypatch):
    m = enabled()
    a = bind(observation(m, 'a', 'p', spatial=True))
    b = bind(observation(m, 'b', 'p', spatial=True))
    mark_fixture_fitted(m, a)
    captured = []
    original = m.virtual.forward_patient
    def record(blocks, **kwargs):
        captured.extend(kwargs['unit_contexts'])
        return original(blocks, **kwargs)
    monkeypatch.setattr(m.virtual, 'forward_patient', record)
    blocks = [b['block'], a['block']]
    expected = [m.staig_adapter.context(v, m.registry)[0] for v in blocks]
    m.forward_context(blocks, condition_id=0, transition_mode='drug')
    assert len(captured) == 2
    for actual, want in zip(captured, expected): torch.testing.assert_close(actual, want)
    post = bind(observation(m, 'post', 'p', spatial=True, phase='post'))
    with pytest.raises(ValueError, match='baseline'): m.forward_context([post['block']])


def test_graph_and_feature_permutation_alignment(contracts):
    m = enabled()
    obs = bind(observation(m, 'a', 'p', spatial=True))
    mark_fixture_fitted(m, obs)
    b = obs['block']
    b.group_ids = torch.tensor([0,0,1,1])
    _, edges = synthetic_graph(b.x, b.pos, b.group_ids, 2)
    assert torch.equal(b.group_ids[edges[0]], b.group_ids[edges[1]])
    expected = m.staig_adapter.context(b, m.registry)[0]
    ix = torch.tensor([2,0,1])
    meta = copy.deepcopy(b.metadata)
    meta['selected_canonical_keys'] = [meta['selected_canonical_keys'][i] for i in ix]
    meta['staig_source_feature_keys'] = list(meta['selected_canonical_keys'])
    permuted = replace(b, x=b.x[:,ix], feature_mask=b.feature_mask[:,ix], feature_ids=b.feature_ids[ix], metadata=meta)
    torch.testing.assert_close(expected, m.staig_adapter.context(permuted, m.registry)[0])


def test_factory_and_identity_guard(contracts, tmp_path):
    m = enabled()
    data = bundle(m, spatial=True)
    mark_fixture_fitted(m, bind(data['observations'][0]))
    c = m.staig_adapter.contract()
    c['factory'] = 'evil.module.Factory'
    with pytest.raises(ValueError, match='unregistered'): fusion.JointSTAIGAdapter.from_contract(c)
    with pytest.raises(PermissionError): fusion.fit_joint_staig(m, bundle(m, split='test'))
    with pytest.raises(ValueError, match='leakage'):
        evaluate_joint(m, bundle(m, split='validation'), coverage={'registry_sha256':m.registry.sha256,'A':{},'B':{},'C':{}})


def test_native_fit_full_dependencies_required(tmp_path):
    """Root-run only: real native graph + net + contrastive fit, SYNTHETIC data."""
    m = enabled()
    data = bundle(m, spatial=True)
    bind(data['observations'][0])
    for source in ('synthetic_b', 'synthetic_c', 'synthetic_d'):
        extra = bind(observation(m, source + '_base', source + '_patient', spatial=True))
        extra['source_id'] = source
        data['observations'].append(extra)
    result = fusion.fit_joint_staig(m, data, steps=8, seed=17)
    assert result['pretraining']['successful_steps'] == 8
    assert set(result['pretraining']['source_exposures'].values()) == {2}
    assert len(result['pretraining']['source_ids']) == 4
    assert len({e['source_id'] for e in result['pretraining']['sampling_events'][:4]}) == 4
    assert result['net_parameters_sha256'] != result['pretraining']['initial_net_parameters_sha256']
    assert all(not p.requires_grad for p in m.staig_adapter.net.parameters())
    native_sha = fusion.parameter_sha(m.staig_adapter.net)
    run = train_joint(m, data, output_dir=tmp_path/'native', max_optimizer_steps=1)
    assert fusion.parameter_sha(m.staig_adapter.net) == native_sha
    assert m.staig_adapter.projection_consumed_steps == 1
    restored, _ = load_joint_checkpoint(run['checkpoint'], True)
    assert restored.get_extra_state() == m.get_extra_state()
    val = bundle(m, split='validation', patient='native_val', spatial=True)
    bind(val['observations'][0])
    snapshot = copy.deepcopy(m.state_dict())
    record = copy.deepcopy(m.staig_adapter.fit_record)
    checked = evaluate_joint(m, val, coverage=run['coverage'])
    assert checked['staig_fusion']['observations'][0]['status'] == 'fused'
    assert m.staig_adapter.fit_record == record
    assert fusion.parameter_sha(m.staig_adapter.net) == native_sha
    for key, value in snapshot.items():
        if isinstance(value, torch.Tensor): assert torch.equal(value, m.state_dict()[key])
        else: assert value == m.state_dict()[key]
    assert not m.staig_adapter.net.training


def test_checkpoint_rejects_native_weight_tamper(contracts, tmp_path):
    m = enabled()
    data = bundle(m, spatial=True)
    mark_fixture_fitted(m, bind(data['observations'][0]))
    run = train_joint(m, data, output_dir=tmp_path/'valid', max_optimizer_steps=1)
    checkpoint = torch.load(run['checkpoint'], weights_only=True)
    key = next(k for k in checkpoint['model_state'] if k.startswith('staig_adapter.net.') and isinstance(checkpoint['model_state'][k], torch.Tensor))
    checkpoint['model_state'][key] = checkpoint['model_state'][key] + 1
    with (tmp_path/'tampered.pt').open('xb') as f:
        torch.save(checkpoint, f)
    with pytest.raises(ValueError, match='parameter SHA256'):
        load_joint_checkpoint(tmp_path/'tampered.pt', True)


def test_panel_is_subset_of_global_registry_without_extra_genes(contracts, monkeypatch):
    m = enabled()
    obs = bind(observation(m, 'a', 'p', spatial=True, ids=(3, 2, 0, 1)))
    mark_fixture_fitted(m, obs)
    values = []
    original = m.staig_adapter.net.forward
    def record(x, edges):
        values.append(x.clone())
        return original(x, edges)
    monkeypatch.setattr(m.staig_adapter.net, 'forward', record)
    block = obs['block']
    m.staig_adapter.context(block, m.registry)
    assert torch.equal(values[0], block.x[:, [2, 3, 1]])
    block.feature_ids = torch.tensor([3, 2, 0])
    block.x = block.x[:, :3]
    block.feature_mask = block.feature_mask[:, :3]
    block.metadata['selected_canonical_keys'] = block.metadata['selected_canonical_keys'][:3]
    block.metadata['staig_source_feature_keys'] = block.metadata['staig_source_feature_keys'][:3]
    _, status = m.staig_adapter.context(block, m.registry)
    assert status['reason'] == 'incomplete_panel'


def test_pretrain_source_balance_is_record_count_and_order_invariant():
    entries = [({'source_id': 'many', 'record_id': 'many_' + str(i)}, None) for i in range(25)]
    entries += [({'source_id': s, 'record_id': s + '_0'}, None) for s in ('rare_a', 'rare_b', 'rare_c')]
    first = list(fusion._source_balanced(entries, 8, 17))
    permuted = list(fusion._source_balanced(list(reversed(entries)), 8, 17))
    assert first == permuted
    sources = [entry[0]['source_id'] for entry in first]
    assert len(set(sources[:4])) == 4
    assert all(sources.count(source) == 2 for source in set(sources))
    assert len({e[0]['source_id'] for e in fusion._source_balanced(entries, 4, 17)}) == 4
