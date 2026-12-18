"""Synthetic-only patient bag contract tests; no real data or training."""
from dataclasses import replace
from copy import deepcopy
import json

import pytest
import torch

from bc_model.feature_registry import FeatureRegistry
from bc_model.multimodal_input import Feature, prepare_input
from bc_model.schemas import ObservationBlock
from bc_model.patient_input_v2 import (PatientBlockInput, from_multimodal,
                                      build_patient_bags, validate_split_isolation)
from bc_model.task_protocol import ECOLOGY, REMODELING, RESPONSE, TASKS


def fixture(n=7, modality='rna', patient='p1', phase='baseline', timepoint='t0',
            sample='s1', split='train', isolation='i1', coords=False):
    key = {'rna': 'RNA:G1', 'probe': 'PROBE:p:v1', 'protein': 'PROTEIN:p:v1'}[modality]
    registry = FeatureRegistry.from_training_keys([key], 'synthetic-v1')
    data = prepare_input(source_id='synthetic', source_file='memory', transform_version='v1',
        modality=modality, unit='cell', scale='synthetic', record_ids=[f'r{i}' for i in range(n)],
        features=[Feature(key, 'g1')], values=[[float(i)] for i in range(n)],
        reasons=[['observed']] * n, record_present=[[True]] * n, patient_id=patient,
        timepoint=timepoint, input_phase=phase,
        coordinates=[[float(i), 0.] for i in range(n)] if coords else None,
        spatial_groups=['fov1'] * n if coords else None)
    item = from_multimodal(data, registry, sample_id=sample, assay_id=0, unit_id=0,
                           split=split, isolation_key=isolation)
    return registry, item


def build(item, registry, **kw):
    return build_patient_bags([item], registry, bag_size=kw.pop('bag_size', 3),
                              n_bags=kw.pop('n_bags', 3), **kw)


def test_disjoint_short_bags_reproducible_and_no_mutation():
    reg, item = fixture()
    before = deepcopy(item.block)
    result = build(item, reg, seed=9)
    again = build(item, reg, seed=9)
    assert [b.n_obs for b in result.bags] == [3, 3, 1]
    ids = [uid for b in result.bags for uid in b.metadata['patient_input_v2']['unit_ids']]
    assert len(ids) == len(set(ids)) == 7
    assert [b.metadata for b in result.bags] == [b.metadata for b in again.bags]
    assert ids != [uid for b in build(item, reg, seed=10).bags for uid in b.metadata['patient_input_v2']['unit_ids']]
    assert item.block.metadata == before.metadata
    assert torch.equal(item.block.x, before.x)
    result.bags[0].x.fill_(99)
    result.bags[0].metadata['multimodal_input_v1']['values'][0][0] = 99
    assert torch.equal(item.block.x, before.x)
    assert item.block.metadata == before.metadata


def test_slice_all_row_fields_and_raw_metadata():
    reg, item = fixture(coords=True)
    n = item.block.n_obs
    b = replace(item.block, pi_prior=torch.tensor([[1., 0.]] * n),
                pi_valid=torch.ones(n, dtype=torch.bool), pi_confidence=torch.arange(n) / n,
                lr_prior=torch.arange(n * 4).float().reshape(n, 2, 2),
                lr_valid=torch.ones(n, 2, 2, dtype=torch.bool), u=torch.arange(n).float()[:, None],
                targets={'clinical': torch.tensor([1.])}, target_masks={'clinical': True})
    item = replace(item, block=b, row_metadata={'quality': list(range(n))}, typed_labels_available=True)
    for out in build(item, reg).bags:
        meta = out.metadata['patient_input_v2']
        ix = meta['selected_indices']
        for field in ('x', 'feature_mask', 'pos', 'group_ids', 'pi_prior', 'pi_valid',
                      'pi_confidence', 'lr_prior', 'lr_valid', 'u'):
            assert torch.equal(getattr(out, field), getattr(b, field)[ix])
        raw = out.metadata['multimodal_input_v1']
        assert len(raw['reasons']) == out.n_obs
        assert raw['record_ids'] == meta['unit_ids']
        assert raw['values'] == [[float(i)] for i in ix]
        assert meta['row_metadata']['quality'] == ix
        assert not out.targets and not out.target_masks
        assert out.condition_id == -1 and out.transition_mode == 'disabled'
        assert meta['original_sample_id'] == 's1'
    assert b.targets


@pytest.mark.parametrize('modality', ['rna', 'probe', 'protein'])
def test_namespace_and_basic_availability(modality):
    reg, item = fixture(modality=modality)
    result = build(item, reg)
    assert all(b.modality == modality for b in result.bags)
    assert not any(result.availability['spatial_input_available'])
    assert not any(result.availability['typed_input_available'])
    assert not any(result.availability['lr_input_available'])
    assert result.availability['trained_capability'] is False
    bad = replace(item, block=replace(item.block, modality='protein' if modality != 'protein' else 'rna'))
    with pytest.raises(ValueError, match='namespace'):
        build(bad, reg)


def test_image_embedding_and_reject_raw_summary():
    reg = FeatureRegistry.from_training_keys(['IMAGE_EMBEDDING:v1:d1'], 'synthetic')
    b = ObservationBlock(torch.ones(2, 1), torch.tensor([0]), torch.ones(1, dtype=torch.bool),
        patient_id='p1', sample_id='s', modality='image_embedding',
        metadata={'input_phase': 'unknown', 'spatial_unit': 'patch'})
    item = PatientBlockInput(b, 'synthetic', 'memory', 'v1', 'p1', None, 'unknown',
        'train', 'i1', 'patch', ('r0', 'r1'), ('p1', 'p1'), (None, None), ('synthetic', 'synthetic'))
    assert build(item, reg).bags[0].n_obs == 2
    for modality in ('raw_image', 'patient_summary'):
        with pytest.raises(ValueError):
            build(replace(item, block=replace(b, modality=modality)), reg)
    with pytest.raises(ValueError, match='unit'):
        build(replace(item, observation_unit='patient_summary'), reg)


@pytest.mark.parametrize('field,value', [('unit_ids', ('r0',) * 7),
    ('row_patients', ('p2',) * 7), ('row_sources', ('other',) * 7),
    ('row_timepoints', ('t1',) * 7), ('input_phase', 'post'), ('unit_ids', ('r0',))])
def test_bad_declarations(field, value):
    reg, item = fixture()
    with pytest.raises(ValueError):
        build(replace(item, **{field: value}), reg)


@pytest.mark.parametrize('split', ['test', 'hold', 'protected', 'holdout'])
def test_forbidden_declared_splits(split):
    reg, item = fixture()
    with pytest.raises(ValueError):
        build(replace(item, split=split), reg)


def test_split_patient_and_isolation_overlap():
    _, item = fixture()
    with pytest.raises(ValueError, match='overlap'):
        validate_split_isolation([item, replace(item, split='validation')])
    with pytest.raises(ValueError, match='overlap'):
        validate_split_isolation([item, replace(item, patient_id='p2', split='development')])
    validate_split_isolation([replace(item, split='val'), replace(item, split='validation')])
    reg, val = fixture(split='val')
    assert build(val, reg).split == 'validation'


@pytest.mark.parametrize('task', ['A', 'B', 'C', 'expression_moments', 'direct_response'])
def test_retired_task_cannot_select_random_spatial_sampling(task):
    reg, item = fixture(coords=True)
    with pytest.raises(ValueError, match='unknown research task'):
        build(item, reg, task=task)


def test_unknown_identity_only_for_generic_encoding():
    reg, item = fixture(patient=None, timepoint=None, phase='unknown')
    generic = build(item, reg)
    assert generic.patient_id is None and not generic.availability['research_task_declared']
    with pytest.raises(ValueError, match='known patient'):
        build(item, reg, task=RESPONSE)


@pytest.mark.parametrize('task', [None, *TASKS])
@pytest.mark.parametrize('source', ['hospital_development_v1', '/output/hospital_c_morphology_pilot_20261216/x',
                                    'NeoTRIP', 'TNBC-HOSPITAL-40', 'sealed_external', '医院_CosMx'])
def test_restricted_sources_cannot_use_generic_or_research_path(task, source):
    reg, item = fixture(coords=True)
    with pytest.raises(PermissionError, match='sealed'):
        build(replace(item, source_file=source), reg, task=task, bag_size=7)


@pytest.mark.parametrize('task', TASKS)
def test_research_inputs_preserve_each_field_and_reject_partial_sampling(task):
    reg, item = fixture(coords=True)
    raw = deepcopy(item.block.metadata['multimodal_input_v1'])
    raw['spatial_groups'] = ['left', 'right', 'left', 'right', 'left', 'right', 'left']
    from bc_model.multimodal_input import MultimodalInput
    item = from_multimodal(MultimodalInput.from_json(json.dumps(raw)), reg, sample_id='fovs',
                           assay_id=0, unit_id=0, split='train', isolation_key='i1')
    result = build(item, reg, task=task, bag_size=4, n_bags=2)
    assert result.availability['task'] == task
    assert result.availability['sampling'] == ['intact_input_group'] * 2
    assert result.availability['trained_capability'] is False
    assert [b.metadata['patient_input_v2']['selected_indices'] for b in result.bags] == [[0, 2, 4, 6], [1, 3, 5]]
    for b in result.bags:
        assert len(b.group_ids.unique()) == 1
        assert len(set(b.metadata['multimodal_input_v1']['spatial_groups'])) == 1
        assert not b.targets and not b.target_masks
    for size, count in ((3, 2), (4, 1)):
        with pytest.raises(ValueError, match='intact spatial groups'):
            build(item, reg, task=task, bag_size=size, n_bags=count)
    wrong_group = replace(item.block, group_ids=torch.zeros_like(item.block.group_ids))
    with pytest.raises(ValueError, match='original field of view'):
        build(replace(item, block=wrong_group), reg, task=task, bag_size=7)


def test_full_name_and_sealed_source_guard():
    reg, item = fixture(coords=True)
    assert build(item, reg, task='微环境空间生态状态表征', bag_size=7).availability['task'] == ECOLOGY
    for field, value in [('source_id', 'TNBC-HOSPITAL-40'), ('source_file', '/sealed/hospital_tnbc_40/sample')]:
        sealed = deepcopy(item)
        sealed.block.metadata['multimodal_input_v1'][field] = value
        if field == 'source_id':
            sealed = replace(sealed, row_sources=(value,) * len(sealed.unit_ids))
        with pytest.raises(PermissionError, match='sealed'):
            build(replace(sealed, **{field: value}), reg, task=REMODELING, bag_size=7)


def test_fragmented_field_is_not_two_independent_views():
    reg, item = fixture(coords=True, n=2)
    raw = deepcopy(item.block.metadata['multimodal_input_v1'])
    raw['record_ids'] = ['extra1','extra2']
    from bc_model.multimodal_input import MultimodalInput
    def make():
        return from_multimodal(MultimodalInput.from_json(json.dumps(raw)), reg, sample_id='s2',
                               assay_id=0, unit_id=0, split='train', isolation_key='i1')
    with pytest.raises(ValueError, match='split across blocks'):
        build_patient_bags([item,make()], reg, bag_size=2, n_bags=2, task=ECOLOGY)
    raw['spatial_groups'] = ['fov2']*2
    result = build_patient_bags([item,make()], reg, bag_size=2, n_bags=2, task=ECOLOGY)
    assert result.availability['row_counts'] == [2,2]


@pytest.mark.parametrize('task', TASKS)
def test_research_inputs_are_baseline_only(task):
    for phase in ('unknown', 'post', 'on_treatment'):
        reg, item = fixture(phase=phase, coords=True)
        with pytest.raises(ValueError, match='baseline'):
            build(item, reg, task=task)
    reg, item = fixture(patient=None, coords=True)
    with pytest.raises(ValueError, match='known patient'):
        build(item, reg, task=task)
    reg, item = fixture()
    if task == ECOLOGY:
        with pytest.raises(ValueError, match='coordinates'):
            build(item, reg, task=task)
    else:
        assert task in (REMODELING, RESPONSE)
        assert build(item, reg, task=task).availability['sampling'] == ['nonspatial_sample'] * 3


def test_multiple_blocks_reject_duplicates_patients_splits_time():
    reg, item = fixture()
    with pytest.raises(ValueError, match='duplicate'):
        build_patient_bags([item, item], reg, bag_size=3, n_bags=2)
    for kwargs in ({'patient': 'p2'}, {'split': 'val'}, {'timepoint': 't1'}, {'phase': 'post'}):
        _, other = fixture(sample='s2', **kwargs)
        with pytest.raises(ValueError):
            build_patient_bags([item, other], reg, bag_size=3, n_bags=2)
    _, other = fixture(sample='s2')
    with pytest.raises(ValueError, match='observation IDs'):
        build_patient_bags([item, other], reg, bag_size=3, n_bags=2)


def test_missing_masks_and_no_spatial_fabrication():
    reg, item = fixture(coords=True)
    no_groups = replace(item, block=replace(item.block, group_ids=None))
    with pytest.raises(ValueError, match='spatial group'):
        build(no_groups, reg)
    no_coords = replace(item, block=replace(item.block, pos=None))
    assert all(b.pos is None for b in build(no_coords, reg).bags)
    assert not any(build(no_coords, reg).availability['spatial_input_available'])
    for fields in ({'feature_mask': None},
                   {'pi_prior': torch.ones(7, 1), 'pi_valid': None},
                   {'feature_ids': torch.tensor([0, 1])}):
        with pytest.raises(ValueError):
            build(replace(item, block=replace(item.block, **fields)), reg)


def test_target_metadata_rejected_and_unknown_metadata_not_guessed():
    reg, item = fixture()
    with pytest.raises(ValueError, match='metadata'):
        build(replace(item, row_metadata={'clinical_label': [0] * 7}), reg)
    with pytest.raises(ValueError, match='unrecognized'):
        build(replace(item, block=replace(item.block, metadata={**item.block.metadata, 'extra': list(range(7))})), reg)
    with pytest.raises(ValueError, match='N rows'):
        build(replace(item, row_metadata={'quality': [1]}), reg)


def test_empty_and_invalid_bag_sizes():
    reg, item = fixture(n=1)
    assert [b.n_obs for b in build(item, reg, bag_size=8, n_bags=4).bags] == [1]
    with pytest.raises(ValueError):
        build_patient_bags([], reg, bag_size=3, n_bags=2)
    for kw in ({'bag_size': 0}, {'n_bags': 0}, {'bag_size': True}, {'seed': True}):
        with pytest.raises(ValueError):
            build(item, reg, **kw)


def test_bridge_dropped_rows_preserve_source_indices_and_valid_zero():
    reg, item = fixture(n=3)
    from bc_model.multimodal_input import MultimodalInput
    raw = deepcopy(item.block.metadata['multimodal_input_v1'])
    raw['values'][1] = [None]
    raw['record_present'][1] = [False]
    raw['reasons'][1] = ['missing_value']
    import json
    data = MultimodalInput.from_json(json.dumps(raw))
    adapted = from_multimodal(data, reg, sample_id='s1', assay_id=0, unit_id=0,
                              split='train', isolation_key='i1')
    result = build(adapted, reg, bag_size=5)
    bag = result.bags[0]
    assert bag.n_obs == 2
    assert set(bag.metadata['patient_input_v2']['unit_ids']) == {'r0', 'r2'}
    assert set(bag.metadata['original_row_indices']) == {0, 2}
    assert bag.feature_mask.all() and 0. in bag.x
    assert len(bag.metadata['multimodal_input_v1']['values']) == 2


def test_row_order_invariant_selection_and_global_rng_unchanged():
    reg, item = fixture()
    from bc_model.multimodal_input import MultimodalInput
    import json
    raw = deepcopy(item.block.metadata['multimodal_input_v1'])
    for key in ('record_ids', 'values', 'reasons', 'record_present'):
        raw[key].reverse()
    reordered = from_multimodal(MultimodalInput.from_json(json.dumps(raw)), reg,
        sample_id='s1', assay_id=0, unit_id=0, split='train', isolation_key='i1')
    state = torch.random.get_rng_state().clone()
    a = build(item, reg, seed=71)
    b = build(reordered, reg, seed=71)
    assert torch.equal(state, torch.random.get_rng_state())
    assert [x.metadata['patient_input_v2']['unit_ids'] for x in a.bags] == [x.metadata['patient_input_v2']['unit_ids'] for x in b.bags]


def test_pi_lr_without_label_evidence_not_available():
    reg, item = fixture(coords=True)
    b = replace(item.block, pi_prior=torch.ones(7, 1), pi_valid=torch.ones(7, dtype=torch.bool),
                lr_prior=torch.ones(7, 1, 1), lr_valid=torch.ones(7, dtype=torch.bool))
    result = build(replace(item, block=b), reg)
    assert all(result.availability['spatial_input_available'])
    assert not any(result.availability['typed_input_available'])
    assert not any(result.availability['lr_input_available'])
    with pytest.raises(ValueError, match='lr_valid'):
        build(replace(item, block=replace(b, lr_valid=None)), reg)


def test_probe_engineering_patient_and_context_forward():
    from bc_model.schemas import ModelConfig
    from bc_model.probe_model import ProbeBCModel, ProbeJointBCModel
    reg, item = fixture(modality='probe')
    config = ModelConfig(n_features=reg.n_features, feature_registry_sha256=reg.sha256)
    result = build(item, reg, task=RESPONSE)
    core = ProbeBCModel(config, reg).eval()
    joint = ProbeJointBCModel(config, reg, condition_names=['c0', 'c1', 'c2'],
                             response_endpoint_names=['e0', 'e1']).eval()
    with torch.no_grad():
        out = core.forward_patient(result.bags)
        bound = [replace(b, metadata={**b.metadata,
                    'condition_names': list(joint.virtual.condition_names),
                    'response_endpoint_names': list(joint.virtual.response_endpoint_names)})
                 for b in result.bags]
        ctx = joint.forward_context(bound)
    assert torch.isfinite(out['response_logit']).all()
    assert isinstance(ctx, dict)
    assert result.availability['trained_capability'] is False
