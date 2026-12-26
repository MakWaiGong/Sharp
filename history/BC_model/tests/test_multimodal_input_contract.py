import json

import pytest
import torch
import numpy as np

from bc_model.feature_registry import FeatureRegistry
from bc_model.multimodal_input import Feature, MultimodalInput, prepare_input, to_observation_block
from bc_model.schemas import ObservationBlock, ModelConfig
from bc_model.model import BCModel


def make(**overrides):
    args = dict(source_id='synthetic', source_file='synthetic.tsv', transform_version='none-v1',
                modality='rna', unit='spot', scale='unknown', record_ids=['r1', 'r2'],
                features=[Feature('RNA:gene1', 'gene1'), Feature('RNA:gene2', 'gene2')],
                values=[[0, None], [7, 3]], reasons=[['observed', 'unknown'], ['qc_failed', 'observed']],
                record_present=[[True, False], [True, True]])
    args.update(overrides)
    return prepare_input(**args)


def registry(*keys):
    return FeatureRegistry.from_training_keys(keys, 'synthetic-training-v1')


def bridge(data):
    return to_observation_block(data, registry(*(f.key for f in data.features)), sample_id='sample-1', assay_id=0, unit_id=0)


def test_zero_unknown_qc_and_raw_values():
    data = make()
    assert data.feature_mask == ((True, False), (False, True))
    block = bridge(data)
    assert block.x.tolist() == [[0, 0], [7, 3]]
    assert block.feature_mask.tolist() == [[True, False], [False, True]]
    assert block.patient_id is None
    assert block.metadata['multimodal_input_v1']['values'] == [[0, None], [7, 3]]
    assert block.targets == {} and block.target_masks == {}
    assert block.validate() is block


def test_all_reasons_and_all_missing_rows():
    data = make(values=[[0, None], [8, None]], reasons=[['observed', 'not_assayed'], ['qc_failed', 'missing_value']],
                record_present=[[True, True], [True, True]])
    block = bridge(data)
    assert block.n_obs == 1 and block.metadata['retained_row_indices'] == [0]
    assert block.metadata['multimodal_input_v1']['reasons'][1] == ['qc_failed', 'missing_value']
    empty = make(reasons=[['qc_failed', 'unknown'], ['qc_failed', 'qc_failed']])
    assert bridge(empty) is None


def test_absent_reason_requires_evidence_and_does_not_impute():
    data = make(values=[[0, None], [7, 3]],
                reasons=[['observed', 'not_assayed'], ['qc_failed', 'observed']],
                record_present=[[True, False], [True, True]],
                reason_details=[[None, 'explicit platform panel'], [None, None]])
    assert data.record_present[0][1] is False
    assert data.feature_mask[0][1] is False
    assert data.values[0][1] is None
    assert MultimodalInput.from_json(data.to_json()) == data


def test_absent_observed_and_shapes_rejected():
    with pytest.raises(ValueError): make(reasons=[['observed', 'observed'], ['qc_failed', 'observed']])
    with pytest.raises(ValueError): make(values=[[0], [7]])
    with pytest.raises(ValueError): make(record_present=[[True, False], [True, False]])
    with pytest.raises(ValueError): make(values=[[0, float('nan')], [7, 3]])
    with pytest.raises(ValueError): make(unit='patient')
    with pytest.raises(ValueError): make(features=[Feature('PROBE:v:p', 'p')])


def test_probe_multimap_preserved_no_rna_transport():
    d = make(modality='probe', unit='aoi', features=[Feature('PROBE:pkc1:p1', 'p1', gene_ids=('g1', 'g2')),
                                                     Feature('PROBE:pkc1:p2', 'p2', gene_ids=('g1',))])
    assert d.features[0].gene_ids == ('g1', 'g2')
    assert MultimodalInput.from_json(d.to_json()) == d
    block = bridge(d)
    assert block.modality == 'probe'
    assert block.metadata['bridge_transport_modality'] == 'probe'


def test_protein_control_and_namespace_identity():
    d = make(modality='protein', unit='cell', features=[Feature('PROTEIN:panel:gene1', 'gene1'),
                                                       Feature('PROTEIN:panel:control', 'control', 'control')],
             values=[[0, 99], [2, 100]], reasons=[['observed', 'observed'], ['observed', 'observed']],
             record_present=[[True, True], [True, True]])
    assert d.feature_mask == ((True, False), (True, False))
    block = bridge(d)
    assert block.x[0, 1] == 99 and not block.feature_mask[0, 1]
    r = registry('RNA:gene1', 'PROTEIN:panel:gene1', 'PROBE:panel:gene1')
    assert len(set(r.encode(['RNA:gene1', 'PROTEIN:panel:gene1', 'PROBE:panel:gene1']))) == 3


def test_spatial_coordinate_group_and_units():
    d = make(coordinates=[[0, 1], [2, 3]], spatial_groups=['fov1', 'fov2'], coordinate_unit='micrometer')
    b = bridge(d)
    assert b.pos.tolist() == [[0, 1], [2, 3]] and b.group_ids.tolist() == [0, 1]
    assert b.metadata['spatial_group_labels'] == ['fov1', 'fov2']
    assert d.spatial_ready
    no_group = make(coordinates=[[0, 1], [2, 3]])
    assert no_group.coordinate_unit is None and bridge(no_group).pos is None
    assert bridge(make()).pos is None
    with pytest.raises(ValueError): make(coordinate_unit='um')
    with pytest.raises(ValueError): make(coordinates=[[0, 1]])
    with pytest.raises(ValueError): make(spatial_groups=['fov1'])


def test_roundtrip_json_and_unknown_registry_key():
    d = make(patient_id='p1', timepoint='t1', input_phase='baseline',
             reason_details=[[None, 'DCC entry missing'], ['failed QC flag', None]])
    assert MultimodalInput.from_json(d.to_json()) == d
    b = to_observation_block(d, registry('RNA:gene1', 'RNA:gene2'), sample_id='s', assay_id=0, unit_id=0, dtype=torch.float32)
    assert b.x.dtype == torch.float32 and b.metadata['input_phase'] == 'baseline'
    assert b.metadata['spatial_unit'] == 'spot'
    assert b.metadata['multimodal_input_v1']['reason_details'][1][0] == 'failed QC flag'
    assert json.loads(d.to_json())['values'][0] == [0, None]
    with pytest.raises(ValueError, match='unknown canonical'):
        to_observation_block(d, registry('RNA:other'), sample_id='s', assay_id=0, unit_id=0)
    with pytest.raises(ValueError): MultimodalInput.from_json(d.to_json().replace('"version": 1', '"version": 2'))


@pytest.mark.parametrize('modality', ['rna', 'protein'])
def test_frozen_registry_synthetic_model_forward(modality):
    fs = ([Feature('RNA:g1', 'g1'), Feature('RNA:g2', 'g2')] if modality == 'rna' else
          [Feature('PROTEIN:panel:g1', 'g1'), Feature('PROTEIN:panel:g2', 'g2')])
    d = make(modality=modality, features=fs)
    r = registry(*(f.key for f in fs))
    block = to_observation_block(d, r, sample_id='s', assay_id=0, unit_id=0)
    config = ModelConfig(n_features=r.n_features, feature_registry_sha256=r.sha256)
    model = BCModel(config, registry=r).eval()
    with torch.no_grad():
        output = model(block)
    assert 'baseline' in output
    with pytest.raises(ValueError, match='requires a model bound'):
        BCModel(ModelConfig(n_features=r.n_features)).eval()(block)


def test_numpy_parsed_matrix_entry():
    data = make(values=np.array([[0.0, 1.0], [7.0, 3.0]]),
                reasons=np.array([['observed', 'observed'], ['qc_failed', 'observed']]),
                record_present=np.ones((2, 2), dtype=bool))
    assert data.feature_mask == ((True, True), (False, True))
    assert MultimodalInput.from_json(data.to_json()) == data


def test_legacy_interface_unchanged():
    b = ObservationBlock(x=torch.tensor([[0.0]]), feature_ids=torch.tensor([0]), feature_mask=torch.tensor([True]))
    assert b.validate() is b and b.patient_id == 'patient'
