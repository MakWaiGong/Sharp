import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bc_model.multimodal_input import Feature
from bc_model.prepared_multimodal import (HARD_MAX_CELLS, from_gse338696_csr,
                                          from_tonic_protein, from_smart_matrix)


def args(features):
    return dict(unit='aoi', source_id='synthetic', source_file='synthetic-memory',
        transform_version='v1', sample_id='s1', patient_id='p1', timepoint='t1',
        input_phase='baseline', scale='raw', split='train', approved_sources=['synthetic'],
        approved_patients=['p1'], record_ids=['r1', 'r2', 'r3'],
        row_samples=['s1', 's1', 's2'], row_patients=['p1', 'p1', 'p2'],
        row_timepoints=['t1', 't1', 't2'], features=features,
        row_indices=[1, 0], feature_indices=[1, 0], max_cells=4)


def probes():
    return [Feature('PROBE:sourceA:p1', 'p1', gene_ids=('gene',)),
            Feature('PROBE:sourceB:p1', 'p1', 'control', ('gene',))]


def test_csr_zero_absence_controls_and_order():
    a = args(probes())
    counts = csr_matrix([[0, 4], [5, 0], [100, 200]])
    present = csr_matrix(np.array([[True, True], [True, False], [True, True]]))
    reasons = np.array([['observed', 'observed'], ['qc_failed', 'not_assayed'], ['observed', 'observed']])
    result = from_gse338696_csr(counts, present, reasons=reasons, **a)
    d = result.data
    assert d.record_ids == ('r2', 'r1')
    assert tuple(f.key for f in d.features) == ('PROBE:sourceB:p1', 'PROBE:sourceA:p1')
    assert d.values == ((None, 5), (4, 0))
    assert d.reasons == (('not_assayed', 'qc_failed'), ('observed', 'observed'))
    assert d.record_present == ((False, True), (True, True))
    assert d.feature_mask == ((False, False), (False, True))
    assert result.qc['usable_cells'] == 1 and result.qc['reason_counts']['observed'] == 2
    assert result.sample_id == 's1' and result.split == 'train'


def test_absence_is_unknown_without_evidence():
    a = args(probes())
    d = from_gse338696_csr(csr_matrix((3, 2)), np.array([[1, 1], [1, 0], [1, 1]], dtype=bool), **a).data
    assert d.values[0][0] is None and d.reasons[0][0] == 'unknown'
    assert d.values[1][1] == 0 and d.reasons[1][1] == 'observed'


def test_tonic_and_smart_preserve_raw_and_missing():
    features = [Feature('PROTEIN:tonic:A', 'A'), Feature('PROTEIN:tonic:C', 'C', 'control')]
    a = args(features)
    vals = np.array([[0, 12], [None, 9], [3, 4]], dtype=object)
    mask = np.array([[True, True], [False, True], [True, True]])
    reasons = np.array([['observed', 'observed'], ['not_assayed', 'qc_failed'], ['observed', 'observed']])
    details = np.array([[None, None], ['panel', 'flag'], [None, None]], dtype=object)
    r = from_tonic_protein(vals, mask, reasons=reasons, reason_details=details, **a)
    assert r.data.values == ((9, None), (12, 0))
    assert r.data.reason_details[0] == ('flag', 'panel')
    assert r.data.feature_mask == ((False, False), (False, True))
    with pytest.raises(ValueError, match='probe or explicitly mapped RNA'):
        from_smart_matrix(vals, mask, modality='protein', reasons=reasons, **a)


@pytest.mark.parametrize('change', [
    {'split': 'test'}, {'approved_sources': []}, {'approved_patients': []},
    {'row_indices': [2]}, {'row_indices': [0, 0]}, {'feature_indices': [0, 0]},
    {'row_indices': slice(None)}, {'max_cells': 3}, {'max_cells': HARD_MAX_CELLS + 1},
    {'record_ids': ['dup', 'dup', 'r3']}, {'row_timepoints': ['t2', 't1', 't2']},
    {'row_samples': ['other', 's1', 's2']},
])
def test_reject_unapproved_or_ambiguous_selection(change):
    a = args(probes()); a.update(change)
    with pytest.raises(ValueError):
        from_gse338696_csr(csr_matrix((3, 2)), np.ones((3, 2), dtype=bool), **a)


def test_nonzero_at_absent_and_nonboolean_mask_rejected():
    a = args(probes())
    counts = csr_matrix([[1, 0], [0, 0], [0, 0]])
    mask = np.ones((3, 2), dtype=bool); mask[0, 0] = False
    with pytest.raises(ValueError, match='nonzero'):
        from_gse338696_csr(counts, mask, **a)
    with pytest.raises(ValueError, match='boolean'):
        from_gse338696_csr(counts, mask.astype(int), **a)


def test_approval_checked_before_matrix_value_access():
    class Guarded:
        shape = (3, 2)
        def __getitem__(self, key):
            raise AssertionError('values accessed before approval')
    a = args(probes()); a['split'] = 'test'
    with pytest.raises(ValueError, match='train'):
        from_gse338696_csr(Guarded(), np.ones((3, 2), dtype=bool), **a)


def test_duplicate_csr_indices_rejected():
    values = csr_matrix((np.array([1, 2]), np.array([0, 0]), np.array([0, 2, 2, 2])), shape=(3, 2))
    assert not values.has_canonical_format
    with pytest.raises(ValueError, match='duplicate'):
        from_gse338696_csr(values, np.ones((3, 2), dtype=bool), **args(probes()))


def test_smart_unknown_patient_uses_approved_source_isolation_not_fake_patient():
    a = args(probes())
    a.update(source_id='SMART_synthetic', source_file='synthetic-memory', sample_id='run1',
             patient_id=None, timepoint=None, input_phase='unknown',
             approved_sources=['SMART_synthetic'], approved_patients=[],
             isolation_key='SMART_source_isolation', approved_isolation_keys=['SMART_source_isolation'],
             row_samples=['run1', 'run1', 'run1'], row_patients=[None, None, None],
             row_timepoints=[None, None, None])
    data = np.array([[0, 1], [2, 3], [4, 5]], dtype=object)
    result = from_smart_matrix(data, np.ones((3, 2), dtype=bool), modality='probe', **a)
    assert result.data.patient_id is None and result.data.timepoint is None
    assert result.data.input_phase == 'unknown' and result.isolation_key == 'SMART_source_isolation'
    bad = dict(a, approved_isolation_keys=[])
    with pytest.raises(ValueError, match='approved isolation'):
        from_smart_matrix(data, np.ones((3, 2), dtype=bool), modality='probe', **bad)


def test_on_treatment_is_preserved_and_hospital_source_rejected():
    a = args(probes()); a['input_phase'] = 'on_treatment'
    result = from_gse338696_csr(csr_matrix((3, 2)), np.ones((3, 2), dtype=bool), **a)
    assert result.data.input_phase == 'on_treatment'
    a['source_file'] = '/data/yat/BC/TNBC_hospital_40/synthetic'
    with pytest.raises(PermissionError, match='sealed'):
        from_gse338696_csr(csr_matrix((3, 2)), np.ones((3, 2), dtype=bool), **a)
