"""In-memory controls for keyed spatial scoring; no cohort or model required."""
from copy import deepcopy
from math import log2

import numpy as np
import pytest

from bc_model.benchmark_spatial import spatial_scores


def _case(jsd=False):
    def field(name, labels):
        cells = [f'cell-{i}' for i in range(len(labels))]
        row = dict(field=name, cells=cells, labels=labels)
        if jsd:
            # First nine form a clique. Additional centers point to 1..8 only.
            row['neighbors'] = [[j for j in range(9) if j != i][-8:] for i in range(len(labels))]
        return row

    plan = dict(metric='field_patient_jsd' if jsd else 'patient_macro_f1',
                n_classes=4, methods=['baseline', 'candidate'])
    first = [field('small', [0] * 9 if jsd else [0, 1]), field('large', [0] * (18 if jsd else 3))]
    last = [field('small', [0] * 10 if jsd else [1])]
    roster = [dict(patient='private-z', fold='B', target=first, reason=None),
              dict(patient='private-x', fold='C', target=None, reason='not measured'),
              dict(patient='private-a', fold='A', target=last, reason=None)]
    # Reverse patients, fields and cells; identifiers are local to their parents.
    perfect = []
    for row in [roster[2], roster[0]]:
        value = [dict(field=f['field'], cells=f['cells'][::-1], labels=f['labels'][::-1])
                 for f in reversed(row['target'])]
        perfect.append(dict(patient=row['patient'], fold=row['fold'], value=value, reason=None))
    other = deepcopy(perfect)
    if jsd:
        other[1]['value'][1]['labels'] = [1] * 9
        other[0]['value'][0]['labels'][-1] = 1  # cell-0, not the last target cell
    else:
        other[1]['value'][1]['labels'][0] = 2  # predicted-only class
    return plan, roster, {'baseline': perfect, 'candidate': other}


def test_f1_pools_fields_within_patient_and_only_scores_union_classes():
    values, aux, failures, folds, excluded = spatial_scores(*_case())
    assert folds.tolist() == ['B', 'A'] and excluded == 1
    assert failures == {'baseline': 0, 'candidate': 0}
    np.testing.assert_allclose(values['baseline'], [1, 1])
    np.testing.assert_allclose(values['candidate'], [1/3, 1])
    assert aux['candidate'] == dict(pooled_macro_f1=pytest.approx(5/9), fields=3, cells=6,
                                    confusion=[[4, 0, 0, 0], [0, 1, 1, 0], [0]*4, [0]*4])


def test_jsd_directed_graph_bits_and_equal_fields_not_equal_cells():
    values, aux, failures, folds, excluded = spatial_scores(*_case(jsd=True))
    assert folds.tolist() == ['B', 'A'] and excluded == 1
    assert failures == {'baseline': 0, 'candidate': 0}
    assert aux['candidate'] == {'fields': 3, 'cells': 37}
    np.testing.assert_allclose(values['baseline'], [0, 0])

    def entropy(x):
        return -x * log2(x) - (1-x) * log2(1-x)

    # Disjoint vs identical fields of different sizes; cell-0 reaches 8/10 centers.
    divergence = entropy(1/16) - entropy(1/8)/2
    np.testing.assert_allclose(values['candidate'], [0.5, 8/10 * divergence])


@pytest.mark.parametrize('jsd', [False, True])
def test_failure_is_method_local_and_never_hides_malformed_rows(jsd):
    plan, roster, pred = _case(jsd)
    pred['baseline'][0].update(value=None, reason='private failure detail')
    values, aux, failures, folds, excluded = spatial_scores(plan, roster, pred)
    assert failures == {'baseline': 1, 'candidate': 0}
    assert set(values) == set(aux) == {'candidate'}
    assert len(values['candidate']) == len(folds) == 2 and excluded == 1
    assert 'private' not in repr((aux, failures))
    pred['baseline'][1]['value'][0]['cells'][0] = 'private-mismatch'
    with pytest.raises(ValueError) as error:
        spatial_scores(plan, roster, pred)
    assert 'private' not in str(error.value)


@pytest.mark.parametrize('change', [dict(metric='other'), dict(n_classes=1), dict(n_classes=4.0),
                                    dict(methods=['baseline']), dict(methods=['baseline', 'candidate'] * 2)])
def test_invalid_plan_or_unregistered_method(change):
    plan, roster, pred = _case()
    with pytest.raises(ValueError):
        spatial_scores({**plan, **change}, roster, pred)


@pytest.mark.parametrize('change', [dict(patient='private-z'), dict(patient=' '), dict(fold=' A'),
                                    dict(fold='B'), dict(reason='unexpected'), dict(extra=0),
                                    dict(value=None, reason=' '), dict(value=[]), dict(value={})])
def test_invalid_prediction_row_or_fold(change):
    plan, roster, pred = _case()
    pred['candidate'][0].update(change)
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)


@pytest.mark.parametrize('change', [dict(patient='private-z'), dict(fold=''), dict(reason=None),
                                    dict(reason=' '), dict(extra=0)])
def test_invalid_exclusion(change):
    plan, roster, pred = _case()
    roster[1].update(change)
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)


def test_excluded_fold_cannot_supply_a_second_eligible_fold():
    plan, roster, pred = _case()
    roster[2]['fold'] = 'B'
    for rows in pred.values():
        rows[0]['fold'] = 'B'
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)


def test_only_eligible_patients_exactly_once():
    plan, roster, pred = _case()
    pred['candidate'].pop()
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)
    pred['candidate'].append(dict(patient='private-x', fold='C', value=None, reason='not measured'))
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)


@pytest.mark.parametrize('change', [dict(field='large'), dict(field=''), dict(field='wrong'),
                                    dict(cells=['same', 'same']), dict(cells=['cell-0', 'wrong']),
                                    dict(cells=['cell-0'], labels=[0]), dict(labels=[0]),
                                    dict(labels=[0, 4]), dict(labels=[-1, 0]), dict(labels=[True, 0]),
                                    dict(labels=[1.0, 0]), dict(neighbors=[])])
@pytest.mark.parametrize('target', [False, True])
def test_invalid_fields_and_cell_coverage(change, target):
    plan, roster, pred = _case()
    field = roster[0]['target'][0] if target else pred['baseline'][1]['value'][1]
    field.update(change)
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)


@pytest.mark.parametrize('neighbors', [list(range(1, 8)), list(range(9)), list(range(8)),
                                       [1] * 8, [*range(1, 8), 9], [*range(1, 8), -1],
                                       [True, *range(2, 9)], [1.0, *range(2, 9)]])
def test_invalid_graph_rejected_even_when_all_methods_fail(neighbors):
    plan, roster, pred = _case(jsd=True)
    roster[0]['target'][0]['neighbors'][0] = neighbors
    for rows in pred.values():
        rows[1].update(value=None, reason='no inference')
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)


def test_only_roster_can_supply_a_complete_graph():
    plan, roster, pred = _case(jsd=True)
    graph = roster[2]['target'][0]['neighbors']
    pred['candidate'][0]['value'][0]['neighbors'] = graph
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)
    del pred['candidate'][0]['value'][0]['neighbors']
    graph.pop()
    with pytest.raises(ValueError):
        spatial_scores(plan, roster, pred)
