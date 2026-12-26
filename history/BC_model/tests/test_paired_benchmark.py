"""Synthetic evidence only, never load trial participants or upstream code."""
import math
import pytest

from bc_model.paired_benchmark import compare_oof
from bc_model.task_protocol import ECOLOGY, REMODELING, RESPONSE


def rows(values, key='value'):
    return [dict(patient=f'synthetic_{i}', fold=f'outer_{i % 2}', reason='missing' if v is None else None,
                 **{key: v}) for i, v in enumerate(values)]


def score(targets=(0, 3, None), baseline=(1, 1), added=(0, 2), task=REMODELING):
    return compare_oof(task, rows(targets, 'target'), {'static': rows(baseline), 'added': rows(added)[::-1]},
                       reference='static')


def test_density_is_patient_paired_and_zero_is_observed():
    result = score()
    assert result['n_eligible'] == 2 and result['eligible_fraction'] == 2/3
    assert result['excluded'] == {'synthetic_2': 'missing'}
    assert result['methods']['static']['score'] == 1.5
    method = result['methods']['added']
    assert method['score'] == .5 and method['mean_improvement'] == 1 and method['wins'] == 2
    assert method['patient_improvement'] == {'synthetic_0': 1, 'synthetic_1': 1}


def test_failed_predictions_do_not_change_the_denominator_or_earn_a_score():
    for result in (score(added=(None, 2)), score(baseline=(None, 2))):
        assert result['methods']['added']['mean_improvement'] is None
        assert result['n_eligible'] == 2
        failed = [r for r in result['methods'].values() if r['failed']]
        assert failed[0]['score'] is None and failed[0]['n_predicted'] == 1


def test_response_and_single_class():
    result = score((0, 1), (.5, .5), (.2, .8), '重塑辅助的临床响应预测')['methods']['added']
    assert result['mean_improvement'] == pytest.approx(math.log(1.6))
    assert result['brier'] == pytest.approx(.04) and result['auroc'] == 1
    only = score((0, 0), (.5, .5), (1, 0), RESPONSE)['methods']['added']
    assert only['auroc'] is only['auprc'] is None and math.isfinite(only['score'])


@pytest.mark.parametrize('error', ['duplicate', 'missing', 'fold', 'no_reason', 'extra', 'nan'])
def test_reject_mismatched_or_invalid_rows(error):
    other = rows([.1, .9])
    if error == 'duplicate': other.append(other[0])
    if error == 'missing': other.pop()
    if error == 'fold': other[1]['fold'] = 'different'
    if error == 'no_reason': other[0]['value'] = None
    if error == 'extra': other[0]['future_area'] = 1
    if error == 'nan': other[0]['value'] = float('nan')
    with pytest.raises(ValueError):
        compare_oof(RESPONSE, rows([0, 1], 'target'), {'static': rows([.1, .2]), 'added': other}, reference='static')


def test_no_incompatible_task_or_invalid_outcome():
    for kwargs in (dict(task=ECOLOGY), dict(task=RESPONSE), dict(targets=(-1, 0)),
                   dict(task=RESPONSE, targets=(0, 1), added=(0, 1.1)), dict(targets=(None, None))):
        with pytest.raises(ValueError):
            score(**kwargs)
