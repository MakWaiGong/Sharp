"""Synthetic research-description tests; no clinical thresholds or patient IO."""
import copy
import json

import numpy as np
import pytest

from bc_model.joint_explanations import (
    RULE_VERSION, classify_research_changes, describe_anchored_program_changes,
    freeze_research_rules,
)


KEYS = ['RNA:fixture:A', 'RNA:fixture:B', 'RNA:fixture:C']
BEFORE = np.array([[1., 2., 3.], [2., 4., 6.]])


def describe(**changes):
    args = dict(before_mask=np.ones((2, 3), dtype=bool), unit_ids=['u1', 'u2'],
                unit_kind='spot', value_scale='synthetic_scale',
                gene_set_reference='synthetic test set, not a biological claim',
                after=BEFORE + 1, after_mask=np.ones((2, 3), dtype=bool),
                after_unit_ids=['u1', 'u2'], after_value_scale='synthetic_scale',
                supervised_feature_keys=KEYS, prediction_provenance='synthetic checkpoint coverage')
    args.update(changes)
    return describe_anchored_program_changes(BEFORE, KEYS, {'example': KEYS[:2]}, **args)


def rules(**changes):
    spec = {'version': RULE_VERSION, 'rule_set_id': 'synthetic-rules',
            'provenance': 'synthetic fixture only, not recommended thresholds',
            'value_scale': 'synthetic_scale', 'source_scope': 'prespecified',
            'fixed_before_test': True,
            'rules': [{'label': 'synthetic-increase',
                       'all': [{'metric': 'program_delta::example', 'op': '>', 'threshold': 0.5}]}]}
    spec.update(changes)
    return spec


def test_common_anchored_change_and_no_causal_claim():
    result = describe()
    change = result['anchored_program_changes']['example']
    assert change['status'] == 'available'
    assert change['delta_mean'] == pytest.approx(1.)
    assert change['n_common_units'] == 2
    assert result['pcr_explanation']['status'] == 'not_established'
    assert result['spatial_remodeling']['status'] == 'unavailable'
    assert result['research_classification']['status'] == 'unavailable'
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('kwargs', [dict(supervised_feature_keys=[]), dict(prediction_provenance=None)])
def test_no_supervision_does_not_score_random_post_head(kwargs):
    result = describe(**kwargs)
    assert result['predicted_programs']['status'] == 'unavailable'
    assert result['anchored_program_changes']['example']['delta_mean'] is None


def test_stages_with_different_measured_members_are_not_subtracted():
    result = describe(before_mask=np.array([[True, False, True]] * 2),
                      after_mask=np.array([[False, True, True]] * 2), min_gene_coverage=0.5)
    assert result['baseline_programs']['example']['status'] == 'available'
    assert result['predicted_programs']['programs']['example']['status'] == 'available'
    assert result['anchored_program_changes']['example']['delta_mean'] is None


def test_uncovered_predicted_features_do_not_count_toward_gene_coverage():
    result = describe(supervised_feature_keys=KEYS[:1], min_gene_coverage=1.)
    assert result['predicted_programs']['programs']['example']['status'] == 'unavailable'


@pytest.mark.parametrize('kwargs', [dict(after_unit_ids=['u2', 'u1']),
    dict(after_value_scale='different_scale'), dict(after=np.ones((3, 3))),
    dict(after_mask=np.ones((2, 3), dtype=int))])
def test_bad_alignment_scale_shape_or_mask_rejected(kwargs):
    with pytest.raises(ValueError):
        describe(**kwargs)


def test_baseline_only_does_not_invent_followup():
    result = describe(after=None, after_mask=None, after_unit_ids=None, after_value_scale=None)
    assert result['baseline_programs']['example']['status'] == 'available'
    assert result['predicted_programs']['status'] == 'unavailable'


@pytest.mark.parametrize('kwargs', [dict(source_scope='test'), dict(source_scope='external'),
                                  dict(fixed_before_test=False)])
def test_test_or_external_derived_rules_rejected(kwargs):
    with pytest.raises(ValueError):
        freeze_research_rules(rules(**kwargs))


def test_rules_are_optional_frozen_nonexclusive_and_not_clinical():
    spec = rules()
    spec['rules'].append({'label': 'synthetic-second-label',
                         'all': [{'metric': 'program_delta::example', 'op': '<', 'threshold': 2}]})
    frozen = freeze_research_rules(spec)
    result = describe(frozen_rules=frozen)['research_classification']
    assert result['matched_labels'] == ['synthetic-increase', 'synthetic-second-label']
    assert result['causal_claim'] is False
    assert result['provenance_independently_verified'] is False


def test_missing_metrics_never_become_zero_or_negative_class():
    result = classify_research_changes({}, freeze_research_rules(rules()), value_scale='synthetic_scale')
    assert result['status'] == 'unavailable'
    assert result['matched_labels'] == []


def test_rule_tampering_or_scale_change_rejected():
    frozen = freeze_research_rules(rules())
    changed = copy.deepcopy(frozen)
    changed['rules'][0]['all'][0]['threshold'] = 10
    with pytest.raises(ValueError):
        classify_research_changes({}, changed, value_scale='synthetic_scale')
    with pytest.raises(ValueError):
        classify_research_changes({}, frozen, value_scale='another_scale')


@pytest.mark.parametrize('value', [float('nan'), float('inf'), True])
def test_nonfinite_and_boolean_thresholds_rejected(value):
    spec = rules()
    spec['rules'][0]['all'][0]['threshold'] = value
    with pytest.raises(ValueError):
        freeze_research_rules(spec)


def test_unmeasured_zero_and_unmeasured_nan_are_distinct():
    mask = np.ones((2, 3), dtype=bool)
    after = BEFORE + 1
    after[:, 2] = np.nan
    mask[:, 2] = False
    result = describe(after=after, after_mask=mask)
    assert result['anchored_program_changes']['example']['delta_mean'] == pytest.approx(1.)
    with pytest.raises(ValueError):
        describe(after=after)
