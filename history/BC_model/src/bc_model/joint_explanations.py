"""Research-only expression-program descriptions for baseline-anchored proposals.

This module does not fit thresholds, infer missing genes/cell types, or turn
parallel expression descriptions into a faithful/causal pCR explanation. Its
optional rule labels are caller-defined research labels, not clinical classes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from numbers import Real

import numpy as np

from .remodeling_functional import score_cell_functions

RULE_VERSION = 'bc_joint_research_rules_v1'
OPS = {'>': lambda a, b: a > b, '>=': lambda a, b: a >= b,
       '<': lambda a, b: a < b, '<=': lambda a, b: a <= b}


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(name + ' must be nonempty trimmed text')
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(name + ' must be a finite number')
    return float(value)


def freeze_research_rules(spec):
    """Validate prespecified/development-derived research rules; never fit them."""
    required = {'version', 'rule_set_id', 'provenance', 'value_scale', 'source_scope',
                'fixed_before_test', 'rules'}
    if not isinstance(spec, dict) or set(spec) != required:
        raise ValueError('rule specification has missing or unexpected fields')
    result = copy.deepcopy(spec)
    if result['version'] != RULE_VERSION or result['fixed_before_test'] is not True:
        raise ValueError('rules must have the supported version and be fixed before test')
    for key in ('rule_set_id', 'provenance', 'value_scale'):
        _text(result[key], key)
    if result['source_scope'] not in ('prespecified', 'training_only', 'training_validation'):
        raise ValueError('test/external-derived thresholds are prohibited')
    if not isinstance(result['rules'], list) or not 1 <= len(result['rules']) <= 50:
        raise ValueError('rules must contain 1..50 explicit research labels')
    labels = set()
    for rule in result['rules']:
        if not isinstance(rule, dict) or set(rule) != {'label', 'all'}:
            raise ValueError('each rule requires exactly label and all')
        label = _text(rule['label'], 'research label')
        if label in labels:
            raise ValueError('research labels must be unique')
        labels.add(label)
        if not isinstance(rule['all'], list) or not 1 <= len(rule['all']) <= 50:
            raise ValueError('each rule needs explicit nonempty conditions')
        seen = set()
        for condition in rule['all']:
            if not isinstance(condition, dict) or set(condition) != {'metric', 'op', 'threshold'}:
                raise ValueError('a condition requires metric, op, threshold')
            metric = _text(condition['metric'], 'rule metric')
            if condition['op'] not in OPS:
                raise ValueError('unsupported rule operator')
            threshold = _finite(condition['threshold'], 'threshold')
            key = (metric, condition['op'], threshold)
            if key in seen:
                raise ValueError('duplicate rule condition')
            seen.add(key)
            condition['threshold'] = threshold
    result['sha256'] = _digest(result)
    return result


def classify_research_changes(metrics, frozen_rules, *, value_scale):
    """Match explicit rules, preserving unavailable inputs rather than zero-filling."""
    if frozen_rules is None:
        return {'status': 'unavailable', 'matched_labels': [],
                'reason': 'no reviewed frozen research classification rules were provided'}
    if not isinstance(frozen_rules, dict) or 'sha256' not in frozen_rules:
        raise ValueError('frozen research rules are required')
    spec = {k: copy.deepcopy(v) for k, v in frozen_rules.items() if k != 'sha256'}
    if freeze_research_rules(spec) != frozen_rules:
        raise ValueError('research rule checksum mismatch')
    if frozen_rules['value_scale'] != value_scale:
        raise ValueError('research thresholds cannot be applied to a different expression scale')
    if not isinstance(metrics, dict):
        raise ValueError('metrics must be an explicit mapping')
    results, matched = [], []
    for rule in frozen_rules['rules']:
        decisions, unavailable = [], []
        for condition in rule['all']:
            value = metrics.get(condition['metric'])
            if value is None:
                unavailable.append(condition['metric'])
            else:
                decisions.append(OPS[condition['op']](_finite(value, 'metric'), condition['threshold']))
        if unavailable:
            status = 'unavailable'
        else:
            status = 'matched' if all(decisions) else 'not_matched'
        if status == 'matched':
            matched.append(rule['label'])
        results.append({'label': rule['label'], 'status': status, 'unavailable_metrics': sorted(set(unavailable))})
    n_missing = sum(r['status'] == 'unavailable' for r in results)
    return {'status': 'unavailable' if n_missing == len(results) else 'partial' if n_missing else 'available',
            'matched_labels': matched, 'rules': results, 'rule_set_sha256': frozen_rules['sha256'],
            'label_semantics': 'nonexclusive caller-defined research rule matches; not validated clinical remodeling classes',
            'provenance': frozen_rules['provenance'], 'source_scope': frozen_rules['source_scope'],
            'provenance_independently_verified': False, 'causal_claim': False}


def _mask(value, shape, name):
    array = np.asarray(value)
    if array.dtype.kind != 'b':
        raise ValueError(name + ' must be boolean, never inferred from zero expression')
    try:
        return np.broadcast_to(array, shape).copy()
    except ValueError as exc:
        raise ValueError(name + ' does not match expression') from exc


def _ids(values, n, name):
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != n:
        raise ValueError(name + ' must identify every unit in order')
    result = list(values)
    if any(not isinstance(x, str) or not x.strip() for x in result) or len(set(result)) != n:
        raise ValueError(name + ' must contain unique nonempty strings')
    return result


def _summary(entry):
    values = [v for v in entry['scores'] if v is not None]
    return {'status': 'available' if values else 'unavailable',
            'mean_score': float(np.mean(values)) if values else None,
            'n_available_units': len(values), 'n_units': len(entry['scores']),
            'matched_feature_keys': entry['matched_feature_ids'],
            'gene_set_size': entry['gene_set_size'], 'min_gene_coverage': entry['min_gene_coverage']}


def describe_anchored_program_changes(before, feature_keys, gene_sets, *, before_mask,
        unit_ids, unit_kind, value_scale, gene_set_reference, after=None, after_mask=None,
        after_unit_ids=None, after_value_scale=None, supervised_feature_keys=(),
        prediction_provenance=None, min_gene_coverage=1.0, frozen_rules=None):
    """Describe supported expression proposals at the original baseline anchors.

    A score is a mean on the explicitly named value scale, not a probability of
    activity. Changes use exactly the same common measured/supervised genes and
    anchors on both sides. This is not a comparison to observed followup cells.
    ``supervised_feature_keys`` must come from the checkpoint's context-specific
    consumed-supervision ledger. Its truth cannot be authenticated by this pure
    analytical function; the joint inference gate is responsible for that.
    """
    if unit_kind not in ('cell', 'spot', 'roi'):
        raise ValueError('invalid observation unit kind')
    _text(value_scale, 'value_scale')
    _text(gene_set_reference, 'gene_set_reference')
    before = np.asarray(before)
    if before.ndim != 2 or not min(before.shape) or before.size > 4000000:
        raise ValueError('before must be a bounded nonempty observation-by-feature matrix')
    ids = _ids(unit_ids, len(before), 'unit_ids')
    keys = list(feature_keys)
    if len(keys) != before.shape[1] or len(set(keys)) != len(keys) or any(not isinstance(k, str) for k in keys):
        raise ValueError('feature keys must be unique strings matching columns')
    baseline_mask = _mask(before_mask, before.shape, 'before_mask')
    before_scores = score_cell_functions(before, keys, gene_sets, feature_mask=baseline_mask,
                                         min_gene_coverage=min_gene_coverage)
    after_scores = None
    unavailable_reason = 'no predicted post-treatment expression was supplied'
    common_scores = None
    if after is not None:
        after = np.asarray(after)
        if after.shape != before.shape:
            raise ValueError('predicted expression must use the identical baseline anchors and feature axis')
        if after_value_scale != value_scale:
            raise ValueError('baseline and predicted expression scales must be explicitly identical')
        if _ids(after_unit_ids, len(after), 'after_unit_ids') != ids:
            raise ValueError('predicted unit order must exactly match baseline anchors')
        predicted_mask = _mask(after_mask, after.shape, 'after_mask')
        covered = set(supervised_feature_keys)
        if any(not isinstance(k, str) for k in covered):
            raise ValueError('supervision feature keys must be exact strings')
        if not covered or prediction_provenance is None:
            unavailable_reason = 'no context-specific supervised prediction evidence; random heads are not scored'
        else:
            _text(prediction_provenance, 'prediction_provenance')
            trained = np.asarray([key in covered for key in keys], dtype=bool)
            predicted_mask &= trained[None, :]
            if not predicted_mask.any():
                unavailable_reason = 'no predicted measured features overlap supervised coverage'
            else:
                after_scores = score_cell_functions(after, keys, gene_sets, feature_mask=predicted_mask,
                                                     min_gene_coverage=min_gene_coverage)
                common_mask = baseline_mask & predicted_mask
                left = score_cell_functions(before, keys, gene_sets, feature_mask=common_mask,
                                            min_gene_coverage=min_gene_coverage)
                right = score_cell_functions(after, keys, gene_sets, feature_mask=common_mask,
                                             min_gene_coverage=min_gene_coverage)
                common_scores = (left, right)
    changes, flat_metrics = {}, {}
    for name, baseline in before_scores.items():
        delta = []
        if common_scores is not None:
            left, right = common_scores
            delta = [b - a for a, b in zip(left[name]['scores'], right[name]['scores']) if a is not None and b is not None]
        value = float(np.mean(delta)) if delta else None
        if value is not None and not math.isfinite(value):
            raise ValueError('nonfinite program difference')
        metric = 'program_delta::' + name
        flat_metrics[metric] = value
        changes[name] = {'status': 'available' if delta else 'unavailable', 'metric_key': metric,
                         'delta_mean': value, 'n_common_units': len(delta),
                         'reason': None if delta else unavailable_reason if after_scores is None else 'insufficient common gene coverage',
                         'comparison': 'same baseline anchors and same common observed/supervised features'}
    classification = classify_research_changes(flat_metrics, frozen_rules, value_scale=value_scale)
    result = {'status': 'research_descriptive_only', 'unit_kind': unit_kind, 'value_scale': value_scale,
        'gene_set_reference': gene_set_reference, 'gene_set_sha256': _digest(gene_sets),
        'baseline_programs': {name: _summary(value) for name, value in before_scores.items()},
        'predicted_programs': {'status': 'unavailable', 'reason': unavailable_reason} if after_scores is None else
            {'status': 'scored_under_declared_supervision', 'programs': {name: _summary(value) for name, value in after_scores.items()}},
        'anchored_program_changes': changes, 'research_classification': classification,
        'spatial_remodeling': {'status': 'unavailable',
            'reason': 'expression proposals do not establish followup cell identities, tumor boundaries, areas or physical migration'},
        'pcr_explanation': {'status': 'not_established',
            'reason': 'parallel program descriptions do not prove that these values drove the response head; no faithful or causal attribution is asserted'},
        'prediction_provenance': prediction_provenance, 'provenance_independently_verified': False,
        'notice': 'No thresholds are fitted. No post-treatment observation or response label is consumed. Not clinical advice.'}
    # Verify that no public NaN/Inf or tensor leaked into the report.
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result
