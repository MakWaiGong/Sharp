"""Opt-in, provenance-explicit remodeling summaries for research predictions.

Baseline annotations are caller declarations, never proof of biological truth.
No follow-up observation, inferred hard cell type, ROI, area, or physical unit
is loaded or inferred here. Predicted expression remains a model proposal.
"""
from __future__ import annotations

import math
import numpy as np

from .remodeling_functional import score_cell_functions
from .remodeling_spatial import analyze_remodeling_spatial, _mask


def _number(value, name, lower=None, upper=None, *, inclusive=True):
    if type(value) not in (int, float):
        raise ValueError(name + ' must be a finite number')
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(name + ' must be a finite number') from exc
    if not math.isfinite(value):
        raise ValueError(name + ' must be a finite number')
    if ((lower is not None and (value < lower or (not inclusive and value == lower)))
            or (upper is not None and value > upper)):
        raise ValueError(name + ' is outside its allowed range')
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(name + ' must be a nonempty trimmed string')
    return value


def validate_remodeling_config(value):
    """Validate opt-in settings and baseline annotations from analysis_spec."""
    if value is None:
        return None
    allowed = {'coordinate_unit', 'radius_um', 'min_gene_coverage',
               'cytotoxic_threshold', 'exhaustion_threshold', 'annotations', 'permutation_count', 'permutation_seed',
               'low_coverage_threshold', 'min_tumor_centers'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('remodeling must contain only documented settings')
    required = {'coordinate_unit', 'radius_um', 'min_gene_coverage'}
    if not required <= value.keys():
        raise ValueError('remodeling requires coordinate_unit, radius_um, and min_gene_coverage')
    if value['coordinate_unit'] not in ('um', 'µm', 'μm'):
        raise ValueError('remodeling coordinate_unit must explicitly declare micrometres')
    result = dict(value)
    result['radius_um'] = _number(value['radius_um'], 'radius_um', 0, 1e150, inclusive=False)
    result['min_gene_coverage'] = _number(value['min_gene_coverage'], 'min_gene_coverage', 0, 1)
    for name in ('cytotoxic_threshold', 'exhaustion_threshold'):
        if name in value:
            result[name] = _number(value[name], name)
    if 'low_coverage_threshold' in value:
        result['low_coverage_threshold'] = _number(value['low_coverage_threshold'], 'low_coverage_threshold', 0, 1)
    if 'min_tumor_centers' in value and (type(value['min_tumor_centers']) is not int or value['min_tumor_centers'] < 1):
        raise ValueError('min_tumor_centers must be a positive integer')
    count = value.get('permutation_count', 0)
    seed = value.get('permutation_seed')
    if (type(count) is not int or count < 0 or
            (seed is not None and (type(seed) is not int or seed < 0)) or (count and seed is None)):
        raise ValueError('permutation_count must be nonnegative; a supplied seed must be a nonnegative integer and is required when count is positive')
    annotations = value.get('annotations', [])
    if not isinstance(annotations, list):
        raise ValueError('remodeling annotations must be a list')
    allowed_annotation = {'patient_id', 'sample_id', 'input_phase', 'annotation_source',
                          'unit_ids', 'group_ids', 'tumor_definition', 'cd8_definition', 'tumor_mask',
                          'cd8_mask', 'effector_mask', 'immune_mask', 'valid_mask',
                          'region_labels', 'cd8_weights', 'state_valid', 'active_mask', 'groups',
                          'window_ids', 'window_boundary_note'}
    required_annotation = {'patient_id', 'sample_id', 'input_phase', 'annotation_source', 'unit_ids', 'group_ids'}
    seen = set()
    for annotation in annotations:
        if (not isinstance(annotation, dict) or set(annotation) - allowed_annotation
                or not required_annotation <= annotation.keys()):
            raise ValueError('invalid remodeling annotation fields')
        patient = _text(annotation['patient_id'], 'annotation patient_id')
        sample = _text(annotation['sample_id'], 'annotation sample_id')
        _text(annotation['annotation_source'], 'annotation_source')
        if annotation['input_phase'] != 'baseline':
            raise ValueError('remodeling annotations must be declared baseline only')
        key = (patient, sample)
        if key in seen:
            raise ValueError('duplicate remodeling annotation for patient and sample')
        seen.add(key)
        ids = annotation['unit_ids']
        if (not isinstance(ids, list) or not ids or any(not isinstance(v, str) or not v.strip() for v in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('annotation unit_ids must be nonempty unique strings')
        group_ids = annotation['group_ids']
        if (not isinstance(group_ids, list) or len(group_ids) != len(ids)
                or any(type(v) is not int for v in group_ids)):
            raise ValueError('annotation group_ids must be integers aligned with unit_ids')
        for mask, definition in (('tumor_mask', 'tumor_definition'), ('cd8_mask', 'cd8_definition')):
            if mask in annotation:
                _text(annotation.get(definition), definition)
        for field in ('tumor_mask', 'cd8_mask', 'effector_mask', 'immune_mask', 'valid_mask',
                      'region_labels', 'cd8_weights', 'state_valid', 'active_mask', 'window_ids'):
            if field in annotation and (not isinstance(annotation[field], list) or len(annotation[field]) != len(ids)):
                raise ValueError(field + ' must have exactly one entry per annotation unit_id')
        if 'window_boundary_note' in annotation:
            _text(annotation['window_boundary_note'], 'window_boundary_note')
        groups = annotation.get('groups', [])
        if not isinstance(groups, list):
            raise ValueError('annotation groups must be a list')
        group_ids = set()
        for group in groups:
            if (not isinstance(group, dict) or set(group) - {'group_id', 'tumor_polygons', 'region_areas_um2'}
                    or type(group.get('group_id')) is not int):
                raise ValueError('each annotation group requires an integer group_id and documented fields')
            if group['group_id'] in group_ids:
                raise ValueError('duplicate annotation group_id')
            group_ids.add(group['group_id'])
    result['annotations'] = annotations
    return result


def _status(n_available, n_total):
    return 'unavailable' if n_available == 0 else ('available' if n_available == n_total else 'partial')


def _stable_mean(values):
    array = np.asarray(values, dtype=float)
    scale = float(np.max(np.abs(array)))
    return 0.0 if scale == 0 else float(np.mean(array / scale) * scale)


def _functional_stage(expression, mask, feature_keys, gene_sets, config, unit_kind, source,
                      *, allow_activity=True, activity_feature_mask=None):
    if expression is None or mask is None:
        return {'status': 'unavailable', 'reason': 'The expression head or its feature coverage is not supervised.',
                'source': source, 'gene_sets': {}}, None
    if not gene_sets:
        return {'status': 'unavailable', 'reason': 'No explicit gene sets were supplied.',
                'source': source, 'gene_sets': {}}, None
    scores = score_cell_functions(expression, feature_keys, gene_sets, feature_mask=mask,
                                  min_gene_coverage=config['min_gene_coverage'])
    summaries = {}
    for name, entry in scores.items():
        available_scores = [v for v in entry['scores'] if v is not None]
        coverage = entry['coverage']
        summaries[name] = {
            'status': _status(len(available_scores), len(entry['scores'])),
            'mean_score': _stable_mean(available_scores) if available_scores else None,
            'mean_score_scope': 'all available input units; not CD8-specific',
            'n_units': len(entry['scores']), 'n_available_units': len(available_scores),
            'coverage_min': min(coverage) if coverage else None,
            'coverage_max': max(coverage) if coverage else None,
            'gene_set_feature_ids': entry['gene_set_feature_ids'],
            'matched_feature_ids': entry['matched_feature_ids'],
            'gene_set_size': entry['gene_set_size'],
            'min_gene_coverage': entry['min_gene_coverage'],
        }
    count = sum(item['status'] != 'unavailable' for item in summaries.values())
    stage = {'status': ('unavailable' if count == 0 else
                        'available' if all(item['status'] == 'available' for item in summaries.values()) else 'partial'),
             'source': source, 'unit_kind': unit_kind, 'gene_sets': summaries,
             'score_definition': 'mean measured gene expression on caller input scale; not protein or cell function'}
    active = None
    stage['active_nonexhausted'] = {'status': 'unavailable', 'n_positive': None,
        'reason': 'RNA thresholds do not establish activity; only an explicit external baseline annotation may define binary state.'}
    return stage, active


def _cd8_group_programs(annotation, unit_kind, unit_ids, group_ids, expression, mask, feature_keys, gene_sets, config):
    unavailable = lambda reason: {'status': 'unavailable', 'reason': reason, 'groups': []}
    if unit_kind != 'cell' or annotation is None:
        return unavailable('Matching explicit baseline cell annotations are required.')
    if unit_ids is None or list(unit_ids) != annotation['unit_ids'] or group_ids is None or np.asarray(group_ids).tolist() != annotation['group_ids']:
        return unavailable('Baseline unit IDs and group IDs must exactly match annotations in order.')
    if expression is None or mask is None or not gene_sets:
        return unavailable('Observed expression, coverage and explicit gene sets are required.')
    if 'cd8_mask' not in annotation:
        return unavailable('Explicit CD8 annotations are required.')
    n = len(unit_ids)
    cd8 = _mask('cd8_mask', annotation['cd8_mask'], n)
    known = _mask('state_valid', annotation.get('state_valid'), n)
    valid = _mask('valid_mask', annotation.get('valid_mask'), n, np.ones(n, dtype=bool))
    scores = score_cell_functions(expression, feature_keys, gene_sets, feature_mask=mask,
                                  min_gene_coverage=config['min_gene_coverage'])
    if any(len(entry['scores']) != n for entry in scores.values()):
        return unavailable('Expression rows do not match baseline annotation units.')
    groups = []
    ids = np.asarray(group_ids)
    for group in dict.fromkeys(annotation['group_ids']):
        member = ids == group
        eligible = member & valid & cd8
        programs = {}
        for name, entry in scores.items():
            scored_indices = [i for i in np.flatnonzero(eligible) if entry['scores'][i] is not None]
            values = [entry['scores'][i] for i in scored_indices]
            coverages = [entry['coverage'][i] for i in scored_indices]
            programs[name] = {'status': _status(len(values), int(eligible.sum())),
                              'mean_score': _stable_mean(values) if values else None,
                              'n_available_cd8': len(values), 'n_eligible_cd8': int(eligible.sum()),
                              'coverage_min': min(coverages) if coverages else None,
                              'coverage_max': max(coverages) if coverages else None,
                              'coverage_scope': 'scored CD8 units only',
                              'matched_feature_ids': entry['matched_feature_ids'],
                              'gene_set_feature_ids': entry['gene_set_feature_ids'],
                              'min_gene_coverage': entry['min_gene_coverage']}
        groups.append({'group_id': int(group),
                       'n_state_unknown_cd8': int(np.count_nonzero(eligible & ~known)) if known is not None else None,
                       'external_state_validity': 'supplied' if known is not None else 'not supplied',
                       'n_eligible_cd8': int(eligible.sum()), 'gene_sets': programs})
    states = [p['status'] for g in groups for p in g['gene_sets'].values()]
    status = 'unavailable' if not any(x != 'unavailable' for x in states) else ('available' if all(x == 'available' for x in states) else 'partial')
    return {'status': status, 'groups': groups, 'source': 'baseline observed expression and caller-declared cell annotations',
            'definition': 'per-group mean of measured continuous programs among valid labeled CD8; external binary state validity does not gate RNA coverage; not activity classification'}


def build_remodeling_report(config, *, patient_id, sample_id, unit_kind, feature_keys,
                            gene_sets, before, before_mask, after=None, after_mask=None,
                            after_activity_mask=None, coordinates=None, group_ids=None, unit_ids=None):
    """Build an opt-in sample report; does not read any post-treatment labels."""
    if after_activity_mask is not None:
        if after is None or after_mask is None:
            raise ValueError('after_activity_mask requires available predicted expression and its mask')
        activity_mask = np.asarray(after_activity_mask)
        expression_mask = np.asarray(after_mask)
        if activity_mask.dtype.kind != 'b' or expression_mask.dtype.kind != 'b':
            raise ValueError('predicted expression masks must be boolean')
        try:
            shape = np.asarray(after).shape
            activity_mask = np.broadcast_to(activity_mask, shape)
            expression_mask = np.broadcast_to(expression_mask, shape)
        except ValueError as exc:
            raise ValueError('predicted expression masks must align with predicted expression') from exc
        if np.any(activity_mask & ~expression_mask):
            raise ValueError('after_activity_mask cannot exceed the predicted expression mask')
        after_activity_mask = activity_mask
    before_stage, _ = _functional_stage(before, before_mask, feature_keys, gene_sets, config,
                                              unit_kind, 'caller-declared baseline observed expression')
    after_stage, _ = _functional_stage(after, after_mask, feature_keys, gene_sets, config,
        unit_kind, 'model-predicted expression proposal; not observed follow-up or validated unit identities',
        allow_activity=after_activity_mask is not None, activity_feature_mask=after_activity_mask)
    chosen = [row for row in config['annotations']
              if row['patient_id'] == patient_id and row['sample_id'] == sample_id]
    before_stage['cd8_group_programs'] = _cd8_group_programs(
        chosen[0] if chosen else None, unit_kind, unit_ids, group_ids, before, before_mask,
        feature_keys, gene_sets, config)
    after_stage['cd8_group_programs'] = {'status': 'unavailable', 'groups': [],
        'reason': 'Baseline cell identities and CD8 labels are not assumed to identify predicted follow-up units.'}
    threshold_policy = {'status': 'not_applied',
        'provided': {name: config[name] for name in ('cytotoxic_threshold', 'exhaustion_threshold') if name in config},
        'reason': 'RNA thresholds are not applied; binary spatial activity requires explicit external active_mask.'}
    spatial = {'status': 'unavailable', 'reason': 'No matching explicit baseline cell annotations were supplied.'}
    if unit_kind != 'cell':
        spatial = {'status': 'unavailable', 'reason': 'Cell-level spatial metrics cannot be computed from spots.'}
    elif chosen:
        annotation = chosen[0]
        if unit_ids is None or list(unit_ids) != annotation['unit_ids']:
            spatial = {'status': 'unavailable', 'reason': 'Baseline unit_ids are missing or do not exactly match annotation order.'}
        elif coordinates is None or group_ids is None:
            spatial = {'status': 'unavailable', 'reason': 'Explicit baseline coordinates and FOV group_ids are required.'}
        elif np.asarray(group_ids).tolist() != annotation['group_ids']:
            spatial = {'status': 'unavailable', 'reason': 'Annotation group_ids do not match baseline group_ids in unit order.'}
        else:
            actual_groups = set(int(x) for x in np.asarray(group_ids).tolist())
            declared_groups = annotation.get('groups', [])
            if any(row['group_id'] not in actual_groups for row in declared_groups):
                raise ValueError('annotation group_id is absent from the matching baseline sample')
            masks = {key: annotation[key] for key in ('tumor_mask', 'cd8_mask', 'effector_mask', 'immune_mask',
                    'valid_mask', 'region_labels', 'cd8_weights', 'state_valid', 'active_mask') if key in annotation}
            state_source = 'caller-declared baseline activity' if 'active_mask' in masks else 'unavailable'
            spatial = analyze_remodeling_spatial(
                coordinates=coordinates, group_ids=group_ids, unit_kind=unit_kind,
                coordinate_unit=config['coordinate_unit'], radius_um=config['radius_um'],
                permutation_count=config.get('permutation_count', 0), permutation_seed=config.get('permutation_seed'),
                window_ids=annotation.get('window_ids'), window_boundary_note=annotation.get('window_boundary_note'),
                low_coverage_threshold=config.get('low_coverage_threshold'), min_tumor_centers=config.get('min_tumor_centers'),
                tumor_polygons={row['group_id']: row['tumor_polygons'] for row in declared_groups if 'tumor_polygons' in row},
                region_areas_um2={row['group_id']: row['region_areas_um2'] for row in declared_groups if 'region_areas_um2' in row},
                **masks)
            spatial.update({'patient_id': patient_id, 'sample_id': sample_id,
                            'source': 'caller-declared baseline coordinates and annotations; not independently verified',
                            'annotation_source': annotation['annotation_source'],
                            'tumor_definition': annotation.get('tumor_definition'),
                            'cd8_definition': annotation.get('cd8_definition'),
                            'state_source': state_source,
                            'weight_source': 'caller-declared baseline weights' if 'cd8_weights' in masks else 'unavailable',
                            'coordinate_basis': 'baseline, declared micrometres',
                            'notice': 'Within declared FOV groups; radius proximity is not measured cell contact.'})
    return {'status': 'research only; not a validated clinical or causal metric',
            'functional': {'before': before_stage, 'after': after_stage, 'rna_activity_thresholds': threshold_policy,
                           'comparison_notice': 'Stages are reported separately; available cells/features may differ.'},
            'spatial': {'before': spatial, 'after': {
                'status': 'unavailable', 'reason': 'Predicted cell labels, tumor boundary and region areas are not independently supplied or validated; baseline labels are not assumed to be follow-up.'}},
            'notice': 'No post-treatment observation is used; declarations and predictions are not independently verified.'}
