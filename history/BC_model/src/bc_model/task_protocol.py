"""TNBC research questions and the first design-only, patient-level comparison.

No patient records, fold assignments, data access, training or authorization.
Frozen historical manifests have their own guard in task_protocol_v1.
"""
from __future__ import annotations

from copy import deepcopy

VERSION = 'bc_task_protocol_v2'
ECOLOGY = 'spatial_ecology'
REMODELING = 'treatment_remodeling'
RESPONSE = 'remodeling_assisted_response'

_TASKS = {
    ECOLOGY: {
        'name': '微环境空间生态状态表征', 'role': 'auxiliary',
        'question': '丰度相似时，表征能否区分功能状态和邻域组织？',
        'inputs': ['baseline_expression_or_protein', 'measurement_mask', 'local_coordinates', 'field_boundaries'],
        'outputs': ['composition', 'functional_state', 'spatial_niche'],
        'supervision': '可用掩码重建预训练；用独立注释或未作输入的邻域统计验证。',
        'metrics': ['patient_macro_f1', 'patient_mae', 'between_field_repeatability'],
        'controls': ['without_coordinates', 'within_field_permutation'],
        'limit': '无坐标不推断生态位；重建或未标注分区不能证明生物学语义。',
    },
    REMODELING: {
        'name': '治疗条件下的微环境重塑预测', 'role': 'primary',
        'question': '控制方案、丰度和原有浸润后，基线空间分布能否改善对未见患者随访表型的预测？',
        'inputs': ['baseline_tissue', 'known_treatment_or_fixed_regimen', 'prespecified_window'],
        'outputs': ['followup_phenotype', 'change_from_baseline'],
        'phenotypes': ['spatial_organization', 'composition', 'functional_program'],
        'supervision': '使用同一患者可比随访实测表型作目标，不用临床响应标签，不做逐细胞配准。',
        'required_pair_evidence': ['same_patient', 'same_source', 'same_organ', 'comparable_specimen',
                                   'comparable_assay_and_unit', 'verified_window', 'valid_region_denominators'],
        'primary_metric': 'patient_mae',
        'metrics': ['patient_mae', 'paired_absolute_error_reduction', 'evaluable_fraction'],
        'controls': ['no_change', 'training_followup_mean', 'baseline_plus_training_mean_change',
                     'nonspatial_ridge', 'core_ridge', 'border_ridge'],
        'limit': '表达矩不能代替空间指标；区域浸润不等于细胞迁移或治疗的因果效应。',
    },
    RESPONSE: {
        'name': '重塑辅助的临床响应预测', 'role': 'downstream_increment',
        'question': '推理时使用相同基线信息，额外重塑监督或预测表型能否降低响应概率的误差？',
        'inputs': ['baseline_tissue', 'matched_treatment_information'],
        'outputs': ['source_specific_response_probability'],
        'supervision': '经核实的患者级来源特异终点。辅助损失与显式嵌套交叉拟合预测特征分别比较。',
        'primary_metric': 'paired_log_loss_reduction_vs_static_spatial',
        'metrics': ['paired_log_loss_reduction_vs_static_spatial', 'brier', 'calibration', 'auroc',
                    'average_precision', 'class_counts', 'evaluable_fraction'],
        'controls': ['training_prevalence', 'static_nonspatial', 'static_spatial',
                     'auxiliary_supervision', 'predicted_remodeling'],
        'limit': '禁止输入真实随访、可用性或未来分母；临床患者不要求有配对组织。',
    },
}
TASKS = tuple(_TASKS)


def task_id(task):
    """Accept a full Chinese research name or its stable machine identifier."""
    for key, definition in _TASKS.items():
        if task in (key, definition['name']):
            return key
    raise ValueError('unknown research task; expected ' + ', '.join(TASKS))


def describe_task(task):
    task = task_id(task)
    return {'task': task, **deepcopy(_TASKS[task])}


def list_tasks():
    return [{'task': key, 'name': value['name'], 'role': value['role']} for key, value in _TASKS.items()]


# These fields belong to the TONIC design, not to the generic task vocabulary.
_WHOLE = 'CD8T__cell_cluster_density'
_CORE = _WHOLE + '__cancer_core'
_BORDER = _WHOLE + '__cancer_border'


def _check_fields(obj, path, fixed, variable=()):
    if not isinstance(obj, dict) or set(obj) != set(fixed).union(variable):
        raise ValueError(f'{path}: missing or unexpected fields; expected {list(fixed) + list(variable)}')
    for key, value in fixed.items():
        if type(obj[key]) is not type(value) or obj[key] != value:
            raise ValueError(f'{path}.{key}: expected {value!r}')


def _check_set(items, path, allowed, *, require_all=True):
    if (not isinstance(items, list) or not items or not all(isinstance(x, str) for x in items)
            or len(set(items)) != len(items) or not set(items) <= set(allowed)
            or (require_all and set(items) != set(allowed))):
        raise ValueError(f'{path}: expected {"all" if require_all else "one or more"} of {allowed}, once each')


def _tonic_comparison(spec):
    _check_fields(spec, REMODELING, {
        'source_id': 'TONIC_MIBI_ZENODO_17065908', 'cohort_role': 'development_candidates_only',
        'input_phase': 'baseline', 'target_window': 'on_nivo', 'target': _CORE,
        'added_predictor': _BORDER, 'missing_region': 'unavailable',
    }, ('treatment', 'adjust_for_baseline_area_fractions', 'required_pair_evidence'))
    _check_set(spec['required_pair_evidence'], 'required_pair_evidence', _TASKS[REMODELING]['required_pair_evidence'])
    if spec['treatment'] not in ('planned_induction_at_baseline', 'single_verified_regimen'):
        raise ValueError('treatment must be known at baseline or restricted to one verified regimen')
    area = spec['adjust_for_baseline_area_fractions']
    if area is not None and type(area) is not bool:
        raise ValueError('adjust_for_baseline_area_fractions must be true, false or undecided (null)')
    nonspatial = [_WHOLE]
    if spec['treatment'] == 'planned_induction_at_baseline':
        nonspatial.append(spec['treatment'])
    core = nonspatial + [_CORE]
    if area:
        core.append('baseline_area_fractions')
    return {
        'source_id': spec['source_id'], 'cohort_role': spec['cohort_role'],
        'input_phase': spec['input_phase'], 'treatment': spec['treatment'],
        'target_only': {'window': spec['target_window'], 'field': spec['target']},
        'area_adjustment_decided': area is not None,
        'simple_references': _TASKS[REMODELING]['controls'][:3],
        'baseline_predictors': {'nonspatial_ridge': nonspatial, 'core_ridge': core,
                                'border_ridge': core + [spec['added_predictor']]},
        'primary_contrast': 'abs_error(core_ridge) - abs_error(border_ridge)',
        'aggregation': 'equal_weight_per_patient_same_outer_folds',
        'negative_control': 'permute_border_within_training_fold',
    }


def validate_manifest(manifest):
    """Check the declared design, never infer that an audit or fit took place."""
    _check_fields(manifest, 'design', {'version': VERSION, 'status': 'design_only',
                  'split_unit': 'patient', 'preprocessing': 'training_fold_only'}, ('tasks',))
    tasks = manifest['tasks']
    _check_fields(tasks, 'tasks', {}, TASKS)
    ecology = tasks[ECOLOGY]
    _check_fields(ecology, ECOLOGY, {'input_phase': 'baseline', 'spatial_context': 'intact_field_of_view'},
                  ('validation', 'controls'))
    _check_set(ecology['validation'], 'validation', ['independent_annotation', 'held_out_neighborhood_statistics'],
               require_all=False)
    _check_set(ecology['controls'], 'controls', _TASKS[ECOLOGY]['controls'])
    comparison = _tonic_comparison(tasks[REMODELING])
    response = tasks[RESPONSE]
    # No verified response endpoint in this pilot. A separate, audited design is required.
    _check_fields(response, RESPONSE, {'input_phase': 'baseline', 'endpoint': None,
                  'require_observed_followup_at_inference': False, 'training_features': 'inner_out_of_fold',
                  'held_out_features': 'outer_training_only'}, ('comparisons',))
    _check_set(response['comparisons'], 'comparisons', _TASKS[RESPONSE]['controls'])
    return {'version': VERSION, 'status': 'design_only', 'tasks': list_tasks(),
            'comparison': comparison, 'executes_model': False, 'training_authorized': False,
            'pending': {ECOLOGY: '独立注释、坐标、分组与视野完整性待审核',
                        REMODELING: '开发名单、取材时序、诱导计划、区域分母、覆盖率与重复性待审核',
                        RESPONSE: '终点未确认，尚无折外重塑增量证据'}}
