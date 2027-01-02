"""Identity and scope checks shared by clinical input and evaluation (no I/O)."""
from __future__ import annotations

import re

from data_pipeline.local import check


INPUT_ONLY = {'API_02', 'API_04', 'API_06'}
EXTERNAL = {'API_08', 'API_36'}
SURVIVAL = {'API_01': 'DRFS', 'API_05': 'PFS'}
_RESPONSE = {'API_03', 'API_07', 'API_09', 'API_11', 'API_34'} | EXTERNAL
FEATURE_POLICY = 'exclude_all_duplicate_occurrences_and_full_date_like_labels_v1'
_SPECIAL = {
    'API_01': 'T3_breast_neoadjuvant_GSE25065_z_holdout_v1',
    'API_09': 'T3_melanoma_tcells_cellbags_response_v1',
    'API_36': 'T3_enlight_deeppt_predicted_expression_response_v1',
}
_DATASET = {
    'API_01': 'breast_neoadjuvant_GSE25065', 'API_02': 'tnbc_tonic_imaging',
    'API_03': 'nsclc_anti_pd1_GSE126044', 'API_04': 'nsclc_dsp_GSE221733',
    'API_05': 'nsclc_rna_GSE135222', 'API_06': 'nsclc_spatial_GSE271689',
    'API_07': 'melanoma_GSE91061', 'API_08': 'melanoma_icb_GSE115821',
    'API_09': 'melanoma_tcells_GSE120575', 'API_11': 'hugo_GSE78220',
    'API_34': 'compass_GSE176307', 'API_36': 'enlight_deeppt_zenodo',
}
# Patient counts are per drug/cohort. A patient ID need only be unique within its unit.
DRUG_SIZES = {
    'ALKi_Alectinib': 8, 'ALKi_Crizotinib': 6, 'PARPi': 13, 'Trastuzumab_1': 64,
    'Trastuzumab_2': 85, 'Bintrafusp_cesc': 16, 'Bintrafusp_hnsc': 33, 'Bintrafusp_lung': 9,
}


def public_text(value):
    check(isinstance(value, str) and value.strip() and not re.search(r'(^|[\s(])(?:/\S|\.\.?/)|\\|://|[A-Za-z]:/', value),
          'expected a public clinical descriptor, not a path')
    return value


def identifiers(values):
    check(isinstance(values, list) and values and all(
        public_text(v).casefold() != 'nan' for v in values
    ) and len(values) == len(set(values)), 'expected nonempty, unique clinical identifiers')
    return values


def fixed_fold(fold):
    check(fold is None or (type(fold) in (str, int) and fold in (0, '0')),
          'clinical protocols have one frozen partition')


def contract(protocol):
    """Check the released variant, not a historical working split or reference view."""
    check(isinstance(protocol, dict), 'missing clinical protocol')
    entry = protocol.get('entry_id')
    check(isinstance(entry, str) and entry in _DATASET, 'unknown clinical entry')
    dataset = _DATASET[entry]
    suffix = 'input_access_v1' if entry in ('API_02', 'API_06') else 'zplatform_v1'
    expected = _SPECIAL.get(entry, f'T3_{dataset}_{suffix}')
    check(protocol.get('dataset_id') == dataset and protocol.get('protocol_id') == expected,
          'wrong clinical dataset or protocol variant')
    if entry in INPUT_ONLY:
        return entry, ('cohort',) if entry == 'API_04' else ()

    fixed_fold(protocol.get('fold'))
    task = ('treatment_response_prediction' if entry in _RESPONSE
            else SURVIVAL[entry].lower() + '_risk_prediction')
    split = protocol.get('split')
    model_input = protocol.get('model_input')
    check(protocol.get('task_key') == task and isinstance(split, dict) and isinstance(model_input, dict)
          and split.get('uses_train_val_test') is (entry not in EXTERNAL)
          and split.get('split_unit') == 'patient_id'
          and split.get('seed') == (None if entry in EXTERNAL else 42)
          and protocol.get('evaluation_mode') == ('external_evaluation' if entry in EXTERNAL else 'patient_holdout'),
          'wrong clinical task, mode or partition')
    if entry == 'API_08':
        check(protocol.get('clinical_evaluation_view') == 'all_pre_patient_mean', 'strict PRE view required')
    if entry == 'API_09':
        check(model_input.get('post_reference') is False, 'post-treatment reference forbidden')
    if entry == 'API_36':
        check(model_input.get('stage') == 'author_predicted_expression'
              and protocol.get('allow_continuous_scores') is True
              and set(identifiers(model_input.get('units'))) == DRUG_SIZES.keys(),
              'expected all eight external predicted-expression units')
        return entry, tuple(DRUG_SIZES)
    return entry, ('z_holdout',) if entry == 'API_01' else ('cohort',)
