"""Identity and scope checks shared by clinical input and evaluation (no I/O)."""
from __future__ import annotations

import re

from data_pipeline.local import check


INPUT_ONLY = {'input_tonic_imaging', 'input_nsclc_geomx', 'input_nsclc_spatial'}
EXTERNAL = {'response_melanoma_pre', 'response_deeppt'}
SURVIVAL = {'drfs_breast_neoadjuvant': 'DRFS', 'pfs_nsclc_immunotherapy': 'PFS'}
_RESPONSE = {'response_nsclc_immunotherapy', 'response_melanoma_prcr', 'response_melanoma_tcells', 'response_melanoma_hugo', 'response_urothelial_compass'} | EXTERNAL
FEATURE_POLICY = 'exclude_all_duplicate_occurrences_and_full_date_like_labels_v1'
_SPECIAL = {
    'drfs_breast_neoadjuvant': 'T3_breast_neoadjuvant_GSE25065_z_holdout_v1',
    'response_melanoma_tcells': 'T3_melanoma_tcells_cellbags_response_v1',
    'response_deeppt': 'T3_enlight_deeppt_predicted_expression_response_v1',
}
_DATASET = {
    'drfs_breast_neoadjuvant': 'breast_neoadjuvant_GSE25065', 'input_tonic_imaging': 'tnbc_tonic_imaging',
    'response_nsclc_immunotherapy': 'nsclc_anti_pd1_GSE126044', 'input_nsclc_geomx': 'nsclc_dsp_GSE221733',
    'pfs_nsclc_immunotherapy': 'nsclc_rna_GSE135222', 'input_nsclc_spatial': 'nsclc_spatial_GSE271689',
    'response_melanoma_prcr': 'melanoma_GSE91061', 'response_melanoma_pre': 'melanoma_icb_GSE115821',
    'response_melanoma_tcells': 'melanoma_tcells_GSE120575', 'response_melanoma_hugo': 'hugo_GSE78220',
    'response_urothelial_compass': 'compass_GSE176307', 'response_deeppt': 'enlight_deeppt_zenodo',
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
    suffix = 'input_access_v1' if entry in ('input_tonic_imaging', 'input_nsclc_spatial') else 'zplatform_v1'
    expected = _SPECIAL.get(entry, f'T3_{dataset}_{suffix}')
    check(protocol.get('dataset_id') == dataset and protocol.get('protocol_id') == expected,
          'wrong clinical dataset or protocol variant')
    if entry in INPUT_ONLY:
        return entry, ('cohort',) if entry == 'input_nsclc_geomx' else ()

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
    if entry == 'response_melanoma_pre':
        check(protocol.get('clinical_evaluation_view') == 'all_pre_patient_mean', 'strict PRE view required')
    if entry == 'response_melanoma_tcells':
        check(model_input.get('post_reference') is False, 'post-treatment reference forbidden')
    if entry == 'response_deeppt':
        check(model_input.get('stage') == 'author_predicted_expression'
              and protocol.get('allow_continuous_scores') is True
              and set(identifiers(model_input.get('units'))) == DRUG_SIZES.keys(),
              'expected all eight external predicted-expression units')
        return entry, tuple(DRUG_SIZES)
    return entry, ('z_holdout',) if entry == 'drfs_breast_neoadjuvant' else ('cohort',)
