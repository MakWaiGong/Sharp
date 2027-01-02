"""Public invariants shared by the representation readers and the offline scorer."""
import re

from data_pipeline.local import check, token


WMC = 'GSE193321_WMC_symbols'
INTEGRATION_UNIT = 'GSE130148_raw_counts'
ADT_BATCHES = ('SLN111', 'SLN208')  # test unit by fold, not a donor assignment
RNA_UNITS = ('cortex_mm10', 'mixture_hg19_mm10', 'pbmc_hg38')
ADT_SCALE = 'log1p_raw_ADT_counts'
_TASKS = {'batch_integration_lung': 'batch_integration', 'rna_to_adt_citeseq': 'rna_to_protein_prediction',
          'frozen_embedding_wmc': 'frozen_cell_embedding'}
_DATASETS = {
    'input_pancreas_atlas': 'scib_GSE81076', 'input_islet_diabetes': 'scib_GSE86469', 'input_bone_marrow': 'scib_GSE120221',
    'input_mouse_hematopoiesis': 'scib_GSE107727', 'input_healthy_pbmc': 'scib_GSE115189', 'input_blood_dendritic': 'scib_GSE94820',
    'batch_integration_lung': 'scib_GSE130148', 'input_neural_atlas': 'scib_scarches_GSE110823',
    'input_single_cell_platforms': 'multivi_GSE132044', 'rna_to_adt_citeseq': 'totalvi_GSE150599',
    'input_monkey_lung': 'uce_GSE156755', 'input_rodent_spleen': 'uce_GSE132642', 'input_chick_retina': 'uce_GSE159107',
    'input_chick_heart': 'uce_GSE149457', 'frozen_embedding_wmc': 'uce_GSE193321',
}


def verify_protocol(protocol, dataset_id, *, scoring=False):
    entry = protocol.get('entry_id')
    check(isinstance(entry, str) and entry in _DATASETS and _DATASETS[entry] == dataset_id
          and dataset_id == protocol.get('dataset_id'), 'representation dataset mismatch')
    if scoring or entry in _TASKS:
        check(entry in _TASKS and protocol.get('task_key') == _TASKS[entry], 'unsupported evaluation task')
    task = 'T5' if dataset_id.startswith('uce_') else 'T4'
    mode = {'input_single_cell_platforms': 'unavailable_RNA_only_not_paired_MULTIVI',
            'rna_to_adt_citeseq': 'Z_leave_source_batch_out_RNA_to_ADT'}.get(
        entry, 'frozen_zero_shot_embedding' if task == 'T5' else 'transductive_integration')
    check(protocol.get('task_id') == task and protocol.get('evaluation_mode') == mode
          and protocol.get('protocol_id') == f'{task}_{dataset_id}_zplatform_v1', 'unexpected protocol')
    split = protocol.get('split')
    check(isinstance(split, dict) and split.get('uses_train_val_test') is False
          and split.get('applicable') is (entry == 'rna_to_adt_citeseq'), 'invalid split contract')
    if entry == 'rna_to_adt_citeseq':
        check(split.get('split_unit') == 'source_batch' and split.get('n_folds') == 2
              and split.get('default_fold') == 0 and type(split['default_fold']) is int,
              'unexpected ADT holdout')
        for i, test in enumerate(ADT_BATCHES):
            check(split.get(f'fold_{i}') == {'train': [ADT_BATCHES[1 - i]], 'validation': [], 'test': [test]},
                  'changed ADT fold members')
    fold_for(entry, protocol.get('fold'))
    return entry


def fold_for(entry, fold):
    if entry != 'rna_to_adt_citeseq':
        check(fold is None, 'this resource has no folds')
        return None
    check(fold is None or (type(fold) is int and fold in (0, 1)), 'expected fold 0 or 1')
    return 0 if fold is None else fold


def scope(entry, uid, meta):
    token(uid)
    check('species' in meta and 'reference_namespace' in meta, 'missing reference declaration')
    species, namespace = meta['species'], meta['reference_namespace']
    if entry == 'frozen_embedding_wmc':
        # The custodian additionally binds the exact released unit and cell lists.
        check(species is None and namespace == WMC and re.fullmatch(r'GSM[0-9]+_AB[0-9]+', uid),
              'only the isolated WMC symbol namespace is supported')
    elif entry == 'batch_integration_lung':
        check(uid == INTEGRATION_UNIT and namespace is None and species in (None, 'human'),
              'unexpected integration reference')
    else:
        check(namespace is None and species in (None, 'human', 'mouse', 'chicken', 'nmr', 'unresolved'),
              'unknown expression reference')


def names(values, *, unique=True):
    check(isinstance(values, list) and values and all(
        isinstance(v, str) and v.strip() and v.isprintable() for v in values), 'invalid identifier vector')
    if unique:
        check(len(values) == len(set(values)), 'repeated identifier')
    return values


def adt_names(values):
    check(all(v.startswith('ADT_') and len(v) > 4 for v in names(values)), 'expected ADT identifiers')
    return values
