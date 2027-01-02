"""Public invariants shared by the representation readers and the offline scorer."""
import re

from data_pipeline.local import check, token


WMC = 'GSE193321_WMC_symbols'
INTEGRATION_UNIT = 'GSE130148_raw_counts'
ADT_BATCHES = ('SLN111', 'SLN208')  # test unit by fold, not a donor assignment
RNA_UNITS = ('cortex_mm10', 'mixture_hg19_mm10', 'pbmc_hg38')
ADT_SCALE = 'log1p_raw_ADT_counts'
_TASKS = {'API_25': 'batch_integration', 'API_28': 'rna_to_protein_prediction',
          'API_33': 'frozen_cell_embedding'}
_DATASETS = {
    'API_19': 'scib_GSE81076', 'API_20': 'scib_GSE86469', 'API_21': 'scib_GSE120221',
    'API_22': 'scib_GSE107727', 'API_23': 'scib_GSE115189', 'API_24': 'scib_GSE94820',
    'API_25': 'scib_GSE130148', 'API_26': 'scib_scarches_GSE110823',
    'API_27': 'multivi_GSE132044', 'API_28': 'totalvi_GSE150599',
    'API_29': 'uce_GSE156755', 'API_30': 'uce_GSE132642', 'API_31': 'uce_GSE159107',
    'API_32': 'uce_GSE149457', 'API_33': 'uce_GSE193321',
}


def verify_protocol(protocol, dataset_id, *, scoring=False):
    entry = protocol.get('entry_id')
    check(isinstance(entry, str) and entry in _DATASETS and _DATASETS[entry] == dataset_id
          and dataset_id == protocol.get('dataset_id'), 'representation dataset mismatch')
    if scoring or entry in _TASKS:
        check(entry in _TASKS and protocol.get('task_key') == _TASKS[entry], 'unsupported evaluation task')
    task = 'T5' if dataset_id.startswith('uce_') else 'T4'
    mode = {'API_27': 'unavailable_RNA_only_not_paired_MULTIVI',
            'API_28': 'Z_leave_source_batch_out_RNA_to_ADT'}.get(
        entry, 'frozen_zero_shot_embedding' if task == 'T5' else 'transductive_integration')
    check(protocol.get('task_id') == task and protocol.get('evaluation_mode') == mode
          and protocol.get('protocol_id') == f'{task}_{dataset_id}_zplatform_v1', 'unexpected protocol')
    split = protocol.get('split')
    check(isinstance(split, dict) and split.get('uses_train_val_test') is False
          and split.get('applicable') is (entry == 'API_28'), 'invalid split contract')
    if entry == 'API_28':
        check(split.get('split_unit') == 'source_batch' and split.get('n_folds') == 2
              and split.get('default_fold') == 0 and type(split['default_fold']) is int,
              'unexpected ADT holdout')
        for i, test in enumerate(ADT_BATCHES):
            check(split.get(f'fold_{i}') == {'train': [ADT_BATCHES[1 - i]], 'validation': [], 'test': [test]},
                  'changed ADT fold members')
    fold_for(entry, protocol.get('fold'))
    return entry


def fold_for(entry, fold):
    if entry != 'API_28':
        check(fold is None, 'this resource has no folds')
        return None
    check(fold is None or (type(fold) is int and fold in (0, 1)), 'expected fold 0 or 1')
    return 0 if fold is None else fold


def scope(entry, uid, meta):
    token(uid)
    check('species' in meta and 'reference_namespace' in meta, 'missing reference declaration')
    species, namespace = meta['species'], meta['reference_namespace']
    if entry == 'API_33':
        # The custodian additionally binds the exact released unit and cell lists.
        check(species is None and namespace == WMC and re.fullmatch(r'GSM[0-9]+_AB[0-9]+', uid),
              'only the isolated WMC symbol namespace is supported')
    elif entry == 'API_25':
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
