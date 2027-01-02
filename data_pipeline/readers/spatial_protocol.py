"""Public, file-free invariants shared by the spatial reader and evaluator."""
from data_pipeline.local import check


DLPFC = 'dlpfc_humanpilot'
OSMFISH = 'osmfish_mouse_cortex'
STARMAP = 'starmap_mouse_visual_cortex'
_SLICES = ('151507', '151508', '151509', '151510', '151669', '151670',
           '151671', '151672', '151673', '151674', '151675', '151676')
_ENTRIES = {
    'spatial_domain_dlpfc': (DLPFC, 'T1a_spatial_domain_dlpfc_v0.1', _SLICES),
    'spatial_domain_osmfish': (OSMFISH, 'T1a_spatial_domain_osmfish_mouse_cortex_v0.1', ('SScortex',)),
    'spatial_domain_starmap': (STARMAP, 'T1a_spatial_domain_starmap_mouse_visual_cortex_v0.1',
               ('STARmap_20180505_BY3_1k',)),
}


def oracle_k(slice_id):
    """The DLPFC protocol publishes k; computing it from an answer file is forbidden."""
    check(slice_id in _SLICES, 'oracle k is only defined for DLPFC slices')
    return 5 if slice_id in ('151669', '151670', '151671', '151672') else 7


def spatial_units(protocol):
    """Bind the exact unsupervised scope, not a subset chosen by a submission."""
    check(isinstance(protocol, dict) and isinstance(protocol.get('entry_id'), str)
          and protocol['entry_id'] in _ENTRIES, 'unknown spatial entry')
    dataset, protocol_id, units = _ENTRIES[protocol['entry_id']]
    dlpfc = dataset == DLPFC
    check(protocol.get('dataset_id') == dataset and protocol.get('protocol_id') == protocol_id
          and protocol.get('task_key') == 'spatial_domain_identification'
          and protocol.get('task_id') == ('T1a_spatial_domain' if dlpfc else 'T1a')
          and protocol.get('evaluation_mode') == ('transductive_per_slice_unsupervised' if dlpfc
                                                   else 'unsupervised_transductive_spatial_domain'),
          'spatial protocol mismatch')
    split, labels, metrics = protocol.get('split'), protocol.get('labels'), protocol.get('metrics')
    check(isinstance(split, dict) and split.get('uses_train_val_test') is False
          and split.get('applicable') is False and protocol.get('fold') is None,
          'spatial domain identification has no folds or train/validation/test split')
    check(isinstance(labels, dict) and labels.get('role') == 'evaluation_only'
          and labels.get('used_as_model_input') is False and labels.get('oracle_k') is dlpfc,
          'wrong spatial label or oracle policy')
    check(isinstance(metrics, dict) and metrics.get('primary') == ('adjusted_rand_index' if dlpfc else 'ari')
          and metrics.get('secondary') == ('normalized_mutual_info_score' if dlpfc else ['nmi']),
          'unsupported spatial metrics')
    if dlpfc:
        data = protocol.get('data')
        check(isinstance(data, dict) and data.get('n_slices') == len(units)
              and isinstance(data.get('slices'), list) and tuple(map(str, data['slices'])) == units,
              'DLPFC requires the twelve declared slices in protocol order')
    else:
        check(split.get('units') == list(units), 'wrong spatial specimen')
    return units
