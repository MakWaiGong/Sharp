"""Pure v1 scope checks shared by the offline reader and the custodian."""
import hashlib
import json
import re

from data_pipeline.local import check


GAMMAS = (2., 1., .5, .1, .01, .005)
DIRECTIONS = {'mmd_rbf': 'minimize', 'l2_means': 'minimize', 'r2_means': 'maximize'}
_SCOPES = {
    'perturbation_kang': ('cellot_GSE96583', 'T2_cellot_GSE96583_v1', 'kang', 'ood:101',
               'condition', 'sample_id', 'ctrl', ['stim']),
    'perturbation_gbm': ('cellot_GSE148842', 'T2_cellot_GSE148842_v1', 'gbm', 'ood:PW034',
               'perturbation', 'sample', 'control', ['panobinostat']),
    'perturbation_sciplex': ('cellot_ethz_609681', 'T2_cellot_ethz_sciplex3_v1', 'sciplex3', 'iid',
               'drug', None, 'control', None),
}
# The nine published unit IDs, not all drugs in the preparation or the 4i bundle.
_SCIPLEX3_SHA256 = '3ec48c19a8f1a494fb972c9b270f71346c797f9315a0d037f0839422edae5410'


def unit_digest(units):
    return hashlib.sha256(json.dumps(sorted(units), separators=(',', ':')).encode()).hexdigest()


def scope(protocol):
    """Check identities and numerical invariants; the platform pins the full protocol."""
    try:
        dataset, pid, family, default, condition, patient, source, targets = _SCOPES[protocol['entry_id']]
        cfg = protocol['cellot']
        experiment = cfg['experiments'][family]
        check(protocol['dataset_id'] == dataset and protocol['protocol_id'] == pid
              and protocol['task_key'] == 'perturbation_distribution_prediction'
              and protocol['task_id'] == 'T2' and protocol['split']['paired'] is False
              and protocol['model_input']['test_target_expression'] is False
              and protocol['labels']['used_as_model_input'] is False
              and protocol['evaluation_mode'] == 'nonpaired_perturbation_distribution_handoff',
              'incompatible distribution protocol')
        check(type(cfg['version']) is int and cfg['version'] == 1 and cfg['default_fold'] == default
              and cfg['evaluation_max_cells'] == 256 and set(cfg['experiments']) == {family}
              and isinstance(cfg['evaluation_scope'], str) and cfg['evaluation_scope']
              and experiment['condition'] == condition and experiment.get('patient_key') == patient
              and experiment['source'] == source and experiment.get('targets') == targets
              and isinstance(experiment['input_scale'], str) and experiment['input_scale']
              and 'features_file' not in experiment, 'incompatible experiment or fold')
        metrics = protocol['metrics']
        sample = metrics['subsampling']
        check(tuple(metrics['mmd_rbf']['gammas']) == GAMMAS
              and all(type(g) in (float, int) for g in metrics['mmd_rbf']['gammas'])
              and all(metrics[name]['direction'] == direction for name, direction in DIRECTIONS.items())
              and sample['max_cells_per_distribution'] == 256 and type(sample['seed']) is int and sample['seed'] == 0
              and sample['all_metrics_use_same_selected_cells'] is True,
              'incompatible metric or subsampling rule')
        if family == 'gbm':
            check(cfg['allowed_holdouts'] == ['PW034'] and protocol['split']['subset'] == [
                'PW034', 'PW036', 'PW040', 'PW051', 'PW053'], 'incompatible GBM feature holdout')
        if family == 'sciplex3':
            units = protocol['unit_allowlist']
            check(isinstance(units, list) and len(units) == 9 and all(isinstance(u, str) for u in units)
                  and unit_digest(units) == _SCIPLEX3_SHA256, 'only the frozen sci-Plex3 scope is supported')
        else:
            check('unit_allowlist' not in protocol and 'targets_file' not in experiment,
                  'unexpected unit override')
            units = [family + '/' + target for target in targets]
        return family, experiment, tuple(units)
    except (KeyError, AttributeError, TypeError):
        raise ValueError('missing or invalid distribution protocol fields') from None


def canonical_fold(family, fold, default):
    if fold is None:
        fold = default
    if family == 'sciplex3':
        check(fold == 'iid' or (type(fold) is int and fold == 0), 'sci-Plex3 requires iid')
        return 'iid'
    check(isinstance(fold, str) and re.fullmatch(r'(iid|ood):[A-Za-z0-9_-]+', fold),
          'expected iid:<patient> or ood:<patient>')
    if family == 'gbm':
        check(fold in ('ood:PW034', 'iid:PW034'), 'holdout incompatible with frozen features')
    return fold
