"""File-free spatial ARI/NMI. Public scoring requires complete predictions before truth."""
from collections import Counter
from math import log
from statistics import mean, median

from data_pipeline.local import check, numeric
from data_pipeline.readers.spatial_protocol import DLPFC, OSMFISH, STARMAP, spatial_units


_DOMAINS = {
    DLPFC: {'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'WM'},
    OSMFISH: {'Layer 6', 'Layer 4', 'White matter', 'Layer 2-3 medial', 'Hippocampus',
              'Layer 5', 'Layer 2-3 lateral', 'Pia Layer 1', 'Layer 3-4', 'Ventricle',
              'Internal Capsule Caudoputamen'},
    STARMAP: {'CC', 'HPC', 'L1', 'L2/3', 'L4', 'L5', 'L6'},
}
_PLACEHOLDERS = {'', 'nan', 'none', 'null', 'inf', '+inf', '-inf',
                 'infinity', '+infinity', '-infinity'}


def _units(obj):
    check(isinstance(obj, dict) and obj.keys() == {'units'} and isinstance(obj['units'], dict),
          'expected spatial units')
    return obj['units']


def _ids(unit, *, labelled):
    fields = {'sample_ids', 'labels'} if labelled else {'sample_ids'}
    check(isinstance(unit, dict) and unit.keys() == fields, 'unexpected spatial unit fields')
    ids = unit['sample_ids']
    check(isinstance(ids, list) and all(isinstance(i, str) and i.strip() for i in ids),
          'invalid spatial identifiers')
    if labelled:
        check(isinstance(unit['labels'], list) and len(unit['labels']) == len(ids),
              'expected one spatial label per identifier')
    return ids


def _valid_label(value):
    return numeric(value) or (isinstance(value, str) and value.strip().lower() not in _PLACEHOLDERS)


def _coverage(protocol, roster, predictions):
    """The source reports errors per slice; no reference labels are needed to find them."""
    expected = spatial_units(protocol)
    frozen, submitted = _units(roster), _units(predictions)
    check(frozen.keys() == set(expected), 'incomplete or unknown spatial roster units')
    check(submitted.keys() <= frozen.keys(), 'unknown spatial prediction unit')
    rows = {}
    for unit in expected:
        ids = _ids(frozen[unit], labelled=False)
        required = set(ids)
        check(ids and len(required) == len(ids), 'empty or duplicate spatial roster identifiers')
        row = rows[unit] = dict(n_input_barcodes=len(ids), n_predicted=0,
                                status='failed', failure_reason='missing_slice', ari=None, nmi=None)
        if unit not in submitted:
            continue
        pred = submitted[unit]
        keys = _ids(pred, labelled=True)
        values = dict(zip(keys, pred['labels'], strict=True))
        row.update(n_predicted=len(values), n_duplicate_predictions=len(keys) - len(values),
                   n_missing_predictions=len(required - values.keys()),
                   n_extra_predictions=len(values.keys() - required),
                   n_invalid_labels=sum(not _valid_label(v) for v in values.values()))
        issues = [reason for field, reason in (('n_duplicate_predictions', 'duplicate_barcode'),
                                                ('n_missing_predictions', 'missing_barcode'),
                                                ('n_extra_predictions', 'extra_barcode'),
                                                ('n_invalid_labels', 'invalid_label')) if row[field]]
        row['failure_reason'] = ';'.join(issues) or None
        row['status'] = 'failed' if issues else 'ok'
    return rows


def validate(protocol: dict, roster: dict, predictions: dict) -> dict:
    """Strict platform gate. Return only unit-level counts and status, never sample values."""
    rows = _coverage(protocol, roster, predictions)
    for row in rows.values():
        if row['failure_reason']:
            raise ValueError('incomplete spatial submission: ' + row['failure_reason'])
    return rows


def _partition_scores(reference, predicted):
    """Hubert–Arabie ARI and arithmetic NMI, including the source's constant conventions."""
    n = len(reference)
    check(n and n == len(predicted), 'empty or unmatched spatial partitions')
    a, b = Counter(reference), Counter(predicted)
    if len(a) == 1 or len(b) == 1:
        value = float(len(a) == len(b))
        return value, value
    joint = Counter(zip(reference, predicted, strict=True))

    def pairs(counts):
        return sum(c * (c - 1) / 2.0 for c in counts.values())

    same, left, right = pairs(joint), pairs(a), pairs(b)
    expected = left * right / (n * (n - 1) / 2.0)
    maximum = 0.5 * (left + right)
    if maximum == expected:
        ari = float(same == maximum)
    else:
        ari = (same - expected) / (maximum - expected)

    def entropy(counts):
        return -sum((c / n) * log(c / n) for c in counts.values())

    mi = 0.0
    for (x, y), c in joint.items():
        mi += (c / n) * log((c * n) / (a[x] * b[y]))
    if -1e-12 < mi < 0:
        mi = 0.0
    return ari, mi / (0.5 * (entropy(a) + entropy(b)))


def _report(protocol, roster, predictions, truth, rows):
    dataset = protocol['dataset_id']
    answers = _units(truth)
    check(answers.keys() == rows.keys(), 'spatial truth units do not match roster')
    for unit, row in rows.items():
        answer = answers[unit]
        keys = _ids(answer, labelled=True)
        ref = dict(zip(keys, answer['labels'], strict=True))
        check(len(ref) == len(keys) and ref.keys() == set(roster['units'][unit]['sample_ids']),
              'duplicate or mismatched spatial truth identifiers')
        check(all((dataset == DLPFC and v is None) or (isinstance(v, str) and v in _DOMAINS[dataset])
                  for v in ref.values()), 'invalid anatomical reference label')
        labelled = sorted(k for k, v in ref.items() if v is not None)
        row.update(n_reference_labelled_in_input=len(labelled), n_reference_not_in_input=0,
                   n_unlabeled_input_ignored_for_metric=len(keys) - len(labelled), n_evaluated=0)
        if not labelled and row['failure_reason'] != 'missing_slice':
            reasons = (row['failure_reason'], 'no_reference_labels_in_input')
            row.update(status='failed', failure_reason=';'.join(filter(None, reasons)))
        if row['status'] == 'failed':
            continue
        submission = predictions['units'][unit]
        pred = dict(zip(submission['sample_ids'], submission['labels'], strict=True))
        row['ari'], row['nmi'] = _partition_scores([ref[k] for k in labelled], [pred[k] for k in labelled])
        row['n_evaluated'] = len(labelled)

    valid = [r for r in rows.values() if r['status'] == 'ok']
    metrics = {f'{stat}_{name}': aggregate([r[name] for r in valid]) if valid else None
               for name in ('ari', 'nmi') for stat, aggregate in (('mean', mean), ('median', median))}
    counts = {field: sum(r[field] for r in rows.values()) for field in (
        'n_input_barcodes', 'n_predicted', 'n_reference_labelled_in_input',
        'n_unlabeled_input_ignored_for_metric')}
    counts.update(n_spots_evaluated=sum(r['n_evaluated'] for r in valid), n_valid=len(valid),
                  n_slices_total=len(rows), n_slices_valid=len(valid), n_slices_failed=len(rows) - len(valid))
    complete = len(valid) == len(rows)
    status = 'complete' if complete else ('partial_failed_slices' if valid else 'failed_all_slices')
    return dict(metrics=metrics, counts=counts, complete=complete, evaluation_status=status,
                per_unit=rows, oracle_k=dataset == DLPFC, aggregation_scope='valid_slices_only',
                diagnostic_only=not complete)


def score(protocol: dict, roster: dict, predictions: dict, truth: dict) -> dict:
    rows = validate(protocol, roster, predictions)
    return _report(protocol, roster, predictions, truth, rows)


def diagnose_synthetic(protocol: dict, roster: dict, predictions: dict, truth: dict) -> dict:
    """Offline regression only. Retain partial-source semantics, not a platform scoring route."""
    rows = _coverage(protocol, roster, predictions)
    return {**_report(protocol, roster, predictions, truth, rows), 'diagnostic_only': True}
