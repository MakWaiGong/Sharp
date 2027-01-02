"""Cell-type annotation: strict preflight, then keyed donor-wise scoring. No file access."""
from collections import Counter
from statistics import median

from data_pipeline.local import check
from data_pipeline.readers.annotation_contract import (
    BARON, SEGERSTOLPE, check_population, identifiers, protocol_splits, selected_fold, valid_label,
)


def _test_donors(protocol):
    splits = protocol_splits(protocol)
    fold = protocol.get('fold')
    # Only the evaluation side may combine the four independently held-out Baron donors.
    folds = splits if fold is None else [selected_fold(splits, fold)]
    return {d: number for number in folds for d in splits[number]['test']}


def _units(payload, expected):
    check(isinstance(payload, dict) and payload.keys() == {'units'}
          and isinstance(payload['units'], dict) and payload['units'].keys() == expected.keys(),
          'expected exactly the held-out annotation donors')
    return payload['units']


def _ids(unit, fold, *, labelled):
    fields = {'sample_ids', 'fold', 'labels'} if labelled else {'sample_ids', 'fold'}
    check(isinstance(unit, dict) and unit.keys() == fields
          and type(unit['fold']) is int and unit['fold'] == fold, 'invalid donor fields or fold')
    return identifiers(unit['sample_ids'])


def _labels(unit, fold, roster_ids, entry, *, prediction):
    ids = _ids(unit, fold, labelled=True)
    labels = unit['labels']
    check(set(ids) == set(roster_ids) and isinstance(labels, list) and len(labels) == len(ids),
          'incomplete or extraneous annotation cells')
    for label in labels:
        if not prediction and entry == BARON and label is None:
            continue  # Explicitly unlabelled; still requires a prediction and a truth row.
        check(valid_label(label, prediction=prediction)
              and (prediction or entry != SEGERSTOLPE or label != 'not applicable'),
              'invalid annotation label')
    return dict(zip(ids, labels, strict=True))


def validate(protocol: dict, roster: dict, predictions: dict) -> None:
    """Validate the entire frozen roster and submission before any reference is consulted."""
    expected = _test_donors(protocol)
    entry = protocol['entry_id']
    frozen, submitted = _units(roster, expected), _units(predictions, expected)
    counts, seen = {}, set()
    for donor, fold in expected.items():
        ids = _ids(frozen[donor], fold, labelled=False)
        if entry != BARON:  # Xin/Segerstolpe have one source-wide sample ID axis.
            check(seen.isdisjoint(ids), 'cell assigned to multiple donors')
            seen.update(ids)
        counts[donor] = len(ids)
        _labels(submitted[donor], fold, ids, entry, prediction=True)
    check_population(entry, counts, all_donors=False)


def _donor_metrics(reference, predicted):
    actual, guessed, correct = Counter(), Counter(), Counter()
    for cell, target in reference.items():
        if target is None:
            continue
        label = predicted[cell]
        actual[target] += 1
        guessed[label] += 1
        if label == target:
            correct[target] += 1
    n = sum(actual.values())
    check(n, 'donor has no evaluable reference labels')
    classes = sorted(actual.keys() | guessed.keys(), key=lambda x: (str(type(x)), str(x)))
    # For a class in the union, support + predicted count = 2*TP + FP + FN > 0.
    f1 = sum(2 * correct[k] / (actual[k] + guessed[k]) for k in classes) / len(classes)
    return dict(accuracy=sum(correct.values()) / n, macro_f1=f1, n_evaluated=n,
                n_input_cells=len(reference), n_unlabelled_input_ignored_for_metric=len(reference) - n,
                status='ok', failure_reason=None)


def score(protocol: dict, roster: dict, predictions: dict, truth: dict) -> dict:
    validate(protocol, roster, predictions)
    expected = _test_donors(protocol)
    answers = _units(truth, expected)
    rows = []
    for donor, fold in expected.items():
        ids = roster['units'][donor]['sample_ids']
        reference = _labels(answers[donor], fold, ids, protocol['entry_id'], prediction=False)
        unit = predictions['units'][donor]
        rows.append(_donor_metrics(reference, dict(zip(unit['sample_ids'], unit['labels'], strict=True))))

    metrics = {}
    for key in ('accuracy', 'macro_f1'):
        values = [row[key] for row in rows]
        metrics['mean_' + key] = sum(values) / len(values)
        metrics['median_' + key] = median(values)
    counts = dict(n_donors_total=len(rows), n_donors_valid=len(rows), n_donors_failed=0,
                  n_valid=len(rows), n_cells_evaluated=sum(row['n_evaluated'] for row in rows),
                  n_input_cells=sum(row['n_input_cells'] for row in rows))
    counts['n_unlabelled_input_ignored_for_metric'] = counts['n_input_cells'] - counts['n_cells_evaluated']
    single = protocol['entry_id'] == BARON and protocol.get('fold') is not None
    return dict(metrics=metrics, counts=counts, per_donor=rows, complete=not single,
                completion_scope='fold_only' if single else 'full_benchmark', fold_complete=True)
