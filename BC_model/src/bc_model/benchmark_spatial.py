"""Score frozen spatial annotations without fitting, graph construction or file I/O."""
import numpy as np

from .benchmark_suite import classification_scores, composition_errors, require


def _key(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _patients(rows, column):
    require(isinstance(rows, list) and rows, 'Expected nonempty patient rows')
    result = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {'patient', 'fold', column, 'reason'},
                'Unexpected patient row fields')
        patient = row['patient']
        require(_key(patient) and _key(row['fold']) and patient not in result,
                'Invalid patient or fold, or duplicate patient')
        if row[column] is None:
            require(isinstance(row['reason'], str) and row['reason'].strip(),
                    'Missing value requires a reason')
        else:
            require(row['reason'] is None, 'Unexpected reason for a present value')
        result[patient] = row
    return result


def _check_graph(graph, size):
    require(isinstance(graph, list) and len(graph) == size, 'Expected one neighbor row per center')
    for center, neighbors in enumerate(graph):
        require(isinstance(neighbors, list) and len(neighbors) == 8
                and all(type(j) is int and 0 <= j < size and j != center for j in neighbors)
                and len(set(neighbors)) == 8, 'Expected eight distinct in-field neighbors excluding self')


def _fields(rows, n_classes, *, with_graph=False):
    require(isinstance(rows, list) and rows, 'Expected nonempty fields')
    keys = {'field', 'cells', 'labels'}
    if with_graph:
        keys.add('neighbors')
    result = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == keys, 'Unexpected field schema')
        field, cells, labels = row['field'], row['cells'], row['labels']
        require(_key(field) and field not in result, 'Invalid or duplicate field')
        require(isinstance(cells, list) and cells and all(map(_key, cells))
                and len(set(cells)) == len(cells), 'Invalid or duplicate cell')
        require(isinstance(labels, list) and len(labels) == len(cells)
                and all(type(y) is int and 0 <= y < n_classes for y in labels), 'Invalid cell labels')
        if with_graph:
            _check_graph(row['neighbors'], len(cells))
        result[field] = row
    return result


def _align(target, rows, n_classes):
    fields = _fields(rows, n_classes)
    require(fields.keys() == target.keys(), 'Field coverage mismatch')
    aligned = {}
    for field, truth in target.items():
        row = fields[field]
        by_cell = dict(zip(row['cells'], row['labels']))
        cells = truth['cells']
        require(by_cell.keys() == set(cells), 'Cell coverage mismatch')
        aligned[field] = np.fromiter((by_cell[c] for c in cells), dtype=int, count=len(cells))
    return aligned


def _field_jsd(truth, prediction, n_classes):
    # Both histograms use exactly the directed rows frozen in target cell order.
    graph = np.asarray(truth['neighbors'], dtype=int)

    def counts(labels):
        hist = np.zeros((len(graph), n_classes), dtype=np.uint8)
        np.add.at(hist, (np.arange(len(graph))[:, None], labels[graph]), 1)
        return hist

    return composition_errors(counts(np.asarray(truth['labels'])), counts(prediction)).mean()


def _macro_f1(targets, predictions, n_classes):
    truth, estimated, scores = [], [], []
    for patient, fields in targets.items():
        y = np.concatenate([row['labels'] for row in fields.values()])
        pred = np.concatenate([predictions[patient][field] for field in fields])
        scores.append(classification_scores(y, pred, n_classes)[0])
        truth.append(y)
        estimated.append(pred)
    pooled, cm = classification_scores(np.concatenate(truth), np.concatenate(estimated), n_classes)
    return np.asarray(scores), {'pooled_macro_f1': pooled, 'confusion': cm.tolist()}


def spatial_scores(plan, roster, predictions):
    """Return scores and folds in eligible roster order; never rank a partial method.

    A missing target excludes a candidate. A missing prediction is a declared
    method failure, not an exclusion. Malformed or unpaired records always fail
    validation, including the other records of an incomplete method.
    """
    require(isinstance(plan, dict), 'Expected a spatial plan')
    metric, n_classes, methods = plan.get('metric'), plan.get('n_classes'), plan.get('methods')
    require(isinstance(metric, str) and metric in ('patient_macro_f1', 'field_patient_jsd'),
            'Invalid spatial metric')
    require(type(n_classes) is int and n_classes >= 2, 'Invalid class count')
    require(isinstance(methods, list) and methods and all(map(_key, methods))
            and len(set(methods)) == len(methods) and isinstance(predictions, dict)
            and predictions.keys() == set(methods), 'Invalid or mismatched methods')

    jsd = metric == 'field_patient_jsd'
    candidates = _patients(roster, 'target')
    targets = {p: _fields(row['target'], n_classes, with_graph=jsd)
               for p, row in candidates.items() if row['target'] is not None}
    folds = np.asarray([candidates[p]['fold'] for p in targets])
    require(len(np.unique(folds)) >= 2, 'Expected at least two eligible folds')
    n_fields = sum(len(fields) for fields in targets.values())
    n_cells = sum(len(row['cells']) for fields in targets.values() for row in fields.values())

    values, aux, failures = {}, {}, {}
    for method in methods:
        rows = _patients(predictions[method], 'value')
        require(rows.keys() == targets.keys() and all(rows[p]['fold'] == candidates[p]['fold'] for p in targets),
                'Eligible patient or fold mismatch')
        aligned = {p: _align(fields, rows[p]['value'], n_classes)
                   for p, fields in targets.items() if rows[p]['value'] is not None}
        failures[method] = len(targets) - len(aligned)
        if failures[method]:
            continue
        if jsd:
            values[method] = np.asarray([
                np.mean([_field_jsd(row, aligned[p][field], n_classes) for field, row in fields.items()])
                for p, fields in targets.items()
            ])
            aux[method] = {}
        else:
            values[method], aux[method] = _macro_f1(targets, aligned, n_classes)
        aux[method].update(cells=n_cells, fields=n_fields)
    return values, aux, failures, folds, len(candidates) - len(targets)
