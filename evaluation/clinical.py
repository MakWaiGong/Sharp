"""Pure, roster-bound clinical scoring. No data readers, model code or filesystem access."""
from __future__ import annotations

from itertools import groupby
from math import fsum
import re

from data_pipeline.local import check, numeric
from data_pipeline.readers.clinical_contract import (
    DRUG_SIZES, EXTERNAL, INPUT_ONLY, SURVIVAL, contract, identifiers,
)


def _units(doc, units):
    check(isinstance(doc, dict) and doc.keys() == {'units'} and isinstance(doc['units'], dict)
          and doc['units'].keys() == set(units) and all(isinstance(v, dict) for v in doc['units'].values()),
          'expected exactly the frozen clinical units')
    return doc['units']


def _values(row, key, ids):
    observed = identifiers(row.get('sample_ids'))
    check(set(observed) == set(ids), 'clinical IDs do not cover the frozen roster')
    values = row.get(key)
    check(isinstance(values, list) and len(values) == len(ids) and all(
        numeric(v) and (type(v) is not int or abs(v) <= 2**53) for v in values
    ), 'expected a finite numeric vector aligned to clinical IDs')
    indexed = dict(zip(observed, values, strict=True))
    return [indexed[i] for i in ids]


def _sample_scope(entry, unit, roster):
    fields = {'sample_ids', 'source_sample_ids'} if entry == 'response_melanoma_pre' else {'sample_ids'}
    check(roster.keys() == fields, 'clinical roster must contain only alignment keys')
    ids = identifiers(roster['sample_ids'])
    if entry == 'response_melanoma_pre':
        sources = roster['source_sample_ids']
        check(len(ids) == 7 and isinstance(sources, dict) and sources.keys() == set(ids),
              'expected all seven PRE patients with their specimen mapping')
        raw_ids = identifiers([i for patient in ids for i in identifiers(sources[patient])])
        check(len(raw_ids) == 11, 'expected eleven distinct strictly PRE samples')
    elif entry == 'response_melanoma_tcells':
        check(len(ids) == 4 and all(re.fullmatch(r'Pre_P[0-9]+', s) for s in ids),
              'expected the four held-out PRE patient IDs, not cell IDs')
    elif entry == 'response_deeppt':
        check(len(ids) == DRUG_SIZES[unit], 'incomplete external clinical unit')
    return ids


def _prediction_kind(entry, row):
    allowed = ('risk',) if entry in SURVIVAL else (
        ('probabilities', 'scores') if entry in EXTERNAL else ('probabilities',))
    for key in allowed:
        if row.keys() == {'sample_ids', key}:
            return key
    raise ValueError('wrong clinical prediction kind or unexpected fields')


def validate(protocol: dict, roster: dict, predictions: dict) -> None:
    """Validate the entire public submission without accepting any truth object."""
    entry, units = contract(protocol)
    check(entry not in INPUT_ONLY, 'input-only clinical resource')
    frozen = _units(roster, units)
    submitted = _units(predictions, units)
    for unit in units:
        ids = _sample_scope(entry, unit, frozen[unit])
        row = submitted[unit]
        key = _prediction_kind(entry, row)
        values = _values(row, key, ids)
        if key == 'probabilities':
            check(all(0 <= v <= 1 for v in values), 'probabilities must lie in [0,1]')


def _binary(values):
    check(all(v in (0, 1) for v in values), 'expected binary truth')
    return [int(v) for v in values]


def _labels(roster, truth):
    check(truth.keys() == {'sample_ids', 'label'}, 'invalid response truth fields')
    patients = roster['sample_ids']
    if 'source_sample_ids' not in roster:
        return _binary(_values(truth, 'label', patients))
    # External PRE response is submitted once per patient. Verify every original
    # specimen, not a pre-voted label, before collapsing to that patient.
    sources = roster['source_sample_ids']
    raw_ids = [s for p in patients for s in sources[p]]
    raw = dict(zip(raw_ids, _binary(_values(truth, 'label', raw_ids)), strict=True))
    labels = []
    for patient in patients:
        group = {raw[s] for s in sources[patient]}
        check(len(group) == 1, 'conflicting PRE labels; majority voting is forbidden')
        labels.append(group.pop())
    return labels


def _response(labels, values, kind):
    positives = sum(labels)
    negatives = len(labels) - positives
    auc = ap = None
    if positives and negatives:
        # Move a whole tie group at once. AP is the step integral of precision
        # against recall, NOT trapezoidal PR-AUC. A positive/negative tie is 1/2.
        tp = seen = twice_concordant = 0
        increments = []
        ranked = sorted(zip(values, labels, strict=True), reverse=True)
        for _, group in groupby(ranked, key=lambda item: item[0]):
            hits = [y for _, y in group]
            new = sum(hits)
            twice_concordant += (len(hits) - new) * (2 * tp + new)
            tp += new
            seen += len(hits)
            increments.append(new * tp / seen)
        auc = twice_concordant / (2 * positives * negatives)
        ap = fsum(increments) / positives
    metrics = {'roc_auc': auc, 'average_precision': ap}
    threshold = None
    if kind == 'probabilities':
        threshold = 0.5
        metrics['accuracy'] = sum((v >= threshold) == y for v, y in zip(values, labels, strict=True)) / len(labels)
    return metrics, {'two_classes': bool(positives and negatives), 'threshold': threshold}


def _survival(truth, ids, risk):
    check(truth.keys() == {'sample_ids', 'event', 'time'}, 'invalid survival truth fields')
    time = _values(truth, 'time', ids)
    check(all(v >= 0 for v in time), 'negative survival time')
    event = _binary(_values(truth, 'event', ids))
    pairs = twice_concordant = 0
    for early, observed, score in zip(time, event, risk, strict=True):
        if observed:
            for late, other in zip(time, risk, strict=True):
                if late > early:
                    pairs += 1
                    twice_concordant += 2 * (score > other) + (score == other)
    index = twice_concordant / (2 * pairs) if pairs else None
    return {'c_index': index}, {'comparable_pairs': pairs}


def score(protocol: dict, roster: dict, predictions: dict, truth: dict) -> dict:
    """Align by ID and return aggregates only. There is no pooled drug metric."""
    validate(protocol, roster, predictions)
    entry, units = contract(protocol)
    answers = _units(truth, units)
    flat, summary = {}, {}
    total = 0
    for unit in units:
        frozen = roster['units'][unit]
        ids = frozen['sample_ids']
        row = predictions['units'][unit]
        kind = _prediction_kind(entry, row)
        values = _values(row, kind, ids)
        if entry in SURVIVAL:
            metrics, details = _survival(answers[unit], ids, values)
        else:
            metrics, details = _response(_labels(frozen, answers[unit]), values, kind)
        summary[unit] = dict(n_samples=len(ids), prediction_kind=kind, metrics=metrics, **details)
        total += len(ids)
        for name, value in metrics.items():
            flat[f'{unit}/{name}' if len(units) > 1 else name] = value
    complete = all(v is not None for v in flat.values())
    return {'metrics': flat, 'complete': complete, 'counts': {'units': len(units), 'samples': total},
            'per_unit': summary, 'status': 'computed' if complete else 'computed_with_undefined_metrics'}
