"""Custodian-only nonpaired distribution metrics, with no file or model access."""
import hashlib
import re

import numpy as np
from scipy.spatial.distance import cdist

from data_pipeline.local import check, numeric
from data_pipeline.readers.perturb_contract import DIRECTIONS, GAMMAS, canonical_fold, scope, unit_digest


def _units(document, expected):
    check(isinstance(document, dict) and document.keys() == {'units'}
          and isinstance(document['units'], dict) and document['units'].keys() == set(expected),
          'expected exactly the frozen distribution units')
    return document['units']


def _ids(values):
    check(isinstance(values, list) and values and all(isinstance(s, str) and s.strip() for s in values)
          and len(set(values)) == len(values), 'missing or repeated identifiers')
    return set(values)


def _rows(family, values):
    ids = _ids(values)
    pattern = re.compile(re.escape(family) + r':(0|[1-9][0-9]*):(.+)')
    rows = set()
    for key in ids:
        match = pattern.fullmatch(key)
        check(match and match[2].strip() and match[1] not in rows, 'invalid or repeated physical cell row')
        rows.add(match[1])
    return rows


def _verify_matrix(item, ids, features):
    check(isinstance(item, dict) and item.keys() == {'sample_ids', 'feature_names', 'values'},
          'expected identifiers, features and values only')
    check(_ids(item['sample_ids']) == set(ids) and _ids(item['feature_names']) == set(features),
          'cell or feature coverage mismatch')
    values = item['values']
    check(isinstance(values, list) and len(values) == len(ids)
          and all(isinstance(row, list) and len(row) == len(features) and all(map(numeric, row))
                  for row in values), 'expected a finite numeric cells-by-features matrix')


def validate(protocol: dict, roster: dict, predictions: dict):
    """Stop at the frozen roster. Even rows not selected for scoring must be valid."""
    family, _, units = scope(protocol)
    fold = canonical_fold(family, protocol.get('fold'), protocol['cellot']['default_fold'])
    members, submitted = _units(roster, units), _units(predictions, units)
    target_rows = set()
    for unit in units:
        member = members[unit]
        check(isinstance(member, dict) and member.keys() == {
            'fold', 'sample_ids', 'target_sample_ids', 'feature_names'} and member['fold'] == fold,
            'wrong fold or distribution roster fields')
        source = _rows(family, member['sample_ids'])
        target = _rows(family, member['target_sample_ids'])
        features = _ids(member['feature_names'])
        check(not (source & target or target_rows & target), 'source and target populations overlap')
        target_rows.update(target)
        if family == 'sciplex3':
            base = members[units[0]]
            check(len(source) == len(target) == 1000 and set(member['sample_ids']) == set(base['sample_ids'])
                  and features == set(base['feature_names']), 'inconsistent sci-Plex3 test populations')
        _verify_matrix(submitted[unit], member['sample_ids'], member['feature_names'])


def _selected(item, features, *, target):
    def rank(key):
        return hashlib.sha256(('cellot-handoff-v1:0:' + key).encode()).digest()

    rows = {key: i for i, key in enumerate(item['sample_ids'])}
    cols = {key: i for i, key in enumerate(item['feature_names'])}
    # The frozen prepared target was materialized as float32. Predictions were not.
    matrix = np.asarray([item['values'][rows[key]] for key in sorted(rows, key=rank)[:256]],
                        dtype=np.float32 if target else np.float64)
    # Match the C-order of the original dense materialization, including its sum order.
    return np.ascontiguousarray(matrix[:, [cols[key] for key in features]], dtype=np.float64)


def _kernels(x, y):
    sums = np.zeros(len(GAMMAS), dtype=np.float64)
    for i in range(0, len(x), 128):
        for j in range(0, len(y), 128):
            distances = cdist(x[i:i + 128], y[j:j + 128], 'sqeuclidean')
            check(np.isfinite(distances).all(), 'nonfinite squared distances')
            for k, gamma in enumerate(GAMMAS):
                sums[k] += np.exp(-gamma * distances).sum()
    return sums / (len(x) * len(y))


def _metrics(x, y):
    # Biased MMD includes both self diagonals. All three statistics use these same rows.
    by_gamma = _kernels(x, x) + _kernels(y, y) - 2 * _kernels(x, y)
    a, b = x.mean(axis=0), y.mean(axis=0)
    ac, bc = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(ac) * np.linalg.norm(bc)
    check(np.isfinite(denom), 'nonfinite correlation denominator')
    pearson = float(np.clip(ac @ bc / denom, -1, 1)) if denom > 0 else None
    values = {'mmd_rbf': float(max(0., by_gamma.mean())), 'l2_means': float(np.linalg.norm(a - b)),
              'r2_means': pearson}
    check(all(v is None or numeric(v) for v in values.values()), 'nonfinite distribution metric')
    return values


def score(protocol: dict, roster: dict, predictions: dict, truth: dict) -> dict:
    validate(protocol, roster, predictions)
    members = roster['units']
    reference = _units(truth, members)
    metrics, counts, undefined = {}, {}, {}
    for unit, member in members.items():
        features = member['feature_names']
        _verify_matrix(reference[unit], member['target_sample_ids'], features)
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                x = _selected(reference[unit], features, target=True)
                y = _selected(predictions['units'][unit], features, target=False)
                result = _metrics(x, y)
        except (OverflowError, FloatingPointError):
            raise ValueError('distribution outside numeric range') from None
        metrics.update({f'{unit}/{name}': value for name, value in result.items()})
        counts[unit] = dict(n_source_test=len(member['sample_ids']), n_target_test=len(member['target_sample_ids']),
                            n_prediction_scored=len(y), n_target_scored=len(x), n_features=len(features))
        if result['r2_means'] is None:
            undefined[unit] = ['r2_means']
    fold = next(iter(members.values()))['fold']
    binding = (protocol['cellot']['evaluation_scope'] + '::protocol=' + protocol['protocol_id']
               + '::units=' + unit_digest(members) + '::fold=' + fold)
    return dict(metrics=metrics, complete=not undefined, counts={'n_units': len(members), 'per_unit': counts},
                undefined_metrics=undefined, fold=fold, evaluation_scope=binding, paired=False,
                paper_reproduction=False, metric_directions=dict(DIRECTIONS), gammas=list(GAMMAS))
