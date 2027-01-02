"""Frozen membership first; no model, dataset or label-file access in this module."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from data_pipeline.local import check, numeric
from data_pipeline.readers.representation_contract import (
    ADT_BATCHES, ADT_SCALE, adt_names, fold_for, names, scope, verify_protocol,
)


_EMBEDDING_BYTES = 256 * 1024**2
_CAP = 2000
_BLOCK = 128


def _units(doc, expected=None):
    check(isinstance(doc, dict) and doc.keys() == {'units'} and isinstance(doc['units'], dict)
          and doc['units'] and all(isinstance(v, dict) for v in doc['units'].values()), 'invalid units')
    if expected is not None:
        check(doc['units'].keys() == expected.keys(), 'unit membership mismatch')
    return doc['units']


def _aligned(actual, expected):
    order = {v: i for i, v in enumerate(names(actual))}
    check(order.keys() == set(expected), 'missing or extra identifiers')
    return [order[v] for v in expected]


def _matrix(values, n, d, *, nonnegative=False, counts=False):
    check(isinstance(values, list) and len(values) == n and d > 0, 'invalid matrix shape')
    for row in values:
        check(isinstance(row, list) and len(row) == d and all(numeric(v) for v in row),
              'matrix must be rectangular and finite')
        if nonnegative or counts:
            check(all(v >= 0 for v in row), 'negative ADT values')
        if counts:
            check(all(v <= 2**53 and int(v) == v for v in row), 'expected integer raw counts')


def _adt_matrix(unit, ref, *, truth=False):
    key = 'raw_counts' if truth else 'values'
    fields = {'sample_ids', 'feature_names', key}
    if not truth:
        check(unit.get('scale', ADT_SCALE) == ADT_SCALE, 'expected log1p raw ADT counts')
        if 'scale' in unit:
            fields.add('scale')
    check(unit.keys() == fields, 'invalid ADT fields')
    rows = _aligned(unit['sample_ids'], ref['sample_ids'])
    cols = _aligned(unit['feature_names'], ref['feature_names'])
    _matrix(unit[key], len(rows), len(cols), nonnegative=True, counts=truth)
    return np.asarray(unit[key], dtype=np.float64)[np.ix_(rows, cols)]


def validate(protocol, roster, predictions):
    """Check the complete frozen scope, including unlabeled cells, without answers."""
    entry = verify_protocol(protocol, protocol.get('dataset_id'), scoring=True)
    frozen = _units(roster)
    supplied = _units(predictions, frozen)
    if entry == 'rna_to_adt_citeseq':
        test = ADT_BATCHES[fold_for(entry, protocol.get('fold'))]
        check(frozen.keys() == {test}, 'incorrect held-out source batch')
        ref = frozen[test]
        check(ref.keys() == {'sample_ids', 'feature_names'}, 'invalid ADT roster')
        check(all(v.startswith(test + ':') and not v.startswith(test + '::') and v[len(test) + 1:].strip()
                  for v in names(ref['sample_ids'])), 'incorrect batch prefix')
        adt_names(ref['feature_names'])
        return _adt_matrix(supplied[test], ref)

    width = None
    total = 0
    for uid, ref in frozen.items():
        check(ref.keys() == {'sample_ids', 'species', 'reference_namespace'}, 'invalid embedding roster')
        scope(entry, uid, ref)
        ids = names(ref['sample_ids'])
        check(all(v.startswith(uid + '::') and v[len(uid) + 2:].strip() for v in ids),
              'wrong cell namespace')
        unit = supplied[uid]
        check(unit.keys() == {'sample_ids', 'embedding'}, 'invalid embedding fields')
        _aligned(unit['sample_ids'], ids)
        matrix = unit['embedding']
        check(isinstance(matrix, list) and matrix and isinstance(matrix[0], list), 'expected embedding rows')
        if width is None:
            width = len(matrix[0])
        total += len(ids) * width * 8
        check(total <= _EMBEDDING_BYTES, 'embedding exceeds 256 MiB')
        _matrix(matrix, len(ids), width)


def _silhouette(x, labels):
    """Euclidean silhouette, bounded row blocks; singletons and 0/0 give zero."""
    _, group, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    if not 1 < len(sizes) < len(x):
        return None
    order = np.argsort(group, kind='stable')
    offsets = np.r_[0, np.cumsum(sizes[:-1])]
    values = np.zeros(len(x), dtype=np.float64)
    for start in range(0, len(x), _BLOCK):
        slab = slice(start, start + _BLOCK)
        own = group[slab]
        idx = np.arange(len(own))
        distances = cdist(x[slab], x, 'euclidean')
        totals = np.add.reduceat(distances[:, order], offsets, axis=1)
        check(np.isfinite(totals).all(), 'non-finite silhouette distances')
        a = totals[idx, own] / np.maximum(sizes[own] - 1, 1)
        totals[idx, own] = np.inf
        b = (totals / sizes).min(axis=1)
        denom = np.maximum(a, b)
        np.divide(b - a, denom, out=values[slab], where=(sizes[own] > 1) & (denom > 0))
    return values


def _embedding(entry, frozen, supplied, answers):
    # The cap is global across units, before filtering either label. Only the
    # selected vectors are converted to a dense float64 working matrix.
    rows = []
    for uid, ref in frozen.items():
        unit, answer = supplied[uid], answers[uid]
        check(answer.keys() == {'sample_ids', 'cell_type', 'batch_ids'}, 'invalid annotation fields')
        ids = ref['sample_ids']
        pred_order = _aligned(unit['sample_ids'], ids)
        truth_order = _aligned(answer['sample_ids'], ids)
        for key in ('cell_type', 'batch_ids'):
            values = answer[key]
            check(isinstance(values, list) and len(values) == len(ids)
                  and all(v is None or (isinstance(v, str) and (key == 'cell_type' or v.strip())) for v in values),
                  'expected one label or null per cell')
        for cid, p, t in zip(ids, pred_order, truth_order, strict=True):
            label = answer['cell_type'][t]
            if label is not None and label.strip().lower() in ('', 'na', 'nan', 'none'):
                label = None
            rows.append((cid, unit['embedding'][p], label, answer['batch_ids'][t]))
    rows.sort(key=lambda r: r[0])
    n = len(rows)
    if n > _CAP:
        rows = [rows[i] for i in np.linspace(0, n - 1, _CAP, dtype=int)]
    labeled = [r for r in rows if r[2] is not None]
    x = np.asarray([r[1] for r in labeled], dtype=np.float64)
    labels = np.asarray([r[2] for r in labeled], dtype=object)
    batches = np.asarray([r[3] for r in labeled], dtype=object)
    metrics, skipped = {}, {}
    silhouettes = _silhouette(x, labels)
    if silhouettes is not None:
        metrics['cell_type_asw'] = float((silhouettes.mean() + 1) / 2)
    else:
        skipped['cell_type_asw'] = 'requires 1 < observed cell types < labeled cells'
    parts = []
    has_batch = np.asarray([b is not None for b in batches], dtype=bool)
    for label in sorted(set(labels)):
        mask = (labels == label) & has_batch
        within = _silhouette(x[mask], batches[mask])
        if within is not None:
            parts.append(float(np.mean(1 - np.abs(within))))
    if parts:
        metrics['batch_asw_within_cell_type'] = float(np.mean(parts))
    else:
        skipped['batch_asw_within_cell_type'] = 'no type with 1 < known batches < cells with known batch'
    return dict(metrics=metrics, complete=not skipped, skipped_metrics=skipped,
                evaluation_status='complete' if not skipped else ('partial' if metrics else 'unsupported'),
                counts=dict(n_units=len(frozen), submitted_cells=n, scope_available_cells=n,
                            missing_scope_cells=0, evaluated_cells_cap=len(rows), labeled_cells_in_cap=len(labeled),
                            eligible_cell_types_for_batch_asw=len(parts)), coverage=1.0, coverage_complete=True,
                frozen_model_required=entry == 'frozen_embedding_wmc', pretraining_exclusion_verified=False,
                paper_reproduction=False)


def _adt(fold, values, ref, answer):
    actual = np.log1p(_adt_matrix(answer, ref, truth=True))
    n_cells, n_features = actual.shape
    pearsons, spearmans = [], []
    for j in range(n_features):
        y, p = actual[:, j], values[:, j]
        if n_cells >= 2 and np.ptp(y) > 0 and np.ptp(p) > 0:
            pearsons.append(float(np.corrcoef(y, p)[0, 1]))
            spearmans.append(float(np.corrcoef(rankdata(y), rankdata(p))[0, 1]))
    metrics = dict(mae=float(np.mean(np.abs(values - actual))),
                   pearson_macro_feature=float(np.mean(pearsons)) if pearsons else None,
                   spearman_macro_feature=float(np.mean(spearmans)) if spearmans else None)
    check(all(v is None or numeric(v) for v in metrics.values()), 'non-finite derived ADT metric')
    complete = len(pearsons) == n_features
    return dict(metrics=metrics, complete=complete, fold=fold, target_scale=ADT_SCALE,
                evaluation_status='complete' if complete else 'complete_with_undefined_correlations',
                counts=dict(n_cells=n_cells, n_features=n_features, defined_correlation_features=len(pearsons),
                            undefined_correlation_features=n_features - len(pearsons)),
                donor_isolation='unverified', paper_reproduction=False)


def score(protocol, roster, predictions, truth):
    validated = validate(protocol, roster, predictions)
    frozen = roster['units']
    answers = _units(truth, frozen)
    entry = protocol['entry_id']
    if entry == 'rna_to_adt_citeseq':
        fold = fold_for(entry, protocol.get('fold'))
        test = ADT_BATCHES[fold]
        return _adt(fold, validated, frozen[test], answers[test])
    return _embedding(entry, frozen, predictions['units'], answers)
