"""Offline, split-isolated H5AD views for the three frozen distribution tasks."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from data_pipeline.adapters.h5ad import _array, _child
from data_pipeline.local import check, read, regular
from .perturb_contract import canonical_fold, scope


_PRODUCTS = {
    'kang': 'datasets/scrna-lupuspatients/kang-hvg.h5ad',
    'gbm': 'datasets/scrna-gbm/handoff-log1p-top1k.h5ad',
    'sciplex3': 'datasets/scrna-sciplex3/hvg.h5ad',
}
_DRUGS = 'datasets/scrna-sciplex3/drugs.txt'
_MATRIX_LIMIT = 512 * 1024**2
_TOTAL_LIMIT = 1024**3


@contextmanager
def _h5(path):
    try:
        with regular(path) as stream, h5py.File(stream, 'r') as h:
            yield h
    except (OSError, RuntimeError, KeyError, IndexError, TypeError, UnicodeError, OverflowError):
        raise ValueError('missing or malformed isolated distribution export') from None


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _vector(node):
    check(isinstance(node, h5py.Dataset) and node.ndim == 1 and 0 < node.nbytes <= _MATRIX_LIMIT
          and (h5py.check_string_dtype(node.dtype) is not None or node.dtype.kind in 'iu'),
          'invalid metadata column')
    return node[:]


def _column(group, key):
    """Read standard and legacy categorical columns, never unselected annotations."""
    node = _child(group, key)
    categories = None
    if isinstance(node, h5py.Group):
        values = _vector(_child(node, 'codes'))
        categories = _vector(_child(node, 'categories'))
    else:
        values = _vector(node)
        if '__categories' in group:
            check(isinstance(group.get('__categories', getlink=True), h5py.HardLink)
                  and isinstance(group['__categories'], h5py.Group), 'invalid legacy categories')
            legacy = group['__categories']
            if key in legacy:
                categories = _vector(_child(legacy, key))
    if categories is not None:
        check(values.dtype.kind in 'iu' and values.min() >= 0 and values.max() < len(categories),
              'missing or invalid category')
        values = categories[values]
    strings = np.asarray([_text(v) for v in values], dtype=object)
    check(all(v.strip() for v in strings), 'empty metadata value')
    return strings


def _index(group):
    return _column(group, _text(group.attrs.get('_index', '_index')))


def _csr_blocks(node, result):
    n, m = result.shape
    check(_text(node.attrs.get('encoding-type')) == 'csr_matrix'
          and tuple(node.attrs.get('shape', ())) == (n, m), 'invalid CSR encoding or shape')
    ptr = _array(_child(node, 'indptr'), kinds='iu')
    idx = _array(_child(node, 'indices'), kinds='iu')
    data = _array(_child(node, 'data'))
    check(ptr.shape == (n + 1,) and idx.shape == data.shape and data.ndim == 1
          and ptr[0] == 0 and ptr[n] == len(data), 'invalid CSR storage')
    for first in range(0, n, 2048):
        last = min(n, first + 2048)
        offsets = ptr[first:last + 1]
        lo, hi = int(offsets[0]), int(offsets[-1])
        check(hi <= len(data) and (offsets[:-1] <= offsets[1:]).all()
              and (np.diff(offsets) <= m).all(), 'invalid CSR offsets')
        indices = idx[lo:hi]
        check(((indices >= 0) & (indices < m)).all(), 'invalid CSR index')
        block = csr_matrix((data[lo:hi], indices, offsets - offsets[0]), shape=(last - first, m))
        block.sort_indices()
        check(block.has_canonical_format, 'duplicate CSR index')
        result[first:last] = block.toarray()


def _matrix(path, ids, features):
    shape = len(ids), len(features)
    check(shape[0] * shape[1] * 4 <= _MATRIX_LIMIT, 'distribution matrix exceeds 512 MiB')
    with _h5(path) as h:
        check(set(h) == {'obs', 'var', 'X'} and _index(_child(h, 'obs')).tolist() == ids
              and _index(_child(h, 'var')).tolist() == features,
              'isolated distribution view does not match frozen rows or features')
        node = _child(h, 'X')
        result = np.empty(shape, dtype=np.float32)
        with np.errstate(over='ignore', invalid='ignore'):
            if isinstance(node, h5py.Dataset):
                check(_array(node).shape == shape, 'invalid dense expression shape')
                for first in range(0, len(ids), 256):
                    result[first:first + 256] = node[first:first + 256]
            else:
                _csr_blocks(node, result)
        check(np.isfinite(result).all(), 'nonfinite prepared expression')
    return result


def _partition(rows, size):
    n = int(np.ceil(len(rows) * size)) if isinstance(size, float) else size
    check(0 < n < len(rows), 'insufficient observations for frozen split')
    order = np.random.RandomState(0).permutation(len(rows))
    return rows[order[n:]], rows[order[:n]]


def _indices(family, conditions, patients, source, target, fold):
    """Preserve physical row order, resetting the random stream for each split."""
    labels = np.full(len(conditions), 'excluded', dtype=object)
    for value in (source, target):
        rows = np.flatnonzero(conditions == value)
        if family == 'sciplex3':
            rest, validation = _partition(rows, 1000)
            train, test = _partition(rest, 1000)
            labels[train], labels[validation], labels[test] = 'train', 'validation', 'test'
        else:
            groups = ([rows[patients[rows] == p] for p in sorted(set(patients))]
                      if family == 'gbm' else [rows])
            for group in groups:
                train, validation = _partition(group, 500 if family == 'gbm' else .2)
                labels[train], labels[validation] = 'train', 'validation'
    if family != 'sciplex3':
        mode, patient = fold.split(':')
        holdout = np.flatnonzero((patients == patient) & np.isin(conditions, [source, target]))
        other, test = _partition(holdout, .5)
        labels[other], labels[test] = ('ignored' if mode == 'ood' else 'train'), 'test'
    return {part: {role: np.flatnonzero((labels == part) & (conditions == value))
                   for role, value in [('source', source), ('target', target)]}
            for part in ('train', 'validation', 'test', 'ignored')}


class _Reader:
    def __init__(self, dataset_id, data_root, protocol):
        self._protocol = deepcopy(protocol)
        self._family, self._spec, self._units = scope(self._protocol)
        check(dataset_id == protocol['dataset_id'] and isinstance(data_root, Path) and data_root.is_absolute(),
              'expected matching dataset and authorized absolute dataset directory')
        check(self._spec.get('path') == _PRODUCTS[self._family]
              and (self._family != 'sciplex3' or self._spec.get('targets_file') == _DRUGS),
              'unrecognized prepared product')
        self._base = data_root / 'prepared' / 'zplatform_v1'
        self._product = self._base / _PRODUCTS[self._family]

    def _metadata(self):
        # Never open the original mixed X, not even to get its axes. Its CSR blocks
        # can include private test rows adjacent to an allowed source observation.
        with _h5(self._product.with_suffix('.axes.h5ad')) as h:
            check(set(h) == {'obs', 'var'}, 'expected an axes-only export')
            obs = _child(h, 'obs')
            ids = [f'{self._family}:{i}:{key}' for i, key in enumerate(_index(obs))]
            features = _index(_child(h, 'var')).tolist()
            condition = _column(obs, self._spec['condition'])
            patients = _column(obs, self._spec['patient_key']) if self._spec.get('patient_key') else None
            check(len(set(features)) == len(features) and len(ids) == len(condition)
                  and (patients is None or len(patients) == len(ids)), 'inconsistent distribution axes')
        if self._family == 'gbm':
            check(set(patients) == set(self._protocol['split']['subset']), 'wrong GBM patient subset')
        if self._family == 'kang':
            check(len(set(patients)) == 8, 'incomplete Kang patient inventory')
        if self._family == 'sciplex3':
            try:
                drugs = read(self._base / _DRUGS, limit=1024**2).decode('utf-8').split()
            except (OSError, RuntimeError, UnicodeError):
                raise ValueError('missing or invalid author drug list') from None
            check(all(drugs.count(u.split('/')[1]) == 1 for u in self._units), 'missing or repeated frozen drug')
        check({self._spec['source'], *(u.split('/')[1] for u in self._units)} <= set(condition),
              'missing distribution condition')
        return ids, features, condition, patients

    def list_units(self):
        _, features, conditions, _ = self._metadata()
        source = self._spec['source']
        return [dict(unit_id=u, experiment=self._family, source_condition=source, target_condition=u.split('/')[1],
                     source_cells=int(np.sum(conditions == source)), target_cells=int(np.sum(conditions == u.split('/')[1])),
                     n_features=len(features), paired=False, input_scale=self._spec['input_scale']) for u in self._units]

    def _plan(self, fold, unit_id=None):
        check(unit_id is None or unit_id in self._units, 'unknown distribution unit')
        if isinstance(fold, dict) and self._family != 'sciplex3':
            check(fold.keys() == {'mode', 'holdout'}, 'invalid patient fold')
            fold = f"{fold['mode']}:{fold['holdout']}"
        fold = canonical_fold(self._family, fold, self._protocol['cellot']['default_fold'])
        ids, features, conditions, patients = self._metadata()
        if patients is not None:
            check(fold.split(':')[1] in set(patients), 'holdout absent from frozen axes')
        parts = {u: _indices(self._family, conditions, patients, self._spec['source'], u.split('/')[1], fold)
                 for u in self._units if unit_id is None or u == unit_id}
        check(all(len(rows) for plan in parts.values() for rows in plan['test'].values()),
              'empty test population in frozen fold')
        return fold, ids, features, patients, parts

    def get_split(self, fold=None):
        fold, ids, _, _, parts = self._plan(fold)
        units = {}
        for unit, split in parts.items():
            units[unit] = {}
            for part, rows in split.items():
                view = {'source_sample_ids': [ids[i] for i in rows['source']], 'target_count': len(rows['target'])}
                if part in ('train', 'validation'):
                    view['target_sample_ids'] = [ids[i] for i in rows['target']]
                units[unit][part] = view
        mode, _, patient = fold.partition(':')
        return dict(dataset_id=self._protocol['dataset_id'], split_status='available', fold=fold, mode=mode,
                    holdout_patient=patient or None, paired=False, units=units, test_target_expression_exposed=False)

    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        split = 'train' if split is None else split
        if split in ('val', 'valid', 'eval'):
            split = 'validation'
        check(split in ('train', 'validation', 'test') and type(load_expression) is bool,
              'expected train, validation or test and boolean load_expression')
        fold, ids, features, patients, parts = self._plan(fold, unit_id)
        if load_expression:
            sizes = [len(rows) * len(features) * 4 for plan in parts.values()
                     for role, rows in plan[split].items() if role == 'source' or split != 'test']
            check(max(sizes) <= _MATRIX_LIMIT and sum(sizes) <= _TOTAL_LIMIT,
                  'expression budget exceeded; select one unit')
        folder = self._product.with_suffix('.views') / fold.replace(':', '_') / split

        def payload(rows, condition):
            selected = [ids[i] for i in rows]
            values = _matrix(folder / (condition + '.h5ad'), selected, features) if load_expression else None
            item = dict(sample_ids=selected, feature_names=list(features), cell_ids=list(selected),
                        gene_names=list(features), shape=[len(rows), len(features)], expression=values,
                        input_scale=self._spec['input_scale'])
            if patients is not None:
                item['patient_ids'] = patients[rows].tolist()
            return item

        inputs, targets = {}, {}
        source = self._spec['source']
        for unit, plan in parts.items():
            target = unit.split('/')[1]
            inputs[unit] = payload(plan[split]['source'], source)
            inputs[unit]['context'] = dict(source_condition=source, target_condition=target)
            if split != 'test':
                targets[unit] = payload(plan[split]['target'], target)
        return dict(dataset_id=self._protocol['dataset_id'], protocol_id=self._protocol['protocol_id'],
                    split=split, fold=fold, paired=False, inputs=inputs, targets=targets or None,
                    target_role='withheld' if split == 'test' else 'independent_training_or_validation_distribution',
                    evaluation_scope=self._protocol['cellot']['evaluation_scope'])


def make_reader(dataset_id: str, data_root: Path, protocol: dict):
    return _Reader(dataset_id, data_root, protocol)
