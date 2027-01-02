"""Selected cells × genes only. File locations are derived from reviewed unit names."""
from contextlib import contextmanager
import csv
import gzip
from io import TextIOWrapper
import struct

import h5py
import numpy as np
from scipy import sparse
from scipy.io import loadmat

from data_pipeline.adapters.h5ad import _array, _block, _child
from data_pipeline.local import check, regular


_MAX_ELEMENTS = 16_000_000


@contextmanager
def _text(path):
    with regular(path) as raw, gzip.GzipFile(fileobj=raw, mode='rb') as source:
        with TextIOWrapper(source, encoding='utf-8', newline='') as f:
            yield f


def _selection(index, size):
    if index is None:
        return np.arange(size)
    if isinstance(index, slice):
        return np.arange(*index.indices(size), dtype=np.int64)
    keys = np.atleast_1d(index)
    check(keys.ndim == 1, 'one-dimensional selection required')
    if keys.dtype.kind == 'b':
        check(len(keys) == size, 'wrong boolean mask length')
        return np.flatnonzero(keys)
    check(not len(keys) or (keys.dtype.kind in 'iu' and np.all(keys < size)
                            and np.all(keys >= -size)), 'invalid expression indices')
    keys = keys.astype(np.int64)
    keys[keys < 0] += size
    check(len(np.unique(keys)) == len(keys), 'duplicate selection')
    return keys


def _table(path, delimiter, cells, genes, r, c):
    columns = {j: k for k, j in enumerate(c)}
    values, ri, ci = [], [], []
    with _text(path) as stream:
        records = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(records)
        check(header == cells or header[1:] == cells, 'expression column mismatch')
        for i, (name, row) in enumerate(zip(genes, records, strict=True)):
            check(len(row) == len(cells) + 1 and row[0] == name, 'expression row mismatch')
            if i in columns:
                selected = np.asarray([row[j + 1] for j in r], dtype=np.float32)
                nonzero = np.flatnonzero(selected)
                values.extend(selected[nonzero])
                ri.extend(nonzero)
                ci.extend([columns[i]] * len(nonzero))
    return sparse.csr_matrix((values, (ri, ci)), shape=(len(r), len(c)), dtype=np.float32)


def _rna_features(features, genes):
    check(all(len(f) in (1, 2, 3) for f in features), 'invalid feature table')
    keep = [i for i, row in enumerate(features) if len(row) < 3 or row[2] == 'Gene Expression']
    check([features[i][1 if len(features[i]) > 1 else 0] for i in keep] == genes, 'RNA features mismatch')
    return np.asarray(keep)


def _market(folder, uid, cells, genes, r, c):
    with _text(folder / f'{uid}.barcodes.tsv.gz') as f:
        check([s.rstrip('\n\r') for s in f] == cells, 'barcode mismatch')
    with _text(folder / f'{uid}.features.tsv.gz') as f:
        features = list(csv.reader(f, delimiter='\t'))
    keep = _rna_features(features, genes)
    rows = {i + 1: j for j, i in enumerate(r)}
    columns = {i + 1: j for j, i in enumerate(keep[c])}
    values, ri, ci = [], [], []
    with _text(folder / f'{uid}.mtx.gz') as f:
        banner = next(f).strip().lower().split()
        check(banner[:3] == ['%%matrixmarket', 'matrix', 'coordinate'] and len(banner) == 5
              and banner[3] in ('integer', 'real') and banner[4] == 'general', 'unsupported MTX')
        nf, nc, nnz = map(int, next(s for s in f if not s.startswith('%')).split())
        check((nf, nc) == (len(features), len(cells)) and nnz >= 0, 'MTX dimensions mismatch')
        count = 0
        for count, line in enumerate(f, 1):
            gene, cell, v = line.split()
            gene, cell = int(gene), int(cell)
            check(1 <= gene <= nf and 1 <= cell <= nc and count <= nnz, 'invalid MTX coordinate')
            if gene in columns and cell in rows:
                values.append(float(v))
                ri.append(rows[cell])
                ci.append(columns[gene])
        check(count == nnz, 'truncated MTX')
    return sparse.csr_matrix((values, (ri, ci)), shape=(len(r), len(c)), dtype=np.float32)


def _compressed(ptr, indices, data, shape, rows, cols=None):
    """Major-axis CSR. For CSC the caller exchanges the two axes and transposes."""
    n, width = shape
    check(ptr.dtype.kind in 'iu' and indices.dtype.kind in 'iu' and data.dtype.kind in 'iuf'
          and ptr.shape == (n + 1,) and indices.ndim == 1 and indices.shape == data.shape,
          'invalid compressed storage')
    ptr = ptr[:]
    check(ptr[0] == 0 and ptr[-1] == len(data) and np.all(ptr[1:] >= ptr[:-1])
          and np.all(np.diff(ptr) <= width), 'invalid sparse pointers')
    if not len(rows):
        return sparse.csr_matrix((0, width if cols is None else len(cols)), dtype=np.float32)
    parts = []
    for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
        step = len(run) if cols is None else 256
        for pos in range(0, len(run), step):
            part = run[pos:pos + step]
            offsets = ptr[part[0]:part[-1] + 2]
            start, end = int(offsets[0]), int(offsets[-1])
            keys = indices[start:end]
            check(np.all((keys >= 0) & (keys < width)), 'invalid sparse indices')
            matrix = sparse.csr_matrix((data[start:end], keys, offsets - start), shape=(len(part), width))
            matrix.sort_indices()
            check(matrix.has_canonical_format, 'duplicate sparse indices')
            parts.append(matrix if cols is None else matrix[:, cols])
    return parts[0] if len(parts) == 1 else sparse.vstack(parts, format='csr')


def _h5_csr(group, shape, rows, cols=None):
    return _compressed(_array(_child(group, 'indptr'), kinds='iu'), _array(_child(group, 'indices'), kinds='iu'),
                       _array(_child(group, 'data')), shape, rows, cols)


def _strings(group, key):
    node = _child(group, key)
    check(isinstance(node, h5py.Dataset) and node.ndim == 1 and h5py.check_string_dtype(node.dtype),
          'expected string axis')
    return list(node.asstr()[:])


def _tenx(h, cells, genes, r, c):
    groups = [_child(h, key) for key in h]
    matrices = [g for g in groups if isinstance(g, h5py.Group) and 'indptr' in g]
    check(len(matrices) == 1, 'exactly one 10x genome group required')
    group = matrices[0]
    check(_strings(group, 'barcodes') == cells, '10x cell order mismatch')
    if 'features' in group:
        feature = _child(group, 'features')
        names = _strings(feature, 'name')
        types = (_strings(feature, 'feature_type') if 'feature_type' in feature
                 else ['Gene Expression'] * len(names))
        keep = _rna_features([(v, v, t) for v, t in zip(names, types, strict=True)], genes)
    else:
        names = _strings(group, 'gene_names')
        check(names == genes, '10x gene order mismatch')
        keep = np.arange(len(names))
    shape = (len(cells), len(names))
    check(tuple(_array(_child(group, 'shape'), kinds='iu')[:]) == shape[::-1], '10x shape mismatch')
    # 10x is features × cells CSC, i.e. the desired cells × features CSR.
    return _h5_csr(group, shape, r, keep[c])


def _h5ad(h, cells, genes, r, c):
    for key, wanted in (('obs', cells), ('var', genes)):
        axis = _child(h, key)
        axis_key = axis.attrs.get('_index', '_index')
        if isinstance(axis_key, bytes):
            axis_key = axis_key.decode()
        check(_strings(axis, axis_key) == wanted, 'H5AD axis mismatch')
    x = _child(h, 'X')
    shape = (len(cells), len(genes))
    if isinstance(x, h5py.Dataset):
        return sparse.csr_matrix(_block(x, r.tolist(), c.tolist(), shape))
    encoding = x.attrs.get('encoding-type')
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    check(tuple(x.attrs.get('shape', ())) == shape, 'H5AD shape mismatch')
    if encoding == 'csr_matrix':
        return _h5_csr(x, shape, r, c)
    check(encoding == 'csc_matrix', 'unsupported H5AD encoding')
    return _h5_csr(x, shape[::-1], c, r).T.tocsr()


def counts_csr(path, cell_ids, features, rows, *, supervision=False):
    """Separately prepared RNA or fold-specific training counts, never a mixed matrix."""
    shape = (len(cell_ids), len(features))
    with regular(path) as raw, h5py.File(raw, 'r') as h:
        check(tuple(h.attrs.get('shape', ())) == shape, 'count matrix shape mismatch')
        if supervision:
            check(_strings(h, 'sample_ids') == cell_ids and _strings(h, 'feature_names') == features,
                  'training target axes do not match')
        matrix = _h5_csr(h, shape, rows)
    for start in range(0, matrix.nnz, 1_000_000):
        values = matrix.data[start:start + 1_000_000]
        check(np.isfinite(values).all() and np.all(values >= 0) and np.all(np.floor(values) == values),
              'expected nonnegative raw counts')
    return matrix


def _tag(f, limit):
    pos = f.tell()
    a, b = struct.unpack('<II', f.read(8))
    if a >> 16:
        check(a >> 16 <= 4 and pos + 8 <= limit, 'invalid small MAT tag')
        return a & 65535, a >> 16, pos + 4, pos + 8
    end = pos + 8 + ((b + 7) // 8) * 8
    check(end <= limit, 'truncated MAT tag')
    return a, b, pos + 8, end


def _mat_arrays(f, shape):
    # Read offsets from the actual v5 DGE only. Never trust supplied offsets or
    # dtypes, never use loadmat on the (potentially very large) expression array.
    limit = f.seek(0, 2)
    f.seek(0)
    check(f.read(128)[-2:] == b'IM', 'expected little-endian MAT v5')
    while f.tell() < limit:
        kind, _, start, end = _tag(f, limit)
        check(kind == 14, 'expected uncompressed MAT matrix')
        f.seek(start)
        meta = []
        for _ in range(3):
            _, size, p, q = _tag(f, end)
            check(size <= 1024, 'invalid MAT header')
            f.seek(p)
            meta.append(f.read(size))
            f.seek(q)
        if meta[2] != b'DGE':
            f.seek(end)
            continue
        check(struct.unpack('<I', meta[0][:4])[0] & 0x8ff == 5 and struct.unpack('<ii', meta[1]) == shape,
              'MAT sparse DGE shape/type mismatch')
        types = {5: '<i4', 6: '<u4', 7: '<f4', 9: '<f8', 12: '<i8', 13: '<u8'}
        arrays = []
        for _ in range(3):
            kind, size, p, q = _tag(f, end)
            check(kind in types, 'unsupported MAT sparse dtype')
            dt = np.dtype(types[kind])
            check(size % dt.itemsize == 0, 'invalid MAT sparse size')
            arrays.append(np.memmap(f, mode='r', dtype=dt, offset=p, shape=(size // dt.itemsize,)))
            f.seek(q)
        return arrays
    raise ValueError('missing MAT sparse DGE')


def _mat(f, cells, genes, r, c):
    shape = (len(cells), len(genes))
    ix, ptr, data = _mat_arrays(f, shape)
    f.seek(0)
    meta = loadmat(f, variable_names=['barcodes', 'genes'], squeeze_me=True)
    for key, expected in (('barcodes', cells), ('genes', genes)):
        check([str(v).strip() for v in np.asarray(meta[key]).reshape(-1)] == expected, 'MAT axis mismatch')
    return _compressed(ptr, ix, data, shape[::-1], c, r).T.tocsr()


def _read(folder, uid, kind, delimiter, cells, genes, r, c):
    if kind == 'table':
        suffix = '.csv.gz' if delimiter == ',' else '.txt.gz'
        return _table(folder / (uid + suffix), delimiter, cells, genes, r, c)
    if kind == 'mtx':
        return _market(folder, uid, cells, genes, r, c)
    if kind == 'mat_csc':
        with regular(folder / f'{uid}.mat') as raw:
            return _mat(raw, cells, genes, r, c)
    suffix = '.h5ad' if kind == 'h5ad' else '.h5'
    with regular(folder / (uid + suffix)) as raw, h5py.File(raw, 'r') as h:
        return (_h5ad if kind == 'h5ad' else _tenx)(h, cells, genes, r, c)


class BackedExpression:
    """No public path/descriptor; returns CSR and never implicitly materializes X."""
    __slots__ = ('shape', '__read')
    ndim = 2
    dtype = np.dtype('float32')

    def __init__(self, folder, row, metadata):
        self.shape = tuple(row['shape'])
        uid, kind, delimiter = row['unit_id'], row['format'], row.get('delimiter')
        cells, genes = metadata['source_cell_ids'].copy(), metadata['gene_names'].copy()
        self.__read = lambda r, c: _read(folder, uid, kind, delimiter, cells, genes, r, c)

    def __array__(self, *args, **kwargs):
        raise ValueError('implicit densification disabled; select a bounded rectangle')

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self.read_rows(key)
        check(len(key) == 2, 'two axes required')
        return self.read_rows(*key)

    def read_rows(self, rows, columns=None):
        r, c = _selection(rows, self.shape[0]), _selection(columns, self.shape[1])
        check(len(r) * len(c) <= _MAX_ELEMENTS, 'request exceeds 16M entries')
        if not len(r) or not len(c):
            return sparse.csr_matrix((len(r), len(c)), dtype=self.dtype)
        try:
            matrix = self.__read(r, c).astype(self.dtype, copy=False)
            check(matrix.shape == (len(r), len(c)) and np.isfinite(matrix.data).all(), 'invalid expression')
            return matrix
        except (OSError, EOFError, StopIteration, ValueError, IndexError, KeyError, TypeError,
                RuntimeError, OverflowError, struct.error, csv.Error):
            raise ValueError('missing, malformed or mismatched expression export') from None
