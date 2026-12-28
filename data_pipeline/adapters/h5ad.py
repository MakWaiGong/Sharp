"""A bounded H5AD subset for pre-filtered, administrator-pinned observation exports."""
from io import BytesIO

from ..local import check, fingerprint, read, token
from ..schemas import MatrixView, ObservationSource, TissueView, _keys


MAX_BYTES = 64 * 1024 * 1024
MAX_AXIS = 250_000
MAX_VALUES = 1_000_000


def _child(group, name):
    import h5py
    if name != '_index':
        token(name)
    check(isinstance(group, h5py.Group) and isinstance(group.get(name, getlink=True), h5py.HardLink),
          'missing or linked H5AD element')
    node = group[name]
    if isinstance(node, h5py.Dataset):
        check(not node.is_virtual and not node.external, 'external H5AD storage is forbidden')
    return node


def _axis(h, name, wanted):
    import h5py
    frame = _child(h, name)
    check(isinstance(frame, h5py.Group) and frame.attrs.get('encoding-type') == 'dataframe',
          'expected a standard H5AD dataframe')
    key = frame.attrs.get('_index', '_index')
    ids = _child(frame, key.decode() if isinstance(key, bytes) else key)
    check(isinstance(ids, h5py.Dataset) and ids.ndim == 1 and 0 < len(ids) <= MAX_AXIS and ids.nbytes <= MAX_BYTES
          and h5py.check_string_dtype(ids.dtype) is not None, 'unsupported H5AD axis')
    names = tuple(ids.asstr()[:])
    check(_keys(names), 'empty or duplicate H5AD keys')
    if wanted is None:
        return names, list(range(len(names))), len(names)
    check(isinstance(wanted, (tuple, list)) and _keys(wanted), 'invalid or duplicate selection')
    lookup = {key: i for i, key in enumerate(names)}
    check(all(k in lookup for k in wanted), 'unknown selection')
    return tuple(wanted), [lookup[k] for k in wanted], len(names)


def _array(node, *, kinds='iuf'):
    import h5py
    check(isinstance(node, h5py.Dataset) and node.dtype.kind in kinds
          and node.dtype.itemsize <= 8, 'expected numeric H5AD array')
    return node


def _block(node, rows, cols, shape, *, mask=False):
    """Materialize just the selected rectangle; do not densify an entire sparse source."""
    import h5py
    import numpy as np
    kinds = 'biuf' if mask else 'iuf'
    if isinstance(node, h5py.Dataset):
        check(_array(node, kinds=kinds).shape == shape, 'dense shape mismatch')
        if len(rows) == shape[0] and len(cols) == shape[1] and rows == list(range(shape[0])) and cols == list(range(shape[1])):
            return node[:]
        order = np.argsort(cols)
        selected = np.asarray(cols)[order]
        if selected[-1] - selected[0] == len(cols) - 1:
            selected = slice(int(selected[0]), int(selected[-1]) + 1)
        result = np.empty((len(rows), len(cols)), dtype=node.dtype)
        for i, source in enumerate(rows):
            result[i, order] = node[source, selected]
        return result

    encoding = node.attrs.get('encoding-type')
    check(encoding in ('csr_matrix', 'csc_matrix') and tuple(node.attrs.get('shape', ())) == shape,
          'unsupported sparse encoding or shape')
    csr = encoding == 'csr_matrix'
    major, minor = (rows, cols) if csr else (cols, rows)
    size, width = shape if csr else shape[::-1]
    ptr = _array(_child(node, 'indptr'), kinds='iu')
    idx = _array(_child(node, 'indices'), kinds='iu')
    data = _array(_child(node, 'data'), kinds=kinds)
    check(ptr.shape == (size + 1,) and idx.ndim == 1 and idx.shape == data.shape,
          'invalid sparse layout')
    ptr = ptr[:]
    check(ptr[0] == 0 and ptr[-1] == len(data) and np.all(ptr[1:] >= ptr[:-1]), 'invalid sparse offsets')
    result = np.zeros((len(major), len(minor)), dtype=data.dtype)
    lookup = np.full(width, -1, dtype=np.int64)
    lookup[minor] = np.arange(len(minor))
    for i, source in enumerate(major):
        start, end = int(ptr[source]), int(ptr[source + 1])
        check(end - start <= width, 'too many sparse entries')
        keys = idx[start:end]
        check(np.all((keys >= 0) & (keys < width)) and len(np.unique(keys)) == len(keys),
              'invalid or duplicate sparse index')
        local = lookup[keys]
        use = local >= 0
        result[i, local[use]] = data[start:end][use]
    return result if csr else result.T


def _measured(h, rows, cols, shape, policy):
    import numpy as np
    var = _child(h, 'var')
    layers = _child(h, 'layers') if 'layers' in h else None
    has_feature = 'measured' in var
    has_layer = layers is not None and 'measured_mask' in layers
    check(policy == ('masked' if has_feature or has_layer else 'all_measured'),
          'missingness declaration mismatch')
    measured = np.ones((len(rows), len(cols)), dtype=bool)
    if has_feature:
        vector = _array(_child(var, 'measured'), kinds='biuf')
        check(vector.shape == (shape[1],), 'feature mask shape mismatch')
        flags = vector[:][cols]
        check(np.isin(flags, [0, 1]).all(), 'invalid feature mask')
        measured &= flags.astype(bool)
    if has_layer:
        flags = _block(_child(layers, 'measured_mask'), rows, cols, shape, mask=True)
        check(np.isin(flags, [0, 1]).all(), 'invalid measurement mask')
        measured &= flags.astype(bool)
    return measured


def read_export(folder, spec, *, obs_ids, feature_ids):
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        raise RuntimeError('install the optional tme-lab[h5ad] dependencies') from exc
    layer = token(spec['layer'])
    check(layer != 'measured_mask', 'a measurement mask is not an expression layer')
    token(spec['assay'])
    token(spec['value_unit'])
    check(spec['unit'] in ('sample', 'cell', 'nucleus', 'spot', 'bin', 'ROI', 'AOI', 'molecule'),
          'invalid observation unit')
    spatial = spec['spatial']
    if spatial is not None:
        check(isinstance(spatial, dict) and spatial.keys() == {'scene_id', 'frame', 'length_unit'}
              and spec['unit'] != 'sample' and spatial['length_unit'] in ('pixel', 'um', 'mm', 'unknown'),
              'invalid spatial declaration')
        token(spatial['scene_id'])
        token(spatial['frame'])
    pin = fingerprint(spec['h5ad_sha256'])
    raw = read(folder / 'observations.h5ad', pin, limit=MAX_BYTES)
    with h5py.File(BytesIO(raw), 'r') as h:
        check(h.attrs.get('encoding-type') == 'anndata', 'not an AnnData export')
        obs, rows, n = _axis(h, 'obs', obs_ids)
        features, cols, m = _axis(h, 'var', feature_ids)
        check(len(rows) * len(cols) <= MAX_VALUES, 'select fewer observations or features')
        node = _child(h, 'X') if layer == 'X' else _child(_child(h, 'layers'), layer)
        values = _block(node, rows, cols, (n, m))
        measured = _measured(h, rows, cols, (n, m), spec['missingness'])
        check(np.isfinite(values[measured]).all(), 'nonfinite measured value')
        if layer == 'counts' or spec['value_unit'] == 'count':
            check((values[measured] >= 0).all(), 'negative count')
        block = values.astype(object)
        block[~measured] = None
        source = ObservationSource(spec['dataset_id'], spec['version'], spec['product_id'], pin)
        matrix = MatrixView(spec['assay'], spec['unit'], layer, spec['value_unit'], obs, features,
                            block.tolist(), source=source)
        if spatial is None:
            return matrix
        xy = _array(_child(_child(h, 'obsm'), 'spatial'))
        check(xy.shape == (n, 2), 'expected two coordinates per observation')
        positions = ((k, *xy[i].tolist()) for k, i in zip(obs, rows))
        return TissueView(**spatial, version=source.version, matrix=matrix, coordinates=positions)
