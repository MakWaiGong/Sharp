"""Input-only readers for per-slice or per-specimen spatial domain identification."""
import csv
from io import TextIOWrapper
from math import isfinite
from pathlib import Path

from data_pipeline.adapters.h5ad import MAX_AXIS, MAX_BYTES, _array, _child
from data_pipeline.local import check, regular
from .spatial_protocol import DLPFC, OSMFISH, oracle_k, spatial_units


def _strings(node, *, unique=True, selected=None):
    import h5py
    import numpy as np

    check(isinstance(node, h5py.Dataset) and node.ndim == 1 and 0 < len(node) <= MAX_AXIS
          and node.nbytes <= MAX_BYTES, 'invalid spatial identifier axis')
    values = node[:]
    if selected is not None:
        check(len(selected) == len(values), 'spatial identifier axis mismatch')
        values = values[selected]
    if h5py.check_string_dtype(node.dtype) is None:
        check(node.dtype.kind in 'iuf' and np.isfinite(values).all(), 'invalid numeric identifiers')
    result = [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in values]
    check(result and all(v.strip() for v in result), 'empty spatial identifiers')
    check(not unique or len(set(result)) == len(result), 'duplicate spatial identifiers')
    return result


def _positions(path, barcodes):
    import numpy as np

    positions = {}
    with regular(path) as raw, TextIOWrapper(raw, encoding='utf-8', newline='') as stream:
        for row in csv.reader(stream, strict=True):
            check(len(row) == 6, 'expected six 10x position columns')
            key = row[0].strip()
            check(key and key not in positions, 'empty or duplicate position barcode')
            try:
                values = list(map(float, row[1:]))
            except ValueError:
                raise ValueError('invalid 10x position value') from None
            check(all(map(isfinite, values)) and values[0] in (0, 1), 'invalid 10x positions')
            positions[key] = dict(barcode=key, in_tissue=values[0], array_row=values[1],
                                  array_col=values[2], pixel_row=values[3], pixel_col=values[4])
    check(positions.keys() >= set(barcodes), 'DLPFC input barcode without coordinates')
    # The positions table also covers spots outside the filtered expression matrix.
    rows = [positions[b] for b in barcodes]
    return np.asarray([[r['pixel_col'], r['pixel_row']] for r in rows]), rows


def _tenx_expression(group, n_spots, n_genes, load):
    import numpy as np

    shape = _array(_child(group, 'shape'), kinds='iu')
    check(shape.shape == (2,) and tuple(shape[:]) == (n_genes, n_spots), '10x shape mismatch')
    data = _array(_child(group, 'data'))
    indices = _array(_child(group, 'indices'), kinds='iu')
    indptr = _array(_child(group, 'indptr'), kinds='iu')
    check(data.ndim == 1 and data.shape == indices.shape and len(data) <= n_spots * n_genes
          and indptr.shape == (n_spots + 1,), 'invalid 10x sparse layout')
    if not load:
        return None
    from scipy.sparse import csr_matrix

    ptr = indptr[:]
    check(ptr[0] == 0 and ptr[-1] == len(data) and np.all(ptr[1:] >= ptr[:-1]),
          'invalid 10x sparse offsets')
    idx, values = indices[:], data[:]
    check(np.all((0 <= idx) & (idx < n_genes)), 'invalid 10x feature indices')
    check(np.isfinite(values).all() and np.all(values >= 0), 'invalid 10x counts')
    # CSC(features x spots) and CSR(spots x features) share the three arrays.
    matrix = csr_matrix((values, idx, ptr), shape=(n_spots, n_genes))
    check(matrix.has_canonical_format or matrix.sorted_indices().has_canonical_format,
          'duplicate 10x feature index within a spot')
    return matrix


def _dlpfc(root, unit, load):
    import h5py

    path = root / 'files' / 'h5' / f'{unit}_filtered_feature_bc_matrix.h5'
    with regular(path) as stream, h5py.File(stream, 'r') as h:
        matrix = _child(h, 'matrix')
        ids = _strings(_child(matrix, 'barcodes'))
        features = _child(matrix, 'features')
        genes = _strings(_child(features, 'id'))
        names = _strings(_child(features, 'name'), unique=False) if 'name' in features else genes.copy()
        check(len(names) == len(genes), '10x feature identifier/name mismatch')
        expression = _tenx_expression(matrix, len(ids), len(genes), load)
    xy, rows = _positions(root / 'files' / '10x' / unit / 'tissue_positions_list.txt', ids)
    return dict(sample_ids=ids, feature_names=genes, gene_ids=genes.copy(), gene_symbols=names,
                feature_identifier_namespace='10x_feature_id', expression=expression,
                coordinates=xy, coordinate_metadata=rows, coordinate_columns=['pixel_col', 'pixel_row'],
                slice_id=unit, oracle_k=oracle_k(unit))


def _fields(group, names):
    """Verify a projected group before opening any child, including linked datasets."""
    import h5py

    check(isinstance(group, h5py.Group) and not group.attrs and set(group) == set(names),
          'expected an input-only spatial export')
    columns = [_child(group, name) for name in names]
    check(all(not node.attrs for node in columns), 'unexpected spatial export attributes')
    return columns


def _specimen(root, unit, dataset, load):
    import h5py
    import numpy as np

    # Original loom and ZIP/H5AD mix inputs with answers. Never open or probe them.
    path = root / 'prepared' / 'spatial_inputs_v1' / f'{unit}.h5'
    with regular(path) as stream, h5py.File(stream, 'r') as h:
        if dataset == OSMFISH:
            matrix, columns, rows = _fields(h, ('matrix', 'col_attrs', 'row_attrs'))
            cell, valid, x, y = _fields(columns, ('CellID', 'Valid', 'X', 'Y'))
            gene, = _fields(rows, ('Gene',))
            check(_array(valid, kinds='biuf').ndim == 1 and 0 < len(valid) <= MAX_AXIS
                  and _array(x).shape == _array(y).shape == valid.shape, 'osmFISH axis mismatch')
            flags = valid[:]
            check(np.isin(flags, (0, 1)).all(), 'invalid osmFISH Valid mask')
            selected = flags == 1
            ids = _strings(cell, selected=selected)
            genes = _strings(gene, unique=False)
            xy = np.column_stack((x[:][selected], y[:][selected]))
            check(_array(matrix).shape == (len(genes), len(flags)), 'osmFISH matrix mismatch')
        else:
            matrix, obs, var, obsm = _fields(h, ('X', 'obs', 'var', 'obsm'))
            cell, = _fields(obs, ('_index',))
            gene, = _fields(var, ('_index',))
            spatial, = _fields(obsm, ('spatial',))
            ids = _strings(cell)
            genes = _strings(gene, unique=False)
            check(_array(matrix).shape == (len(ids), len(genes)), 'STARmap matrix mismatch')
            check(_array(spatial).shape == (len(ids), 2), 'STARmap coordinate shape mismatch')
            xy = spatial[:]
        check(matrix.nbytes <= 128 * 1024 * 1024, 'oversized spatial specimen matrix')
        check(np.isfinite(xy).all(), 'nonfinite spatial coordinates')
        expression = None
        if load:
            expression = matrix[:, np.flatnonzero(selected)].T if dataset == OSMFISH else matrix[:]
            check(np.isfinite(expression).all(), 'nonfinite spatial expression')
    return dict(sample_ids=ids, gene_names=genes, feature_names=genes.copy(),
                coordinates=xy, expression=expression)


class _SpatialReader:
    def __init__(self, dataset_id, data_root, protocol):
        self._units = spatial_units(protocol)
        check(protocol['dataset_id'] == dataset_id, 'spatial dataset mismatch')
        check(isinstance(data_root, Path) and data_root.is_absolute(), 'absolute dataset root required')
        self._dataset, self._root = dataset_id, data_root
        self._protocol_id = protocol['protocol_id']
        self._mode = protocol['evaluation_mode']
        self._split_unit = protocol['split'].get('split_unit', 'not_applicable')

    def get_split(self, fold=None):
        check(fold is None, 'no folds in the unsupervised spatial protocol')
        return dict(protocol_id=self._protocol_id, evaluation_mode=self._mode,
                    applicable=False, uses_train_val_test=False, split_unit=self._split_unit,
                    unit=self._split_unit, train=None, validation=None, test=None,
                    split='all', fold=None, all=list(self._units), unit_ids=list(self._units))

    def list_units(self):
        if self._dataset == DLPFC:
            return [dict(unit_id=u, slice_id=u, oracle_k=oracle_k(u)) for u in self._units]
        return [dict(unit_id=self._units[0])]

    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        check(split in (None, 'all') and fold is None, 'use split=all without a fold')
        check(type(load_expression) is bool, 'load_expression must be boolean')
        if unit_id is None and self._dataset != DLPFC:
            unit_id = self._units[0]
        check(unit_id in self._units, 'one known spatial unit_id is required')
        try:
            if self._dataset == DLPFC:
                item = _dlpfc(self._root, unit_id, load_expression)
            else:
                item = _specimen(self._root, unit_id, self._dataset, load_expression)
        except ImportError:
            raise ValueError('spatial input requires h5py and numpy; 10x expression also requires scipy') from None
        except (OSError, RuntimeError, KeyError, TypeError, UnicodeError, csv.Error, OverflowError):
            raise ValueError('spatial inputs unavailable or malformed; verify the input-only export') from None
        ids = item['sample_ids']
        item.update(unit_id=unit_id, barcodes=ids.copy(), cell_ids=ids.copy(),
                    shape=[len(ids), len(item['feature_names'])], expression_scale='source_unmodified',
                    reference_labels_included=False)
        return dict(inputs={unit_id: item}, targets=None, split='all', fold=None)


def make_reader(dataset_id: str, data_root: Path, protocol: dict):
    return _SpatialReader(dataset_id, data_root, protocol)
