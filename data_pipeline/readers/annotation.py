"""Read one authorised, pre-sliced annotation view. Never open mixed source material."""
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from data_pipeline.local import check, fingerprint, parse, read
from .annotation_contract import (
    BARON, ROLES, SEGERSTOLPE, XIN, check_population, identifiers, protocol_splits, selected_fold,
    valid_label,
)


_VIEW_FIELDS = {'schema', 'dataset_id', 'protocol_id', 'fold', 'split', 'source_scale',
                'n_genes', 'genes_sha256', 'cell_counts', 'units'}
_CSR_FILES = {'format.npy', 'shape.npy', 'data.npy', 'indices.npy', 'indptr.npy'}


def _matrix(raw, shape, *, umi):
    import numpy as np
    from scipy.sparse import csr_matrix

    # Only the five ordinary arrays written by scipy.sparse.save_npz(csr_matrix).
    stream = BytesIO(raw)
    with ZipFile(stream) as package:
        files = package.infolist()
        check(len(files) == len(_CSR_FILES) and set(package.namelist()) == _CSR_FILES
              and sum(f.file_size for f in files) <= 12 * shape[0] * (shape[1] + 1) + 65536,
              'unexpected CSR archive')
    stream.seek(0)
    # Check raw arrays before the SciPy constructor can trim a dangling tail or cast indices.
    with np.load(stream, allow_pickle=False) as arrays:
        fmt, dims = arrays['format'], arrays['shape']
        check(fmt.shape == () and fmt.item() == b'csr' and dims.shape == (2,)
              and dims.dtype.kind in 'iu' and tuple(dims.tolist()) == shape, 'wrong CSR format or shape')
        ptr, idx, data = arrays['indptr'], arrays['indices'], arrays['data']
    check(ptr.dtype.kind == idx.dtype.kind == 'i' and ptr.shape == (shape[0] + 1,)
          and idx.ndim == data.ndim == 1 and ptr[0] == 0 and ptr[-1] == idx.size == data.size
          and (ptr[1:] >= ptr[:-1]).all() and (idx >= 0).all() and (idx < shape[1]).all(),
          'invalid CSR indices')
    check(data.dtype == np.float32 and np.isfinite(data).all() and (data >= 0).all(),
          'expected finite nonnegative float32 expression')
    if umi:
        check((data == np.floor(data)).all(), 'fractional raw UMI counts')
    matrix = csr_matrix((data, idx, ptr), shape=shape)
    check(matrix.has_canonical_format, 'ambiguous CSR column order or duplicates')
    return matrix


class _Reader:
    def __init__(self, dataset_id, data_root, protocol):
        self._splits = protocol_splits(protocol)
        check(dataset_id == protocol['dataset_id'], 'annotation dataset mismatch')
        check(isinstance(data_root, Path) and data_root.is_absolute(), 'authorised dataset root required')
        self._base = data_root / 'prepared' / 'annotation_v1'
        self._dataset = dataset_id
        self._entry = protocol['entry_id']
        self._protocol = protocol['protocol_id']
        self._bound = protocol.get('fold')
        if self._bound is not None:
            selected_fold(self._splits, self._bound)
        self._donors = sorted(d for role in ROLES for d in self._splits[1][role])

    def _number(self, fold):
        number = selected_fold(self._splits, fold)
        check(self._bound in (None, number), 'annotation fold differs from bound fold')
        return number

    def get_split(self, fold=None):
        number = self._number(fold)
        return dict(protocol_id=self._protocol, fold=number, applicable=True,
                    uses_train_val_test=True, split_unit='donor', unit='donor',
                    **{role: list(ids) for role, ids in self._splits[number].items()})

    def list_units(self):
        # No target files, label-derived statistics or data directories in discovery.
        return [dict(unit_id=donor, donor_id=donor) for donor in self._donors]

    def _view(self, folder, number, role):
        view = parse(read(folder / 'view.json'))
        check(isinstance(view, dict) and view.keys() == _VIEW_FIELDS and type(view['schema']) is int
              and view['schema'] == 1 and view['dataset_id'] == self._dataset
              and view['protocol_id'] == self._protocol and type(view['fold']) is int
              and view['fold'] == number and view['split'] == role,
              'wrong annotation export, fold or split')
        counts, units = view['cell_counts'], view['units']
        check(isinstance(counts, dict) and counts.keys() == set(self._donors)
              and isinstance(units, dict) and units.keys() == set(self._splits[number][role]),
              'wrong annotation view donors')
        check_population(self._entry, counts, all_donors=True)
        pins = {'inputs_sha256', 'matrix_sha256'}
        if role != 'test':
            pins.add('targets_sha256')
        for unit in units.values():
            check(isinstance(unit, dict) and unit.keys() == pins, 'unexpected annotation unit fields')
            for value in unit.values():
                fingerprint(value)
        scale = 'raw_umi_counts' if self._entry == BARON else 'RPKM'
        genes = identifiers(parse(read(folder / 'genes.json', fingerprint(view['genes_sha256']))))
        check(view['source_scale'] == scale and type(view['n_genes']) is int
              and view['n_genes'] == len(genes), 'wrong annotation scale or gene axis')
        if self._entry == BARON:
            check(len(genes) == 20125 and not {'barcode', 'assigned_cluster'}.intersection(genes),
                  'invalid Baron gene axis')
        elif self._entry == XIN:
            check(all(g.isascii() and g.isdecimal() for g in genes), 'expected Xin numeric gene IDs')
        else:
            check(not any(g.startswith('ERCC') or g == 'eGFP' for g in genes),
                  'Segerstolpe control features are not eligible')
        return view, genes

    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        number = self._number(fold)
        if split is None and self._entry != BARON:
            split = 'test'
        if split == 'val':
            split = 'validation'
        check(split in ROLES and type(load_expression) is bool, 'invalid annotation selection')
        donors = self._splits[number][split]
        if unit_id is not None:
            check(unit_id in donors, 'donor outside the selected fold and split')
            donors = [unit_id]
        try:
            return self._load(number, split, donors, load_expression)
        except ImportError:
            raise ValueError('NumPy and SciPy required for annotation matrices') from None
        except (OSError, EOFError, BadZipFile, ZlibError, RuntimeError, KeyError, IndexError,
                AttributeError, TypeError, OverflowError, ValueError):
            # Do not forward filenames, IDs or parser excerpts from the controlled view.
            raise ValueError('missing or invalid pre-sliced annotation view; re-export required') from None

    def _load(self, number, role, donors, load_expression):
        folder = self._base / role
        view, genes = self._view(folder, number, role)
        inputs, seen = {}, set()
        targets = None if role == 'test' else {}
        for donor in donors:
            pins = view['units'][donor]
            stem = f'unit_{self._donors.index(donor):02d}'
            item = parse(read(folder / (stem + '.inputs.json'), pins['inputs_sha256']))
            check(isinstance(item, dict) and item.keys() == {'cell_ids'}, 'unexpected model inputs')
            ids = identifiers(item['cell_ids'])
            check(len(ids) == view['cell_counts'][donor], 'wrong donor size')
            if self._entry != BARON:
                check(seen.isdisjoint(ids), 'cell assigned to multiple donors')
                seen.update(ids)
            expression = None
            if load_expression:
                raw = read(folder / (stem + '.npz'), pins['matrix_sha256'], limit=256 * 1024 * 1024)
                expression = _matrix(raw, (len(ids), len(genes)), umi=self._entry == BARON)
            inputs[donor] = dict(unit_id=donor, cell_ids=ids, gene_names=list(genes),
                                 expression=expression, source_scale=view['source_scale'],
                                 reference_labels_included=False)
            if targets is not None:
                labels = parse(read(folder / (stem + '.targets.json'), pins['targets_sha256']))
                check(isinstance(labels, dict) and labels.keys() == set(ids)
                      and all(valid_label(v) and (self._entry != SEGERSTOLPE or v != 'not applicable')
                              for v in labels.values()), 'invalid supervision or coverage')
                targets[donor] = {key: labels[key] for key in ids}
        return dict(inputs=inputs, targets=targets, split=role, fold=number)


def make_reader(dataset_id: str, data_root: Path, protocol: dict):
    return _Reader(dataset_id, data_root, protocol)
