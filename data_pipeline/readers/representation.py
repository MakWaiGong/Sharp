"""Read only pre-authorized expression exports; never build a dataset or open test targets."""
from pathlib import Path
import re

import numpy as np

from data_pipeline.local import check, parse, read
from .representation_contract import (
    ADT_BATCHES, ADT_SCALE, RNA_UNITS, adt_names, fold_for, names, scope, verify_protocol,
)
from .representation_matrix import BackedExpression, counts_csr


def _document(path):
    try:
        obj = parse(read(path))
    except (OSError, ValueError, RuntimeError):
        raise ValueError('a valid, separate representation input export is required') from None
    check(isinstance(obj, dict), 'invalid input document')
    return obj


def _unit(entry, row):
    fields = {'unit_id', 'shape', 'format', 'species', 'reference_namespace', 'observation_kind'}
    check(isinstance(row, dict) and fields <= row.keys(), 'missing unit fields')
    uid, shape, fmt = row['unit_id'], row['shape'], row['format']
    scope(entry, uid, row)
    check(isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape),
          'invalid cell × gene dimensions')
    check(fmt in ('table', '10x_h5', 'mtx', 'mat_csc', 'h5ad'), 'unsupported expression format')
    if fmt == 'table':
        fields.add('delimiter')
        check(row.get('delimiter') in (',', '\t'), 'invalid table delimiter')
    check(row.keys() == fields, 'unexpected fields in input index')
    kind = 'spatial_spot' if 'spatial_RNAseq' in uid else 'cell_or_nucleus'
    check(row['observation_kind'] == kind, 'conflicting observation kind')
    if entry == 'frozen_embedding_wmc':
        check(fmt == 'table' and kind == 'cell_or_nucleus', 'WMC requires original expression tables')
    elif entry == 'input_neural_atlas':
        check(fmt == 'mat_csc' and uid != 'GSM3017260_100_CNS_nuclei', 'excluded or mismatched MAT unit')
    elif entry == 'input_rodent_spleen':
        species = re.search(r'_(nmr|mouse)(?:[_.]|$)', uid)
        check(row['species'] == (species[1] if species else 'unresolved'), 'unexpected species token')
    elif entry in ('input_chick_retina', 'input_chick_heart'):
        check(row['species'] == 'chicken', 'unexpected source species')


class _ExpressionReader:
    def __init__(self, root, dataset, entry):
        self._prepared = root / 'prepared' / 'zplatform_v1'
        self._files = root / 'files'
        self._dataset = dataset
        self._entry = entry

    def _index(self):
        # The historical index points at mixed label files by absolute paths.
        # Require a projection, never fall back to that index or its units/.
        data = _document(self._prepared / 'integration_inputs.json')
        check(data.keys() == {'schema', 'dataset_id', 'units'} and type(data['schema']) is int
              and data['schema'] == 1 and data['dataset_id'] == self._dataset
              and isinstance(data['units'], list) and data['units'], 'invalid expression index')
        units = {}
        for row in data['units']:
            _unit(self._entry, row)
            check(row['unit_id'] not in units, 'duplicate expression unit')
            units[row['unit_id']] = row
        return units

    def list_units(self):
        return [{k: v for k, v in row.items() if k != 'delimiter'} for row in self._index().values()]

    def required_files(self):
        base = 'prepared/zplatform_v1/'
        paths = {base + 'integration_inputs.json'}
        extensions = {'10x_h5': ('.h5',), 'mat_csc': ('.mat',), 'h5ad': ('.h5ad',),
                      'mtx': ('.mtx.gz', '.barcodes.tsv.gz', '.features.tsv.gz')}
        for uid, row in self._index().items():
            paths.add(base + 'inputs/' + uid + '.json')
            exts = (('.csv.gz' if row['delimiter'] == ',' else '.txt.gz',)
                    if row['format'] == 'table' else extensions[row['format']])
            paths.update('files/' + uid + ext for ext in exts)
        return paths

    def get_split(self, fold=None):
        fold_for(self._entry, fold)
        return dict(applicable=False, uses_train_val_test=False, train=None, validation=None, test=None,
                    all=list(self._index()), fold=None)

    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        check(split in (None, 'all') and type(load_expression) is bool, 'expected all-only access')
        fold_for(self._entry, fold)
        units = self._index()
        if unit_id is not None:
            check(isinstance(unit_id, str) and unit_id in units, 'unknown or excluded unit')
            units = {unit_id: units[unit_id]}
        inputs = {}
        for uid, row in units.items():
            meta = _document(self._prepared / 'inputs' / f'{uid}.json')
            check(meta.keys() == {'cell_ids', 'source_cell_ids', 'gene_names', 'batch_ids'},
                  'only projected expression metadata is allowed')
            cells = names(meta['source_cell_ids'])
            ids = names(meta['cell_ids'])
            genes = names(meta['gene_names'], unique=False)  # original symbols may repeat
            batches = meta['batch_ids']
            check(ids == [uid + '::' + key for key in cells] and row['shape'] == [len(ids), len(genes)]
                  and isinstance(batches, list) and len(batches) == len(ids)
                  and all(v is None or (isinstance(v, str) and v.strip()) for v in batches),
                  'inconsistent expression identity or dimensions')
            x = BackedExpression(self._files, row, meta) if load_expression else None
            inputs[uid] = dict(**meta, sample_ids=ids.copy(), expression=x, shape=tuple(row['shape']),
                               observation_kind=row['observation_kind'], species=row['species'],
                               reference_namespace=row['reference_namespace'])
        return dict(inputs=inputs, targets=None, split='all', fold=None)


def _counts(path, ids, features, rows, *, supervision=False):
    try:
        return counts_csr(path, ids, features, rows, supervision=supervision)
    except (OSError, ValueError, IndexError, TypeError, RuntimeError, KeyError, OverflowError):
        raise ValueError('missing, invalid or mismatched count export') from None


class _CountsReader:
    def __init__(self, root, dataset, entry, protocol):
        self._prepared = root / 'prepared' / 'zplatform_v1'
        self._dataset = dataset
        self._entry = entry
        self._paired = entry == 'rna_to_adt_citeseq'
        self._units = ADT_BATCHES if self._paired else RNA_UNITS
        self._fixed_fold = protocol.get('fold')
        self._limit = protocol.get('load_max_cells')
        check(self._limit is None or (type(self._limit) is int and self._limit > 0), 'invalid smoke limit')

    def _meta(self, uid):
        m = _document(self._prepared / f'{uid}.json')
        check(m.get('schema_version') == '1.0' and m.get('dataset_id') == self._dataset
              and m.get('unit_id') == uid and m.get('paired') is self._paired
              and m.get('input_scale') == 'raw_counts', 'count export identity mismatch')
        ids = names(m.get('cell_ids'))
        barcodes = names(m.get('barcodes'))
        expected_batch = [uid] * len(ids) if self._paired else [b.split('.')[0] for b in barcodes]
        check(all(not b.startswith(':') for b in barcodes)
              and ids == [uid + ':' + b for b in barcodes] and m.get('batch_ids') == expected_batch
              and all(expected_batch), 'invalid source batch or barcode')
        rna = names(m.get('feature_names'))
        proteins = m.get('protein_feature_names')
        if self._paired:
            adt_names(proteins)
            symbols = names(m.get('protein_feature_symbols'), unique=False)
            check(m.get('target_scale') == ADT_SCALE and len(symbols) == len(proteins)
                  and not any('isotype' in s.lower() for s in symbols)
                  and not any(s.startswith(('ADT_', 'HTO_')) for s in rna), 'unexpected RNA or ADT features')
        else:
            check(proteins == [] and m.get('protein_feature_symbols') == [], 'unexpected paired modality')
        return dict(cell_ids=ids, batch_ids=expected_batch, feature_names=rna, target_feature_names=proteins)

    def list_units(self):
        items = []
        for uid in self._units:
            meta = self._meta(uid)
            items.append(dict(unit_id=uid, n_cells=len(meta['cell_ids']), n_features=len(meta['feature_names']),
                              n_protein=len(meta['target_feature_names']), batch_ids=sorted(set(meta['batch_ids']))))
        return items

    def _fold(self, fold):
        if fold is not None and self._fixed_fold is not None:
            check(fold == self._fixed_fold, 'outside bound fold')
        return fold_for(self._entry, self._fixed_fold if fold is None else fold)

    def get_split(self, fold=None):
        fold = self._fold(fold)
        if not self._paired:
            return dict(applicable=False, uses_train_val_test=False, fold=None, train=[], validation=[], test=[],
                        reason='RNA only: no paired ATAC ground truth')
        test, train = ADT_BATCHES[fold], ADT_BATCHES[1 - fold]
        return dict(applicable=True, uses_train_val_test=False, fold=fold, n_folds=2, split_unit='source_batch',
                    train_units=[train], validation_units=[], test_units=[test], validation=[],
                    train=self._meta(train)['cell_ids'], test=self._meta(test)['cell_ids'], donor_isolation='unverified')

    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        check(type(load_expression) is bool, 'invalid expression flag')
        check(split is None or (self._paired and split in ('all', 'train', 'test', 'validation', 'val')),
              'invalid source batch split')
        fold = self._fold(fold)
        split = 'validation' if split == 'val' else (split or 'all')
        if split == 'all':
            units = self._units
        elif split == 'validation':
            units = ()
        else:
            units = (ADT_BATCHES[fold if split == 'test' else 1 - fold],)
        if unit_id is not None:
            check(unit_id in units, 'unknown unit or wrong split')
            units = (unit_id,)
        inputs, targets = {}, {}
        for uid in units:
            meta = self._meta(uid)
            cells = meta['cell_ids']
            n = min(len(cells), self._limit or len(cells))
            rows = np.arange(n)
            ids = cells[:n]
            rna, proteins = meta['feature_names'], meta['target_feature_names']
            x = _counts(self._prepared / f'{uid}.rna.h5', cells, rna, rows) if load_expression else None
            item = dict(cell_ids=ids, sample_ids=ids.copy(), feature_names=rna, batch_ids=meta['batch_ids'][:n],
                        donor_ids=None, input_scale='raw_counts', paired_available=self._paired,
                        target_masked=self._paired, target_feature_names=proteins, load_truncated=n != len(cells))
            if self._paired:
                item['split'] = 'test' if uid == ADT_BATCHES[fold] else 'train'
                item['modalities'] = {'rna': dict(expression=x, feature_names=rna, cell_ids=ids)}
                if split == 'train' and load_expression:
                    # Only approved fold-specific supervision, never the historical
                    # sibling .protein.h5 (it is the test set of the other fold).
                    path = self._prepared / 'training' / f'fold_{fold}' / f'{uid}.protein.h5'
                    counts = _counts(path, cells, proteins, rows, supervision=True)
                    values = counts.copy()
                    values.data = np.log1p(values.data, dtype=np.result_type(values.dtype, np.float32))
                    targets[uid] = dict(sample_ids=ids.copy(), feature_names=proteins.copy(), raw_counts=counts,
                                        values=values, scale=ADT_SCALE)
            else:
                item.update(expression=x, split='unassigned')
            inputs[uid] = item
        return dict(inputs=inputs, targets=targets or None, split=split, fold=fold)


def make_reader(dataset_id: str, data_root: Path, protocol: dict):
    entry = verify_protocol(protocol, dataset_id)
    check(isinstance(data_root, Path) and data_root.is_absolute() and data_root.is_dir()
          and data_root.resolve() == data_root, 'expected a real authorized dataset root')
    if entry in ('input_single_cell_platforms', 'rna_to_adt_citeseq'):
        return _CountsReader(data_root, dataset_id, entry, protocol)
    return _ExpressionReader(data_root, dataset_id, entry)
