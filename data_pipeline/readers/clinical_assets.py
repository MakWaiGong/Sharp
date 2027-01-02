"""Bounded TONIC FOV / GeoMx segment views. No artificial folds or outcomes."""
from __future__ import annotations

import csv
import gzip
from io import BytesIO, StringIO
import os
from zipfile import ZipFile

from data_pipeline.adapters.h5ad import _array, _child
from data_pipeline.local import check, fingerprint, read, regular
from .clinical_contract import identifiers, public_text
from .clinical_io import document, guarded, member, shape2


def _dcc(blob, metadata):
    import numpy as np

    limit = 8 * 1024**2
    with gzip.GzipFile(fileobj=BytesIO(blob)) as compressed:
        data = compressed.read(limit + 1)
    check(len(data) <= limit, 'oversized DCC')
    section = None
    seen, scan, ids, counts = set(), {}, [], []
    for row in csv.reader(StringIO(data.decode('utf-8-sig')), strict=True):
        if not row:
            continue
        tag = row[0].strip()
        if tag.startswith('</'):
            check(section == '<' + tag[2:], 'incorrect DCC section end')
            section = None
        elif tag.startswith('<'):
            check(section is None and tag not in seen, 'duplicate or nested DCC section')
            seen.add(tag)
            section = tag
        elif section == '<Scan_Attributes>':
            check(len(row) == 2 and tag not in scan, 'duplicate or invalid DCC attribute')
            scan[tag] = row[1]
        elif section == '<Code_Summary>':
            check(len(row) == 2 and row[1].strip().isascii() and row[1].strip().isdecimal(), 'invalid DCC count')
            ids.append(tag)
            counts.append(int(row[1]))
    check(section is None and scan.get('ID') and scan == metadata, 'DCC segment metadata mismatch')
    return identifiers(ids), np.asarray([counts], dtype=np.int64)


def _fov(blob, load_expression):
    import numpy as np

    with ZipFile(BytesIO(blob)) as archive:
        check(sorted(archive.namelist()) == ['expression.npy', 'feature_ids.npy']
              and sum(x.file_size for x in archive.infolist()) <= 128 * 1024**2, 'unexpected FOV archive')
    with np.load(BytesIO(blob), allow_pickle=False) as arrays:
        ids = identifiers(arrays['feature_ids'].tolist())
        x = arrays['expression'] if load_expression else None
        if x is not None:
            check(x.dtype.kind in 'iuf' and x.shape == (1, len(ids)) and not np.isinf(x).any()
                  and np.isfinite(x).any(), 'invalid FOV measurements')
    return ids, x


def _feature_metadata(folder, manifest, ids):
    import pandas as pd

    path = member(folder, manifest['feature_metadata'], '.csv')
    digest = manifest['source_members']['TONIC_Cohort/analysis_files/feature_metadata.csv']['sha256']
    raw = read(path, digest, limit=128 * 1024**2)
    # No arbitrary columns from harmonized/clinical metadata or the source archive.
    allowed = {'feature_name_unique', 'feature_name', 'feature_type', 'compartment', 'cell_type',
               'cell_pop', 'cell_pop_level', 'cell_pop_type', 'cell_pop_1', 'cell_pop_2', 'marker'}
    frame = pd.read_csv(BytesIO(raw), usecols=lambda c: c in allowed, dtype=str, keep_default_na=False)
    identifiers(frame['feature_name_unique'].tolist())
    return frame.set_index('feature_name_unique').loc[ids].reset_index()


def _column(node, low, high, count, *, required=False):
    import h5py
    import numpy as np

    if isinstance(node, h5py.Dataset):
        check(node.shape == (count,), 'unaligned TONIC attribute')
        return node.asstr()[low:high].tolist()
    category = _child(node, 'categories')
    code = _array(_child(node, 'codes'), kinds='iu')
    check(category.ndim == 1 and 0 < len(category) <= 250_000 and code.shape == (count,), 'invalid categories')
    names = identifiers(category.asstr()[:].tolist())
    codes = code[low:high]
    check(np.all(codes >= (0 if required else -1)) and np.all(codes < len(names)), 'invalid TONIC category index')
    return [names[int(k)] if k >= 0 else None for k in codes]


def _cells(path, record, view, load_expression):
    import h5py
    import numpy as np
    import pandas as pd

    low, high, fov = record['row_start'], record['row_stop'], record['fov']
    n, width = shape2(view['shape'])
    check(0 <= low < high <= n and high - low <= 20000 and width <= 512
          and record['shape'] == [high - low, width] and record['sha256'] == fingerprint(view['sha256']),
          'unbounded or misaligned TONIC cell view')
    # The large immutable H5AD is verified in full at release; recheck its
    # signature, storage, keys and selected FOV at every bounded read.
    with regular(path) as raw:
        stat = os.fstat(raw.fileno())
        check(stat.st_size == view['bytes'] and stat.st_mtime_ns == view['mtime_ns'], 'changed TONIC export')
        with h5py.File(raw, 'r') as h:
            obs = _child(h, 'obs')
            var = _child(_child(h, 'var'), '_index')
            source = _child(obs, '_index')
            x = _array(_child(h, 'X'))
            xy = _array(_child(_child(h, 'obsm'), 'spatial'))
            labels = _array(_child(obs, 'label'))
            check(x.shape == (n, width) and xy.shape == (n, 2) and var.shape == (width,)
                  and source.shape == labels.shape == (n,), 'stale TONIC schema')
            features = identifiers(var.asstr()[:].tolist())
            check(features == view['feature_ids'], 'TONIC feature order mismatch')
            fovs = _column(_child(obs, 'fov'), max(0, low - 1), min(n, high + 1), n, required=True)
            check(fovs[int(low > 0):int(low > 0) + high - low] == [fov] * (high - low)
                  and (low == 0 or fovs[0] != fov) and (high == n or fovs[-1] != fov), 'incomplete FOV')
            cells = identifiers(source.asstr()[low:high].tolist())
            segment = labels[low:high]
            check(np.isfinite(segment).all() and len(np.unique(segment)) == len(cells), 'invalid segment IDs')
            columns = {'source_cell_id': cells, 'segmentation_label': segment, 'fov': [fov] * len(cells)}
            for field in ('cell_cluster', 'cell_cluster_broad', 'cell_meta_cluster', 'compartment'):
                # pandas 3 infers string dtype and turns an absent category into float NaN.
                columns[field] = pd.Series(_column(_child(obs, field), low, high, n), dtype=object)
            coords = xy[low:high, :]
            values = x[low:high, :] if load_expression else None
            check(np.isfinite(coords).all() and (values is None or not np.isinf(values).any()), 'invalid cell values')
    return {'sample_ids': [fov + '::' + c for c in cells], 'source_cell_ids': cells, 'expression': values,
            'feature_names': features, 'feature_ids': features, 'obs': pd.DataFrame(columns),
            'coordinates': coords, 'coordinate_units': 'unknown_as_deposited', 'coordinate_axis_order': 'as_deposited',
            'feature_metadata': pd.DataFrame({'feature_id': features, 'kind': [
                'derived_positivity_or_composite' if f.endswith('+') else 'marker_or_technical_channel'
                for f in features]})}


class SpatialInputs:
    def __init__(self, folder, dataset, entry):
        self._folder, self.dataset, self._tonic = folder, dataset, entry == 'input_tonic_imaging'
        self._doc = document(folder / 'manifest.json')
        check(self._doc['dataset_id'] == dataset
              and self._doc['capabilities'] == {'load': True, 'split': False, 'evaluate': False},
              'unexpected clinical asset capabilities')
        kind, namespace = (('derived_spatial_features', 'TONIC.feature_name_unique') if self._tonic else
                           ('geomx_probe_counts', 'GeoMx.RTS_probe_id'))
        check(self._doc['modality'] == kind and self._doc['feature_identifier_namespace'] == namespace,
              'wrong clinical asset modality or namespace')
        self._records = self._doc['units']
        identifiers(list(self._records))
        segments, samples, ranges = [], [], []
        for name, record in self._records.items():
            rows, cols = shape2(record['shape'])
            fingerprint(record['sha256'])
            if record.get('format') == 'h5ad_fov':
                low, high = record['row_start'], record['row_stop']
                fov = record['fov']
                check(self._tonic and name == 'cells::' + fov and record['artifact'] == 'adata_processed.h5ad'
                      and record['metadata'] == self._records[fov]['metadata']
                      and type(low) is type(high) is int and high - low == rows <= 20000 and cols <= 512,
                      'invalid cell FOV index')
                ranges.append((low, high))
            else:
                check(rows == 1 and 'format' not in record, 'unexpected clinical asset record')
                samples.append(record['sample_id'])
                if self._tonic:
                    check(record['sample_id'] == name and not name.startswith('cells::'), 'FOV ID mismatch')
                else:
                    segments.append(record['metadata']['ID'])
        identifiers(samples)
        if self._tonic:
            view = self._doc['cell_view']
            check(view['modality'] == 'cell_marker_and_derived_positivity_features'
                  and view['feature_identifier_namespace'] == 'TONIC.h5ad.var_index', 'wrong TONIC cell view')
            end = 0
            for low, high in sorted(ranges):
                check(low == end, 'overlapping or missing FOV')
                end = high
            check(len(ranges) == view['unit_count'] and end == view['total_cells'] == shape2(view['shape'])[0],
                  'incomplete TONIC cell view')
        else:
            identifiers(segments)

    def get_split(self, fold=None):
        check(fold is None, 'input-only clinical assets have no fold')
        return {'dataset_id': self.dataset, 'applicable': False, 'uses_train_val_test': False,
                'split_unit': None, 'fold': None}

    def list_units(self):
        return [{'unit_id': name, 'shape': list(r['shape'])} for name, r in self._records.items()]

    def _read(self, name, load_expression):
        record = self._records[name]
        view = self._doc
        if record.get('format') == 'h5ad_fov':
            view = view['cell_view']
            result = _cells(member(self._folder, record['artifact'], '.h5ad'), record, view, load_expression)
        else:
            path = member(self._folder, record['artifact'], '.npz' if self._tonic else '.dcc.gz')
            blob = read(path, fingerprint(record['sha256']), limit=128 * 1024**2)
            if self._tonic:
                ids, values = _fov(blob, load_expression)
            else:
                ids, values = _dcc(blob, record['metadata'])
            check(record['shape'] == [1, len(ids)], 'asset shape mismatch')
            result = {'sample_ids': [record['sample_id']], 'feature_names': ids, 'feature_ids': ids,
                      'expression': values if load_expression else None}
            if self._tonic:
                result['feature_metadata'] = _feature_metadata(self._folder, view, ids)
            else:
                result['segment_id'] = record['metadata']['ID']
        if self._tonic:
            metadata = record['metadata']
            for key, field in (('patient_ids', 'Patient_ID'), ('timepoints', 'Timepoint')):
                result[key] = identifiers([metadata[field]]) * len(result['sample_ids'])
        result.update(shape=list(record['shape']), modality=view['modality'], expression_scale=public_text(view['value_scale']),
                      feature_identifier_namespace=view['feature_identifier_namespace'])
        return result

    @guarded
    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        check(split in (None, 'all') and fold is None and type(load_expression) is bool,
              'input-only assets have no clinical split')
        check(unit_id in self._records or (unit_id is None and not load_expression),
              'select one known unit for numeric access')
        units = self._records if unit_id is None else (unit_id,)
        return {'dataset_id': self.dataset, 'split': None, 'fold': None, 'targets': None,
                'inputs': {u: self._read(u, load_expression) for u in units}}
