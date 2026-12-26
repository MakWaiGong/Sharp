#!/usr/bin/env python3
"""Convert a bounded GEO series matrix into a basic-input ROI NPZ."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

MAX_COMPRESSED = 64 * 1024 * 1024
MAX_TEXT = 128 * 1024 * 1024
MAX_LINE = 2 * 1024 * 1024
MAX_ELEMENTS = 4_000_000


def bounded_lines(path):
    if os.stat(path).st_size > MAX_COMPRESSED:
        raise ValueError('compressed input exceeds size limit')
    total = 0
    with gzip.open(path, 'rb') as fh:
        while True:
            line = fh.readline(MAX_LINE + 1)
            if not line:
                break
            total += len(line)
            if len(line) > MAX_LINE or total > MAX_TEXT:
                raise ValueError('decompressed input exceeds size limit')
            yield line.decode('utf-8-sig' if total == len(line) else 'utf-8')


def prepare(source, output, selected=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(str(output))
    selected = None if selected is None else list(selected)
    if selected is not None and (not selected or len(set(selected)) != len(selected)):
        raise ValueError('selected GSMs must be nonempty and unique')
    csv.field_size_limit(MAX_LINE)
    samples = {}
    series = None
    begin = end = False
    header = None
    features, matrix = [], []
    seen = set()
    for row in csv.reader(bounded_lines(source), delimiter='\t', strict=True):
        if not row:
            continue
        tag = row[0]
        if tag == '!Series_geo_accession' and not begin:
            if series is not None or len(row) != 2:
                raise ValueError('duplicate or malformed series accession')
            series = row[1]
        elif tag in ('!Sample_geo_accession', '!Sample_title', '!Sample_label_ch1') and not begin:
            if tag in samples:
                raise ValueError('duplicate sample metadata: ' + tag)
            samples[tag] = row[1:]
        elif tag == '!series_matrix_table_begin':
            if begin or end or len(row) != 1:
                raise ValueError('duplicate or malformed table begin')
            begin = True
        elif tag == '!series_matrix_table_end':
            if not begin or end or header is None or len(row) != 1:
                raise ValueError('unexpected table end')
            end = True
        elif begin and not end:
            if header is None:
                if tag != 'ID_REF' or len(row) < 2:
                    raise ValueError('missing ID_REF header')
                header = row[1:]
                if any(not x or x != x.strip() for x in header) or len(set(header)) != len(header):
                    raise ValueError('empty or duplicate GSM identifiers')
                continue
            if len(row) != len(header) + 1:
                raise ValueError('matrix row width mismatch')
            if not tag or tag != tag.strip() or tag in seen or any(ord(c) < 32 for c in tag):
                raise ValueError('empty, duplicate or invalid feature identifier')
            seen.add(tag)
            if (len(features) + 1) * len(header) > MAX_ELEMENTS:
                raise ValueError('matrix exceeds element limit')
            try:
                values = [float(v) for v in row[1:]]
            except ValueError as exc:
                raise ValueError('invalid or missing measurement in ' + tag) from exc
            if not all(math.isfinite(v) and abs(v) <= np.finfo(np.float32).max for v in values):
                raise ValueError('nonfinite or float32-out-of-range measurement in ' + tag)
            features.append(tag)
            matrix.append(values)
    if not begin or not end or header is None or not features:
        raise ValueError('incomplete or empty matrix')
    if series != 'GSE249568':
        raise ValueError('only GSE249568 is supported')
    required = ('!Sample_geo_accession', '!Sample_title', '!Sample_label_ch1')
    if any(k not in samples for k in required):
        raise ValueError('missing sample metadata')
    if samples[required[0]] != header:
        raise ValueError('sample accession metadata does not exactly match matrix order')
    for key in required:
        if len(samples[key]) != len(header) or any(not value.strip() for value in samples[key]):
            raise ValueError('incomplete sample metadata: ' + key)
    if selected is None:
        indices = list(range(len(header)))
    else:
        requested = set(selected)
        if not requested.issubset(header):
            raise ValueError('unknown selected GSM')
        indices = [i for i, gsm in enumerate(header) if gsm in requested]
    # Known control labels from this panel are retained separately, never called RNA genes.
    controls = {'Custom Negative Probe', 'Negative Probe'}
    control_cols = [i for i, name in enumerate(features) if name in controls]
    rna_cols = [i for i, name in enumerate(features) if name not in controls]
    if not rna_cols:
        raise ValueError('no non-control panel features')
    # Percent-encoding is a reversible representation, not biological mapping.
    keys = ['RNA:GSE249568_PANEL:' + quote(features[i], safe='') for i in rna_cols]
    if len(set(keys)) != len(keys):
        raise ValueError('feature key encoding collision')
    all_values = np.asarray(matrix, dtype=np.float64).T[indices]
    x = all_values[:, rna_cols]
    metadata = {
        'unit': 'roi', 'source': str(source.resolve()), 'source_format': 'GEO series matrix',
        'scale': 'unknown', 'counts': False,
        'value_processing': 'original finite numeric matrix values parsed as float64; no normalization',
        'feature_key_encoding': 'RNA:GSE249568_PANEL: plus UTF-8 percent-encoded source ID_REF; not a verified canonical mapping',
        'feature_semantics': 'assay-scoped source ID_REF labels include symbols and combined labels; not canonical genes',
        'control_handling': 'Custom Negative Probe and Negative Probe retained separately in control_x; not model inputs',
        'original_feature_order': 'feature_source_indices and control_source_indices reconstruct the full source order',
        'sample_metadata': 'sample_titles and sample_labels are copied verbatim from GEO metadata',
        'source_roi_count': len(header), 'selected_roi_count': len(indices),
        'roi_subset': selected is not None, 'coordinates': 'not provided',
        'patient_level_labels': 'not provided'
    }
    with output.open('xb') as fh:
        np.savez_compressed(fh, x=x, feature_keys=np.asarray(keys, dtype=np.str_),
                            feature_mask=np.ones(len(rna_cols), dtype=np.bool_),
                            metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                            feature_original_ids=np.asarray([features[i] for i in rna_cols], dtype=np.str_),
                            feature_source_indices=np.asarray(rna_cols, dtype=np.int64),
                            control_x=all_values[:, control_cols],
                            control_original_ids=np.asarray([features[i] for i in control_cols], dtype=np.str_),
                            control_source_indices=np.asarray(control_cols, dtype=np.int64),
                            sample_ids=np.asarray([header[i] for i in indices], dtype=np.str_),
                            sample_titles=np.asarray([samples['!Sample_title'][i] for i in indices], dtype=np.str_),
                            sample_labels=np.asarray([samples['!Sample_label_ch1'][i] for i in indices], dtype=np.str_))
    return x.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='GEO series matrix .txt.gz')
    parser.add_argument('output', help='new NPZ path; parent directory must exist')
    parser.add_argument('--gsm', action='append', help='include this exact GSM; repeat to select a subset')
    args = parser.parse_args()
    shape = prepare(args.source, args.output, args.gsm)
    print('Wrote ROI × feature matrix:', shape)


if __name__ == '__main__':
    main()
