#!/usr/bin/env python3
"""Bounded, auditable conversion of one GSE302960 Visium sample; no training."""
from __future__ import annotations
import argparse
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
from urllib.parse import quote
import numpy as np

MAX_COMPRESSED = 512 * 1024 * 1024
MAX_TEXT = 1024 * 1024 * 1024
MAX_ANNOTATION = 64 * 1024 * 1024
MAX_LINE = 1024 * 1024
MAX_ELEMENTS = 4_000_000
SUFFIXES = ('features.tsv.gz', 'barcodes.tsv.gz', 'tissue_positions.csv.gz', 'matrix.mtx.gz')


def lines(member, limit):
    total = 0
    with gzip.GzipFile(fileobj=member, mode='rb') as z:
        while True:
            line = z.readline(MAX_LINE + 1)
            if not line:
                break
            total += len(line)
            if len(line) > MAX_LINE or total > limit:
                raise ValueError('decompressed member exceeds byte/line limit')
            yield line.decode('utf-8', errors='strict').rstrip('\r\n')


def scan(path, sample, wanted, consume):
    expected = {sample + '_' + s: s for s in SUFFIXES}
    found = set()
    with tarfile.open(path, mode='r|*') as tar:
        for member in tar:
            if member.name not in expected:
                continue
            if member.name in found:
                raise ValueError('duplicate required tar member: ' + member.name)
            found.add(member.name)
            if not member.isfile() or member.size > MAX_COMPRESSED:
                raise ValueError('invalid or oversized required tar member')
            suffix = expected[member.name]
            if suffix in wanted:
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError('unreadable member')
                consume(suffix, lines(stream, MAX_TEXT if suffix == 'matrix.mtx.gz' else MAX_ANNOTATION))
    if found != set(expected):
        raise ValueError('missing required tar member(s): ' + str(sorted(set(expected)-found)))


def prepare(archive, sample, output, max_spots=100, max_genes=100, spot_offset=0, gene_offset=0):
    if len(sample) > 256 or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', sample):
        raise ValueError('sample must be an exact safe member prefix')
    if not (1 <= max_spots <= 2048 and 1 <= max_genes <= 50000 and max_spots * max_genes <= MAX_ELEMENTS and spot_offset >= 0 and gene_offset >= 0):
        raise ValueError('invalid bounded block limits or offsets')
    output = Path(output)
    if output.suffix != '.npz':
        raise ValueError('output must end in .npz')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    annotations = {}
    def read_annotation(kind, it):
        annotations[kind] = list(it)
    scan(archive, sample, set(SUFFIXES[:3]), read_annotation)
    features = [line.split('\t') for line in annotations['features.tsv.gz']]
    if not features or any(len(f) != 3 or not f[0] or not f[1] or len(f[0]) > 512 or len(f[1]) > 512 or f[2] != 'Gene Expression' for f in features):
        raise ValueError('features must have ID, name and Gene Expression')
    ids = [f[0] for f in features]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate feature IDs')
    barcodes = annotations['barcodes.tsv.gz']
    if not barcodes or any(not b or len(b) > 512 or '\t' in b or b.strip() != b for b in barcodes) or len(set(barcodes)) != len(barcodes):
        raise ValueError('invalid or duplicate barcodes')
    rows = list(csv.reader(annotations['tissue_positions.csv.gz']))
    header = ['barcode','in_tissue','array_row','array_col','pxl_row_in_fullres','pxl_col_in_fullres']
    if not rows or rows[0] != header:
        raise ValueError('expected explicit tissue_positions header')
    positions = {}
    for row in rows[1:]:
        if len(row) != 6 or row[0] in positions or row[1] not in ('0', '1'):
            raise ValueError('invalid or duplicate tissue position')
        if any(not re.fullmatch(r'\d+', v) for v in row[2:]):
            raise ValueError('invalid position coordinate')
        positions[row[0]] = (int(row[1]), *map(int, row[2:]))
    barcode_set = set(barcodes)
    missing_positions = barcode_set - set(positions)
    extra_positions = set(positions) - barcode_set
    if missing_positions or any(positions[b][0] != 0 for b in extra_positions):
        raise ValueError('missing barcode position or extra in-tissue position')
    tissue_indices = [i for i, b in enumerate(barcodes) if positions[b][0] == 1]
    selected = tissue_indices[spot_offset:spot_offset + max_spots]
    selected_genes = list(range(gene_offset, min(len(ids), gene_offset + max_genes)))
    if not selected or not selected_genes:
        raise ValueError('selected block is empty')
    keys = ['RNA:GSE302960_PANEL:' + quote(ids[i], safe='') for i in selected_genes]
    if len(set(keys)) != len(keys):
        raise ValueError('feature identifiers map many-to-one')
    spot_map = {idx + 1: j for j, idx in enumerate(selected)}
    gene_map = {idx + 1: j for j, idx in enumerate(selected_genes)}
    x = np.zeros((len(selected), len(selected_genes)), dtype=np.float32)
    def matrix(kind, it):
        try:
            if next(it) != '%%MatrixMarket matrix coordinate integer general':
                raise ValueError('unsupported Matrix Market type')
            for line in it:
                if line.startswith('%'):
                    continue
                dims = line.split()
                break
            else:
                raise ValueError('missing matrix dimensions')
            if len(dims) != 3 or any(not v.isdigit() for v in dims):
                raise ValueError('invalid matrix dimensions')
            nf, nb, nnz = map(int, dims)
            if nf != len(features) or nb != len(barcodes):
                raise ValueError('matrix dimensions disagree with annotation')
            previous = (0, 0)
            count = 0
            for line in it:
                fields = line.split()
                if len(fields) != 3 or any(not v.isdigit() for v in fields):
                    raise ValueError('invalid sparse matrix entry')
                g, b, value = map(int, fields)
                if not 1 <= g <= nf or not 1 <= b <= nb or not value or (b, g) <= previous:
                    raise ValueError('invalid, duplicate or unordered sparse coordinate')
                previous = (b, g)
                # float32 must preserve exact source integers; loader converts to float32.
                if value > 16777216 or int(np.float32(value)) != value:
                    raise ValueError('matrix count cannot be preserved exactly in float32')
                if b in spot_map and g in gene_map:
                    x[spot_map[b], gene_map[g]] = value
                count += 1
            if count != nnz:
                raise ValueError('matrix nnz mismatch')
        except StopIteration as exc:
            raise ValueError('empty matrix') from exc
    scan(archive, sample, {'matrix.mtx.gz'}, matrix)
    selected_barcodes = [barcodes[i] for i in selected]
    array_pos = np.asarray([positions[b][1:3] for b in selected_barcodes], dtype=np.int64)
    pixel_pos = np.asarray([positions[b][3:5] for b in selected_barcodes], dtype=np.int64)
    if (pixel_pos > 2**53).any() or (array_pos > 2**53).any():
        raise ValueError('coordinate exceeds exact floating-point range')
    meta = {'unit':'spot', 'study':'GSE302960', 'sample':sample, 'patient':'unknown', 'phase':'unknown', 'selection':{'spot_order':'in-tissue barcodes.tsv order', 'spot_offset':spot_offset, 'max_spots':max_spots, 'in_tissue_total':len(tissue_indices), 'selected_spots':len(selected), 'gene_order':'features.tsv order', 'gene_offset':gene_offset, 'max_genes':max_genes, 'total_genes':len(ids), 'selected_genes':len(selected_genes)}, 'pos_axes':['pxl_row_in_fullres','pxl_col_in_fullres'], 'pos_unit':'full-resolution image pixels, not micrometers', 'array_pos_axes':['array_row','array_col'], 'array_pos_unit':'Visium array grid indices', 'value':'original integer counts represented exactly as float32', 'feature_key':'RNA:GSE302960_PANEL:percent-encoded original feature ID; not cross-study harmonized'}
    arrays = dict(x=x, feature_mask=np.ones(x.shape, dtype=bool), feature_keys=np.asarray(keys), metadata=np.asarray(json.dumps(meta, ensure_ascii=False)), pos=pixel_pos.astype(np.float64), group_ids=np.asarray([sample]*len(selected)), barcodes=np.asarray(selected_barcodes), array_pos=array_pos, feature_ids=np.asarray([ids[i] for i in selected_genes]), feature_names=np.asarray([features[i][1] for i in selected_genes]))
    meta['position_audit'] = {'extra_position_rows': len(extra_positions), 'extra_position_handling': 'excluded only after confirming every extra position has in_tissue=0', 'matrix_barcodes_without_positions': 0}
    arrays['metadata'] = np.asarray(json.dumps(meta, ensure_ascii=False))
    # Loader limits aggregate uncompressed ZIP bytes, including NPY headers.
    if sum(a.nbytes for a in arrays.values()) + 4096 * len(arrays) > 128 * 1024 * 1024:
        raise ValueError('output exceeds basic loader uncompressed byte limit')
    # Exclusive creation prevents overwrite even if another writer races us.
    with output.open('xb') as out:
        # If serialization fails, preserve the partial output for inspection;
        # never remove a path that another process may have replaced.
        np.savez_compressed(out, **arrays)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True)
    p.add_argument('--sample', required=True, help='exact tar member prefix including _spatial')
    p.add_argument('--output', required=True)
    p.add_argument('--max-spots', type=int, default=100)
    p.add_argument('--max-genes', type=int, default=100)
    p.add_argument('--spot-offset', type=int, default=0)
    p.add_argument('--gene-offset', type=int, default=0)
    a = p.parse_args()
    print(json.dumps(prepare(a.archive, a.sample, a.output, a.max_spots, a.max_genes, a.spot_offset, a.gene_offset), indent=2))

if __name__ == '__main__':
    main()
