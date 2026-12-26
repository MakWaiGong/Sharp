"""Read the frozen public_v1 GSE246613 training-side development inputs only.

The shared split and bag index contain exclusion metadata for four validation
patients. Never follow their paths or open the mixed development label file.
The verified train-only OOF archive supplies R/NR targets, not model predictions.
This is a nonspatial baseline proxy task, not strict pCR or clinical validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bc_model.benchmark_receipts import PRIOR
from bc_model.benchmark_suite import require
from bc_model.joint_split import canonical_sha256
from bc_model.task_json import read_json

if __package__:
    from . import run_public_benchmarks as base
else:
    import run_public_benchmarks as base


@dataclass(frozen=True, repr=False)
class GSEData:
    x: np.ndarray
    patients: np.ndarray
    bags: np.ndarray
    outcomes: dict[str, int]
    folds: dict[str, str]


def _train_index():
    root = base.WORK / 'public_v1'
    prior = read_json(base.check(root / 'verification.json', PRIOR))
    lock = read_json(base.check(root / 'design.lock.json', prior['lock']))
    cfg, split = lock['design'], lock['splits']['gse']
    require(cfg['scope'] == prior['scope'] == 'public_technical_development_only'
            and cfg['gse']['development_only'] == 'train_18_fixed_3fold'
            and cfg['gse']['endpoint'] == 'GSE246613_source_R_NR'
            and split == prior['splits']['gse'], 'GSE development protocol changed')
    allowed, ids, folds = base.gse_index(cfg)
    pairs = [[p, int(k)] for p, k in zip(ids, folds)]
    require(split['n'] == len(ids) == 18 and np.bincount(folds).tolist() == split['outer_sizes'] == [7, 6, 5]
            and canonical_sha256(pairs) == split['assignment_sha256'], 'GSE assignment mismatch')
    # public_v1 writes y and folds in the same sorted patient order as gse_index.
    path = base.check(root / 'gse/oof.npz', prior['oof_sha256']['gse'])
    with np.load(path, allow_pickle=False) as archive:
        require(np.array_equal(archive['folds'], folds), 'GSE OOF fold mismatch')
        y = archive['y']
    require(y.shape == (18,) and y.dtype.kind in 'iuf' and np.isin(y, [0, 1]).all()
            and y.sum() == 13, 'invalid GSE train-only R/NR targets')
    return cfg['gse'], allowed, dict(zip(ids, map(int, y))), dict(zip(ids, map(str, folds)))


def load_gse() -> GSEData:
    """Return the original 62 bags in manifest order, without fitting or resampling."""
    cfg, allowed, outcomes, folds = _train_index()
    manifest = read_json(base.check(base.GSE / 'manifest.json', cfg['manifest']))
    rows = [row for row in manifest['bags'] if row['partition'] == 'train']
    require(manifest['status'] == 'passed' and len(rows) == 62
            and {row['patient_key'] for row in rows} == set(allowed)
            and len({row['sample_id'] for row in rows}) == len(rows), 'GSE bag coverage mismatch')

    # Bind each file to its training identity before any bag is opened.
    paths = []
    for row in rows:
        key = row['patient_key']
        patient = allowed[key]
        index = row['bag_index']
        path = base.GSE / row['path']
        require(row['original_record_id'] == patient['record_id'] and row['isolation_key'] == patient['isolation_key']
                and row['input_phase'] == 'baseline' and row['spatial'] is False
                and row['transform'] == 'sourceX_scale_unknown_preserved'
                and row['n_features'] == 54 and 0 < row['n_cells'] <= 128 and 0 <= index < 4
                and path.parent == base.GSE / 'bags' and path.name == f"{key.split('::')[-1]}_bag{index:02d}.npz",
                'GSE bag role, identity or path mismatch')
        paths.append(path)
    require(len(set(paths)) == len(paths), 'duplicate GSE bag path')

    matrices, patients, bags = [], [], []
    seen, axis = set(), None
    for path, row in zip(paths, rows):
        try:
            base.check(path, row['sha256'])
        except (OSError, ValueError):
            raise ValueError('GSE bag integrity failure') from None  # filenames contain patient keys
        with np.load(path, allow_pickle=False) as z:
            x, mask = z['x'], z['feature_mask']
            features, units = z['feature_keys'].tolist(), z['unit_ids'].tolist()
        require(x.shape == (row['n_cells'], 54) and x.dtype.kind == 'f' and np.isfinite(x).all()
                and mask.shape == x.shape and mask.dtype == bool and mask.all()
                and len(features) == len(set(features)) == 54 and (axis is None or axis == features)
                and units == row['unit_ids'] and len(units) == len(set(units)) == len(x)
                and seen.isdisjoint(units), 'GSE matrix, mask, axis or cell mismatch')
        axis = features
        seen.update(units)
        matrices.append(x)
        patients.extend([row['patient_key']] * len(x))
        bags.extend([row['sample_id']] * len(x))
    require(len(seen) == 7482, 'GSE cell coverage mismatch')
    return GSEData(np.vstack(matrices), np.asarray(patients), np.asarray(bags), outcomes, folds)
