"""Read only the frozen Stanford public development run, in its original cell order.

``train_mask`` selects candidate centers, NOT a fold's training set. Intersect it
with the outer training patients before fitting. Keep full fields for context;
``labels`` are targets and ``reference`` is for independent OOF comparison only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bc_model.joint_split import canonical_sha256
from bc_model.task_json import read_json


# Archived aggregate receipt: docs/benchmark_data/stanford_ext_v3.json.
VERIFICATION_SHA256 = '59913d13d2edade5d911b6a4eaa824fe9bcda57c3261317b2abd0e3fce3061e0'
REFERENCE = 'marker_dictionary'


@dataclass(frozen=True, repr=False, eq=False)
class StanfordData:
    x: np.ndarray
    xy: np.ndarray
    labels: np.ndarray
    patients: np.ndarray
    fields: np.ndarray
    cells: np.ndarray
    neighbors: np.ndarray
    permuted: np.ndarray
    folds: dict[str, str]
    train_mask: np.ndarray
    reference: np.ndarray
    seed: int
    linear_C: float


def _locked_inputs(base):
    """Follow one pinned receipt back to both reports, runners, splits and payloads."""
    from bc_model.benchmark_suite import require

    old = base.WORK / 'public_v1'
    ext = base.WORK / 'stanford_ext_v3'
    check = base.check
    receipt = read_json(check(ext / 'verification.json', VERIFICATION_SHA256))
    design = read_json(check(ext / 'design.lock.json', receipt['lock']))
    result = read_json(check(ext / 'results/report.json', receipt['report']))
    require(design == receipt['design'] and result['lock'] == receipt['lock']
            and result['files'] == receipt['files'], 'Stanford extension binding changed')
    check(base.PROJECT / 'tools/stanford_extension.py', design['runner'])
    prior = read_json(check(old / 'verification.json', design['prior']))
    lock = read_json(check(old / 'design.lock.json', prior['lock']))
    report = read_json(check(old / 'stanford/report.json', prior['reports']['stanford']))
    cfg = lock['design']
    require(report['lock'] == prior['lock'] and report['action'] == 'stanford'
            and report['file_sha256']['oof.npz'] == prior['oof_sha256']['stanford']
            and cfg['scope'] == 'public_technical_development_only'
            and cfg['stanford'] == design['cfg']['stanford'] and cfg['seed'] == design['cfg']['seed']
            and design['split'] == prior['splits']['stanford'] == lock['splits']['stanford'],
            'Stanford source protocol changed')
    for name, digest in lock['sources'].items():
        check(base.PROJECT / name, digest)
    source = check(base.STANFORD, lock['pins'][str(base.STANFORD.relative_to(base.ROOT))])

    def payload(root, hashes):
        check(root / 'fit_trace.json', hashes['fit_trace.json'])
        return check(root / 'oof.npz', hashes['oof.npz'])

    public = payload(old / 'stanford', report['file_sha256'])
    reference = payload(ext / 'results', result['files'])
    return source, public, reference, cfg, design['split']


def _assemble(f, public, history, cfg, split, index):
    from bc_model.benchmark_suite import field_graph, groups, require

    ids, folds, patient, field = index
    s = cfg['stanford']
    n = len(patient)
    require(np.array_equal(folds, public['folds']) and np.array_equal(folds, history['folds'])
            and canonical_sha256([[p, int(k)] for p, k in zip(ids, folds)]) == split['assignment_sha256'],
            'frozen patient folds changed')
    require(np.array_equal(patient, public['patient']) and np.array_equal(field, public['fields']),
            'patient or field order changed')
    cells = f['obs/_index'][:]
    require(cells.shape == (n,) and np.array_equal(cells, f['obsm/spatial/_index'][:]),
            'spatial cell keys changed')
    cells = cells.astype(str)
    xy = np.column_stack([f['obsm/spatial/centroid-' + str(j)][:] for j in (0, 1)])
    require(xy.shape == (n, 2) and np.isfinite(xy).all() and np.array_equal(xy, public['xy']),
            'coordinate order changed')
    labels = public['y']
    require(labels.shape == (n,) and labels.dtype.kind in 'iu'
            and np.array_equal(labels, f['obs/' + s['labels'] + '/codes'][:])
            and np.array_equal(np.unique(labels), np.arange(s['n_classes'])), 'annotation order changed')
    names = f['var/_index'].asstr()[:]
    keep = ~np.isin(names, s['excluded_markers'])
    require(len(set(names)) == len(names) == 36 and keep.sum() == 35, 'marker schema changed')
    x = f['X'][:, keep].astype(np.float32)
    require(x.shape == (n, 35) and np.isfinite(x).all(), 'invalid marker matrix')

    selected = public['selected']
    expected = np.zeros(n, dtype=bool)
    rng = np.random.default_rng(cfg['seed'])
    for ix in groups(patient):
        expected[rng.choice(ix, s['train_cells_per_patient'], replace=False)] = True
    require(selected.dtype == bool and np.array_equal(selected, expected), 'frozen training centers changed')

    # The extension has no per-cell key column. Its signed-off byte order comes
    # from the pinned runner writing pred[test] in the verified public row order.
    reference = history[REFERENCE]
    require(reference.shape == (n,) and reference.dtype.kind in 'iu'
            and reference.min() >= 0 and reference.max() < s['n_classes'], 'invalid dictionary OOF')
    edges = public['neighbors']
    k = s['neighbors_per_field']
    require(edges.shape == (2, n, k) and edges.dtype.kind in 'iu', 'invalid frozen graphs')
    rng = np.random.default_rng(cfg['seed'] + 1)
    for ix in groups(field):
        keys = cells[ix]
        require((keys != '').all() and len(np.unique(keys)) == len(ix), 'missing or duplicate field cell key')
        for j, points in enumerate((xy[ix], rng.permutation(xy[ix], axis=0))):
            # Only the first return is directed. The symmetric adjacency is NOT an 8-NN list.
            near, _ = field_graph(points, k)
            require(np.array_equal(edges[j, ix], ix[near]), 'directed field graph changed')

    field_ids, inverse = np.unique(field, return_inverse=True)
    return StanfordData(x=x, xy=xy, labels=labels, patients=np.asarray(ids)[patient],
                        fields=np.asarray(list(map(str, field_ids)))[inverse], cells=cells,
                        neighbors=edges[0], permuted=edges[1], folds=dict(zip(ids, map(str, folds))),
                        train_mask=selected, reference=reference, seed=cfg['seed'], linear_C=s['linear_C'])


def load_stanford() -> StanfordData:
    """No path overrides, clinical loaders, fitting, subsampling of context or writes."""
    import h5py
    if __package__:
        from . import run_public_benchmarks as base
    else:
        import run_public_benchmarks as base

    source, public, reference, cfg, split = _locked_inputs(base)
    with h5py.File(source, 'r') as f, np.load(public, allow_pickle=False) as prior, \
            np.load(reference, allow_pickle=False) as history:
        return _assemble(f, prior, history, cfg, split, base.stanford_index(f, cfg))
