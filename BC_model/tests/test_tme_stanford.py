"""Synthetic, in-memory Stanford adapter tests; no patient files or model fits."""
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from bc_model.benchmark_suite import hash_folds
from bc_model.joint_split import canonical_sha256

with patch('sys.path', [str(Path(__file__).resolve().parents[1] / 'tools'), *sys.path]):
    import tme_stanford as adapter


class StanfordInputTests(unittest.TestCase):
    def setUp(self):
        # Noncontiguous rows, two fields per patient, cell names local to a field.
        seed = 93
        self.cfg = dict(seed=seed, stanford=dict(n_classes=7, labels='cluster', linear_C=.1,
                        excluded_markers=['m4'], train_cells_per_patient=6, neighbors_per_field=8))
        field = np.tile(np.arange(10), 12)
        patient = field // 2
        n = len(field)
        ids = [f'group-{i}' for i in range(5)]
        folds = hash_folds(ids, 5, seed)
        self.index = ids, folds, patient, field
        self.split = dict(assignment_sha256=canonical_sha256([[p, int(k)] for p, k in zip(ids, folds)]))
        cells = np.repeat(np.arange(12), 10).astype('S')
        xy = np.random.default_rng(41).normal(size=(n, 2))
        y = np.arange(n) % 7
        self.f = h5py.File(BytesIO(), 'w')
        self.addCleanup(self.f.close)
        self.f['obs/_index'] = cells
        self.f['obsm/spatial/_index'] = cells
        self.f['obsm/spatial/centroid-0'] = xy[:, 0]
        self.f['obsm/spatial/centroid-1'] = xy[:, 1]
        self.f['obs/cluster/codes'] = y
        self.f['var/_index'] = np.array([f'm{i}' for i in range(36)], dtype='S')
        self.f['X'] = np.arange(n * 36, dtype=np.float32).reshape(n, 36)

        rng = np.random.default_rng(seed)
        selected = np.zeros(n, dtype=bool)
        for k in range(5):
            selected[rng.choice(np.flatnonzero(patient == k), 6, replace=False)] = True
        graph = np.empty((2, n, 8), dtype=np.int32)
        rng = np.random.default_rng(seed + 1)
        for k in range(10):
            ix = np.flatnonzero(field == k)
            for j, points in enumerate((xy[ix], rng.permutation(xy[ix]))):
                dist = np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
                graph[j, ix] = ix[np.argsort(dist, axis=1)[:, 1:9]]
        self.public = dict(folds=folds.copy(), patient=patient.copy(), fields=field.copy(),
                           xy=xy, selected=selected, y=y, neighbors=graph)
        self.history = dict(folds=folds.copy(), marker_dictionary=(y + 1) % 7)

    def assemble(self):
        return adapter._assemble(self.f, self.public, self.history, self.cfg, self.split, self.index)

    def test_full_fields_global_directed_edges_and_outer_training_centers(self):
        data = self.assemble()
        ids, folds, patient, field = self.index
        np.testing.assert_array_equal(data.x, np.delete(self.f['X'][:], 4, axis=1))
        self.assertEqual(data.x.dtype, np.float32)
        np.testing.assert_array_equal(data.cells, self.f['obs/_index'][:].astype(str))
        np.testing.assert_array_equal(data.fields, field.astype(str))
        np.testing.assert_array_equal(data.patients, np.asarray(ids)[patient])
        np.testing.assert_array_equal(data.reference, self.history['marker_dictionary'])
        np.testing.assert_array_equal(data.labels, self.public['y'])
        np.testing.assert_array_equal(data.neighbors, self.public['neighbors'][0])
        np.testing.assert_array_equal(data.permuted, self.public['neighbors'][1])
        self.assertFalse(np.array_equal(data.neighbors, data.permuted))
        self.assertTrue((~data.train_mask[data.neighbors[data.train_mask]]).any())
        for k in range(5):
            held = np.array([data.folds[p] == str(k) for p in data.patients])
            np.testing.assert_array_equal(held, folds[patient] == k)
            self.assertEqual(held.sum(), 24)
            self.assertEqual((data.train_mask & ~held).sum(), 24)
            self.assertTrue(held[data.neighbors[held]].all() and held[data.permuted[held]].all())

    def test_reject_misaligned_keys_including_duplicate_within_field(self):
        self.f['obs/_index'][0] = b'1'
        with self.assertRaisesRegex(ValueError, 'spatial cell keys'):
            self.assemble()
        self.f['obsm/spatial/_index'][0] = b'1'
        with self.assertRaisesRegex(ValueError, 'duplicate field cell key'):
            self.assemble()

    def test_reject_changed_folds_rows_or_centers_even_at_same_counts(self):
        for key in ('folds', 'patient', 'fields', 'xy', 'selected', 'y'):
            with self.subTest(key=key), patch.dict(self.public, {key: np.roll(self.public[key], 2, axis=0)}):
                with self.assertRaises(ValueError):
                    self.assemble()
        with patch.dict(self.split, assignment_sha256='changed'), self.assertRaisesRegex(ValueError, 'folds'):
            self.assemble()

    def test_reject_wrong_graph_or_invalid_oof(self):
        for j in (0, 1):
            graph = self.public['neighbors'].copy()
            graph[j, 0, 0] = 0
            with patch.dict(self.public, neighbors=graph), self.assertRaisesRegex(ValueError, 'directed'):
                self.assemble()
        with patch.dict(self.history, folds=np.roll(self.history['folds'], 1)), self.assertRaises(ValueError):
            self.assemble()
        ref = self.history['marker_dictionary']
        for invalid in (ref[:-1], ref.astype(float), ref + 1):
            with patch.dict(self.history, marker_dictionary=invalid), self.assertRaisesRegex(ValueError, 'OOF'):
                self.assemble()


class StanfordBindingTests(unittest.TestCase):
    def test_receipt_must_bind_both_oof_files_not_just_folds_and_shapes(self):
        root = Path('synthetic')
        base = SimpleNamespace(WORK=root, PROJECT=root, STANFORD=root / 'input', ROOT=root)
        cfg = dict(seed=1, scope='public_technical_development_only', stanford={})
        design = dict(prior='first', cfg=cfg, split={}, runner='runner')
        hashes = {'oof.npz': 'dictionary', 'fit_trace.json': 'dictionary-trace'}
        docs = {
            adapter.VERIFICATION_SHA256: dict(design=design, files=hashes, lock='ext', report='result'),
            'ext': design,
            'result': dict(lock='ext', files=hashes),
            'first': dict(lock='v1', reports=dict(stanford='report'), splits=dict(stanford={}),
                          oof_sha256=dict(stanford='public')),
            'v1': dict(design=cfg, splits=dict(stanford={}), sources={}, pins={'input': 'source'}),
            'report': dict(lock='v1', action='stanford',
                           file_sha256={'oof.npz': 'public', 'fit_trace.json': 'public-trace'}),
        }
        payloads = {root / 'public_v1/stanford/oof.npz': 'public',
                    root / 'stanford_ext_v3/results/oof.npz': 'dictionary'}

        def check(path, digest):
            if path in payloads and payloads[path] != digest:
                raise ValueError('changed OOF bytes')
            return docs.get(digest, path)

        base.check = check
        with patch.object(adapter, 'read_json', lambda value: value):
            self.assertEqual(adapter._locked_inputs(base)[1:3], tuple(payloads))
            for path in payloads:
                with patch.dict(payloads, {path: 'reordered'}), self.assertRaisesRegex(ValueError, 'OOF bytes'):
                    adapter._locked_inputs(base)
