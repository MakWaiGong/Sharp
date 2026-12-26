"""Synthetic, offline replay of the public_v1 GSE input boundary."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bc_model.joint_split import canonical_sha256

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'tools'), *sys.path]):
    import tme_gse as gse


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, obj):
    path.write_text(json.dumps(obj), encoding='utf8')
    return digest(path)


class TestGSE(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name).resolve()
        self.source, self.run = work / 'synthetic', work / 'public_v1'
        (self.source / 'bags').mkdir(parents=True)
        (self.run / 'gse').mkdir(parents=True)
        roots = patch.multiple(gse.base, WORK=work, GSE=self.source)
        roots.start()
        self.addCleanup(roots.stop)

        self.ids = [f'mock::p{i:02d}' for i in range(18)]
        records = [dict(patient_key=f'mock::p{i:02d}', record_id=f'r{i}', isolation_key=f'g{i}',
                        partition='train' if i < 18 else 'validation') for i in range(22)]
        self.k = np.repeat([0, 1, 2], [7, 6, 5])
        self.y = (np.arange(18) % 4 != 0).astype(int)
        self.split = dict(n=18, outer_sizes=[7, 6, 5], assignment_sha256=canonical_sha256(
            [[p, int(k)] for p, k in zip(self.ids, self.k)]))
        inner = [dict(fit_patient_keys=[p for p, f in zip(self.ids, self.k) if f != k],
                      inner_validation_patient_keys=[p for p, f in zip(self.ids, self.k) if f == k])
                 for k in range(3)]
        self.index = dict(endpoint='GSE246613_source_R_NR', positive_class='R',
                          records=records[::-1], inner_folds=inner)
        self.rows = []
        axis = [f'RNA:JOINT_SYMBOL_V1:g{i}' for i in range(54)]
        # 8 patients with four bags, 10 with three; keep short final bags.
        for i in reversed(range(18)):
            count = 4 if i < 8 else 3
            for j in range(count):
                n = 128 if j < count - 1 else (102 if i < 4 else 103)
                units = [f'u{i}_{j}_{c}' for c in range(n)]
                rel = f'bags/p{i:02d}_bag{j:02d}.npz'
                x = np.full((n, 54), i * 10 + j, np.float32)
                np.savez(self.source / rel, x=x, feature_mask=np.ones(x.shape, bool),
                         feature_keys=axis, unit_ids=units)
                self.rows.append(dict(patient_key=self.ids[i], original_record_id=f'r{i}', isolation_key=f'g{i}',
                                      partition='train', sample_id=f'b{i}_{j}', bag_index=j, n_cells=n,
                                      n_features=54, input_phase='baseline', spatial=False, unit_ids=units,
                                      transform='sourceX_scale_unknown_preserved', path=rel,
                                      sha256=digest(self.source / rel)))
        # Intentionally no validation NPZ, mixed label file or model predictions.
        self.rows.extend(dict(partition='validation', patient_key=r['patient_key']) for r in records[18:])
        self.oof = self.run / 'gse/oof.npz'
        np.savez(self.oof, folds=self.k, y=self.y)

    def pin(self):
        cfg = dict(endpoint='GSE246613_source_R_NR', development_only='train_18_fixed_3fold',
                   development_split_index=put(self.source / 'development_split_index.json', self.index),
                   manifest=put(self.source / 'manifest.json', dict(status='passed', bags=self.rows)))
        scope = 'public_technical_development_only'
        splits = {'gse': self.split}
        lock = put(self.run / 'design.lock.json', dict(design=dict(scope=scope, gse=cfg), splits=splits))
        prior = put(self.run / 'verification.json', dict(scope=scope, splits=splits, lock=lock,
                                                         oof_sha256={'gse': digest(self.oof)}))
        pin = patch.object(gse, 'PRIOR', prior)
        pin.start()
        self.addCleanup(pin.stop)

    def test_exact_train_cells_groups_and_labels(self):
        self.pin()
        with patch.object(gse.base, 'check', wraps=gse.base.check) as checked:
            d = gse.load_gse()
        opened = [c.args[0] for c in checked.call_args_list if c.args[0].suffix == '.npz']
        self.assertEqual(opened, [self.oof] + [self.source / r['path'] for r in self.rows[:62]])
        self.assertEqual(d.outcomes, dict(zip(self.ids, self.y.tolist())))
        self.assertEqual(d.folds, dict(zip(self.ids, map(str, self.k))))
        self.assertEqual(d.x.shape, (7482, 54))
        self.assertEqual(len(set(d.bags)), 62)
        offset = 0
        for r in self.rows[:62]:
            s = slice(offset, offset + r['n_cells'])
            self.assertTrue(np.all(d.patients[s] == r['patient_key']))
            self.assertTrue(np.all(d.bags[s] == r['sample_id']))
            self.assertTrue(np.all(d.x[s] == self.ids.index(r['patient_key']) * 10 + r['bag_index']))
            offset = s.stop

    def test_assignment_digest_mismatch(self):
        self.split['assignment_sha256'] = '0' * 64
        self.pin()
        with self.assertRaisesRegex(ValueError, 'assignment'):
            gse.load_gse()

    def test_wrong_oof_order(self):
        np.savez(self.oof, folds=np.roll(self.k, 1), y=self.y)
        self.pin()
        with self.assertRaisesRegex(ValueError, 'OOF fold'):
            gse.load_gse()

    def test_validation_path_rejected_before_bags(self):
        self.rows[61]['path'] = 'bags/p18_bag00.npz'
        self.pin()
        with patch.object(np, 'load', wraps=np.load) as opened, self.assertRaisesRegex(ValueError, 'path mismatch'):
            gse.load_gse()
        opened.assert_called_once_with(self.oof, allow_pickle=False)

    def test_tampered_bag(self):
        self.pin()
        (self.source / self.rows[0]['path']).write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError, 'bag integrity'):
            gse.load_gse()

    def test_reused_cell_with_valid_hash(self):
        row = self.rows[1]
        path = self.source / row['path']
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        arrays['unit_ids'][0] = row['unit_ids'][0] = self.rows[0]['unit_ids'][0]
        np.savez(path, **arrays)
        row['sha256'] = digest(path)
        self.pin()
        with self.assertRaisesRegex(ValueError, 'cell mismatch'):
            gse.load_gse()
