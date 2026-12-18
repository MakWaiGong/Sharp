import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig
from bc_model import staig_snapshot as snap


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reg = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B'], 'ref-v1')
        self.cfg = ModelConfig(n_features=self.reg.n_features, feature_registry_sha256=self.reg.sha256)
        records = []
        for split in ('train', 'validation', 'test'):
            path = self.root / (split + '.npz')
            np.savez(path, x=np.array([[1., 2.]], dtype=np.float32),
                     feature_keys=np.array(['RNA:A', 'RNA:B']), feature_mask=np.array([True, True]))
            records.append({'patient_id': 'p-' + split, 'sample_id': 's-' + split, 'split': split,
                            'endpoint_id': 0, 'baseline': {'path': path.name, 'unit': 'cell',
                            'input_phase': 'baseline', 'provenance': {'input_layer': 'counts',
                            'audited_by': 'researcher', 'evidence': 'audit-record-1',
                            'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}})
        self.manifest = self.root / 'input.json'
        self.manifest.write_text(json.dumps({'records': records}), encoding='utf-8')

    def change(self, fn):
        data = json.loads(self.manifest.read_text())
        fn(data)
        self.manifest.write_text(json.dumps(data))

    def create(self, name='out'):
        return snap.create_snapshot(self.manifest, self.root / name, self.reg, self.cfg)

    def test_identity_real_loader_and_heldout_not_opened(self):
        (self.root / 'test.npz').unlink()
        real_open = snap.os.open
        def checked(path, *args, **kwargs):
            self.assertNotEqual(str(path), 'test.npz')
            return real_open(path, *args, **kwargs)
        with patch.object(snap.os, 'open', checked):
            out = self.create()
            result = snap.load_snapshot(out, self.reg, self.cfg, split='train')
            self.assertEqual(result[0].sample_id, 's-train')
            self.assertEqual(result[0].baseline.metadata['input_provenance']['input_layer'], 'counts')
            self.assertEqual(result[0].baseline.metadata['staig_input_layer'], 'counts')
            self.assertEqual(result[0].baseline.metadata['staig_input_layer_provenance'], 'caller-declared; not authenticated')
            self.assertEqual(result[0].baseline.x.tolist(), [[1., 2.]])
            validation = snap.load_snapshot(out, self.reg, self.cfg, split='validation')
            self.assertEqual(len(validation), 1)
            self.assertEqual(validation[0].baseline.metadata['staig_input_layer'], 'counts')
        self.assertEqual((out / 'baseline-00000.npz').read_bytes(), (self.root / 'train.npz').read_bytes())
        original = json.loads(self.manifest.read_text())
        derived = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(derived['records'][2], original['records'][2])
        self.assertEqual(derived['records'][0]['baseline']['path'], 'baseline-00000.npz')
        with self.assertRaises(ValueError):
            snap.load_snapshot(out, self.reg, self.cfg, split='test')
        with self.assertRaises(FileExistsError):
            self.create()

    def test_invalid_declarations(self):
        original = self.manifest.read_text()
        mutations = [
            lambda d: d['records'][0]['baseline']['provenance'].update(source_sha256='0' * 64),
            lambda d: d['records'][0]['baseline']['provenance'].pop('evidence'),
            lambda d: d['records'][1]['baseline'].update(path='train.npz'),
            lambda d: d['records'][0]['baseline'].update(path='../train.npz'),
            lambda d: d['records'][2].update(survival={'endpoint': 'x', 'time': 1, 'event': 1}),
            lambda d: d['records'][0].update(mystery='bad'),
            lambda d: d['records'][0]['baseline']['provenance'].update(automatic_training_allowed=False),
            lambda d: d['records'][2]['baseline'].update(path='train.npz'),
        ]
        for i, mutation in enumerate(mutations):
            with self.subTest(case=i):
                self.manifest.write_text(original)
                self.change(mutation)
                with self.assertRaises((ValueError, OSError)):
                    self.create('bad' + str(i))
        self.manifest.write_text(original)
        (self.root / 'train.npz').unlink()
        with self.assertRaises(OSError):
            self.create('missing')

    def test_duplicate_json_and_nonfinite(self):
        original = self.manifest.read_text()
        for i, text in enumerate((original[:-1] + ', "records": []}', '{"records": [], "x": NaN}')):
            self.manifest.write_text(text)
            with self.assertRaises(ValueError):
                self.create('json' + str(i))

    def test_symlinks_and_hardlinks(self):
        os.link(self.root / 'train.npz', self.root / 'alias.npz')
        with self.assertRaisesRegex(ValueError, 'hard links'):
            self.create('hardlink')
        (self.root / 'alias.npz').unlink()
        (self.root / 'link').symlink_to(self.root, target_is_directory=True)
        self.change(lambda d: d['records'][0]['baseline'].update(path='link/train.npz'))
        with self.assertRaises(OSError):
            self.create('symlink-dir')
        self.change(lambda d: d['records'][0]['baseline'].update(path='train.npz'))
        (self.root / 'train.npz').rename(self.root / 'actual.npz')
        (self.root / 'train.npz').symlink_to('actual.npz')
        with self.assertRaises(OSError):
            self.create('symlink-file')

    def test_changed_source_during_copy(self):
        orig = snap.os.read
        changed = []
        def mutate(fd, count):
            data = orig(fd, count)
            if data and not changed and len(data) > 100 and data[:2] == b'PK':
                changed.append(True)
                with (self.root / 'train.npz').open('ab') as f:
                    f.write(b'changed')
            return data
        with patch.object(snap.os, 'read', mutate):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.create()
        self.assertTrue(changed)

    def test_snapshot_tamper(self):
        out = self.create()
        with (out / 'baseline-00000.npz').open('ab') as f:
            f.write(b'tamper')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            snap.load_snapshot(out, self.reg, self.cfg, split='train')


if __name__ == '__main__':
    unittest.main()
