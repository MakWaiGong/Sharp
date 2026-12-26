"""Synthetic, local-only evaluator integration; no training or cohort imports."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import tme_score as bridge


METHODS = ('baseline', 'candidate')


def synthetic():
    # Two fields for the first patient. All fields interleaved in global row order.
    ids = [f'private-key-{i}' for i in range(4)]
    folds = {p: str(i % 2) for i, p in enumerate(ids)}
    patients = np.tile(ids + [ids[0]], 9)
    fields = np.tile(['a', 'b', 'c', 'd', 'e'], 9)
    cells = np.repeat([f'cell-{i}' for i in range(9)], 5)
    edges = np.array([[j for j in range(i % 5, 45, 5) if j != i] for i in range(45)])
    stanford = SimpleNamespace(patients=patients, fields=fields, cells=cells, neighbors=edges,
                               labels=np.repeat(np.arange(9) % 7, 5), folds=folds)
    gse = SimpleNamespace(patients=np.repeat(ids, 2), bags=np.repeat(list('abcd'), 2),
                          outcomes=dict(zip(ids, [1, 0, 0, 1])), folds=folds)
    return stanford, gse


def records(data, path):
    result = {}
    for i, name in enumerate(METHODS):
        if hasattr(data, 'labels'):
            predictions = data.labels.copy() if i else (data.labels + 1) % 7
        else:
            predictions = {p: np.float32(.1 + .8 * y if i else .5) for p, y in data.outcomes.items()}
        result[name] = dict(predictions=predictions, code_sha256='a' * 64, config_sha256='b' * 64,
                            states={'0': path, '1': hashlib.sha256(b'state 1').hexdigest()},
                            train_patients={k: [p for p, v in data.folds.items() if v != k] for k in ('0', '1')})
    return result


class TestBridge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()
        self.archive = self.out / 'fold-0.bin'
        self.archive.write_bytes(b'state 0')
        self.stanford, self.gse = synthetic()

    def test_spatial_freeze_score_replay(self):
        data = self.stanford
        locks = bridge.prepare_stanford(self.out, data, METHODS, METHODS[0])
        reports = bridge.score_stanford(self.out, data, records(data, self.archive), locks)
        self.assertEqual(set(reports), {'patient_macro_f1', 'field_patient_jsd'})
        for metric, report in reports.items():
            self.assertEqual(report['design_sha256'], locks[metric])
            self.assertTrue(report['predictions_pinned'] and report['declared_folds_checked'])
            self.assertFalse(report['training_provenance_verified'])
            self.assertEqual(report['n_eligible'], 4)
            candidate = report['rows'][1]
            self.assertEqual(candidate['score'], float(metric == 'patient_macro_f1'))
            self.assertGreater(candidate['improvement'], 0)
            self.assertEqual(candidate['aux']['fields'], 5)
            self.assertEqual(candidate['aux']['cells'], 45)
            self.assertNotIn('private-key-', json.dumps(report))
            path = self.out / metric / 'submission-001.json'
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), report['prediction_sha256']['candidate'])
            entry = json.loads(path.read_bytes())
            self.assertNotIn('target', entry['predictions'][0])
            self.assertNotIn('neighbors', entry['predictions'][0]['value'][0])
            self.assertEqual(entry['trace']['folds'][0]['state_sha256'], hashlib.sha256(b'state 0').hexdigest())
        before = {p: p.stat().st_mtime_ns for p in self.out.rglob('*')}
        self.assertEqual(bridge.replay(self.out, json.loads(json.dumps(reports))), reports)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.out.rglob('*')})
        with self.assertRaises(FileExistsError):
            bridge.prepare_stanford(self.out, data, METHODS, METHODS[0])

    def test_response_integrity(self):
        data = self.gse
        locks = bridge.prepare_gse(self.out, data, METHODS, METHODS[0], budget='fixed baseline')
        reports = bridge.score_gse(self.out, data, records(data, self.archive), locks)
        self.assertEqual(bridge.replay(self.out, reports), reports)
        result = reports['log_loss']
        self.assertEqual(result['protocol']['endpoint'], 'GSE246613_source_R_NR')
        self.assertEqual(result['rows'][1]['aux']['auroc'], 1.)
        self.assertNotIn('private-key-', json.dumps(result))
        root = self.out / 'log_loss'
        for file in ('plan.json', 'roster.json', 'submission-000.json', 'receipt.json', 'report.json'):
            path = root / file
            original = path.read_bytes()
            path.write_bytes(b'{}' if file in ('receipt.json', 'report.json') else original + b' ')
            with self.subTest(file=file), self.assertRaises(ValueError):
                bridge.replay(self.out, reports)
            path.write_bytes(original)

    def test_training_and_prediction_contract(self):
        data = self.gse
        locks = bridge.prepare_gse(self.out, data, METHODS, METHODS[0])
        for mistake in ('leak', 'state', 'missing', 'probability', 'config', 'source'):
            runs = records(data, self.archive)
            first = runs[METHODS[0]]
            patient = next(iter(data.folds))
            if mistake == 'leak':
                first['train_patients']['0'].append(patient)
            elif mistake == 'state':
                first['states'].pop('1')
            elif mistake == 'missing':
                first['predictions'].pop(patient)
            elif mistake == 'probability':
                first['predictions'][patient] = 1.1
            elif mistake == 'config':
                first['config_sha256'] = 'not-a-digest'
            else:
                first['states']['0'] = self.out / 'Neo_TRIP' / 'missing'
            with self.subTest(mistake=mistake), self.assertRaises((ValueError, PermissionError)) as caught:
                bridge.score_gse(self.out, data, runs, locks)
            self.assertNotIn('private-key-', str(caught.exception))
            self.assertFalse((self.out / 'log_loss' / 'submission-000.json').exists())

    def test_cell_order_binding_and_cross_field_graph(self):
        data = self.stanford
        locks = bridge.prepare_stanford(self.out, data, METHODS, METHODS[0])
        data.cells = data.cells[::-1]
        with self.assertRaises(ValueError):
            bridge.score_stanford(self.out, data, records(data, self.archive), locks)
        data.neighbors[0, 0] = 1
        with self.assertRaises(ValueError):
            bridge.prepare_stanford(self.out / 'invalid', data, METHODS, METHODS[0])

    def test_restricted_before_reading_input(self):
        for source in ('ＴＯＮＩＣ', 'Neo_TRIP', 'hospital_tnbc_40', 'sealed'):
            with self.subTest(source=source), self.assertRaises(PermissionError):
                bridge.prepare_gse(self.out, SimpleNamespace(source=source), METHODS, METHODS[0])
        with self.assertRaises(PermissionError):
            bridge.prepare_gse(self.out / 'holdout', self.gse, METHODS, METHODS[0])


if __name__ == '__main__':
    unittest.main()
