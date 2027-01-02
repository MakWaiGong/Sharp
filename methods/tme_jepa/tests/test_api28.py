"""Operator-side integration test. Reuse the platform's local synthetic exports only."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from scipy import sparse

from methods.tme_jepa.src.adt import fit_api28, predict_api28
from methods.tme_jepa.src.artifacts import digest, encode, source_digest
from methods.tme_jepa.src.config import METHOD, recipe
from tme_lab import Lab

sys.path.insert(0, str(METHOD.parents[1] / 'tests'))
try:
    from test_native_end_to_end import Batch, store
    import test_native_representation as mod
finally:
    sys.path.pop(0)


class Native(unittest.TestCase):
    def test_both_source_batches_fit_predict_and_verify_without_answers(self):
        for fold, held in enumerate(mod.ADT_BATCHES):
            with self.subTest(fold=fold), TemporaryDirectory() as temp:
                b = Batch(Path(temp).resolve(), 'API_28', stages=['train', 'test'], fold=fold)
                fx = mod.RepresentationReads()
                fx.prepared = b.payload / 'prepared/zplatform_v1'
                fx.prepared.mkdir(parents=True)
                fx.x = np.array([[1, 0], [0, 2], [3, 4]], dtype='float32')
                fx.counts_fixture('API_28')
                train = mod.ADT_BATCHES[1-fold]
                folder = fx.prepared / 'training' / f'fold_{fold}'
                folder.mkdir(parents=True)
                def ids(uid):
                    return [uid + ':' + key for key in ('a.1', 'a.2', 'b.3')]
                with h5py.File(folder / f'{train}.protein.h5', 'w') as h:
                    mod.csr(h, sparse.csr_matrix(fx.x[:, ::-1]))
                    h['sample_ids'] = ids(train)
                    h['feature_names'] = ['ADT_p', 'ADT_q']
                b.doc['roster']['units'] = {held: dict(sample_ids=ids(held), feature_names=['ADT_p', 'ADT_q'])}
                b.register()
                b.grant['views'][0]['method'] = 'tme_jepa'
                store(b.operator, b.grant)
                op = Lab(b.operator)
                options = dict(view_id='view1', method='tme_jepa')
                task = op.tasks.open('API_28', project=METHOD.parents[1], **options)
                training = task.load('train', fold=fold)
                cfg = recipe(steps=3)
                net, log = fit_api28(training, cfg)
                self.assertTrue(all(row['paired_adt'] > 0 and row['grad_norm'] > 0 for row in log))
                testing = task.load('test', fold=fold)
                self.assertIsNone(testing['targets'])
                with self.assertRaises(ValueError):
                    fit_api28(testing, cfg)
                for bad in (dict(testing, fold=1-fold), dict(testing, targets=training['targets']),
                            dict(testing, view_sha256='0'*64)):
                    with self.assertRaises(ValueError):
                        predict_api28(net, bad)
                units = predict_api28(net, testing, chunk_size=2)
                self.assertEqual(units[held]['sample_ids'], ids(held))
                payload = dict(units=units, view_sha256=testing['view_sha256'], code_sha256=source_digest(),
                               config_sha256=digest(encode(asdict(cfg))))
                receipt = op.runs.submit_native(**options, run_id='demo', predictions=payload)
                self.assertEqual(receipt['rows'], 3)
                self.assertFalse(receipt['scored'] or receipt['truth_opened'])
                self.assertEqual(receipt, op.runs.verify_native(**options, run_id='demo', expected_sha256=receipt['sha256']))
                self.assertNotIn('truth', json.dumps(units))
