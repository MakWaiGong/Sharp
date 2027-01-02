"""Custodian acceptance tests. Every input, receipt and answer is synthetic."""
from copy import deepcopy
import csv
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from evaluation import scalar
from tme_lab import Lab
import test_local_api as fixtures


ROOT = Path(__file__).resolve().parents[1]
BATCH = 'demo_v1'
TARGETS = (2, 5, 4, 0, 10)
PREDICTIONS = ((1, 7, 8, 0, 12), (2, 4, 5, 3, 10))


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        c = self.c = fixtures.LocalAPI()
        self.addCleanup(c.doCleanups)
        c.setUp()
        c.spec['failure_rule'] = 'require_complete'
        c.bind()
        roster = [dict(patient=f'private_{i}', fold='a' if i < 2 else 'b') for i in range(5)]
        rows = [dict(row, features={'J0': i, 'H0': None}) for i, row in enumerate(roster)]
        self.vault = c.tmp/'custody'/BATCH
        self.config = c.tmp/'evaluator.yaml'
        self.truth = dict(schema=1, batch_id=BATCH, protocol_sha256=c.obj['protocol_sha256'],
                          rows=[dict(row, value=v) for row, v in zip(roster, TARGETS)][::-1])
        self.plan = dict(schema=1, batch_id=BATCH, purpose='synthetic', dataset_id=c.opts['dataset_id'],
                         version=c.version, task=c.opts['task'], split_version=c.spec['split_version'],
                         protocol_sha256=c.obj['protocol_sha256'], catalog_sha256=c.cfg['catalog_sha256'],
                         truth_sha256=fixtures.dump(self.vault/'truth.json', self.truth), roster=roster, runs=[])
        self.cfg = dict(role='evaluator_v1', evaluation_root=str(self.vault.parent), run_root=str(c.runs),
                        view_root=str(c.data/'targets'), benchmark_root=c.cfg['benchmark_root'], receipts=[])
        self.views = []
        c.cfg['views'] = []
        for i in range(len(PREDICTIONS)):
            method = f'method_{i}'
            self.views.append(c.path.parent.parent/method/'inputs.json')
            view_hash = fixtures.dump(self.views[-1], dict(c.obj, method=method, rows=rows))
            c.cfg['views'].append(dict(c.opts, method=method, sha256=view_hash))
            self.plan['runs'].append(dict(run_id=f'run_{i}', method=method, view_sha256=view_hash,
                                          code_sha256=fixtures.digest(method.encode()), config_sha256='2'*64))
        fixtures.dump(c.config, c.cfg)
        self.pin_plan()
        # Only submit after pinning the planned scope; receipts are a separate handoff.
        for spec, predictions in zip(self.plan['runs'], PREDICTIONS, strict=True):
            args = dict(c.opts, method=spec['method'], run_id=spec['run_id'])
            pred = {k: spec[k] for k in ('view_sha256', 'code_sha256', 'config_sha256')}
            pred['rows'] = [dict(row, value=value, reason=None) for row, value in zip(roster, predictions)]
            receipt = c.lab.runs.submit(**args, predictions=pred)
            assert not receipt['scored']
            self.cfg['receipts'].append(dict(batch_id=BATCH, run_id=spec['run_id'], sha256=receipt['sha256']))
        self.write_config()
        self.lab = Lab(config=self.config)
        self.last = c.runs/'run_1/submission.json'

    def write_config(self):
        fixtures.dump(self.config, self.cfg)

    def pin_plan(self):
        digest = fixtures.dump(self.vault/'plan.json', self.plan)
        self.cfg['evaluations'] = [dict(batch_id=BATCH, sha256=digest)]
        self.write_config()

    def replace_last(self, doc):
        self.cfg['receipts'][-1]['sha256'] = fixtures.dump(self.last, doc)
        self.write_config()

    def cli(self, *args, ok=True):
        cmd = [sys.executable, '-B', '-m', 'tme_lab', '--config', str(self.config), *args]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0 if ok else 2, p.stderr)
        self.assertEqual(p.stderr if ok else p.stdout, '')
        self.assertNotIn('private_', p.stdout + p.stderr)
        self.assertNotIn(str(self.c.tmp), p.stdout + p.stderr)
        return p.stdout if ok else json.loads(p.stderr)

    def before_truth(self, operation=None):
        with patch.object(scalar, '_load_truth', side_effect=AssertionError('early truth read')) as opener:
            with self.assertRaises((ValueError, OSError)):
                (operation or self.lab.evaluation.score)(BATCH)
            opener.assert_not_called()

    def test_same_rows_do_not_make_method_views_or_receipts_interchangeable(self):
        c = self.c
        a, b = self.plan['runs']
        opts_a, opts_b = (dict(c.opts, method=run['method']) for run in (a, b))
        view_a, view_b = (c.lab.tasks.inputs(**opts) for opts in (opts_a, opts_b))
        self.assertEqual(view_a['rows'], view_b['rows'])
        self.assertNotEqual(view_a['view_sha256'], view_b['view_sha256'])
        pred = {k: a[k] for k in ('view_sha256', 'code_sha256', 'config_sha256')}
        pred['rows'] = [dict(row, value=v, reason=None)
                        for row, v in zip(self.plan['roster'], PREDICTIONS[0], strict=True)]
        with self.assertRaisesRegex(ValueError, 'different input'):
            c.lab.runs.submit(**opts_b, run_id='swapped', predictions=pred)
        self.assertFalse((c.runs/'swapped').exists())
        receipt_a, receipt_b = self.cfg['receipts']
        checked = c.lab.runs.verify(**opts_b, run_id=b['run_id'], expected_sha256=receipt_b['sha256'])
        self.assertFalse(checked['scored'])
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            c.lab.runs.verify(**opts_b, run_id=b['run_id'], expected_sha256=receipt_a['sha256'])

    def test_full_coverage_and_independent_decimal_oracle(self):
        with patch.object(scalar, '_load_truth', wraps=scalar._load_truth) as opener:
            result = self.lab.evaluation.score(BATCH)
            opener.assert_called_once()
        self.assertEqual((result['n_patients'], result['n_runs'], result['n_scored']), (5, 2, 10))
        self.assertEqual(result['purpose'], 'synthetic')
        self.assertFalse(result['rankable'])
        self.assertNotIn('private_', json.dumps(result))
        for run, pred in zip(result['runs'], PREDICTIONS, strict=True):
            self.assertEqual([r['fold'] for r in run['folds']], ['a','b'])
            for block, indices in zip([run, *run['folds']], [range(5),range(2),range(2,5)], strict=True):
                expected = sum(abs(Decimal(pred[i])-Decimal(TARGETS[i])) for i in indices) / len(indices)
                self.assertEqual(block['n'], len(indices))
                self.assertAlmostEqual(block['mae'], float(expected), places=14)

    def test_preflight_succeeds_with_unreadable_answers_and_does_not_bypass_recheck(self):
        # Leave the sealed answer digest unchanged. A scorer would fail on these bytes.
        target = self.vault/'truth.json'
        target.write_bytes(b'not a truth export')
        with patch.object(scalar, '_load_truth', side_effect=AssertionError('read during preflight')):
            pre = self.lab.evaluation.check_batch(BATCH)
        self.assertEqual(json.loads(self.cli('check-batch', BATCH)), pre)
        self.assertFalse(pre['truth_opened'] or pre['scored'] or pre['rankable'])
        self.assertEqual((pre['n_patients'],pre['n_runs'],pre['n_predictions']), (5,2,10))
        self.assertNotIn('mae', pre)
        self.last.write_bytes(b'changed after preflight')
        self.before_truth()
        self.assertIn('error', self.cli('check-batch', BATCH, ok=False))

    def test_cli_tsv_and_replay_are_read_only(self):
        def tree():
            return {p: fixtures.digest(p.read_bytes()) for p in self.c.tmp.rglob('*') if p.is_file()}
        before = tree()
        doc = json.loads(self.cli('score', BATCH))
        self.assertEqual(doc, self.lab.evaluation.score(BATCH))
        rows = list(csv.DictReader(io.StringIO(self.cli('score', BATCH, '--format', 'tsv')), delimiter='\t'))
        self.assertEqual(len(rows), 6)
        self.assertEqual([float(x['mae']) for x in rows if x['scope'] == 'overall'], [1.8, 1.0])
        self.assertEqual(sum(int(x['n']) for x in rows if x['scope']=='fold'), doc['n_scored'])
        self.assertEqual({r['report_sha256'] for r in rows}, {doc['report_sha256']})
        self.assertTrue(json.loads(self.cli('replay', BATCH, '--expected-sha256', doc['report_sha256']))['matched'])
        self.assertIn('error', self.cli('replay', BATCH, '--expected-sha256', '0'*64, ok=False))
        self.assertEqual(tree(), before)

    def test_model_default_unapproved_or_revoked_config_never_reads_truth(self):
        self.before_truth(self.c.lab.evaluation.score)
        with patch.dict(os.environ, {'TME_LAB_CONFIG': str(self.config)}):
            self.before_truth(Lab().evaluation.score)
        self.lab.evaluation.score(BATCH)
        for changes in ({'evaluations': []}, {'role': 'model'}, {'organization_seal_sha256': '0'*64},
                        {'receipts': []}, {'receipts': self.cfg['receipts'][:1]},
                        {'receipts': self.cfg['receipts']*2}, {'view_root': self.cfg['run_root']}):
            with self.subTest(fields=tuple(changes)):
                fixtures.dump(self.config, {**self.cfg, **changes})
                self.before_truth()

    def test_incomplete_or_bad_last_run_blocks_entire_batch(self):
        original = json.loads(self.last.read_bytes())
        rows = original['predictions']
        for change in [dict(predictions=rows[:-1]), dict(predictions=rows[::-1]), dict(predictions=rows+[rows[0]]),
                       dict(predictions=[rows[1], *rows[1:]]), dict(code_sha256='0'*64), dict(config_sha256='0'*64),
                       dict(method='other'), dict(catalog_sha256='0'*64), dict(split_version='changed'),
                       dict(schema=True), dict(truth=1), dict(protocol_sha256='f'*64)]:
            self.replace_last({**original, **change})
            self.before_truth()
        for row in [dict(fold='wrong'), dict(value=None, reason='failed'), dict(value=True), dict(value=2**54),
                    dict(value=float('inf')), dict(value=float('nan')), dict(reason='private_reason')]:
            self.replace_last(dict(original, predictions=[dict(rows[0], **row), *rows[1:]]))
            self.before_truth()
        self.assertIn('error', self.cli('score', BATCH, '--format', 'tsv', ok=False))

    def test_pins_checked_before_parsing_or_truth(self):
        for path in [self.vault/'plan.json', self.last, self.views[-1], self.c.protocol]:
            raw = path.read_bytes()
            path.write_bytes(raw+b' ')
            self.before_truth()
            path.write_bytes(raw)
        self.last.write_bytes(b'{"schema":1,"schema":1}')
        self.cfg['receipts'][-1]['sha256'] = fixtures.digest(self.last.read_bytes())
        self.write_config()
        self.before_truth()

    def test_frozen_plan_rejects_changed_membership_and_scope(self):
        original = deepcopy(self.plan)
        for mutation in [dict(roster=original['roster'][:1]), dict(roster=original['roster'][::-1]),
                         dict(roster=original['roster']*2), dict(runs=original['runs']*2), dict(runs=[]),
                         dict(batch_id='../x'), dict(purpose='ranking'), dict(task='../x'),
                         dict(version='other'), dict(split_version='other'), dict(protocol_sha256='f'*64)]:
            self.plan = {**original, **mutation}
            self.pin_plan()
            self.before_truth()

    def test_even_resealed_different_inputs_are_not_comparable(self):
        doc = json.loads(self.views[-1].read_bytes())
        doc['rows'][0]['features']['H0'] = 0
        digest = fixtures.dump(self.views[-1], doc)
        self.plan['runs'][-1]['view_sha256'] = digest
        self.pin_plan()
        self.replace_last(dict(json.loads(self.last.read_bytes()), view_sha256=digest))
        with patch.object(scalar, '_load_truth', side_effect=AssertionError('read early')):
            with self.assertRaisesRegex(ValueError, 'different method inputs'):
                self.lab.evaluation.score(BATCH)

    def test_pending_or_wrong_failure_policy_not_scorable(self):
        for fields in [dict(status='pending'), dict(failure_rule='keep_missing'), dict(metric='other')]:
            self.plan['protocol_sha256'] = fixtures.dump(self.c.protocol, {**self.c.spec, **fields})
            self.pin_plan()
            self.before_truth()

    def test_truth_must_match_pin_identity_scope_and_finiteness(self):
        target = self.vault/'truth.json'
        target.write_bytes(target.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.lab.evaluation.score(BATCH)
        rows = self.truth['rows']
        for change in [dict(rows=rows[:-1]), dict(rows=[rows[1], *rows[1:]]), dict(batch_id='other'),
                       dict(protocol_sha256='0'*64), dict(rows=[dict(rows[0],fold='wrong'), *rows[1:]]),
                       *(dict(rows=[dict(rows[0],value=v), *rows[1:]]) for v in (None,True,float('nan')))]:
            self.plan['truth_sha256'] = fixtures.dump(target, {**self.truth, **change})
            self.pin_plan()
            with self.assertRaises(ValueError):
                self.lab.evaluation.score(BATCH)

    def test_no_reopen_of_submissions_after_batch_validation(self):
        load = scalar._load_truth
        def change_then_load(*args):
            self.last.write_bytes(b'changed')
            return load(*args)
        with patch.object(scalar, '_load_truth', side_effect=change_then_load):
            self.assertEqual(self.lab.evaluation.score(BATCH)['runs'][1]['mae'], 1.0)
        self.before_truth()

    @unittest.skipUnless(os.name == 'posix', 'POSIX file links')
    def test_linked_submission_rejected_before_truth(self):
        os.link(self.last, self.c.tmp/'alias')
        self.before_truth()
