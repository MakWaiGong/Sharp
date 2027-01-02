"""Only synthetic submissions, synthetic project definitions and source metadata."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_local_api as fixtures
from experiments.inventory import Inventory
from tme_lab import Lab


ROOT = Path(__file__).resolve().parents[1]


class Platform(unittest.TestCase):
    def setUp(self):
        c = self.c = fixtures.LocalAPI()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.lab = c.lab
        self.plan = dict(id='demo', status='pending', benchmark='toy_task', contrast=['a', 'b'],
                         variants=[dict(id='a', method='example', features=['J0']),
                                   dict(id='b', method='example', features=['H0'])])
        self.plan_path = c.tmp / 'experiments/paper/test/demo.yaml'
        self.method = dict(kind='adapter', source_id='ref', status='planned', entrypoint=None)
        self.registry = c.tmp / 'methods/registry.yaml'
        fixtures.dump(self.registry, dict(schema=1, methods={'example': self.method}))
        fixtures.dump(c.tmp / 'third_party/sources.yaml', dict(schema=1, sources={'ref': {'private': 'hidden'}}))
        fixtures.dump(self.plan_path, self.plan)
        (c.tmp/'README.md').write_text('```mermaid\nflowchart TD\n```\n', encoding='utf-8')

    def cli(self, *args, ok=True):
        p = subprocess.run([sys.executable, '-B', '-m', 'tme_lab', *args], capture_output=True,
                           cwd=ROOT, env={**os.environ, 'TME_LAB_CONFIG': str(self.c.tmp/'absent.yaml')})
        self.assertEqual(p.returncode, 0 if ok else 2, p.stderr)
        self.assertEqual(p.stderr if ok else p.stdout, b'')
        return json.loads(p.stdout if ok else p.stderr)

    def test_source_apis_work_without_local_settings_and_match_cli(self):
        lab = Lab(config=self.c.tmp / 'missing-config.yaml')
        overview = lab.overview(project=ROOT)
        self.assertEqual(overview, self.cli('overview'))
        self.assertEqual(lab.check(project=ROOT), self.cli('check'))
        self.assertEqual(self.cli('check')['counts'], overview['counts'])
        self.assertIn('error', self.cli('--config', str(self.c.config), 'overview', ok=False))

    def test_plan_preview_requires_no_data_and_omits_private_metadata(self):
        c = self.c
        with patch.object(self.lab, '_settings', side_effect=AssertionError('config accessed')):
            doc = self.lab.overview(project=c.tmp)
            preview = self.lab.tasks.preview_experiment('demo', project=c.tmp, fold='01', stage='val')
        self.assertEqual(doc['counts']['entrypoints_declared'], 0)
        self.assertEqual(doc['counts']['variants'], 2)
        self.assertEqual(preview['blockers'], ['plan_pending','entrypoint_missing:example','method_not_ready:example'])
        self.assertTrue(preview['preview_only'])
        self.assertNotIn('hidden', json.dumps([doc, preview]))
        self.assertEqual([v['features'] for v in preview['entries']], [['J0'], ['H0']])
        self.assertEqual(list(c.runs.iterdir()), [])

    def test_definition_digest_tracks_fold_stage_plan_method_source_and_protocol(self):
        def peek(fold='1', stage='val'):
            return self.lab.tasks.preview_experiment('demo', project=self.c.tmp, fold=fold, stage=stage)
        before = peek()
        self.assertEqual(before, peek())
        variants = [before, peek('2'), peek(stage='train')]
        fixtures.dump(self.plan_path, {**self.plan, 'seed': 42})
        variants.append(peek())
        fixtures.dump(self.registry, {'methods': {'example': dict(self.method, status='ready', entrypoint='x')}})
        variants.append(peek())
        fixtures.dump(self.c.tmp/'third_party/sources.yaml', {'sources': {'ref': {'version': 'v2'}}})
        variants.append(peek())
        self.c.protocol.write_bytes(self.c.protocol.read_bytes()+b'\n')
        variants.append(peek())
        self.assertEqual(len({v['preview_sha256'] for v in variants}), len(variants))
        self.assertEqual(before['entries'], variants[-1]['entries'])

    def test_unknown_status_source_and_false_approval(self):
        for change in [{'status': 'apprved'}, {'variants': None}, {'contrast': ['a','unknown']}]:
            fixtures.dump(self.plan_path, {**self.plan, **change})
            with self.assertRaises(ValueError):
                self.lab.overview(project=self.c.tmp)
        fixtures.dump(self.plan_path, self.plan)
        fixtures.dump(self.registry, {'methods': {'example': dict(self.method, source_id='absent')}})
        with self.assertRaisesRegex(ValueError, 'unknown upstream'):
            self.lab.overview(project=self.c.tmp)
        with self.assertRaisesRegex(ValueError, 'pending protocol'):
            self.lab.tasks.preview(dict(self.plan, status='approved'), dict(self.c.spec, status='pending'),
                                   {'example': self.method}, fold='1', stage='test')

    def test_nested_static_imports_rejected_without_executing_code(self):
        src = self.c.tmp/'evaluation/scorer.py'
        src.parent.mkdir()
        for statement in ('import methods.model as model', 'from third_party import x', 'import history'):
            src.write_text('raise RuntimeError()\ndef inner():\n    '+statement+'\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'prohibited dependency'):
                Inventory(self.c.tmp).audit()
        src.write_text('raise RuntimeError()\nfrom . import local\n', encoding='utf-8')
        self.assertEqual(Inventory(self.c.tmp).audit()['modules_checked'], 1)
        with self.assertRaisesRegex(ValueError, 'incomplete platform source'):
            self.lab.check(project=self.c.tmp)

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory links')
    def test_linked_plans_fail_closed(self):
        (self.c.tmp/'experiments/paper/elsewhere').symlink_to(self.c.data, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'linked'):
            self.lab.overview(project=self.c.tmp)

    def test_verify_run_round_trip_no_patient_fields_no_changes(self):
        c = self.c
        receipt = c.submit()
        path = c.runs/'sample/submission.json'
        original = path.read_bytes()
        report = self.lab.runs.verify(**c.opts, run_id='sample', expected_sha256=receipt['sha256'])
        args = ['--config', str(c.config), 'verify-run', 'toy', '--version', c.version, '--task', 'toy_task',
                '--method', 'example', '--run-id', 'sample', '--expected-sha256']
        self.assertEqual(self.cli(*args, receipt['sha256']), report)
        self.assertEqual({k: report[k] for k in receipt}, receipt)
        self.assertEqual(report['failures'], 1)
        self.assertFalse(report['scored'])
        self.assertEqual(set(report), set(receipt) | {'audit','protocol_sha256'})
        self.assertNotIn(str(c.tmp), json.dumps(self.cli(*args, '0'*64, ok=False)))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_pin_before_parsing_and_revocation_before_reading_submission(self):
        c = self.c
        receipt = c.submit()
        path = c.runs/'sample/submission.json'
        path.write_bytes(b'bad JSON')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.lab.runs.verify(**c.opts, run_id='sample', expected_sha256=receipt['sha256'])
        c.cfg['views'] = []
        fixtures.dump(c.config, c.cfg)
        with patch('experiments.submission.read', side_effect=AssertionError('submission opened')):
            with self.assertRaisesRegex(ValueError, 'grant'):
                self.lab.runs.verify(**c.opts, run_id='sample', expected_sha256=receipt['sha256'])

    def test_matching_hash_alone_does_not_prove_coverage(self):
        c = self.c
        c.submit()
        path = c.runs/'sample/submission.json'
        body = json.loads(path.read_bytes())
        rows = body['predictions']
        for mutation in [dict(run_id='other'), dict(schema=True), dict(task='other'), dict(truth=42),
                         dict(protocol_sha256='0'*64), dict(predictions=rows[:1]), dict(predictions=rows[::-1]),
                         dict(predictions=[dict(rows[0], fold='wrong'), rows[1]]),
                         dict(predictions=[dict(rows[0], value=True), rows[1]])]:
            with self.subTest(fields=tuple(mutation)), self.assertRaises(ValueError):
                pin = fixtures.dump(path, {**body, **mutation})
                self.lab.runs.verify(**c.opts, run_id='sample', expected_sha256=pin)

    def test_discovery_only_overrides_even_present_grants(self):
        c = self.c
        c.cfg.update(organization_seal_sha256='a'*64,
                     weights=[dict(weight_id='w', version='r', sha256='a'*64)])
        fixtures.dump(c.config, c.cfg)
        self.assertEqual(self.lab.data.search()['count'], 1)
        self.assertEqual(self.lab.tasks.list()['count'], 1)
        for op in (lambda: self.lab.tasks.inputs(**c.opts), c.submit, lambda: self.lab.weight('w',version='r'),
                   lambda: self.lab.runs.verify(**c.opts, run_id='sample', expected_sha256='a'*64)):
            with self.assertRaisesRegex(ValueError, 'discovery-only'):
                op()
        self.assertEqual(list(c.runs.iterdir()), [])
