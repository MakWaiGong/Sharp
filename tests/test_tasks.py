"""Synthetic task discovery, input bindings and project-wide plan checks."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

import test_local_api as fixtures
from tools.check_layout import check


class TaskDiscovery(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.LocalAPI()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.tasks = self.case.lab.tasks

    def test_metadata_only_sorted_pending_and_config_refresh(self):
        c = self.case
        fixtures.dump(c.config, {'benchmark_root': c.cfg['benchmark_root']})
        draft = dict(c.spec, id='draft', status='pending', budget=None, private_note='not public')
        del draft['allowed_features']
        pin = fixtures.dump(c.protocol.with_name('draft.yaml'), draft)
        result = self.tasks.list()
        self.assertEqual(result['count'], 2)
        self.assertEqual([r['id'] for r in result['tasks']], ['draft', 'toy_task'])
        card = self.tasks.describe('draft')
        self.assertEqual(result['tasks'][0], card)
        self.assertEqual(card['protocol_sha256'], pin)
        self.assertEqual(card['missing_fields'], ['budget', 'allowed_features'])
        self.assertNotIn('private_note', card)
        self.assertNotIn('phenotype_rules', card)
        fixtures.dump(c.config, {})
        with self.assertRaisesRegex(ValueError, 'benchmark_root'):
            self.tasks.list()

    def test_discovery_and_input_share_digest_but_not_grants(self):
        c = self.case
        card = self.tasks.describe('toy_task')
        self.assertEqual(card['missing_fields'], [])
        self.assertEqual(card['protocol_sha256'], self.tasks.inputs(**c.opts)['protocol_sha256'])
        c.cfg['views'] = []
        fixtures.dump(c.config, c.cfg)
        self.assertEqual(card, self.tasks.describe('toy_task'))
        with self.assertRaisesRegex(ValueError, 'grant'):
            self.tasks.inputs(**c.opts)
        self.assertEqual(list(c.runs.iterdir()), [])

    def test_pending_even_when_fields_complete(self):
        c = self.case
        c.spec['status'] = 'pending'
        c.bind()
        card = self.tasks.describe('toy_task')
        self.assertEqual((card['status'], card['missing_fields']), ('pending', []))
        with self.assertRaisesRegex(ValueError, 'protocol'):
            self.tasks.inputs(**c.opts)

    def test_invalid_protocol_never_disappears_from_checks(self):
        c = self.case
        for update in ({'id': 'different'}, {'status': 'apprved'}, {'budget': None},
                       {'allowed_features': ['J1']}, {'allowed_features': ['x', 'X']},
                       {'metric': 'unknown'}, {'split_version': '../x'}):
            with self.subTest(update=update):
                fixtures.dump(c.protocol, dict(c.spec, **update))
                with self.assertRaises(ValueError):
                    self.tasks.list()
                with self.assertRaises(ValueError):
                    self.tasks.inputs(**c.opts)
        c.protocol.write_text('id: toy_task\nid: toy_task\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'repeated'):
            self.tasks.describe('toy_task')

    def test_cli_matches_sdk_and_rejects_unknown_ids(self):
        cmd = [sys.executable, '-B', '-m', 'tme_lab', '--config', str(self.case.config), 'tasks']
        for args, expected in [([], self.tasks.list()), (['toy_task'], self.tasks.describe('toy_task')),
                               (['missing'], None), (['../other'], None)]:
            proc = subprocess.run(cmd + args, cwd=Path(__file__).resolve().parents[1], capture_output=True)
            if expected is None:
                self.assertEqual((proc.returncode, proc.stdout), (2, b''))
                self.assertIn('error', json.loads(proc.stderr))
                self.assertNotIn(str(self.case.tmp), proc.stderr.decode())
            else:
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(json.loads(proc.stdout), expected)

    def test_layout_checks_every_plan_not_just_first(self):
        c = self.case
        fixtures.dump(c.tmp / 'methods/registry.yaml', {'methods': {'foo': {'kind': 'statistical'}}})
        fixtures.dump(c.tmp / 'third_party/sources.yaml', {'sources': {'toy': {}}})
        (c.tmp / 'README.md').write_text('```mermaid\nflowchart TD\n```\n', encoding='utf-8')
        plan = dict(id='p1', benchmark='toy_task', status='pending', contrast=['a', 'b'],
                    variants=[dict(id=k, method='foo', features=['J0']) for k in ('a', 'b')])
        fixtures.dump(c.tmp / 'experiments/paper/demo/a.yaml', plan)
        second = c.tmp / 'experiments/paper/next/b.yaml'
        fixtures.dump(second, dict(plan, id='p2'))
        self.assertIn('p2: pending', check(c.tmp))
        fixtures.dump(c.protocol, dict(c.spec, status='pending'))
        for update, message in [({'id': 'p1'}, 'Duplicate experiment'),
                                ({'benchmark': 'unknown'}, 'unknown protocol'),
                                ({'status': 'approved'}, 'pending protocol')]:
            fixtures.dump(second, {**plan, 'id': 'p2', **update})
            with self.assertRaisesRegex(ValueError, message):
                check(c.tmp)
