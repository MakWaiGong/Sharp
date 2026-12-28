"""All positive cases are synthetic. No real export, training or scoring required."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tme_lab import Lab


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return digest(raw)


class LocalAPI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name).resolve()
        self.data, self.runs = self.tmp / 'data', self.tmp / 'runs'
        self.runs.mkdir()
        (self.tmp / 'weights').mkdir()
        self.config = self.tmp / 'config.yaml'
        self.study = dict(dataset_id='toy', title='Synthetic', scope='breast', status='verified',
                          platform='array', tags='TNBC', species='test', accessions='local:fixture',
                          training_approved='yes', raw_files=0, processed_files=0,
                          directory='do-not-export', clinical='not-public')
        self.cfg = dict(data_root=str(self.data), run_root=str(self.runs),
                        weights_root=str(self.tmp / 'weights'), benchmark_root=str(self.tmp / 'benchmarks'))
        self.protocol = self.tmp / 'benchmarks/forecasting/toy_task.yaml'
        self.spec = dict(id='toy_task', status='approved', unit='patient', input_phase='baseline',
                         target_phase='early_on_treatment', target='J1', metric='patient_mae',
                         allowed_features=['J0', 'H0'], split_version='s1', phenotype_rules='p1',
                         budget='fixed', failure_rule='keep_missing')
        self.bind()
        self.lab = Lab(self.config)
        self.pred = self.predictions()

    def bind(self):
        root = self.data / 'manifests'
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'datasets.tsv').open('w', newline='', encoding='utf-8') as stream:
            w = csv.DictWriter(stream, fieldnames=self.study, delimiter='\t')
            w.writeheader()
            w.writerow(self.study)
        for name in ('files.tsv', 'sources.tsv'):
            (root / name).write_bytes(b'fixture\n')
        files = {name: digest((root / name).read_bytes()) for name in ('datasets.tsv', 'sources.tsv', 'files.tsv')}
        self.version = 'v1-' + digest(json.dumps(files, sort_keys=True, separators=(',', ':')).encode())[:16]
        self.cfg['catalog_sha256'] = dump(root / 'catalog.json', dict(schema=1, version=self.version,
                                                                 snapshot_at='fixture', files=files))
        self.opts = dict(dataset_id='toy', version=self.version, task='toy_task', method='example')
        self.path = self.data.joinpath('targets', *self.opts.values(), 'inputs.json')
        self.spec['cohort_version'] = self.version
        protocol_sha = dump(self.protocol, self.spec)
        self.obj = dict(self.opts, schema=1, split_version='s1', protocol_sha256=protocol_sha,
                        rows=[dict(patient='p1', fold='a', features=dict(J0=1, H0=None)),
                              dict(patient='p2', fold='b', features=dict(J0=0, H0=2.5))])
        self.pin()

    def pin(self):
        self.view_hash = dump(self.path, self.obj)
        self.cfg['views'] = [dict(self.opts, sha256=self.view_hash)]
        dump(self.config, self.cfg)

    def predictions(self):
        return dict(view_sha256=self.view_hash, code_sha256='1'*64, config_sha256='2'*64,
                    rows=[dict(patient='p2', fold='b', value=None, reason='missing_measurement'),
                          dict(patient='p1', fold='a', value=0, reason=None)])

    def submit(self, run='sample'):
        return self.lab.submit(**self.opts, run_id=run, predictions=self.pred)

    def test_discovery(self):
        result = self.lab.list(search='tnbc array', scope='breast')
        self.assertEqual((result['count'], result['version']), (1, self.version))
        self.assertEqual(self.lab.list(scope='lung')['count'], 0)
        output = self.lab.show('toy', version=self.version)
        self.assertNotIn('directory', output)
        self.assertNotIn('clinical', output)
        with self.assertRaisesRegex(ValueError, 'unknown dataset'):
            self.lab.show('unknown', version=self.version)

    def test_version_and_catalog_pin(self):
        with self.assertRaisesRegex(ValueError, 'version'):
            self.lab.inputs(**{**self.opts, 'version': 'old'})
        for name in ('datasets.tsv', 'catalog.json'):
            path = self.data / 'manifests' / name
            old = path.read_bytes()
            path.write_bytes(old + b' ')
            with self.assertRaisesRegex(ValueError, 'digest'):
                self.lab.list()
            path.write_bytes(old)

    def test_restricted_incomplete_unapproved_block_before_input_read(self):
        for fields in (dict(scope='restricted'), dict(status='active'), dict(status='indexed'),
                       dict(status='incomplete'), dict(training_approved='no')):
            original = self.study.copy()
            self.study.update(fields)
            self.bind()
            self.path.unlink()
            with self.assertRaisesRegex(ValueError, 'not approved'):
                self.lab.inputs(**self.opts)
            self.study = original

    def test_features_and_missingness(self):
        result = self.lab.inputs(**self.opts)
        self.assertEqual(result['view_sha256'], self.view_hash)
        self.assertIsNone(result['rows'][0]['features']['H0'])
        self.assertEqual(result['rows'][1]['features']['J0'], 0)
        for extra in ('truth', 'J1', 'unlisted'):
            self.obj['rows'][0]['features'][extra] = 4
            self.pin()
            with self.assertRaisesRegex(ValueError, 'feature'):
                self.lab.inputs(**self.opts)
            del self.obj['rows'][0]['features'][extra]
        self.obj['rows'][0]['truth'] = 1
        self.pin()
        with self.assertRaisesRegex(ValueError, 'fields'):
            self.lab.inputs(**self.opts)

    def test_protocol_status_and_target_exclusion(self):
        self.spec['status'] = 'pending'
        self.bind()
        with self.assertRaisesRegex(ValueError, 'protocol'):
            self.lab.inputs(**self.opts)
        self.spec.update(status='approved', allowed_features=['j1'])
        self.bind()
        with self.assertRaisesRegex(ValueError, 'target'):
            self.lab.inputs(**self.opts)

    def test_binding_and_revocation(self):
        self.lab.inputs(**self.opts)
        with self.assertRaisesRegex(ValueError, 'grant'):
            self.lab.inputs(**{**self.opts, 'method': 'other'})
        self.path.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.submit()
        self.obj['split_version'] = 'other'
        self.pin()
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.lab.inputs(**self.opts)
        self.cfg['views'] = []
        dump(self.config, self.cfg)
        with self.assertRaisesRegex(ValueError, 'grant'):
            self.lab.inputs(**self.opts)

    def test_prediction_receipt_and_duplicate(self):
        receipt = self.submit()
        output = self.runs / 'sample/submission.json'
        self.assertEqual(digest(output.read_bytes()), receipt['sha256'])
        self.assertFalse(receipt['scored'])
        self.assertEqual(receipt['failures'], 1)
        body = json.loads(output.read_bytes())
        self.assertEqual(body['predictions'], self.pred['rows'][::-1])
        self.assertNotIn('features', output.read_text())
        with self.assertRaisesRegex(ValueError, 'reserved'):
            self.submit()
        self.assertEqual(digest(output.read_bytes()), receipt['sha256'])

    def test_protocol_bytes_pinned_and_duplicate_rows_rejected(self):
        self.spec['budget'] = 'different'
        dump(self.protocol, self.spec)
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.lab.inputs(**self.opts)
        self.bind()
        self.obj['rows'][1]['patient'] = 'p1'
        self.pin()
        with self.assertRaisesRegex(ValueError, 'duplicate patient'):
            self.lab.inputs(**self.opts)

    def test_submit_never_uses_data_or_weight_root(self):
        self.cfg['run_root'] = self.cfg['weights_root']
        dump(self.config, self.cfg)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.submit()
        self.assertEqual(list((self.tmp / 'weights').iterdir()), [])

    def test_cannot_drop_failures_or_inject_labels(self):
        for change in ({'truth': 4}, {'fold': 'other'}, {'patient': 'p1'}, {'patient': 'p3'},
                       {'reason': ''}, {'value': float('inf'), 'reason': None},
                       {'value': True, 'reason': None}, {'value': 0}):
            self.pred = self.predictions()
            self.pred['rows'][0].update(change)
            with self.assertRaises(ValueError):
                self.submit()
        self.pred['rows'].pop(0)
        with self.assertRaises(ValueError):
            self.submit()
        self.pred = self.predictions()
        self.pred['view_sha256'] = '3'*64
        with self.assertRaisesRegex(ValueError, 'different input'):
            self.submit()
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_exclusive_submission(self):
        def attempt(_):
            try:
                return bool(self.submit('race'))
            except ValueError as exc:
                self.assertIn('reserved', str(exc))
                return False
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sum(pool.map(attempt, range(4))), 1)
        self.assertEqual(len(list((self.runs / 'race').iterdir())), 1)

    def test_no_path_selection(self):
        for name in ('../outside', '/root', 'a/b', 'sub\\path', '.', '..', 'a:b'):
            with self.assertRaises(ValueError):
                self.submit(name)
        with self.assertRaises(ValueError):
            self.lab.inputs(**{**self.opts, 'task': '../other'})
        self.cfg['run_root'] = str(self.data)
        dump(self.config, self.cfg)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.submit()

    @unittest.skipUnless(os.name == 'posix', 'POSIX links')
    def test_no_symlink_or_hardlink_even_with_valid_bytes(self):
        other = self.tmp / 'hidden'
        self.path.rename(other)
        self.path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, 'symbolic'):
            self.lab.inputs(**self.opts)
        self.path.unlink()
        os.link(other, self.path)
        with self.assertRaisesRegex(ValueError, 'standalone'):
            self.lab.inputs(**self.opts)

    def test_verified_weight_not_loaded(self):
        w = self.tmp / 'weights/example/w1/weights.safetensors'
        w.parent.mkdir(parents=True)
        w.write_bytes(b'not a model; only verify bytes')
        self.cfg['weights'] = [{'weight_id': 'example', 'version': 'w1', 'sha256': digest(w.read_bytes())}]
        dump(self.config, self.cfg)
        self.assertEqual(self.lab.weight('example', version='w1')['path'], str(w))
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            self.lab.weight('example', version='w2')
        w.write_bytes(b'altered')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.lab.weight('example', version='w1')

    def test_duplicate_config_keys(self):
        self.config.write_text('views: []\nviews: []\n')
        with self.assertRaisesRegex(ValueError, 'repeated'):
            self.lab.list()

    def test_cli_round_trip(self):
        def cli(*args, expected=0):
            p = subprocess.run([sys.executable, '-B', '-m', 'tme_lab', '--config', str(self.config), *args],
                               cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
            self.assertEqual(p.returncode, expected, p.stderr)
            return json.loads(p.stdout if expected == 0 else p.stderr)
        self.assertEqual(cli('list', '--scope', 'breast')['count'], 1)
        self.assertEqual(cli('show', 'toy', '--version', self.version)['dataset_id'], 'toy')
        args = ['toy', '--version', self.version, '--task', 'toy_task', '--method', 'example']
        self.assertEqual(cli('inputs', *args)['view_sha256'], self.view_hash)
        path = self.tmp / 'out.json'
        dump(path, self.pred)
        submit = ['submit', *args, '--run-id', 'r1', '--predictions', str(path)]
        self.assertEqual(cli(*submit)['failures'], 1)
        self.assertIn('reserved', cli(*submit, expected=2)['error'])
        self.assertIn('unregistered', cli('weight', 'no', '--version', 'v1', expected=2)['error'])
