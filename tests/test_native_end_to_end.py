"""Isolated, synthetic, offline integration contracts. No repository or real grant changes."""
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tme_lab import Lab, main
from data_pipeline.native import Catalog
from analysis.native_report import as_tsv


ROOT = Path(__file__).resolve().parents[1]
SCIENCE = all(find_spec(s) for s in ('numpy', 'scipy', 'h5py', 'pandas'))


def fixtures(family):
    return import_module((__package__ + '.' if __package__ else '') + 'test_native_' + family)


def encode(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False).encode()


def store(path, obj):
    raw = encode(obj)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


class Batch:
    """Build separate synthetic operator and custodian roots, not production grant generators."""
    def __init__(self, root, entry, *, stages=None, fold=None):
        self.root = root
        self.view = root / 'views' / 'view1'
        self.run = root / 'runs'
        self.batch = root / 'private' / 'batch1'
        self.payload = self.view / 'payload'
        for p in (self.payload, self.run, self.batch):
            p.mkdir(parents=True)
        self.cat = Catalog(ROOT / 'benchmarks')
        self.row = self.cat.select(entry)
        self.entry = entry
        self.spec = self.cat.protocol(self.row)
        self.operator = root / 'operator.yaml'
        self.custodian = root / 'custodian.yaml'
        self.common = dict(benchmark_root=str(ROOT / 'benchmarks'), view_root=str(self.view.parent),
                           run_root=str(self.run), registry_sha256=self.cat.digest, purpose='synthetic')
        if self.row['task_key']:
            roster, self.pred, self.truth = fixtures(self.row['family']).example(entry)
        else:
            roster, self.pred, self.truth = ({'units': {}} for _ in range(3))
        default = 'all' if entry in ('spatial_domain_dlpfc', 'spatial_domain_osmfish', 'spatial_domain_starmap', 'batch_integration_lung', 'frozen_embedding_wmc') else 'test'
        self.doc = dict(schema=1, purpose='synthetic', view_id='view1', entry_id=entry,
                        protocol_sha256=self.row['protocol_sha256'], data_version='synthetic-demo',
                        split_version='fixture1', fold=fold, stages=stages or [default], roster=roster, files={})
        self.identities = []
        self.receipts = []
        self.register()

    def register(self):
        self.doc['files'] = {p.relative_to(self.payload).as_posix(): sha256(p.read_bytes()).hexdigest()
                             for p in sorted(self.payload.rglob('*')) if p.is_file()}
        self.pin = store(self.view / 'view.json', self.doc)
        self.grant = dict(**self.common, role='native_operator_v1',
                          views=[dict(method='dummy', view_id='view1', sha256=self.pin)])
        store(self.operator, self.grant)
        self.options = dict(method='dummy', view_id='view1')
        self.inputs = dict(**self.pred, view_sha256=self.pin, code_sha256='1' * 64, config_sha256='2' * 64)
        self.lab = Lab(self.operator)
        self.task = self.lab.tasks.open(self.entry, project=ROOT, **self.options)

    def submit(self, run_id='r1'):
        result = self.lab.runs.submit_native(**self.options, run_id=run_id, predictions=self.inputs)
        self.identities.append(dict(run_id=run_id, method='dummy', code_sha256='1' * 64, config_sha256='2' * 64))
        self.receipts.append(dict(batch_id='batch1', run_id=run_id, sha256=result['sha256']))
        return result

    def freeze(self):
        self.answers = dict(schema=1, view_sha256=self.pin, batch_id='batch1', **self.truth)
        self.plan = dict(schema=1, purpose='synthetic', batch_id='batch1', entry_id=self.entry,
                         protocol_sha256=self.row['protocol_sha256'], view_id='view1', view_sha256=self.pin,
                         truth_sha256=sha256(encode(self.answers)).hexdigest(), runs=self.identities)
        self.ev = dict(**self.common, role='native_evaluator_v1', evaluation_root=str(self.batch.parent),
                       evaluations=[dict(batch_id='batch1', sha256=store(self.batch / 'plan.json', self.plan))],
                       receipts=self.receipts)
        store(self.custodian, self.ev)
        return Lab(self.custodian).evaluation


class NativeCatalog(unittest.TestCase):
    def test_named_entries_resolve_directly_and_numbered_selectors_fail(self):
        lab = Lab()
        rows = lab.tasks.list_native(project=ROOT, include_inputs=True)['entries']
        for ordinal, row in enumerate(rows, start=1):
            name = row['entry_id']
            with self.subTest(name=name):
                self.assertRegex(name, r'^[a-z]+(?:_[a-z]+)+$')
                self.assertEqual(name.startswith('input_'), row['scope'] == 'input_only')
                meta = lab.tasks.open(name, project=ROOT).describe()
                self.assertEqual({k: meta[k] for k in row}, row)
                with self.assertRaisesRegex(ValueError, 'unknown'):
                    lab.tasks.open(f'API_{ordinal:02d}', project=ROOT)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(['native-describe', f'API_{len(rows):02d}']), 2)

    def test_discovery_without_real_settings_and_all_pending(self):
        with patch.dict(os.environ, TME_LAB_CONFIG='not-readable'):
            lab = Lab()
            self.assertEqual(lab.tasks.list_native(project=ROOT)['count'], 21)
            full = lab.tasks.list_native(project=ROOT, include_inputs=True)
            self.assertEqual(full['count'], 36)
            self.assertEqual(full['inventory']['tasks'], 9)
            self.assertEqual(full['inventory']['approved_evaluations'], 0)
            for row in full['entries']:
                task = lab.tasks.open(row['protocol_id'], project=ROOT)
                meta = task.describe()
                self.assertEqual(meta['entry_id'], row['entry_id'])
                self.assertFalse(meta['grants_access'] or meta['rankable'])
                self.assertEqual(meta['status'], 'pending')
                self.assertIsNone(meta['data_version'])
                with self.assertRaisesRegex(ValueError, 'explicit'):
                    task.list_units()
            self.assertTrue(lab.tasks.open('spatial_domain_dlpfc', project=ROOT).describe()['oracle_k'])
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                lab.tasks.open('treatment_response_prediction', project=ROOT)
            self.assertEqual(lab.tasks.open('spatial_domain_identification', dataset_id='dlpfc_humanpilot',
                                            project=ROOT).entry_id, 'spatial_domain_dlpfc')
            self.assertEqual(lab.results.reported(project=ROOT, kind='paper')['count'], 482)
            self.assertEqual(lab.results.reported(project=ROOT, kind='paper_current', entry_id='spatial_domain_dlpfc')['count'], 6)

    def test_all_fifteen_input_only_scopes_cannot_submit(self):
        entries = Lab().tasks.list_native(project=ROOT, include_inputs=True)['entries']
        for row in entries:
            if row['scope'] == 'input_only':
                with self.subTest(entry=row['entry_id']), TemporaryDirectory() as td:
                    b = Batch(Path(td).resolve(), row['entry_id'], stages=['all'])
                    with self.assertRaisesRegex(ValueError, 'evaluation scope'):
                        b.submit()
                    self.assertFalse(list(b.run.iterdir()))

    def test_cli_public_commands_and_redacted_failures(self):
        for cmd in (['native-list', '--task-key', 'cell_type_annotation'], ['native-describe', 'frozen_embedding_wmc'],
                    ['reported', '--entry-id', 'spatial_domain_dlpfc', '--kind', 'paper_current']):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(cmd), 0)
            self.assertIsInstance(json.loads(out.getvalue()), dict)
        for cmd in (['native-check-batch', 'untrusted'], ['native-score', 'untrusted'],
                    ['--config', 'not-readable', 'native-describe', 'drfs_breast_neoadjuvant']):
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(cmd), 2)
            self.assertNotIn('untrusted', err.getvalue())


@unittest.skipUnless(SCIENCE, 'requires optional benchmark dependencies')
class NativePipeline(unittest.TestCase):
    def test_all_twenty_one_precheck_score_replay_and_export(self):
        total = 0
        for row in Lab().tasks.list_native(project=ROOT)['entries']:
            with self.subTest(entry=row['entry_id']), TemporaryDirectory() as td:
                b = Batch(Path(td).resolve(), row['entry_id'])
                receipt = b.submit()
                self.assertFalse(receipt['scored'] or receipt['truth_opened'])
                self.assertEqual(receipt, b.lab.runs.verify_native(**b.options, run_id='r1',
                                                                  expected_sha256=receipt['sha256']))
                custody = b.freeze()
                with patch('evaluation.native_batch._answers', side_effect=AssertionError('early answer read')):
                    summary = custody.check_native_batch('batch1')
                self.assertFalse(summary['truth_opened'])
                self.assertFalse((b.batch / 'truth.json').exists())
                store(b.batch / 'truth.json', b.answers)
                report = custody.score_native('batch1')
                self.assertTrue(report['complete'])
                self.assertFalse(report['rankable'])
                self.assertNotIn('sample_ids', encode(report).decode())
                self.assertNotIn('target_sample_ids', encode(report).decode())
                self.assertEqual(report['purpose'], 'synthetic')
                pin = report['report_sha256']
                self.assertTrue(custody.replay_native('batch1', expected_sha256=pin)['matched'])
                rows = Lab().results.compare(report, expected_sha256=pin)
                self.assertGreater(rows['count'], 0)
                self.assertIn('effective_fold', as_tsv(rows))
                if b.entry == 'rna_to_adt_citeseq':
                    self.assertEqual(rows['rows'][0]['effective_fold'], 0)
                if b.entry == 'drfs_breast_neoadjuvant':
                    self.assertIn('comparable_pairs', report['runs'][0]['details']['per_unit']['z_holdout'])
                if b.entry == 'spatial_domain_dlpfc':
                    self.assertEqual(len(report['runs'][0]['details']['per_unit']), 12)
                total += 1
        self.assertEqual(total, 21)

    def test_whole_batch_identity_coverage_and_replay_tampering(self):
        with TemporaryDirectory() as td:
            b = Batch(Path(td).resolve(), 'response_nsclc_immunotherapy')
            receipt = b.submit()
            with self.assertRaisesRegex(ValueError, 'reserved'):
                b.submit()
            b.submit('r2')
            custody = b.freeze()
            store(b.batch / 'truth.json', b.answers)
            report = custody.score_native('batch1')
            self.assertEqual(report['n_runs'], 2)
            self.assertEqual(Lab().results.compare(report, expected_sha256=report['report_sha256'])['count'], 6)
            report['runs'][0]['metrics'].clear()
            with self.assertRaisesRegex(ValueError, 'unverified'):
                Lab().results.compare(report, expected_sha256=report['report_sha256'])
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                custody.replay_native('batch1', expected_sha256='3' * 64)
            with self.assertRaises(ValueError):
                b.lab.runs.verify_native('view1', method='other', run_id='r1', expected_sha256=receipt['sha256'])
            with patch('evaluation.native_batch._answers', side_effect=AssertionError('early answer read')):
                store(b.custodian, {**b.ev, 'receipts': b.receipts[:1]})
                with self.assertRaisesRegex(ValueError, 'receipts'):
                    custody.score_native('batch1')
                store(b.custodian, b.ev)
                file = b.run / 'r2/submission.json'
                data = json.loads(file.read_bytes())
                next(iter(data['units'].values()))['sample_ids'].pop()
                b.receipts[1]['sha256'] = store(file, data)
                store(b.custodian, b.ev)
                with self.assertRaises(ValueError):
                    custody.score_native('batch1')
                b.identities[-1]['config_sha256'] = '9' * 64
                with self.assertRaisesRegex(ValueError, 'configuration changed'):
                    b.freeze().score_native('batch1')

    def test_revoke_ambient_role_and_release_boundaries(self):
        with TemporaryDirectory() as td:
            b = Batch(Path(td).resolve(), 'pfs_nsclc_immunotherapy')
            with patch.dict(os.environ, TME_LAB_CONFIG=str(b.operator)), self.assertRaisesRegex(ValueError, 'explicit'):
                Lab().runs.submit_native(**b.options, run_id='x', predictions=b.inputs)
            with self.assertRaises(ValueError):
                b.lab.evaluation.score_native('batch1')
            for change in ({'views': []}, {'registry_sha256': 'a' * 64}, {'view_root': str(b.run)},
                           {'evaluation_root': str(b.batch)}, {'purpose': 'development'}):
                store(b.operator, {**b.grant, **change})
                with self.assertRaises(ValueError):
                    b.submit()
            b.doc.update(purpose='development', data_version='live')
            b.common.update(purpose='development')
            b.register()
            with self.assertRaisesRegex(ValueError, 'not approved'):
                b.submit()
            self.assertFalse(list(b.run.iterdir()))

    def test_heldout_stage_must_match_the_scientific_endpoint(self):
        for entry, stage in [('batch_integration_lung', 'test'), ('frozen_embedding_wmc', 'test'), ('rna_to_adt_citeseq', 'all'),
                             ('spatial_domain_dlpfc', 'test'), ('cell_type_segerstolpe', 'train'), ('drfs_breast_neoadjuvant', 'all')]:
            with self.subTest(entry=entry), TemporaryDirectory() as td:
                with self.assertRaises(ValueError):
                    Batch(Path(td).resolve(), entry, stages=[stage]).submit()

    def test_annotation_export_through_load_submit_and_pretruth_recheck(self):
        with TemporaryDirectory() as td:
            b = Batch(Path(td).resolve(), 'cell_type_segerstolpe', fold=1)
            folder, view = fixtures('annotation')._export(b.payload, b.spec, 'test')
            b.register()
            self.assertEqual(set(b.task.get_split(fold=1)['test']), set(view['units']))
            self.assertNotIn('train', b.task.get_split(fold=1))
            self.assertEqual(len(b.task.list_units(fold=1)), 10)
            with self.assertRaises(ValueError):
                b.task.load('test', fold=2)
            with self.assertRaises(ValueError):
                b.task.load('train', fold=1)
            data = b.task.load('test', fold=1)
            self.assertIsNone(data['targets'])
            self.assertEqual(data['view_sha256'], b.pin)
            self.assertTrue(all(x['expression'].shape[1] == 2 for x in data['inputs'].values()))
            receipt = b.submit()
            custody = b.freeze()
            self.assertEqual(custody.check_native_batch('batch1')['n_units'], 2)
            store(b.batch / 'truth.json', b.answers)
            self.assertTrue(custody.score_native('batch1')['complete'])
            (folder / 'genes.json').write_bytes(b'[]')
            with patch('evaluation.native_batch._answers', side_effect=AssertionError('early read')):
                with self.assertRaisesRegex(ValueError, 'digest'):
                    custody.score_native('batch1')
            with self.assertRaisesRegex(ValueError, 'digest'):
                b.lab.runs.verify_native(**b.options, run_id='r1', expected_sha256=receipt['sha256'])
            (folder / 'unit_01.targets.json').write_bytes(b'{}')
            b.register()
            with patch('data_pipeline.native_views.verify_files', side_effect=AssertionError('opened mixed export')):
                with self.assertRaises(ValueError):
                    b.task.load('test', fold=1)

    def test_actual_rna_axes_both_folds_and_unpaired_resource(self):
        import numpy as np
        mod = fixtures('representation')
        for entry, fold in [('input_single_cell_platforms', None), ('rna_to_adt_citeseq', 0), ('rna_to_adt_citeseq', 1)]:
            with self.subTest(entry=entry, fold=fold), TemporaryDirectory() as td:
                b = Batch(Path(td).resolve(), entry, fold=fold, stages=['all', 'test'] if fold is not None else ['all'])
                prepared = b.payload / 'prepared/zplatform_v1'
                prepared.mkdir(parents=True)
                fx = mod.RepresentationReads()
                fx.prepared, fx.x = prepared, np.array([[1, 0], [0, 2], [3, 4]], dtype='float32')
                fx.counts_fixture(entry)
                if fold is None:
                    b.register()
                    self.assertEqual(len(b.task.load('all')['inputs']), 3)
                    continue
                uid = mod.ADT_BATCHES[fold]
                ids = [uid + ':' + v for v in ['a.1', 'a.2', 'b.3']]
                b.doc['roster']['units'] = {uid: dict(sample_ids=ids, feature_names=['ADT_p', 'ADT_q'])}
                b.register()
                self.assertEqual(len(b.task.load('all', fold=fold)['inputs']), 2)
                self.assertEqual(b.task.load('test', fold=fold)['inputs'][uid]['target_feature_names'], ['ADT_p', 'ADT_q'])
                b.doc['roster']['units'][uid]['feature_names'].reverse()
                b.register()
                with self.assertRaisesRegex(ValueError, 'feature order'):
                    b.submit()
                (prepared / (uid + '.protein.h5')).write_bytes(b'not an input')
                b.register()
                with patch('data_pipeline.native_views.verify_files', side_effect=AssertionError('opened private file')):
                    with self.assertRaises(ValueError):
                        b.task.list_units(fold=fold)

    def test_test_only_out_of_fold_seal_is_not_a_model_input(self):
        with TemporaryDirectory() as td:
            b = Batch(Path(td).resolve(), 'cell_type_baron')
            for number in range(1, 5):
                fixtures('annotation')._export(b.payload / f'fold_{number}', b.spec, 'test', fold=number)
            b.register()
            with self.assertRaisesRegex(ValueError, 'not a model input'):
                b.task.list_units()
            self.assertEqual(b.submit()['rows'], 8569)
            custody = b.freeze()
            self.assertEqual(custody.check_native_batch('batch1')['n_units'], 4)
            store(b.batch / 'truth.json', b.answers)
            self.assertTrue(custody.score_native('batch1')['complete'])

    def test_public_spatial_readers_through_authorized_task(self):
        import h5py
        mod = fixtures('spatial')
        for entry in ('spatial_domain_dlpfc', 'spatial_domain_osmfish', 'spatial_domain_starmap'):
            with self.subTest(entry=entry), TemporaryDirectory() as td:
                b = Batch(Path(td).resolve(), entry)
                fx = mod.SpatialInput()
                fx.root, fx.h5 = b.payload, h5py
                units = mod._UNITS[entry]
                if entry == 'spatial_domain_dlpfc':
                    for uid in units:
                        fx.dlpfc(uid)
                else:
                    fx.specimen(entry)
                b.doc['roster']['units'] = {u: dict(sample_ids=['a', 'b', 'c']) for u in units}
                b.register()
                self.assertEqual(len(b.task.list_units()), len(units))
                self.assertEqual(b.task.get_split()['all'], list(units))
                result = b.task.load('all', unit_id=units[0])
                self.assertIsNone(result['targets'])
                self.assertEqual(result['inputs'][units[0]]['expression'].shape, (3, 2))

    def test_native_cli_transport(self):
        def cli(config, *args):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(['--config', str(config), *args]), 0)
            return out.getvalue()
        with TemporaryDirectory() as td:
            b = Batch(Path(td).resolve(), 'drfs_breast_neoadjuvant')
            pred = b.root / 'p.json'
            store(pred, b.inputs)
            args = ['view1', '--method', 'dummy', '--run-id', 'r1']
            rec = json.loads(cli(b.operator, 'native-submit', *args, '--predictions', str(pred)))
            self.assertEqual(json.loads(cli(b.operator, 'native-verify-run', *args, '--expected-sha256', rec['sha256'])), rec)
            b.identities.append(dict(run_id='r1', method='dummy', code_sha256='1' * 64, config_sha256='2' * 64))
            b.receipts.append(dict(batch_id='batch1', run_id='r1', sha256=rec['sha256']))
            b.freeze()
            self.assertFalse(json.loads(cli(b.custodian, 'native-check-batch', 'batch1'))['truth_opened'])
            store(b.batch / 'truth.json', b.answers)
            report = json.loads(cli(b.custodian, 'native-score', 'batch1'))
            self.assertIn('c_index', cli(b.custodian, 'native-score', 'batch1', '--format', 'tsv'))
            self.assertTrue(json.loads(cli(b.custodian, 'native-replay', 'batch1', '--expected-sha256',
                                           report['report_sha256']))['matched'])
