import copy
import contextlib
import io
import hashlib
import json
import subprocess
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import test_virtual_evaluate as fixtures
from test_virtual_evaluate import write_json
from bc_model import virtual_predict
from bc_model.publication_plots import generate_evaluation_figures


class CurveEntrypointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.VirtualEvaluateTests.setUpClass()
        cls.fixture = fixtures.VirtualEvaluateTests
        cls.addClassCleanup(shutil.rmtree, cls.fixture.root)

    def test_five_curves_and_privacy(self):
        from types import SimpleNamespace
        from test_experiment_binding import BindingTests, put, digest
        from bc_model import experiment_curves
        b = BindingTests(methodName='test_valid_and_lexical_skip')
        b.setUp()
        self.addCleanup(b.doCleanups)
        rule = {'threshold': .5, 'source': 'PRIVATE_SOURCE_735', 'bin_index': 0,
                'time_edges': [0, 10], 'terminal_definition': 'PRIVATE_TERMINAL_735'}
        config = {'calibration_edges': [0, .5, 1], 'km_rules': [
            {'dataset_id': 'cohort', 'endpoint': {'type': 'string', 'value': 'OS'}, 'rule': rule}]}
        records = [SimpleNamespace(dataset_id='cohort', patient_id='p1'),
                   SimpleNamespace(dataset_id='cohort', patient_id='p2')]
        metric = {'status': 'available', 'mean_absolute_mean_error': .2,
                  'mean_absolute_variance_error': .3, 'mean_wasserstein_1': .4}
        samples = [{'dataset_id': 'cohort', 'patient_id': 'p1',
                    'prediction_vs_followup': metric, 'no_change_vs_followup': dict(metric, mask_basis='same as prediction'),
                    'ecm_vs_followup': {'status': 'unavailable'},
                    'ecm_no_change_vs_followup': {'status': 'unavailable'}}]
        aggregate = experiment_curves.aggregate(records, samples,
            [('p1', 0, 0, .2), ('p2', 0, 1, .8)],
            {('string', 'OS', 0, (0, 10)): [('p1', 2, 1, .2), ('p2', 3, 0, .8)]}, config)
        put(b.config, config)
        aggregate['binding'] = b.report['experiment_aggregates']['binding']
        aggregate['binding']['config_sha256'] = digest(b.config)
        aggregate['config'] = config
        b.report['experiment_aggregates'] = aggregate
        put(b.evaluation, b.report)
        out = b.root / 'five-curves'
        result = generate_evaluation_figures(b.pred, b.evaluation, out, manifest_path=b.manifest,
                    registry_path=b.registry, curve_config_path=b.config, expected_split='test',
                    expected_report_sha256=digest(b.evaluation),
                    formats=('svg',), dpi=72)
        self.assertEqual({f['kind'] for f in result['figures']}, {'roc', 'pr', 'calibration', 'km', 'no_change'})
        text = (out / 'manifest.json').read_text() + ''.join(p.read_text() for p in out.glob('*.svg'))
        for secret in ('DO_NOT_DECODE', 'PRIVATE_SOURCE_735', 'PRIVATE_TERMINAL_735'):
            self.assertNotIn(secret, text)

    def test_cli_and_api(self):
        f = self.fixture
        document = copy.deepcopy(f.document)
        for row in document['records']:
            if row['split'] == 'test':
                row['dataset_id'] = 'A' if row['patient_id'] in ('test-a', 'test-b') else 'B'
            for kind in ('baseline', 'post'):
                if kind in row:
                    row[kind]['path'] = str(f.root / row[kind]['path'])
        manifest = f.root / 'curve-entry-manifest.json'
        write_json(manifest, document)
        pred = f.root / 'curve-entry-pred'
        virtual_predict.run_predict(f.checkpoint, manifest, f.registry_path, pred, split='test', trust_checkpoint=True)
        config = f.root / 'curve-entry-config.json'
        write_json(config, {'calibration_edges': [0, .5, 1], 'km_rules': [
            {'dataset_id': 'A', 'endpoint': {'type': 'string', 'value': 'PFS'},
             'rule': {'threshold': .5, 'source': 'SECRET_RULE_SOURCE', 'bin_index': 0,
                      'time_edges': [0, 1, 3], 'terminal_definition': 'SECRET_RULE_DEFINITION'}}]})
        out = f.root / 'curve-entry-eval'
        cmd = [sys.executable, '-m', 'bc_model.virtual_cli', 'evaluate', '--prediction-dir', str(pred),
               '--manifest', str(manifest), '--registry', str(f.registry_path), '--output', str(out),
               '--split', 'test', '--curve-config', str(config), '--figure-formats', 'svg', '--figure-dpi', '72']
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        from bc_model import virtual_cli, virtual_evaluate
        original_evaluate = virtual_evaluate.run_evaluate
        swapped = f.root / 'curve-entry-swapped'
        swapped_args = cmd[3:].copy()
        swapped_args[swapped_args.index('--output') + 1] = str(swapped)
        def replace_after_write(*args, **kw):
            report = original_evaluate(*args, **kw)
            path = swapped / 'evaluation.json'
            changed = json.loads(path.read_text())
            changed['experiment_aggregates']['by_dataset']['A']['patients_total'] += 1
            write_json(path, changed)
            return report
        with mock.patch.object(virtual_evaluate, 'run_evaluate', side_effect=replace_after_write), contextlib.redirect_stderr(io.StringIO()) as err:
            status = virtual_cli.main(swapped_args)
        self.assertEqual(status, 2)
        self.assertIn('binding verification failed', err.getvalue())
        self.assertFalse((swapped / 'publication_figures').exists())
        figures = out / 'publication_figures'
        report = json.loads((figures / 'manifest.json').read_text())
        kinds = {item['kind'] for item in report['figures']}
        self.assertTrue({'roc', 'pr', 'calibration', 'no_change'} <= kinds, kinds)
        controls = [item for item in report['figures'] if item['kind'] == 'no_change']
        self.assertEqual({item['endpoint'] for item in controls}, {'expression_mean', 'expression_variance'})
        self.assertTrue(all(item['dataset']=='A' for item in controls))
        for item in controls:
            svg = (figures / item['files'][0]).read_text()
            self.assertIn('Equal patient weight', svg)
            self.assertNotIn('wasserstein', svg.lower())
        text = (figures / 'manifest.json').read_text() + ''.join(p.read_text() for p in figures.glob('*.svg'))
        for private in ('test-a', 'SECRET_RULE_SOURCE', 'SECRET_RULE_DEFINITION'):
            self.assertNotIn(private, text)
        kwargs = dict(manifest_path=manifest, registry_path=f.registry_path, curve_config_path=config,
                      expected_split='test', expected_report_sha256=hashlib.sha256((out / 'evaluation.json').read_bytes()).hexdigest(),
                      formats=('svg',), dpi=72)
        with self.assertRaises(ValueError):
            generate_evaluation_figures(pred, out, f.root / 'bad-split', **dict(kwargs, expected_split='train'))
        with self.assertRaises(ValueError):
            generate_evaluation_figures(pred, out, f.root / 'missing', **dict(kwargs, registry_path=None))
        with self.assertRaises(ValueError):
            generate_evaluation_figures(pred, out, f.root / 'missing-digest', **dict(kwargs, expected_report_sha256=None))
        report_path = out / 'evaluation.json'
        original_report = report_path.read_bytes()
        altered = json.loads(original_report)
        altered['experiment_aggregates']['by_dataset']['A']['patients_total'] += 1
        write_json(report_path, altered)
        with self.assertRaises(ValueError):
            generate_evaluation_figures(pred, out, f.root / 'altered-aggregate', **kwargs)
        report_path.write_bytes(original_report)
        for i, path in enumerate((manifest, config, pred / 'overview.json')):
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            with self.assertRaises(ValueError):
                generate_evaluation_figures(pred, out, f.root / ('altered-' + str(i)), **kwargs)
            path.write_bytes(original)
        with self.assertRaises(FileExistsError):
            generate_evaluation_figures(pred, out, figures, **kwargs)
        self.assertTrue(report['skipped'])
        report_path = out / 'evaluation.json'
        original_report = report_path.read_bytes()
        adversarial = json.loads(original_report)
        adversarial['response']['patients'] = [{'id': 'SECRET_RESPONSE_PATIENT', 'nested': [1, {'x': '} , \"'}]}]
        adversarial['survival']['patients'] = [{'id': 'SECRET_SURVIVAL_PATIENT'}]
        write_json(report_path, adversarial)
        original_decode = json.JSONDecoder.raw_decode
        def guard(decoder, text, idx=0):
            value, end = original_decode(decoder, text, idx)
            self.assertNotIn('SECRET_RESPONSE_PATIENT', repr(value))
            self.assertNotIn('SECRET_SURVIVAL_PATIENT', repr(value))
            return value, end
        with mock.patch.object(json.JSONDecoder, 'raw_decode', guard):
            legacy = generate_evaluation_figures(pred, out, f.root / 'legacy-entry', formats=('svg',), dpi=72)
        report_path.write_bytes(original_report)
        self.assertEqual(legacy['kind'], 'evaluation')


if __name__ == '__main__':
    unittest.main()
