"""Independent CLI smoke/serialization tests, using only unittest and temp dirs.

All subprocesses use the current interpreter, CPU, bounded thread counts, and
PYTHONDONTWRITEBYTECODE. No packages are installed and source inputs are read-only.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True

import torch

torch.set_num_threads(2)

PROJECT = Path(__file__).resolve().parents[1]
BRAF_PATH = Path(os.environ.get('BC_MODEL_BRAF_H5AD',
                               '/data/yat/BC/braf_gbm_nuclei_spatial_input/model_input.h5ad'))


def cli_run(*arguments, expect_success=True):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(PROJECT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    env.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    command = [sys.executable, '-m', 'bc_model.cli', *map(str, arguments)]
    completed = subprocess.run(command, cwd=PROJECT, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    if expect_success and completed.returncode != 0:
        raise AssertionError(f'CLI failed ({completed.returncode}): {command}\n'
                             f'STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}')
    return completed


def load_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


class CLIAssertions:
    def checkpoint_states(self, checkpoint):
        expected = {'schema_version', 'config', 'model_state', 'optimizer_state',
                    'rng_state', 'smoke_spec', 'step', 'data_provenance'}
        self.assertTrue(expected.issubset(checkpoint), expected - set(checkpoint))
        self.assertTrue(checkpoint['model_state'])
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in checkpoint['model_state'].values()))
        self.assertIn('state', checkpoint['optimizer_state'])
        self.assertIn('param_groups', checkpoint['optimizer_state'])
        self.assertTrue(checkpoint['optimizer_state']['param_groups'])
        self.assertTrue(checkpoint['rng_state'])
        return checkpoint['model_state'], checkpoint['optimizer_state']

    def dictionary_nodes(self, value):
        if isinstance(value, dict):
            yield value
            for child in value.values():
                yield from self.dictionary_nodes(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from self.dictionary_nodes(child)

    def active_task_lists(self, value):
        return [node['active_tasks'] for node in self.dictionary_nodes(value) if 'active_tasks' in node]

    def assertFiniteTree(self, value, context='root'):
        if isinstance(value, float):
            self.assertTrue(math.isfinite(value), f'nonfinite JSON number at {context}: {value}')
        elif isinstance(value, torch.Tensor) and value.is_floating_point():
            self.assertTrue(torch.isfinite(value).all(), f'nonfinite tensor at {context}')
        elif isinstance(value, dict):
            for key, child in value.items():
                self.assertFiniteTree(child, f'{context}.{key}')
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                self.assertFiniteTree(child, f'{context}[{index}]')

    def assertTreeEqual(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertIsInstance(second, torch.Tensor)
            torch.testing.assert_close(first, second, rtol=0, atol=0, equal_nan=True)
        elif isinstance(first, dict):
            self.assertEqual(set(first), set(second))
            for key in first:
                with self.subTest(key=key):
                    self.assertTreeEqual(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assertTreeEqual(a, b)
        else:
            self.assertEqual(first, second)


class CLIBasicTests(unittest.TestCase):
    def test_help_exposes_smoke_and_evaluate(self):
        result = cli_run('--help')
        self.assertIn('smoke', result.stdout)
        self.assertIn('evaluate', result.stdout)

    def test_missing_checkpoint_fails_instead_of_fabricating_results(self):
        with tempfile.TemporaryDirectory(prefix='bc_model_test_cli_invalid_') as temp:
            output = Path(temp) / 'evaluation.json'
            result = cli_run('evaluate', '--trust-checkpoint', '--checkpoint', Path(temp) / 'missing.pt',
                             '--output', output, expect_success=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_evaluate_without_trust_refuses_before_deserialization_and_output_creation(self):
        with tempfile.TemporaryDirectory(prefix='bc_model_test_cli_trust_gate_') as temp:
            root = Path(temp)
            checkpoint = root / 'sample.pt'
            checkpoint.write_bytes(b'')  # Harmless owned sentinel, not a pickle payload.
            output = root / 'not-created' / 'evaluation.json'
            arguments = ['evaluate', '--checkpoint', str(checkpoint), '--output', str(output)]
            cli = importlib.import_module('bc_model.cli')
            with mock.patch.object(torch, 'load',
                                   side_effect=AssertionError('torch.load reached without explicit trust')) as load:
                with self.assertRaisesRegex(PermissionError, 'trust'):
                    cli.main(arguments)
                load.assert_not_called()
            self.assertFalse(output.exists())
            self.assertFalse(output.parent.exists())
            result = cli_run(*arguments, expect_success=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('trust', result.stderr.lower())
            self.assertFalse(output.exists())
            self.assertFalse(output.parent.exists())
            self.assertEqual(checkpoint.read_bytes(), b'')

    def test_trusted_non_zip_is_still_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory(prefix='bc_model_test_cli_container_gate_') as temp:
            root = Path(temp)
            checkpoint = root / 'sample.pt'
            payload = b'Owned plain-text sentinel; not a torch archive.\n'
            checkpoint.write_bytes(payload)
            output = root / 'not-created' / 'evaluation.json'
            cli = importlib.import_module('bc_model.cli')
            with mock.patch.object(torch, 'load',
                                   side_effect=AssertionError('non-ZIP input reached torch.load')) as load:
                with self.assertRaisesRegex(ValueError, 'container|zip|legacy'):
                    cli.main(['evaluate', '--trust-checkpoint', '--checkpoint', str(checkpoint),
                              '--output', str(output)])
                load.assert_not_called()
            self.assertFalse(output.exists())
            self.assertFalse(output.parent.exists())
            self.assertEqual(checkpoint.read_bytes(), payload)
            # This format rejection and explicit trust flag are not claimed to
            # sanitize an untrusted ZIP/pickle or fix the installed PyTorch CVE.


class SyntheticCLITests(CLIAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='bc_model_test_cli_synthetic_')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.run_dir = cls.root / 'first-run'
        cls.smoke_process = cli_run('smoke', '--output', cls.run_dir,
                                    '--steps', 2, '--seed', 37, '--device', 'cpu')
        cls.checkpoint = torch.load(cls.run_dir / 'checkpoint.pt', map_location='cpu', weights_only=False)
        cls.metrics = load_json(cls.run_dir / 'metrics.json')

    def test_smoke_saves_nonempty_checkpoint_config_metrics_and_finite_numbers(self):
        for filename in ('checkpoint.pt', 'metrics.json'):
            path = self.run_dir / filename
            self.assertTrue(path.is_file(), filename)
            self.assertGreater(path.stat().st_size, 0)
        self.assertIsInstance(self.checkpoint, dict)
        model_state, optimizer_state = self.checkpoint_states(self.checkpoint)
        self.assertTrue(optimizer_state['state'], 'trained optimizer moments must be saved')
        expected_metrics = {'mode', 'initial_loss', 'final_loss', 'active_tasks', 'steps',
                            'checkpoint_path', 'reload_max_abs_diff', 'model_config',
                            'smoke_spec', 'data_provenance', 'loss_history'}
        self.assertTrue(expected_metrics.issubset(self.metrics), expected_metrics - set(self.metrics))
        self.assertEqual(self.metrics['steps'], 2)
        self.assertEqual(self.checkpoint['step'], 2)
        self.assertEqual(self.checkpoint['smoke_spec']['seed'], 37)
        self.assertTreeEqual(self.metrics['model_config'], self.checkpoint['config'])
        self.assertTreeEqual(self.metrics['smoke_spec'], self.checkpoint['smoke_spec'])
        self.assertTreeEqual(self.metrics['data_provenance'], self.checkpoint['data_provenance'])
        self.assertEqual(Path(self.metrics['checkpoint_path']).resolve(), (self.run_dir / 'checkpoint.pt').resolve())
        self.assertLessEqual(self.metrics['reload_max_abs_diff'], 1e-6)
        self.assertGreaterEqual(self.metrics['reload_max_abs_diff'], 0)
        self.assertGreaterEqual(len(self.metrics['loss_history']), 2)
        self.assertTrue(self.metrics['active_tasks'])
        self.assertIn('synthetic', json.dumps(self.checkpoint['data_provenance'], default=str).lower())
        self.assertFiniteTree(self.metrics)
        self.assertFiniteTree(self.checkpoint)
        schema = importlib.import_module('bc_model.schemas')
        schema.ModelConfig(**self.checkpoint['config']).validate()
        self.assertEqual(self.checkpoint['schema_version'], schema.SCHEMA_VERSION)

    def test_checkpoint_strictly_restores_model_and_optimizer_state(self):
        schema = importlib.import_module('bc_model.schemas')
        model_class = importlib.import_module('bc_model.model').BCModel
        model = model_class(schema.ModelConfig(**self.checkpoint['config']))
        saved_model, saved_optimizer = self.checkpoint_states(self.checkpoint)
        incompatible = model.load_state_dict(saved_model, strict=True)
        self.assertFalse(incompatible.missing_keys)
        self.assertFalse(incompatible.unexpected_keys)
        self.assertTreeEqual(model.state_dict(), saved_model)
        # Base Optimizer tests the portable state mapping, without claiming that
        # a different optimizer algorithm has equivalent training semantics.
        optimizer = torch.optim.Optimizer(model.parameters(), defaults={})
        optimizer.load_state_dict(saved_optimizer)
        self.assertTreeEqual(optimizer.state_dict(), saved_optimizer)

    def test_saved_checkpoint_evaluate_is_reproducible(self):
        first = self.root / 'evaluate-first.json'
        second = self.root / 'evaluate-second.json'
        for output in (first, second):
            cli_run('evaluate', '--trust-checkpoint', '--checkpoint', self.run_dir / 'checkpoint.pt', '--output', output)
            self.assertTrue(output.is_file())
        a, b = load_json(first), load_json(second)
        expected = {'loss', 'components', 'active_tasks', 'response_probability', 'output_shapes',
                    'mode', 'scientific_claims'}
        self.assertTrue(expected.issubset(a), expected - set(a))
        self.assertIs(a['scientific_claims'], False)
        self.assertEqual(a['mode'], self.metrics['mode'])
        self.assertGreaterEqual(a['response_probability'], 0)
        self.assertLessEqual(a['response_probability'], 1)
        self.assertAlmostEqual(a['loss'], self.metrics['final_loss'], places=6)
        self.assertEqual(a['active_tasks'], self.metrics['active_tasks'])
        self.assertFiniteTree(a)
        self.assertTreeEqual(a, b)

    def test_same_seed_training_reproduces_model_and_optimizer(self):
        other_dir = self.root / 'same-seed-run'
        cli_run('smoke', '--output', other_dir, '--steps', 2, '--seed', 37, '--device', 'cpu')
        other = torch.load(other_dir / 'checkpoint.pt', map_location='cpu', weights_only=False)
        self.assertTreeEqual(self.checkpoint['config'], other['config'])
        first_model, first_optimizer = self.checkpoint_states(self.checkpoint)
        second_model, second_optimizer = self.checkpoint_states(other)
        self.assertTreeEqual(first_model, second_model)
        self.assertTreeEqual(first_optimizer, second_optimizer)
        other_metrics = load_json(other_dir / 'metrics.json')
        for key in ('initial_loss', 'final_loss', 'loss_history', 'active_tasks', 'model_config'):
            with self.subTest(metric=key):
                self.assertTreeEqual(self.metrics[key], other_metrics[key])


@unittest.skipUnless(BRAF_PATH.is_file(), 'real BRAF fixture is not available on this host')
class RealBRAFCLITests(CLIAssertions, unittest.TestCase):
    def test_real_braf_smoke_reload_is_finite_without_clinical_supervision(self):
        before = BRAF_PATH.stat()
        with tempfile.TemporaryDirectory(prefix='bc_model_test_cli_braf_') as temp:
            root = Path(temp)
            run_dir = root / 'run'
            cli_run('smoke', '--input', BRAF_PATH, '--sample', 'primary', '--max-units', 8,
                    '--max-genes', 12, '--output', run_dir, '--steps', 1, '--seed', 19,
                    '--device', 'cpu')
            checkpoint = torch.load(run_dir / 'checkpoint.pt', map_location='cpu', weights_only=False)
            metrics = load_json(run_dir / 'metrics.json')
            first, second = root / 'evaluate-first.json', root / 'evaluate-second.json'
            for output in (first, second):
                cli_run('evaluate', '--trust-checkpoint', '--checkpoint', run_dir / 'checkpoint.pt', '--output', output)
            a, b = load_json(first), load_json(second)
            self.checkpoint_states(checkpoint)
            self.assertEqual(checkpoint['step'], 1)
            self.assertEqual(metrics['steps'], 1)
            self.assertLessEqual(metrics['reload_max_abs_diff'], 1e-6)
            meta = checkpoint['data_provenance']
            self.assertEqual(meta['sample_id'], 'primary')
            self.assertEqual(meta['patient_id'], '')
            self.assertFalse(meta['patient_mapping_verified'])
            self.assertEqual(len(meta['selected_obs_names']), 8)
            self.assertEqual(len(meta['selected_gene_ids']), 12)
            self.assertTrue(all(name.startswith('primary::') for name in meta['selected_obs_names']))
            self.assertEqual(Path(meta['input_path']).resolve(), BRAF_PATH.resolve())
            self.assertIs(a['scientific_claims'], False)
            self.assertAlmostEqual(a['loss'], metrics['final_loss'], places=6)
            self.assertEqual(a['mode'], metrics['mode'])
            for active_tasks in (metrics['active_tasks'], a['active_tasks']):
                self.assertFalse(any(key.startswith('post_') for key in active_tasks))
                self.assertNotIn('response', active_tasks)
                self.assertNotIn('communication_delta', active_tasks)
            for key in ('post_composition', 'post_density', 'post_counts', 'post_programs',
                        'post_distribution', 'post_spatial', 'communication_delta'):
                self.assertIsNone(a['output_shapes'].get(key))
            self.assertFiniteTree(checkpoint)
            self.assertFiniteTree(metrics)
            self.assertFiniteTree(a)
            self.assertTreeEqual(a, b)
        after = BRAF_PATH.stat()
        self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))


if __name__ == '__main__':
    unittest.main(verbosity=2)
