"""X-only CLI checks: provided expression is not guessed to be counts/labels.

Synthetic H5AD fixtures contain deliberately unverified treatment/response
annotations. They are data-adapter fixtures, not synthetic training supervision.
All outputs stay in TemporaryDirectory. Optional real HCC uses <=8 rows/genes;
only small header/footer fingerprints (not a whole 4.9 GB hash) plus stat are
checked for that read-only source. Small fixture files receive full SHA256 checks.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

torch.set_num_threads(2)

PROJECT = Path(__file__).resolve().parents[1]
HCC_PATH = Path(os.environ['BC_MODEL_HCC_X_H5AD']) if os.environ.get('BC_MODEL_HCC_X_H5AD') else None
REGULARIZERS = {'region_smooth', 'region_entropy', 'region_occupancy'}
POST_KEYS = ('post_composition', 'post_density', 'post_counts', 'post_programs',
             'post_distribution', 'post_spatial', 'communication_delta')


def cli_run(*arguments, success=True):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(PROJECT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    env.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    command = [sys.executable, '-m', 'bc_model.cli', *map(str, arguments)]
    result = subprocess.run(command, cwd=PROJECT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    if success and result.returncode != 0:
        raise AssertionError(f'CLI exit {result.returncode}: {command}\n'
                             f'STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}')
    return result


def read_json(path):
    with Path(path).open(encoding='utf-8') as handle:
        return json.load(handle)


def fixture_fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def bounded_real_fingerprint(path):
    stat = path.stat()
    with path.open('rb') as handle:
        first = handle.read(4096)
        handle.seek(max(0, stat.st_size - 4096))
        last = handle.read(4096)
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(first + last).hexdigest()


def first_hcc_sample(path):
    """Read one actual sample label from metadata, never infer a treatment label."""
    with h5py.File(path, 'r') as handle:
        if 'sample_id' not in handle['obs']:
            raise AssertionError('the optional HCC fixture needs explicit sample_id metadata')
        node = handle['obs']['sample_id']
        if isinstance(node, h5py.Dataset):
            value = node[0]
        elif 'categories' in node and 'codes' in node:
            code = int(node['codes'][0])
            if code < 0:
                raise AssertionError('the first HCC sample label is unavailable')
            value = node['categories'][code]
        else:
            raise AssertionError('unsupported optional HCC sample_id encoding')
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


class XLayerAssertions:
    def assertOnlyUnsupervisedSpatialTasks(self, result):
        self.assertEqual(result['mode'], 'real_h5ad_smoke')
        self.assertIs(result['scientific_claims'], False)
        active = set(result['active_tasks'])
        self.assertTrue(active, 'a spatial smoke must actually train a regularizer')
        self.assertTrue(active.issubset(REGULARIZERS), active - REGULARIZERS)
        self.assertNotIn('response', active)
        self.assertNotIn('composition_base', active)
        self.assertFalse(any(key.startswith('post_') for key in active))

    def assertSafeEvaluation(self, result, metrics):
        self.assertOnlyUnsupervisedSpatialTasks(result)
        self.assertIsNone(result['response_probability'],
                          'untrained real-data response must not be shown as a medical probability')
        self.assertAlmostEqual(result['loss'], metrics['final_loss'], places=6)
        self.assertEqual(result['active_tasks'], metrics['active_tasks'])
        self.assertTrue(set(result['components']).issubset(REGULARIZERS))
        for key in POST_KEYS:
            self.assertIsNone(result['output_shapes'].get(key), key)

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


class XOnlyFixtureCLITests(XLayerAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from h5ad_fixture_options import portable_fixture_strings
        portable_fixture_strings(cls)
        cls.temp = tempfile.TemporaryDirectory(prefix='bc_model_test_cli_x_')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.source = cls.root / 'x-only-multisample.h5ad'
        cls.values = np.asarray([
            [0., .5, -.25, 1.25, 2.5, 3.75],
            [100., 101., 102., 103., 104., 105.],
            [1.5, 0., -.5, 2.25, 3.5, 4.75],
            [110., 111., 112., 113., 114., 115.],
            [2.5, 1.5, 0., -.75, 4.5, 5.75],
            [120., 121., 122., 123., 124., 125.],
            [3.5, 2.5, 1.5, 0., -.125, 6.75],
            [130., 131., 132., 133., 134., 135.],
        ], dtype=np.float32)
        samples = ['sample-A', 'sample-B'] * 4
        cls.obs_names = [f'{sample}::row-{i}' for i, sample in enumerate(samples)]
        cls.gene_ids = [f'original-feature-{i}' for i in range(6)]
        obs = pd.DataFrame({
            'sample_id': samples,
            'patient_id': ['fixture-P-A', 'fixture-P-B'] * 4,
            'spot_id': [f'raw-spot-{i}' for i in range(8)],
            'response': [1, 0] * 4,
            'Response': ['R', 'NR'] * 4,
            'response_label': ['responder', 'nonresponder'] * 4,
            'treatment': ['unverified-drug', 'unverified-control'] * 4,
            'condition_id': [0, 1] * 4,
            'condition_raw': ['drug-label', 'control-label'] * 4,
        }, index=cls.obs_names)
        var = pd.DataFrame({'gene_symbol': [f'fixture-gene-{i}' for i in range(6)]}, index=cls.gene_ids)
        data = ad.AnnData(X=sparse.csr_matrix(cls.values), obs=obs, var=var)
        data.obsm['spatial'] = np.column_stack((np.arange(8) // 2, np.zeros(8))).astype(np.float32)
        data.uns['task_masks'] = {'patient_response': True, 'treatment_conditioned_post': True}
        data.uns['input_metadata'] = {
            'note': 'synthetic adapter fixture; response/treatment annotations are unverified',
            'coordinate_unit': 'fixture_grid',
        }
        data.write_h5ad(cls.source)
        cls.source_before = fixture_fingerprint(cls.source)
        cls.run_dir = cls.root / 'x-layer-run'
        cli_run('smoke', '--input', cls.source, '--sample', 'sample-A', '--layer', 'X',
                '--max-units', 4, '--max-genes', 5, '--output', cls.run_dir,
                '--steps', 1, '--seed', 23, '--device', 'cpu')
        cls.metrics = read_json(cls.run_dir / 'metrics.json')
        cls.checkpoint = torch.load(cls.run_dir / 'checkpoint.pt', map_location='cpu', weights_only=True)

    def tearDown(self):
        self.assertEqual(fixture_fingerprint(self.source), self.source_before,
                         'the X-only source file changed during a CLI or loader call')

    def test_x_smoke_preserves_selected_values_and_records_stored_identity(self):
        meta = self.metrics['data_provenance']
        self.assertEqual(meta['source_layer'], 'X')
        self.assertEqual(meta['transform'], 'stored_identity')
        self.assertEqual(meta['sample_id'], 'sample-A')
        self.assertEqual(meta['selected_gene_ids'], self.gene_ids[:5])
        self.assertEqual(len(meta['selected_obs_names']), 4)
        self.assertTrue(all(name.startswith('sample-A::') for name in meta['selected_obs_names']))
        self.assertFalse(meta['clinical_labels_loaded'])
        self.assertIn(self.checkpoint['smoke_spec']['layer'], (None, 'X'))
        self.assertFalse(self.checkpoint['smoke_spec']['use_pi'])
        self.assertLessEqual(self.metrics['reload_max_abs_diff'], 1e-6)
        self.assertOnlyUnsupervisedSpatialTasks(self.metrics)
        loader = importlib.import_module('bc_model.data.h5ad').load_h5ad_block
        block, loaded_meta = loader(self.source, sample_id='sample-A', max_units=4,
                                    max_genes=5, seed=23, layer=None, use_pi=False)
        rows = [self.obs_names.index(name) for name in loaded_meta['selected_obs_names']]
        np.testing.assert_array_equal(block.x.numpy(), self.values[rows, :5])
        self.assertTrue((block.x < 0).any(), 'stored signed values must not be transformed as counts')
        self.assertTrue(block.feature_mask.all())
        self.assertFalse(block.targets)
        self.assertFalse(block.target_masks)
        self.assertEqual(block.condition_id, -1)
        self.assertEqual(block.transition_mode, 'disabled')
        self.assertIsNone(block.pi_prior)

    def test_valid_x_checkpoint_without_explicit_trust_is_rejected(self):
        checkpoint = self.run_dir / 'checkpoint.pt'
        before = fixture_fingerprint(checkpoint)
        output = self.root / 'unconfirmed-evaluation.json'
        result = cli_run('evaluate', '--checkpoint', checkpoint, '--output', output, success=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('trust', result.stderr.lower())
        self.assertFalse(output.exists())
        self.assertEqual(fixture_fingerprint(checkpoint), before)

    def test_checkpoint_evaluate_replays_x_layer_and_has_no_clinical_output(self):
        first = self.root / 'evaluate-x-first.json'
        second = self.root / 'evaluate-x-second.json'
        checkpoint_before = fixture_fingerprint(self.run_dir / 'checkpoint.pt')
        for output in (first, second):
            cli_run('evaluate', '--trust-checkpoint', '--checkpoint', self.run_dir / 'checkpoint.pt', '--output', output)
        a, b = read_json(first), read_json(second)
        self.assertSafeEvaluation(a, self.metrics)
        self.assertEqual(a, b)
        self.assertEqual(fixture_fingerprint(self.run_dir / 'checkpoint.pt'), checkpoint_before)
        self.assertTreeEqual(self.checkpoint['data_provenance'], self.metrics['data_provenance'])

    def test_omitting_layer_x_fails_without_inventing_counts(self):
        output = self.root / 'missing-counts-run'
        result = cli_run('smoke', '--input', self.source, '--sample', 'sample-A',
                         '--max-units', 4, '--max-genes', 5, '--output', output,
                         '--steps', 1, '--seed', 23, success=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('counts', result.stderr.lower())
        self.assertFalse((output / 'checkpoint.pt').exists())
        self.assertFalse((output / 'metrics.json').exists())

    def test_multisample_x_without_sample_fails_instead_of_mixing_patients(self):
        output = self.root / 'missing-sample-run'
        result = cli_run('smoke', '--input', self.source, '--layer', 'X',
                         '--max-units', 4, '--max-genes', 5, '--output', output,
                         '--steps', 1, '--seed', 23, success=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('sample', result.stderr.lower())
        self.assertFalse((output / 'checkpoint.pt').exists())
        self.assertFalse((output / 'metrics.json').exists())

    def test_response_and_treatment_metadata_changes_do_not_change_training(self):
        data = ad.read_h5ad(self.source)
        data.obs['response'] = 1 - data.obs['response'].to_numpy()
        data.obs['Response'] = ['changed-unverified-response'] * data.n_obs
        data.obs['response_label'] = ['opposite-unverified-label'] * data.n_obs
        data.obs['treatment'] = ['different-unverified-drug'] * data.n_obs
        data.obs['condition_id'] = [2] * data.n_obs
        data.obs['condition_raw'] = ['different-raw-category'] * data.n_obs
        data.uns['task_masks'] = {'patient_response': False, 'treatment_conditioned_post': False}
        changed_source = self.root / 'changed-clinical-metadata.h5ad'
        data.write_h5ad(changed_source)
        before = fixture_fingerprint(changed_source)
        output = self.root / 'changed-metadata-run'
        cli_run('smoke', '--input', changed_source, '--sample', 'sample-A', '--layer', 'X',
                '--max-units', 4, '--max-genes', 5, '--output', output,
                '--steps', 1, '--seed', 23, '--device', 'cpu')
        other = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=True)
        metrics = read_json(output / 'metrics.json')
        self.assertOnlyUnsupervisedSpatialTasks(metrics)
        self.assertTreeEqual(self.checkpoint['config'], other['config'])
        self.assertTreeEqual(self.checkpoint['model_state'], other['model_state'])
        self.assertTreeEqual(self.checkpoint['optimizer_state'], other['optimizer_state'])
        for key in ('initial_loss', 'final_loss', 'loss_history', 'active_tasks'):
            self.assertTreeEqual(self.metrics[key], metrics[key])
        self.assertEqual(fixture_fingerprint(changed_source), before)


@unittest.skipUnless(HCC_PATH is not None and HCC_PATH.is_file(), 'optional HCC fixture not supplied')
class OptionalHCCXLayerCLITests(XLayerAssertions, unittest.TestCase):
    def test_real_hcc_x_only_smoke_is_small_read_only_and_not_clinical_training(self):
        before = bounded_real_fingerprint(HCC_PATH)
        sample = first_hcc_sample(HCC_PATH)
        with tempfile.TemporaryDirectory(prefix='bc_model_test_hcc_x_') as temp:
            root = Path(temp)
            run_dir = root / 'run'
            cli_run('smoke', '--input', HCC_PATH, '--sample', sample, '--layer', 'X',
                    '--max-units', 8, '--max-genes', 8, '--output', run_dir,
                    '--steps', 1, '--seed', 29, '--device', 'cpu')
            metrics = read_json(run_dir / 'metrics.json')
            self.assertOnlyUnsupervisedSpatialTasks(metrics)
            meta = metrics['data_provenance']
            self.assertEqual(meta['source_layer'], 'X')
            self.assertEqual(meta['transform'], 'stored_identity')
            self.assertEqual(meta['sample_id'], sample)
            self.assertGreater(len(meta['selected_obs_names']), 0)
            self.assertLessEqual(len(meta['selected_obs_names']), 8)
            self.assertLessEqual(len(meta['selected_gene_ids']), 8)
            self.assertFalse(meta['clinical_labels_loaded'])
            self.assertFalse(metrics['smoke_spec']['use_pi'])
            self.assertLessEqual(metrics['reload_max_abs_diff'], 1e-6)
            first, second = root / 'evaluate-first.json', root / 'evaluate-second.json'
            for output in (first, second):
                cli_run('evaluate', '--trust-checkpoint', '--checkpoint', run_dir / 'checkpoint.pt', '--output', output)
            a, b = read_json(first), read_json(second)
            self.assertSafeEvaluation(a, metrics)
            self.assertEqual(a, b)
        self.assertEqual(bounded_real_fingerprint(HCC_PATH), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
