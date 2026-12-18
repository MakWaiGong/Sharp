"""Independent frozen-registry -> H5AD integration tests (standard unittest).

All IDs and observations below are engineering fixtures, not biological mapping
claims. The registry is built only from explicitly declared TRAINING keys; no
held-out H5AD is read to fit or extend it. A train_only declaration and SHA256
are provenance/integrity metadata, not proof of an actual clinical split.

Only this test file and system temporary fixtures are written. No real dataset,
old input package, implementation module, or installed dependency is modified.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

torch.set_num_threads(2)

REFERENCE_VERSION = 'synthetic-canonical-reference-v1'
# Artificial canonical identities: exact spelling is significant, not symbols.
TRAIN_CANONICAL = (
    'ENSG00000000003', 'ENSG00000000001', 'ENSG00000000002', 'ENSG00000000004',
)
TRAIN_KEYS = tuple('RNA:' + value for value in TRAIN_CANONICAL)
HELDOUT_CANONICAL = (TRAIN_CANONICAL[2], TRAIN_CANONICAL[3], TRAIN_CANONICAL[0])


class H5ADRegistryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from h5ad_fixture_options import portable_fixture_strings
        portable_fixture_strings(cls)
        cls.Registry = importlib.import_module('bc_model.feature_registry').FeatureRegistry
        cls.loader = staticmethod(importlib.import_module('bc_model.data.h5ad').load_h5ad_block)
        cls.ModelConfig = importlib.import_module('bc_model.schemas').ModelConfig

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='bc_model_test_h5ad_registry_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train_path = self.root / 'training-panel.h5ad'
        self.heldout_path = self.root / 'heldout-panel.h5ad'
        self.train_raw_ids = ['train_raw_C', 'train_raw_A', 'train_raw_B', 'train_raw_D']
        self.heldout_raw_ids = ['target_raw_B', 'target_raw_D', 'target_raw_C']
        self.train_values = np.asarray([[0., 2., 3., 4.], [5., 0., 7., 8.],
                                        [9., 10., 0., 12.], [13., 14., 15., 0.]], dtype=np.float32)
        self.heldout_values = np.asarray([[0., 3., 8.], [2., 0., 4.], [7., 6., 0.]], dtype=np.float32)
        # Fit before writing/reading the held-out file. These four keys are all
        # present in the complete training fixture, even when its smoke panel is smaller.
        self.registry = self.Registry.from_training_keys(TRAIN_KEYS, REFERENCE_VERSION,
                                                         source_scope='train_only')
        self.write_fixture(self.train_path, TRAIN_CANONICAL, self.train_raw_ids,
                           self.train_values, 'training-sample')
        self.write_fixture(self.heldout_path, HELDOUT_CANONICAL, self.heldout_raw_ids,
                           self.heldout_values, 'heldout-sample')

    def write_fixture(self, path, canonical, raw_ids, values, sample_id, mask=None):
        values = np.asarray(values, dtype=np.float32)
        obs = pd.DataFrame({
            'sample_id': [sample_id] * len(values),
            'patient_id': ['fixture-' + sample_id] * len(values),
            'spot_id': [f'original-spot-{i}' for i in range(len(values))],
        }, index=[f'{sample_id}::obs-{i}' for i in range(len(values))])
        # Shared symbols and distinct raw var_names must not replace canonical identity.
        var = pd.DataFrame({'canonical_gene_id': pd.Categorical(list(canonical)),
                            'gene_symbol': ['shared-unverified-symbol'] * len(raw_ids)}, index=raw_ids)
        data = ad.AnnData(X=sparse.csr_matrix(values), obs=obs, var=var)
        data.layers['counts'] = sparse.csr_matrix(values)
        data.obsm['spatial'] = np.column_stack((np.arange(len(values)), np.zeros(len(values)))).astype(np.float32)
        if mask is not None:
            data.layers['measured_mask'] = sparse.csr_matrix(np.asarray(mask, dtype=bool))
        data.write_h5ad(path)

    def load(self, path, **overrides):
        options = dict(sample_id=None, max_units=99, max_genes=99, seed=17,
                       layer=None, use_pi=False, registry=self.registry)
        options.update(overrides)
        return self.loader(path, **options)

    def rewrite_heldout_canonical(self, canonical):
        data = ad.read_h5ad(self.heldout_path)
        data.var['canonical_gene_id'] = pd.Categorical(list(canonical))
        data.write_h5ad(self.heldout_path)

    def registry_snapshot(self, registry=None):
        registry = self.registry if registry is None else registry
        return (registry.keys, registry.n_features, registry.reference_version,
                registry.source_scope, registry.sha256)

    def assert_registry_metadata(self, block, metadata, keys, registry=None):
        registry = self.registry if registry is None else registry
        self.assertEqual(metadata['feature_index_scope'], 'frozen_train_registry')
        self.assertEqual(metadata['selected_canonical_keys'], list(keys))
        self.assertEqual(metadata['registry_reference_version'], registry.reference_version)
        self.assertEqual(metadata['registry_sha256'], registry.sha256)
        self.assertRegex(metadata['registry_sha256'], r'^[0-9a-f]{64}$')
        self.assertEqual(metadata['registry_source_scope'], 'train_only')
        self.assertEqual(metadata['registry_n_features'], registry.n_features)
        for key in ('feature_index_scope', 'selected_canonical_keys', 'registry_reference_version',
                    'registry_sha256', 'registry_source_scope', 'registry_n_features'):
            self.assertEqual(block.metadata[key], metadata[key])
        torch.testing.assert_close(block.feature_ids, torch.tensor(registry.encode(keys), dtype=torch.long),
                                   rtol=0, atol=0)
        block.validate(self.ModelConfig(n_features=registry.n_features))

    def test_shared_canonical_features_have_same_ids_across_partial_reordered_panels(self):
        training, train_meta = self.load(self.train_path, max_genes=3)
        heldout, heldout_meta = self.load(self.heldout_path, max_genes=3)
        train_keys = list(TRAIN_KEYS[:3])
        heldout_keys = ['RNA:' + value for value in HELDOUT_CANONICAL]
        self.assert_registry_metadata(training, train_meta, train_keys)
        self.assert_registry_metadata(heldout, heldout_meta, heldout_keys)
        self.assertEqual(int(training.feature_ids[2]), int(heldout.feature_ids[0]))
        self.assertEqual(int(training.feature_ids[0]), int(heldout.feature_ids[2]))
        self.assertEqual(len(set(train_keys) & set(heldout_keys)), 2)
        self.assertNotEqual(training.sample_id, heldout.sample_id)
        self.assertFalse(torch.equal(training.feature_ids, torch.arange(3)),
                         'a local 0..F-1 index cannot stand in for the shared vocabulary')

    def test_global_embedding_ids_can_exceed_local_panel_width(self):
        block, metadata = self.load(self.heldout_path, max_genes=2)
        self.assertEqual(block.n_features, 2)
        self.assertEqual(metadata['registry_n_features'], 4)
        self.assertGreaterEqual(int(block.feature_ids.max()), block.n_features)
        block.validate(self.ModelConfig(n_features=self.registry.n_features))
        with self.assertRaises(ValueError):
            block.validate(self.ModelConfig(n_features=block.n_features))

    def test_reordered_h5ad_keeps_value_identity_and_original_id_provenance(self):
        original, original_meta = self.load(self.heldout_path)
        permutation = [2, 0, 1]
        data = ad.read_h5ad(self.heldout_path)
        path = self.root / 'permuted-heldout.h5ad'
        data[:, permutation].copy().write_h5ad(path)
        permuted, metadata = self.load(path)
        torch.testing.assert_close(permuted.feature_ids, original.feature_ids[permutation], rtol=0, atol=0)
        torch.testing.assert_close(permuted.x, original.x[:, permutation], rtol=0, atol=0)
        self.assertEqual(metadata['selected_gene_ids'], [original_meta['selected_gene_ids'][i] for i in permutation])
        self.assertEqual(metadata['selected_canonical_keys'], [original_meta['selected_canonical_keys'][i] for i in permutation])
        self.assertEqual(metadata['selected_obs_names'], original_meta['selected_obs_names'])

    def test_namespaces_never_share_integer_ids_and_select_correct_modality(self):
        bodies = ['fixture-panel:feature-a', 'fixture-panel:feature-b']
        modalities = {'RNA': 'rna', 'PROBE': 'rna', 'PROTEIN': 'protein',
                      'IMAGE_EMBEDDING': 'image_embedding'}
        keys = [namespace + ':' + body for namespace in modalities for body in bodies]
        registry = self.Registry.from_training_keys(keys, 'synthetic-multimodal-reference-v1')
        path = self.root / 'training-multimodal-panel.h5ad'
        self.write_fixture(path, bodies, ['raw-panel-A', 'raw-panel-B'],
                           np.asarray([[0., 2.], [3., 0.]], dtype=np.float32), 'multimodal-fixture')
        seen = set()
        for namespace, modality in modalities.items():
            with self.subTest(namespace=namespace):
                block, metadata = self.load(path, namespace=namespace, registry=registry)
                selected_keys = [namespace + ':' + body for body in bodies]
                self.assert_registry_metadata(block, metadata, selected_keys, registry)
                self.assertEqual(block.modality, modality)
                encoded = set(block.feature_ids.tolist())
                self.assertFalse(seen & encoded, 'namespace collision in shared embedding IDs')
                seen |= encoded
        self.assertEqual(len(seen), 8)

    def test_already_namespaced_keys_are_not_prefixed_twice(self):
        canonical = ['RNA:' + HELDOUT_CANONICAL[0], HELDOUT_CANONICAL[1], 'RNA:' + HELDOUT_CANONICAL[2]]
        self.rewrite_heldout_canonical(canonical)
        block, metadata = self.load(self.heldout_path)
        self.assert_registry_metadata(block, metadata, ['RNA:' + value for value in HELDOUT_CANONICAL])
        self.assertFalse(any(key.startswith('RNA:RNA:') for key in metadata['selected_canonical_keys']))

    def test_mismatched_or_invalid_namespace_is_rejected(self):
        self.rewrite_heldout_canonical(['PROTEIN:fixture-panel:marker'] + list(HELDOUT_CANONICAL[1:]))
        with self.assertRaises(ValueError):
            self.load(self.heldout_path, namespace='RNA')
        for namespace in ('rna', '', 'OTHER', None):
            with self.subTest(namespace=namespace), self.assertRaises(ValueError):
                self.load(self.train_path, namespace=namespace)

    def test_unknown_selected_key_is_rejected_without_extending_registry_or_fallback_zero(self):
        before = self.registry_snapshot()
        self.rewrite_heldout_canonical([HELDOUT_CANONICAL[0], 'ENSG99999999999', HELDOUT_CANONICAL[2]])
        with self.assertRaises((ValueError, KeyError)):
            self.load(self.heldout_path)
        self.assertEqual(self.registry_snapshot(), before)
        self.assertEqual(self.registry.encode(TRAIN_KEYS), [2, 0, 1, 3])
        # ID 0 is a real, known feature, never an unknown or padding sentinel.
        self.assertEqual(self.registry.encode(['RNA:' + TRAIN_CANONICAL[1]]), [0])

    def test_selected_unknown_is_rejected_even_when_that_feature_is_unmeasured(self):
        canonical = [HELDOUT_CANONICAL[0], 'ENSG99999999999', HELDOUT_CANONICAL[2]]
        mask = np.ones(self.heldout_values.shape, dtype=bool)
        mask[:, 1] = False
        self.write_fixture(self.heldout_path, canonical, self.heldout_raw_ids,
                           self.heldout_values, 'heldout-sample', mask=mask)
        with self.assertRaises((ValueError, KeyError)):
            self.load(self.heldout_path)

    def test_missing_canonical_values_are_rejected_without_using_raw_symbol(self):
        for missing in ('', ' ', None, np.nan, 'null'):
            with self.subTest(missing=repr(missing)):
                self.rewrite_heldout_canonical([HELDOUT_CANONICAL[0], missing, HELDOUT_CANONICAL[2]])
                with self.assertRaises((ValueError, KeyError)):
                    self.load(self.heldout_path)

    def test_duplicate_canonical_columns_are_rejected_including_prefixed_alias(self):
        duplicate_cases = (
            [HELDOUT_CANONICAL[0], HELDOUT_CANONICAL[0], HELDOUT_CANONICAL[2]],
            [HELDOUT_CANONICAL[0], 'RNA:' + HELDOUT_CANONICAL[0], HELDOUT_CANONICAL[2]],
        )
        for canonical in duplicate_cases:
            with self.subTest(canonical=canonical):
                self.rewrite_heldout_canonical(canonical)
                with self.assertRaises(ValueError):
                    self.load(self.heldout_path)

    def test_missing_canonical_column_never_guesses_from_symbols(self):
        data = ad.read_h5ad(self.heldout_path)
        data.var['gene_symbol'] = list(HELDOUT_CANONICAL)
        del data.var['canonical_gene_id']
        data.write_h5ad(self.heldout_path)
        with self.assertRaises(ValueError):
            self.load(self.heldout_path)

    def test_explicit_custom_canonical_column_is_supported(self):
        data = ad.read_h5ad(self.heldout_path)
        data.var['curated_reference_id'] = data.var['canonical_gene_id'].copy()
        del data.var['canonical_gene_id']
        data.write_h5ad(self.heldout_path)
        with self.assertRaises(ValueError):
            self.load(self.heldout_path)
        block, metadata = self.load(self.heldout_path, canonical_column='curated_reference_id')
        self.assert_registry_metadata(block, metadata, ['RNA:' + value for value in HELDOUT_CANONICAL])

    def test_symbol_case_or_version_spelling_is_never_guessed_or_merged(self):
        for unknown in ('shared-unverified-symbol', HELDOUT_CANONICAL[0].lower(),
                        HELDOUT_CANONICAL[0] + '.9'):
            with self.subTest(unknown=unknown):
                self.rewrite_heldout_canonical([unknown] + list(HELDOUT_CANONICAL[1:]))
                with self.assertRaises((ValueError, KeyError)):
                    self.load(self.heldout_path)

    def test_validation_is_selected_features_only_not_a_claim_about_unselected_axis(self):
        before = self.registry_snapshot()
        for unselected in ('ENSG99999999999', '', None, HELDOUT_CANONICAL[0], 'PROTEIN:panel:marker'):
            with self.subTest(unselected=repr(unselected)):
                canonical = list(HELDOUT_CANONICAL[:2]) + [unselected]
                self.rewrite_heldout_canonical(canonical)
                block, metadata = self.load(self.heldout_path, max_genes=2)
                self.assert_registry_metadata(block, metadata, ['RNA:' + value for value in HELDOUT_CANONICAL[:2]])
                self.assertEqual(metadata['selected_gene_ids'], self.heldout_raw_ids[:2])
                self.assertEqual(self.registry_snapshot(), before)

    def test_measurement_mask_observed_zero_and_original_ids_are_preserved(self):
        mask = np.ones(self.heldout_values.shape, dtype=bool)
        mask[0, 1] = False
        mask[2, 0] = False
        changed = self.heldout_values.copy()
        changed[~mask] = np.nan
        self.write_fixture(self.heldout_path, HELDOUT_CANONICAL, self.heldout_raw_ids,
                           changed, 'heldout-sample', mask=mask)
        block, metadata = self.load(self.heldout_path)
        np.testing.assert_array_equal(block.feature_mask.numpy(), mask)
        np.testing.assert_array_equal(block.x.numpy()[mask], changed[mask])
        self.assertTrue(bool(block.feature_mask[0, 0]))
        self.assertEqual(float(block.x[0, 0]), 0.)
        self.assert_registry_metadata(block, metadata, ['RNA:' + value for value in HELDOUT_CANONICAL])
        self.assertEqual(metadata['selected_gene_ids'], self.heldout_raw_ids)
        self.assertEqual(metadata['selected_spot_ids'], ['original-spot-0', 'original-spot-1', 'original-spot-2'])
        self.assertFalse(block.targets)
        self.assertEqual(block.condition_id, -1)
        self.assertEqual(block.transition_mode, 'disabled')

    def test_counts_values_and_selection_do_not_change_when_global_ids_are_enabled(self):
        local, local_meta = self.load(self.train_path, registry=None, layer='counts', max_genes=3, max_units=3)
        frozen, frozen_meta = self.load(self.train_path, layer='counts', max_genes=3, max_units=3)
        torch.testing.assert_close(local.x, frozen.x, rtol=0, atol=0)
        torch.testing.assert_close(local.feature_mask, frozen.feature_mask, rtol=0, atol=0)
        torch.testing.assert_close(local.pos, frozen.pos, rtol=0, atol=0)
        self.assertEqual(local_meta['selected_obs_names'], frozen_meta['selected_obs_names'])
        self.assertEqual(local_meta['selected_gene_ids'], frozen_meta['selected_gene_ids'])
        self.assertNotEqual(local_meta['feature_index_scope'], frozen_meta['feature_index_scope'])
        self.assert_registry_metadata(frozen, frozen_meta, TRAIN_KEYS[:3])

    def test_local_smoke_mode_remains_explicit_and_needs_no_canonical_column(self):
        data = ad.read_h5ad(self.heldout_path)
        del data.var['canonical_gene_id']
        data.write_h5ad(self.heldout_path)
        block, metadata = self.load(self.heldout_path, registry=None)
        torch.testing.assert_close(block.feature_ids, torch.arange(3), rtol=0, atol=0)
        self.assertEqual(metadata['feature_index_scope'], 'local_smoke_only')
        self.assertIsNone(metadata['selected_canonical_keys'])
        self.assertNotIn('registry_sha256', metadata)
        self.assertEqual(metadata['selected_gene_ids'], self.heldout_raw_ids)

    def test_loader_never_refits_registry_or_mutates_sources_on_heldout_read(self):
        before_registry = self.registry_snapshot()
        before_files = {path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
                        for path in (self.train_path, self.heldout_path)}
        with mock.patch.object(self.Registry, 'from_training_keys',
                               side_effect=AssertionError('loader must not fit a new registry')):
            block, metadata = self.load(self.heldout_path)
            self.assert_registry_metadata(block, metadata, ['RNA:' + value for value in HELDOUT_CANONICAL])
        self.assertEqual(self.registry_snapshot(), before_registry)
        after_files = {path: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
                       for path in before_files}
        self.assertEqual(after_files, before_files)

    def test_saved_training_registry_restores_same_loader_ids_version_and_fingerprint(self):
        path = self.root / 'frozen-training-registry.json'
        self.registry.save(path)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        restored = self.Registry.load(path, expected_reference_version=REFERENCE_VERSION)
        original, original_meta = self.load(self.heldout_path)
        reloaded, reloaded_meta = self.load(self.heldout_path, registry=restored)
        torch.testing.assert_close(original.feature_ids, reloaded.feature_ids, rtol=0, atol=0)
        self.assert_registry_metadata(reloaded, reloaded_meta,
                                      ['RNA:' + value for value in HELDOUT_CANONICAL], restored)
        self.assertEqual(original_meta['registry_sha256'], reloaded_meta['registry_sha256'])
        self.assertEqual(self.registry_snapshot(restored), self.registry_snapshot())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
        with self.assertRaises(ValueError):
            self.Registry.load(path, expected_reference_version='different-reference-v2')


if __name__ == '__main__':
    unittest.main(verbosity=2)
