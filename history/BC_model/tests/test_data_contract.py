"""Independent data-contract checks; run with standard-library unittest.

Only temporary fixture H5ADs are written. Real inputs remain read-only and are
read in small selections. These tests assert engineering contracts, not efficacy.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True

import numpy as np
import torch

torch.set_num_threads(2)


class TensorTreeAssertions:
    def assertTreeEqual(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertIsInstance(right, torch.Tensor)
            self.assertEqual(left.dtype, right.dtype)
            torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                with self.subTest(key=key):
                    self.assertTreeEqual(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assertTreeEqual(a, b)
        else:
            self.assertEqual(left, right)


class ObservationContractTests(TensorTreeAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        schema = importlib.import_module('bc_model.schemas')
        cls.ObservationBlock = schema.ObservationBlock
        cls.config = schema.ModelConfig(n_features=12, n_cell_types=3,
                                       d_model=8, u_dim=2, n_conditions=3)

    def block(self, **overrides):
        kwargs = dict(
            x=torch.tensor([[0., 1., 2., 3.], [4., 0., 6., 7.], [8., 9., 0., 11.]]),
            feature_ids=torch.tensor([7, 1, 10, 3], dtype=torch.long),
            feature_mask=torch.ones(4, dtype=torch.bool),
            pos=torch.tensor([[0., 0.], [1., 0.], [0., 1.]]),
            group_ids=torch.tensor([0, 0, 1], dtype=torch.long),
            sample_id='sample-A', patient_id='patient-A')
        kwargs.update(overrides)
        return self.ObservationBlock(**kwargs)

    def assertInvalid(self, **overrides):
        with self.assertRaises(ValueError):
            self.block(**overrides).validate(self.config)

    def test_valid_block_properties_and_optional_modalities(self):
        for modality in ('rna', 'protein', 'image_embedding'):
            with self.subTest(modality=modality):
                block = self.block(modality=modality, pos=None, group_ids=None)
                self.assertIs(block.validate(self.config), block)
                self.assertEqual(block.n_obs, 3)
                self.assertEqual(block.n_features, 4)
                self.assertIsNone(block.pos)
                self.assertIsNone(block.pi_prior)
        self.assertInvalid(modality='raw_image')

    def test_unmeasured_nan_is_allowed_in_both_mask_layouts(self):
        for mask in (torch.tensor([True, False, True, True]),
                     torch.tensor([[True, False, True, True]] * 3)):
            with self.subTest(shape=tuple(mask.shape)):
                x = self.block().x.clone()
                x[:, 1] = float('nan')
                self.block(x=x, feature_mask=mask).validate(self.config)

    def test_measured_nan_or_infinity_is_rejected(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                x = self.block().x.clone()
                x[0, 0] = value
                self.assertInvalid(x=x)

    def test_all_missing_observation_is_rejected(self):
        self.assertInvalid(feature_mask=torch.zeros(4, dtype=torch.bool))
        mask = torch.ones(3, 4, dtype=torch.bool)
        mask[1] = False
        self.assertInvalid(feature_mask=mask)

    def test_empty_observations_or_feature_axis_is_rejected(self):
        self.assertInvalid(x=torch.empty(0, 4), pos=None, group_ids=None)
        self.assertInvalid(x=torch.empty(3, 0), feature_ids=torch.empty(0, dtype=torch.long),
                           feature_mask=torch.empty(0, dtype=torch.bool))

    def test_invalid_measurement_mask_dtype_or_shape_is_rejected(self):
        for mask in (torch.ones(4), torch.ones(3, dtype=torch.bool),
                     torch.ones(3, 3, dtype=torch.bool), torch.ones(3, 4, 1, dtype=torch.bool)):
            with self.subTest(dtype=mask.dtype, shape=tuple(mask.shape)):
                self.assertInvalid(feature_mask=mask)

    def test_invalid_feature_identity_is_rejected(self):
        for ids in (torch.tensor([1, 1, 2, 3]), torch.tensor([-1, 1, 2, 3]),
                    torch.tensor([12, 1, 2, 3]), torch.tensor([1, 2, 3]),
                    torch.tensor([1., 2., 3., 4.])):
            with self.subTest(ids=ids.tolist()):
                self.assertInvalid(feature_ids=ids)

    def test_invalid_expression_rank_is_rejected(self):
        for shape in ((12,), (3, 4, 1)):
            with self.subTest(shape=shape):
                self.assertInvalid(x=torch.ones(shape))

    def test_position_and_group_shape_are_validated(self):
        self.assertInvalid(pos=torch.ones(3, 3))
        self.assertInvalid(pos=torch.tensor([[0., 0.], [float('nan'), 0.], [1., 1.]]))
        self.assertInvalid(group_ids=torch.tensor([0, 1]))
        self.assertInvalid(group_ids=torch.tensor([0., 0., 1.]))

    def test_valid_and_invalid_pi_rows_are_distinguished(self):
        prior = torch.tensor([[.2, .3, .5], [float('nan')] * 3, [0., 0., 0.]])
        valid = torch.tensor([True, False, False])
        block = self.block(pi_prior=prior, pi_valid=valid, pi_source='fixture', pi_kind='proportions')
        block.validate(self.config)
        self.assertTreeEqual(block.pi_valid, valid)
        self.assertTrue(torch.isnan(block.pi_prior[1]).all())

    def test_invalid_valid_pi_rows_are_rejected(self):
        rows = ([.2, .3, .4], [-.2, .5, .7], [float('nan'), .5, .5],
                [float('inf'), 0., 0.], [0., 0., 0.])
        for row in rows:
            with self.subTest(row=row):
                self.assertInvalid(pi_prior=torch.tensor([row, [.2, .3, .5], [.2, .3, .5]]))

    def test_pi_shapes_masks_and_confidence_are_validated(self):
        prior = torch.tensor([[.2, .3, .5]] * 3)
        self.assertInvalid(pi_prior=torch.ones(3, 2) / 2)
        self.assertInvalid(pi_prior=prior, pi_valid=torch.ones(2, dtype=torch.bool))
        self.assertInvalid(pi_prior=prior, pi_valid=torch.ones(3))
        for confidence in (torch.tensor([1.1, .5, .5]), torch.tensor([-.1, .5, .5]),
                           torch.tensor([float('nan'), .5, .5]), torch.ones(2)):
            with self.subTest(confidence=confidence.tolist()):
                self.assertInvalid(pi_prior=prior, pi_confidence=confidence)

    def test_lr_validity_mask_is_distinct_from_zero_values_and_missing_pi(self):
        prior = torch.tensor([[.2, .3, .5]] * 3)
        lr = torch.zeros(3, 3, 3)
        self.assertInvalid(lr_prior=lr)
        self.assertInvalid(lr_valid=torch.ones(3, dtype=torch.bool))
        self.block(pi_prior=prior, lr_prior=lr, lr_valid=torch.ones(3, dtype=torch.bool)).validate(self.config)
        lr[1] = float('nan')
        self.block(pi_prior=prior, lr_prior=lr,
                   lr_valid=torch.tensor([True, False, True])).validate(self.config)
        self.assertInvalid(pi_prior=prior, lr_prior=lr, lr_valid=torch.ones(3, dtype=torch.bool))
        self.assertInvalid(pi_prior=prior, lr_prior=torch.zeros(3, 3, 2))
        self.assertInvalid(pi_prior=prior, lr_prior=torch.zeros(3, 3, 3), lr_valid=torch.ones(3))

    def test_unknown_condition_is_not_control(self):
        unknown = self.block()
        unknown.validate(self.config)
        self.assertEqual(unknown.condition_id, -1)
        self.assertEqual(unknown.transition_mode, 'disabled')
        self.assertFalse(unknown.horizon_known)
        self.assertInvalid(condition_id=-1, transition_mode='drug')
        self.block(condition_id=0, transition_mode='drug').validate(self.config)
        cohort = self.block(condition_id=-1, transition_mode='cohort')
        cohort.validate(self.config)
        self.assertEqual(cohort.condition_id, -1)

    def test_invalid_mode_condition_and_area_are_rejected(self):
        self.assertInvalid(transition_mode='control')
        self.assertInvalid(condition_id=self.config.n_conditions, transition_mode='drug')
        for area in (0., -1., float('nan'), float('inf')):
            with self.subTest(area=area):
                self.assertInvalid(density_enabled=True, target_area=area)
        self.block(density_enabled=False, target_area=None).validate(self.config)
        self.block(density_enabled=True, target_area=10.).validate(self.config)

    def test_explicit_false_target_mask_is_preserved(self):
        block = self.block(targets={'response': torch.tensor(float('nan'))},
                           target_masks={'response': False})
        block.validate(self.config)
        self.assertIs(block.target_masks['response'], False)

    def test_nonboolean_target_masks_are_rejected(self):
        for mask in (1, 'false', torch.ones(3)):
            with self.subTest(mask=str(mask)):
                self.assertInvalid(target_masks={'phenotype': mask})

    def test_to_meta_moves_nested_tensors_without_mutating_original(self):
        block = self.block(targets={'response': torch.tensor(1.)},
                           target_masks={'response': torch.tensor(True)},
                           metadata={'nested': [torch.tensor([2.]), {'t': torch.tensor([3.])}]})
        moved = block.to('meta')
        for tensor in (moved.x, moved.feature_ids, moved.feature_mask, moved.pos, moved.group_ids,
                       moved.targets['response'], moved.target_masks['response'],
                       moved.metadata['nested'][0], moved.metadata['nested'][1]['t']):
            self.assertEqual(tensor.device.type, 'meta')
        self.assertEqual(block.x.device.type, 'cpu')
        self.assertEqual(block.metadata['nested'][1]['t'].device.type, 'cpu')

    def test_to_returns_new_block_and_recursively_moves_tensors(self):
        block = self.block(targets={'post_programs': torch.tensor([1., 2.])},
                           target_masks={'post_programs': torch.tensor([True, False])},
                           metadata={'source': 'fixture', 'nested': {'tensor': torch.tensor([2.])}})
        moved = block.to('cpu')
        self.assertIsNot(moved, block)
        self.assertEqual(moved.sample_id, block.sample_id)
        self.assertEqual(moved.patient_id, block.patient_id)
        for field in dataclasses.fields(block):
            self.assertTreeEqual(getattr(block, field.name), getattr(moved, field.name))


class SpatialGraphContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build_graph = staticmethod(importlib.import_module('bc_model.data.graphs').build_spatial_graph)

    def check_graph(self, edges, pos, groups):
        self.assertEqual(edges.dtype, torch.long)
        self.assertEqual(edges.ndim, 2)
        self.assertEqual(edges.shape[0], 2)
        pairs = [tuple(edge) for edge in edges.t().tolist()]
        self.assertEqual(len(pairs), len(set(pairs)), 'duplicate edges change message weights')
        for source, destination in pairs:
            self.assertNotEqual(source, destination)
            self.assertLess(source, len(pos))
            self.assertLess(destination, len(pos))
            self.assertGreaterEqual(source, 0)
            self.assertGreaterEqual(destination, 0)
            self.assertEqual(int(groups[source]), int(groups[destination]))
            self.assertIn((destination, source), pairs)

    def test_group_boundaries_hold_even_for_coincident_coordinates(self):
        pos = torch.tensor([[0., 0.], [1., 0.], [0., 0.], [1., 0.], [0., 0.]])
        groups = torch.tensor([10, 10, 25, 25, 99])
        edges = self.build_graph(pos, group_ids=groups, k=4)
        self.check_graph(edges, pos, groups)
        self.assertEqual(set(map(tuple, edges.t().tolist())), {(0, 1), (1, 0), (2, 3), (3, 2)})

    def test_maximum_distance_is_honored(self):
        pos = torch.tensor([[0., 0.], [1., 0.], [50., 0.], [0., 1.]])
        groups = torch.zeros(4, dtype=torch.long)
        edges = self.build_graph(pos, group_ids=groups, k=3, max_distance=1.1)
        self.check_graph(edges, pos, groups)
        distances = torch.linalg.vector_norm(pos[edges[0]] - pos[edges[1]], dim=1)
        self.assertTrue(torch.all(distances <= 1.1))
        self.assertNotIn(2, edges.flatten().tolist())
        self.assertGreater(edges.shape[1], 0)

    def test_missing_positions_singletons_and_separate_groups_have_no_edges(self):
        empty = self.build_graph(None)
        self.assertEqual(tuple(empty.shape), (2, 0))
        self.assertEqual(empty.dtype, torch.long)
        for pos, groups in ((torch.zeros(1, 2), None),
                            (torch.zeros(3, 2), torch.tensor([2, 7, 11]))):
            with self.subTest(n=len(pos)):
                self.assertEqual(tuple(self.build_graph(pos, group_ids=groups).shape), (2, 0))

    def test_graph_is_deterministic_and_defaults_to_one_group(self):
        pos = torch.tensor([[0., 0.], [2., 0.], [5., 0.], [9., 0.]])
        first = self.build_graph(pos, k=1)
        second = self.build_graph(pos, k=1)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.check_graph(first, pos, torch.zeros(4, dtype=torch.long))
        self.assertGreater(first.shape[1], 0)


class SyntheticContractTests(TensorTreeAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        schema = importlib.import_module('bc_model.schemas')
        cls.config = schema.ModelConfig(n_features=20, n_cell_types=3, d_model=8,
                                       n_programs=3, n_distribution_points=5, u_dim=2)
        cls.make = staticmethod(importlib.import_module('bc_model.data.synthetic').make_synthetic)

    def test_seed_reproduces_all_generated_fields_and_other_seed_changes_data(self):
        first = self.make(self.config, seed=17, n_units=9, n_post=7, patient_id='seed-case')
        second = self.make(self.config, seed=17, n_units=9, n_post=7, patient_id='seed-case')
        first.validate(self.config)
        for field in dataclasses.fields(first):
            with self.subTest(field=field.name):
                self.assertTreeEqual(getattr(first, field.name), getattr(second, field.name))
        third = self.make(self.config, seed=18, n_units=9, n_post=7, patient_id='seed-case')
        self.assertFalse(torch.equal(first.x, third.x))

    def test_synthetic_labels_have_explicit_provenance_and_distinct_patients(self):
        first = self.make(self.config, seed=3, n_units=8, patient_id='train-patient')
        second = self.make(self.config, seed=3, n_units=8, patient_id='test-patient')
        self.assertEqual(first.patient_id, 'train-patient')
        self.assertEqual(second.patient_id, 'test-patient')
        self.assertIn('synthetic', json.dumps(first.metadata, default=str).lower())
        required = {'post_composition', 'post_density', 'post_counts', 'post_programs',
                    'post_distribution', 'post_spatial', 'response', 'communication_delta'}
        self.assertTrue(required.issubset(first.targets), required - set(first.targets))
        self.assertTrue(first.density_enabled)
        self.assertGreater(first.target_area, 0)

    def test_synthetic_lr_is_not_reconstructed_from_pi_outer_product(self):
        block = self.make(self.config, seed=3, n_units=8, with_pi=True)
        self.assertIsNotNone(block.lr_prior)
        pi_product = block.pi_prior[:, :, None] * block.pi_prior[:, None, :]
        self.assertFalse(torch.allclose(block.lr_prior, pi_product),
                         'synthetic LR evidence must be independently generated, not a pi outer product')
        self.assertIn('synthetic', json.dumps(block.metadata, default=str).lower())

    def test_no_pi_uses_none_not_fabricated_zero_or_uniform_prior(self):
        block = self.make(self.config, seed=9, n_units=8, with_pi=False)
        block.validate(self.config)
        self.assertIsNone(block.pi_prior)
        self.assertIsNone(block.lr_prior)
        self.assertIn('composition_base', block.targets)

    def test_nonspatial_synthetic_does_not_fabricate_positions(self):
        block = self.make(self.config, seed=9, n_units=8, spatial=False)
        block.validate(self.config)
        self.assertIsNone(block.pos)


class H5ADContractTests(TensorTreeAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from h5ad_fixture_options import portable_fixture_strings
        portable_fixture_strings(cls)
        cls.loader = staticmethod(importlib.import_module('bc_model.data.h5ad').load_h5ad_block)
        cls.ad = importlib.import_module('anndata')
        cls.pd = importlib.import_module('pandas')
        cls.sp = importlib.import_module('scipy.sparse')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='bc_model_test_data_')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'fixture.h5ad'
        self.samples = ['S-B', 'S-A'] * 7
        self.obs_names = [f'{sample}::barcode-{i:02d}' for i, sample in enumerate(self.samples)]
        self.gene_ids = ['ENSG000009', 'SYMBOL:TP53', 'ENSG000001.3', 'unmapped:alpha',
                         'HGNC:OTHER', 'ENSG_X', 'GENE7', 'ID:8', 'ID:9']
        self.symbols = ['DUP', 'TP53', 'DUP', '', 'OTHER', 'X', 'G7', 'G8', 'G9']
        rng = np.random.default_rng(5)
        self.counts = rng.integers(0, 15, size=(14, 9)).astype(np.float32)
        self.counts[:, 0] += 1
        self.stored = (self.counts % 5) * np.float32(.25)
        self.positions = np.column_stack((np.arange(14), np.arange(14) ** 2)).astype(np.float32)
        self.write_fixture()

    def write_fixture(self, sparse_format='csr', samples=None, patients=None,
                      spatial=True, counts=True, pi=True):
        samples = self.samples if samples is None else samples
        patients = [s.replace('S-', 'P-') for s in samples] if patients is None else patients
        obs = self.pd.DataFrame({
            'sample_id': samples, 'patient_id': patients,
            'spot_id': [f'raw-spot-{i // 2:02d}' for i in range(14)],
            'condition_raw': ['unverified-control'] * 14,
            'condition_id': [''] * 14, 'response_label': ['unverified-responder'] * 14,
        }, index=self.obs_names)
        var = self.pd.DataFrame({'gene_symbol': self.symbols,
                                'feature_id': ['raw-' + g for g in self.gene_ids],
                                'canonical_gene_id': self.gene_ids}, index=self.gene_ids)
        constructor = self.sp.csr_matrix if sparse_format == 'csr' else self.sp.csc_matrix
        adata = self.ad.AnnData(X=constructor(self.stored), obs=obs, var=var)
        if counts:
            adata.layers['counts'] = constructor(self.counts)
        if spatial:
            adata.obsm['spatial'] = self.positions.copy()
        adata.obsm['X_umap'] = np.ones((14, 2), dtype=np.float32) * 100
        if pi:
            adata.obsm['pi'] = np.tile(np.array([[.2, .3, .5]], dtype=np.float32), (14, 1))
            adata.uns['pi_cell_types'] = ['type-A', 'type-B', 'type-C']
        adata.write_h5ad(self.path)

    def load(self, **kwargs):
        args = dict(sample_id='S-A', max_units=4, max_genes=5, seed=11, layer=None)
        args.update(kwargs)
        return self.loader(self.path, **args)

    def selected_rows(self, metadata):
        names = metadata['selected_obs_names']
        self.assertEqual(len(names), len(set(names)))
        rows = [self.obs_names.index(name) for name in names]
        self.assertEqual(rows, sorted(rows), 'selected rows must retain original file order')
        return rows

    def assert_no_clinical_labels(self, block):
        self.assertEqual(block.condition_id, -1)
        self.assertEqual(block.transition_mode, 'disabled')
        self.assertFalse(block.horizon_known)
        self.assertFalse(block.density_enabled)
        self.assertIsNone(block.target_area)
        for key in list(block.targets) + list(block.target_masks):
            if key.startswith('post_') or key in ('response', 'communication_delta'):
                self.assertNotIn(key, block.targets, 'unverified real data must not gain clinical targets')
                self.assertFalse(bool(torch.as_tensor(block.target_masks[key]).any()))

    def test_selects_one_sample_and_records_exact_original_identifiers(self):
        before = self.path.stat()
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        block, meta = self.load()
        rows = self.selected_rows(meta)
        self.assertEqual(len(rows), 4)
        self.assertEqual({self.samples[i] for i in rows}, {'S-A'})
        self.assertEqual(block.sample_id, 'S-A')
        self.assertEqual(block.patient_id, 'P-A')
        self.assertEqual(meta['sample_id'], 'S-A')
        self.assertEqual(meta['patient_id'], 'P-A')
        self.assertTrue(meta['patient_mapping_verified'])
        self.assertEqual(meta['selected_gene_ids'], self.gene_ids[:5])
        self.assertEqual(meta['gene_symbols'], self.symbols[:5])
        self.assertEqual(meta['selected_spot_ids'], [f'raw-spot-{i // 2:02d}' for i in rows])
        self.assertEqual(Path(meta['input_path']).resolve(), self.path.resolve())
        self.assertEqual(meta['source_size_bytes'], before.st_size)
        self.assertEqual(meta['source_mtime_ns'], before.st_mtime_ns)
        self.assertEqual(meta['selection_seed'], 11)
        torch.testing.assert_close(block.feature_ids, torch.arange(5), rtol=0, atol=0)
        np.testing.assert_array_equal(block.pos.numpy(), self.positions[rows])
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), digest)
        self.assertEqual(self.path.stat().st_mtime_ns, before.st_mtime_ns)
        self.assert_no_clinical_labels(block)

    def test_stored_expression_is_not_renormalized_and_zero_is_measured(self):
        block, meta = self.load(max_units=14, max_genes=9, layer=None)
        rows = self.selected_rows(meta)
        np.testing.assert_array_equal(block.x.numpy(), self.stored[rows])
        self.assertEqual(meta['transform'], 'stored_identity')
        mask = block.feature_mask.expand_as(block.x) if block.feature_mask.ndim == 1 else block.feature_mask
        self.assertTrue(mask.all())
        self.assertTrue((block.x == 0).any())
        self.assertTrue(mask[block.x == 0].all())

    def test_counts_transform_uses_full_source_library_log1p_cp10k(self):
        block, meta = self.load(layer='counts')
        rows = self.selected_rows(meta)
        raw = self.counts[rows, :5]
        library = self.counts[rows].sum(1, keepdims=True)
        expected = np.log1p(raw / np.maximum(library, 1) * 10000)
        np.testing.assert_allclose(block.x.numpy(), expected, rtol=1e-6, atol=1e-6)
        self.assertEqual(meta['source_layer'], 'counts')
        self.assertEqual(meta['transform'], 'log1p_cp10k_all_source_genes')
        wider, wider_meta = self.load(layer='counts', max_genes=9)
        self.assertEqual(meta['selected_obs_names'], wider_meta['selected_obs_names'])
        torch.testing.assert_close(block.x, wider.x[:, :5], rtol=1e-6, atol=1e-6)

    def test_selection_seed_is_reproducible_and_changes_selected_rows(self):
        first, first_meta = self.load(seed=3, max_units=3)
        second, second_meta = self.load(seed=3, max_units=3)
        self.assertTreeEqual(first.x, second.x)
        self.assertTreeEqual(first_meta, second_meta)
        selections = {tuple(self.load(seed=i, max_units=3)[1]['selected_obs_names']) for i in range(6)}
        self.assertGreater(len(selections), 1)

    def test_multisample_omission_and_unknown_sample_are_rejected(self):
        with self.assertRaises(ValueError):
            self.load(sample_id=None)
        with self.assertRaises(ValueError):
            self.load(sample_id='does-not-exist')

    def test_single_sample_can_be_inferred_without_inventing_patient(self):
        self.write_fixture(samples=['one-sample'] * 14, patients=[''] * 14)
        block, meta = self.load(sample_id=None)
        self.assertEqual(block.sample_id, 'one-sample')
        self.assertEqual(block.patient_id, '')
        self.assertEqual(meta['patient_id'], '')
        self.assertFalse(meta['patient_mapping_verified'])
        self.assert_no_clinical_labels(block)

    def test_one_sample_cannot_silently_mix_multiple_patients(self):
        self.write_fixture(samples=['one-sample'] * 14, patients=['P1', 'P2'] * 7)
        with self.assertRaises(ValueError):
            self.load(sample_id='one-sample', max_units=14)

    def test_missing_real_coordinates_does_not_substitute_umap(self):
        self.write_fixture(spatial=False)
        block, _ = self.load()
        self.assertIsNone(block.pos)

    def test_slide_and_fov_groups_remain_separate_after_h5ad_selection(self):
        adata = self.ad.read_h5ad(self.path)
        adata.obs['slide_ID_numeric'] = [i // 6 for i in range(14)]
        adata.obs['fov'] = [(i // 2) % 2 for i in range(14)]
        adata.obsm['spatial'] = np.column_stack((np.arange(14) % 3,
                                                (np.arange(14) // 3) % 2)).astype(np.float32)
        adata.write_h5ad(self.path)
        block, meta = self.load(max_units=14)
        rows = self.selected_rows(meta)
        keys = [(int(adata.obs.iloc[row]['slide_ID_numeric']), int(adata.obs.iloc[row]['fov']))
                for row in rows]
        self.assertGreater(len(set(keys)), 1)
        for i in range(len(rows)):
            for j in range(len(rows)):
                self.assertEqual(bool(block.group_ids[i] == block.group_ids[j]), keys[i] == keys[j])
        graph_builder = importlib.import_module('bc_model.data.graphs').build_spatial_graph
        edges = graph_builder(block.pos, group_ids=block.group_ids, k=4)
        self.assertGreater(edges.shape[1], 0)
        for i, j in edges.t().tolist():
            self.assertEqual(keys[i], keys[j])

    def test_delimiters_in_scope_names_do_not_merge_distinct_spatial_groups(self):
        adata = self.ad.read_h5ad(self.path)
        adata.obs['Run_Tissue_name'] = ['extra'] * 14
        adata.obs['fov'] = [f'fov-{i}' for i in range(14)]
        adata.obs.loc[self.obs_names[1], ['Run_Tissue_name', 'fov']] = ['A|B', 'C']
        adata.obs.loc[self.obs_names[3], ['Run_Tissue_name', 'fov']] = ['A', 'B|C']
        adata.write_h5ad(self.path)
        block, meta = self.load(max_units=14)
        rows = self.selected_rows(meta)
        first, second = rows.index(1), rows.index(3)
        self.assertNotEqual(int(block.group_ids[first]), int(block.group_ids[second]),
                            'distinct (run, FOV) tuples collided after delimiter concatenation')
        graph_builder = importlib.import_module('bc_model.data.graphs').build_spatial_graph
        edges = set(map(tuple, graph_builder(block.pos, group_ids=block.group_ids, k=4).t().tolist()))
        self.assertNotIn((first, second), edges)
        self.assertNotIn((second, first), edges)

    def test_nonbinary_source_measurement_masks_are_rejected(self):
        for storage in ('layer', 'var'):
            for invalid in (2., -1., float('nan')):
                with self.subTest(storage=storage, invalid=invalid):
                    self.write_fixture()
                    adata = self.ad.read_h5ad(self.path)
                    if storage == 'layer':
                        mask = np.ones(self.counts.shape, dtype=np.float32)
                        mask[:, 2] = invalid
                        adata.layers['measured_mask'] = self.sp.csr_matrix(mask)
                    else:
                        mask = np.ones(self.counts.shape[1], dtype=np.float32)
                        mask[2] = invalid
                        adata.var['measured'] = mask
                    adata.write_h5ad(self.path)
                    with self.assertRaises(ValueError):
                        self.load(layer=None, max_units=14)

    def test_text_false_pi_valid_is_never_coerced_to_true(self):
        adata = self.ad.read_h5ad(self.path)
        adata.obs['pi_valid'] = ['False'] * 14
        adata.write_h5ad(self.path)
        try:
            block, _ = self.load(use_pi=True, max_units=14)
        except ValueError:
            return  # Rejecting unsupported text masks is safe; truthiness is not.
        self.assertIsNotNone(block.pi_valid)
        self.assertFalse(block.pi_valid.any(), 'the text False must never become valid=True')

    def test_source_pi_valid_mask_preserves_invalid_nan_and_zero_rows(self):
        adata = self.ad.read_h5ad(self.path)
        valid = np.ones(14, dtype=bool)
        valid[[1, 5]] = False
        prior = np.tile(np.array([[.2, .3, .5]], dtype=np.float32), (14, 1))
        prior[1] = np.nan
        prior[5] = 0
        adata.obs['pi_valid'] = valid
        adata.obsm['pi'] = prior
        adata.write_h5ad(self.path)
        block, meta = self.load(use_pi=True, max_units=14)
        rows = self.selected_rows(meta)
        np.testing.assert_array_equal(block.pi_valid.numpy(), valid[rows])
        torch.testing.assert_close(block.pi_prior, torch.tensor(prior[rows]), rtol=0, atol=0, equal_nan=True)
        self.assertIsNone(block.lr_prior)
        block.validate()

    def test_invalid_valid_source_pi_is_rejected_not_silently_normalized(self):
        for row in ([2., 3., 5.], [-.2, .3, .9], [float('nan'), .3, .7]):
            with self.subTest(row=row):
                self.write_fixture()
                adata = self.ad.read_h5ad(self.path)
                adata.obsm['pi'] = np.tile(np.asarray([row], dtype=np.float32), (14, 1))
                adata.write_h5ad(self.path)
                with self.assertRaises(ValueError):
                    self.load(use_pi=True)

    def test_pi_requires_opt_in_and_does_not_fabricate_lr(self):
        default, _ = self.load()
        self.assertIsNone(default.pi_prior)
        block, meta = self.load(use_pi=True)
        self.assertEqual(tuple(block.pi_prior.shape), (4, 3))
        torch.testing.assert_close(block.pi_prior, torch.tensor([[.2, .3, .5]] * 4))
        self.assertEqual(list(meta['pi_cell_types']), ['type-A', 'type-B', 'type-C'])
        self.assertNotEqual(block.pi_source, 'unavailable')
        self.assertNotEqual(block.pi_kind, 'unavailable')
        self.assertIsNone(block.pi_confidence)
        self.assertIsNone(block.lr_prior)
        self.assert_no_clinical_labels(block)

    def test_csr_and_csc_subset_before_dense_materialization(self):
        for sparse_format in ('csr', 'csc'):
            with self.subTest(sparse_format=sparse_format):
                self.write_fixture(sparse_format=sparse_format)
                original_read = self.ad.read_h5ad
                original_csr = self.sp.csr_matrix.toarray
                original_csc = self.sp.csc_matrix.toarray
                shapes = []
                def read_guard(*args, **kwargs):
                    self.assertEqual(kwargs.get('backed'), 'r', 'H5AD must not be bulk-loaded')
                    return original_read(*args, **kwargs)
                def dense_guard(original):
                    def guarded(matrix, *args, **kwargs):
                        shapes.append(matrix.shape)
                        self.assertLessEqual(matrix.shape[0], 3, 'densified rows before sample selection')
                        self.assertLessEqual(matrix.shape[1], 4, 'densified genes before feature selection')
                        return original(matrix, *args, **kwargs)
                    return guarded
                with mock.patch.object(self.ad, 'read_h5ad', side_effect=read_guard), \
                     mock.patch.object(self.sp.csr_matrix, 'toarray', dense_guard(original_csr)), \
                     mock.patch.object(self.sp.csc_matrix, 'toarray', dense_guard(original_csc)):
                    block, meta = self.load(max_units=3, max_genes=4, layer='counts')
                self.assertEqual(tuple(block.x.shape), (3, 4))
                rows = self.selected_rows(meta)
                raw = self.counts[rows, :4]
                expected = np.log1p(raw / self.counts[rows].sum(1, keepdims=True) * 10000)
                np.testing.assert_allclose(block.x.numpy(), expected, rtol=1e-6, atol=1e-6)

    def test_unmeasured_count_placeholders_cannot_change_measured_normalization(self):
        for storage, constructor in (('csr', self.sp.csr_matrix), ('csc', self.sp.csc_matrix),
                                     ('dense', np.asarray)):
            with self.subTest(storage=storage):
                self.write_fixture()
                adata = self.ad.read_h5ad(self.path)
                measured = np.ones(self.counts.shape, dtype=bool)
                measured[:, -1] = False
                adata.layers['measured_mask'] = constructor(measured)
                first_counts = self.counts.copy()
                first_counts[:, -1] = 0
                adata.layers['counts'] = constructor(first_counts)
                adata.write_h5ad(self.path)
                first, _ = self.load(layer='counts', max_genes=5)
                second_counts = first_counts.copy()
                second_counts[:, -1] = 1e8
                adata.layers['counts'] = constructor(second_counts)
                adata.write_h5ad(self.path)
                second, _ = self.load(layer='counts', max_genes=5)
                torch.testing.assert_close(first.x, second.x, rtol=0, atol=0)

    def test_unmeasured_count_nan_is_ignored_not_treated_as_invalid_measurement(self):
        for storage, constructor in (('csr', self.sp.csr_matrix), ('csc', self.sp.csc_matrix),
                                     ('dense', np.asarray)):
            with self.subTest(storage=storage):
                self.write_fixture()
                adata = self.ad.read_h5ad(self.path)
                measured = np.ones(self.counts.shape, dtype=bool)
                measured[1::4, 1] = False
                changed = self.counts.copy()
                changed[~measured] = np.nan
                adata.layers['measured_mask'] = constructor(measured)
                adata.layers['counts'] = constructor(changed)
                adata.write_h5ad(self.path)
                block, meta = self.load(layer='counts', max_genes=5, max_units=14)
                rows = self.selected_rows(meta)
                mask = block.feature_mask.expand_as(block.x) if block.feature_mask.ndim == 1 else block.feature_mask
                np.testing.assert_array_equal(mask.numpy(), measured[rows, :5])
                self.assertTrue(torch.isfinite(block.x[mask]).all())
                block.validate()

    def test_var_measured_mask_also_excludes_missing_counts_from_library(self):
        adata = self.ad.read_h5ad(self.path)
        measured = np.ones(self.counts.shape[1], dtype=bool)
        measured[-1] = False
        adata.var['measured'] = measured
        changed = self.counts.copy()
        changed[:, -1] = np.nan
        adata.layers['counts'] = self.sp.csr_matrix(changed)
        adata.write_h5ad(self.path)
        block, meta = self.load(layer='counts', max_genes=5)
        rows = self.selected_rows(meta)
        expected = np.log1p(self.counts[rows, :5] / self.counts[rows, :-1].sum(1, keepdims=True) * 10000)
        np.testing.assert_allclose(block.x.numpy(), expected, rtol=1e-6, atol=1e-6)

    def test_zero_library_is_finite_measured_zero(self):
        self.counts[1::2] = 0
        self.write_fixture()
        block, _ = self.load(layer='counts')
        self.assertTrue(torch.isfinite(block.x).all())
        self.assertTrue((block.x == 0).all())
        self.assertTrue(block.feature_mask.all())

    def test_invalid_counts_outside_selected_panel_are_not_used_for_library_size(self):
        original = self.counts.copy()
        for value in (-1., float('nan'), float('inf')):
            with self.subTest(value=value):
                self.counts = original.copy()
                self.counts[1::2, -1] = value
                self.write_fixture()
                with self.assertRaises(ValueError):
                    self.load(layer='counts', max_genes=3)

    def test_missing_counts_layer_is_not_silently_replaced_by_x(self):
        self.write_fixture(counts=False)
        with self.assertRaises((ValueError, KeyError)):
            self.load(layer='counts')

    def test_invalid_selection_sizes_are_rejected(self):
        for args in ({'max_units': 0}, {'max_genes': 0}, {'max_units': -1}, {'max_genes': -1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.load(**args)


BRAF_PATH = Path(os.environ['BC_MODEL_BRAF_H5AD']) if os.environ.get('BC_MODEL_BRAF_H5AD') else None


@unittest.skipUnless(BRAF_PATH is not None and BRAF_PATH.is_file(), 'optional BRAF fixture not supplied')
class RealBRAFContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = staticmethod(importlib.import_module('bc_model.data.h5ad').load_h5ad_block)
        cls.ad = importlib.import_module('anndata')

    def test_small_read_preserves_source_and_never_invents_treatment_response(self):
        before = BRAF_PATH.stat()
        block, meta = self.loader(BRAF_PATH, sample_id='primary', max_units=16,
                                  max_genes=12, seed=31, layer='counts', use_pi=False)
        self.assertEqual(tuple(block.x.shape), (16, 12))
        self.assertTrue(torch.isfinite(block.x).all())
        self.assertEqual(block.sample_id, 'primary')
        self.assertEqual(block.patient_id, '')
        self.assertFalse(meta['patient_mapping_verified'])
        self.assertEqual(block.condition_id, -1)
        self.assertEqual(block.transition_mode, 'disabled')
        self.assertFalse(block.horizon_known)
        self.assertFalse(block.density_enabled)
        self.assertIsNone(block.pi_prior)
        self.assertIsNone(block.lr_prior)
        self.assertIsNone(block.target_area)
        self.assertFalse(block.targets)
        for key in ('response', 'post_composition', 'post_density', 'post_counts', 'post_programs',
                    'post_distribution', 'post_spatial', 'communication_delta'):
            self.assertFalse(bool(torch.as_tensor(block.target_masks.get(key, False)).any()))
        adata = self.ad.read_h5ad(BRAF_PATH, backed='r')
        try:
            names = meta['selected_obs_names']
            self.assertEqual(len(set(names)), 16)
            rows = adata.obs_names.get_indexer(names)
            self.assertTrue((rows >= 0).all())
            self.assertEqual(rows.tolist(), sorted(rows.tolist()))
            self.assertEqual(set(adata.obs.iloc[rows]['sample_id'].astype(str)), {'primary'})
            self.assertEqual(meta['selected_gene_ids'], list(adata.var_names[:12]))
            self.assertEqual(meta['selected_spot_ids'], list(adata.obs.iloc[rows]['spot_id'].astype(str)))
            np.testing.assert_array_equal(block.pos.numpy(), adata.obsm['spatial'][rows, :2])
        finally:
            adata.file.close()
        after = BRAF_PATH.stat()
        self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))

    def test_control_named_sample_does_not_imply_known_control_or_response(self):
        before = BRAF_PATH.stat()
        block, meta = self.loader(BRAF_PATH, sample_id='rec_ctrl', max_units=4,
                                  max_genes=6, seed=7, use_pi=False)
        self.assertEqual(block.sample_id, 'rec_ctrl')
        self.assertEqual(block.condition_id, -1)
        self.assertEqual(block.transition_mode, 'disabled')
        self.assertEqual(block.patient_id, '')
        self.assertFalse(meta['patient_mapping_verified'])
        self.assertFalse(block.targets)
        self.assertTrue(all(name.startswith('rec_ctrl::') for name in meta['selected_obs_names']))
        after = BRAF_PATH.stat()
        self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))

    def test_q05_prior_is_opt_in_estimate_without_type_specific_lr_or_labels(self):
        block, meta = self.loader(BRAF_PATH, sample_id='primary', max_units=8,
                                  max_genes=8, seed=31, use_pi=True)
        self.assertEqual(block.pi_prior.shape[0], 8)
        self.assertEqual(block.pi_prior.shape[1], len(meta['pi_cell_types']))
        valid = block.pi_valid if block.pi_valid is not None else torch.ones(8, dtype=torch.bool)
        self.assertTrue(valid.any())
        q = block.pi_prior[valid]
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue((q >= 0).all())
        torch.testing.assert_close(q.sum(1), torch.ones(len(q)), rtol=1e-4, atol=1e-4)
        self.assertNotEqual(block.pi_source, 'unavailable')
        self.assertNotEqual(block.pi_kind, 'unavailable')
        self.assertIsNone(block.pi_confidence)
        self.assertIsNone(block.lr_prior)
        self.assertNotIn('response', block.targets)
        self.assertFalse(any(key.startswith('post_') for key in block.targets))


if __name__ == '__main__':
    unittest.main(verbosity=2)
