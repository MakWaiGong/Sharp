"""Virtual supervision contracts; run with standard-library unittest."""
import math
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from bc_model.virtual_losses import compute_virtual_block_losses, compute_virtual_patient_losses
from bc_model.survival import discrete_time_survival_nll
from bc_model.virtual_tissue import VirtualTissueHead


torch.set_num_threads(2)


def example():
    expr = torch.tensor([[1., 2., float('nan')], [3., float('nan'), float('nan')]], requires_grad=True)
    std = torch.ones((2, 3), requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    tissue = {'expression': expr, 'expression_mask': mask, 'expression_std': std,
              'predicted_position': None, 'birth_displacement': None,
              'presence_logit': None, 'birth_logit': None}
    block = SimpleNamespace(feature_ids=torch.tensor([11, 5, 9]), metadata={}, pos=None, group_ids=None)
    followup = {'x': torch.tensor([[2., 1., float('nan')], [float('nan'), 3., 20.],
                                   [float('nan'), 5., 25.]]),
                'feature_ids': torch.tensor([5, 11, 8]),
                'feature_mask': torch.tensor([[True, True, False], [False, True, True],
                                               [False, True, True]])}
    return {'virtual_tissue': tissue, 'ecm': None}, block, followup


def geo_example():
    output, block, followup = example()
    block.metadata = {'spatial_unit': 'cell'}
    block.pos = torch.tensor([[0., 0.], [2., 0.]])
    positions = torch.tensor([[0., 0.], [2., 0.]], requires_grad=True)
    displacement = torch.tensor([[1., 0.], [1., 0.]], requires_grad=True)
    presence = torch.zeros(2, requires_grad=True)
    birth = torch.zeros(2, requires_grad=True)
    output['virtual_tissue'].update(predicted_position=positions, birth_displacement=displacement,
                                    presence_logit=presence, birth_logit=birth)
    followup.update(unit='cell', pos=torch.tensor([[0., 0.], [2., 0.], [4., 0.]]),
                    same_physical_roi_declared=True, coordinates_registered_declared=True)
    return output, block, followup


def type_example():
    output, block, followup = example()
    block.metadata = {'spatial_unit': 'cell'}
    # Deliberately unrelated baseline prior: it is never a follow-up label.
    block.pi_prior = torch.tensor([[1., 0.], [1., 0.]])
    output['virtual_tissue'].update(
        type_logits=torch.tensor([[math.log(3.), 0.], [0., 0.]], requires_grad=True),
        cell_type_names=['A', 'B'])
    followup.update(unit='cell', cell_type_ids=torch.tensor([0, 1, -1]),
                    cell_type_valid=torch.tensor([True, True, False]),
                    cell_type_names=['A', 'B'])
    return output, block, followup


def paired_type_example():
    output, block, followup = type_example()
    block.metadata['unit_ids'] = ['cell-a', 'cell-b']
    # Deliberately use a different expression panel: type pairing is independent.
    followup.update(x=torch.zeros((2, 2)), feature_ids=torch.tensor([91, 5]),
                    feature_mask=torch.ones((2, 2), dtype=torch.bool),
                    unit_ids=['cell-a', 'cell-b'], paired_unit_correspondence_declared=True,
                    cell_type_ids=torch.tensor([0, 1]), cell_type_valid=torch.ones(2, dtype=torch.bool))
    output['virtual_tissue']['type_logits'] = torch.tensor([[12., -12.], [-12., 12.]], requires_grad=True)
    return output, block, followup


class VirtualExpressionTests(unittest.TestCase):
    def test_unpaired_moments_ids_masks_and_gradients(self):
        output, block, post = example()
        result = compute_virtual_block_losses(output, block, post)
        self.assertEqual(result['active_tasks'], ('expression_mean', 'expression_variance'))
        self.assertAlmostEqual(result['expression_mean'].item(), .5, places=6)
        self.assertAlmostEqual(result['expression_variance'].item(), 25 / 18, places=6)
        result['total'].backward()
        grad = output['virtual_tissue']['expression'].grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(grad[0, 2].item(), 0.)
        self.assertNotEqual(grad[0, 0].item(), 0.)

    def test_no_shared_observation_does_not_fabricate_zero_target(self):
        output, block, post = example()
        post['feature_ids'] = torch.tensor([21, 22, 23])
        result = compute_virtual_block_losses(output, block, post)
        self.assertEqual(result['active_tasks'], ())
        self.assertEqual(result['total'].item(), 0.)
        result['total'].backward()
        self.assertIsNotNone(output['virtual_tissue']['expression'].grad)
        self.assertTrue(torch.equal(output['virtual_tissue']['expression'].grad, torch.zeros(2, 3)))
        post['feature_ids'] = torch.tensor([11, 5, 9])
        post['feature_mask'] = torch.zeros((3, 3), dtype=torch.bool)
        self.assertEqual(compute_virtual_block_losses(output, block, post)['active_tasks'], ())

    def test_paired_nll_requires_declaration_and_ordered_ids(self):
        output, block, _ = example()
        block.metadata['unit_ids'] = ['cell-a', 'cell-b']
        post = {'x': torch.tensor([[1., 2., 999.], [4., 999., 999.]]),
                'feature_ids': block.feature_ids.clone(),
                'feature_mask': torch.tensor([[True, True, False], [True, False, False]]),
                'unit_ids': ['cell-a', 'cell-b']}
        self.assertNotIn('paired_expression_nll', compute_virtual_block_losses(output, block, post))
        post['paired_unit_correspondence_declared'] = True
        result = compute_virtual_block_losses(output, block, post)
        self.assertAlmostEqual(result['paired_expression_nll'].item(), .5 * math.log(2 * math.pi) + 1 / 6, places=6)
        result['total'].backward()
        self.assertIsNotNone(output['virtual_tissue']['expression_std'].grad)
        self.assertTrue(torch.isfinite(output['virtual_tissue']['expression_std'].grad).all())
        post['unit_ids'] = ['cell-b', 'cell-a']
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)
        post['unit_ids'] = ['cell-a', 'cell-b']
        post['feature_ids'] = torch.tensor([5, 11, 9])
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)
        post['feature_ids'] = block.feature_ids.clone()
        post['x'] = post['x'][:1]
        post['feature_mask'] = post['feature_mask'][:1]
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)

    def test_declared_expression_groups_detect_swapped_distributions(self):
        expr = torch.tensor([[0.], [10.]], requires_grad=True)
        output = {'virtual_tissue': {'expression': expr, 'expression_std': torch.ones_like(expr),
                                     'expression_mask': torch.ones_like(expr, dtype=torch.bool)}, 'ecm': None}
        block = SimpleNamespace(feature_ids=torch.tensor([1]), metadata={}, pos=None,
                                group_ids=torch.tensor([0, 1]))
        post = {'x': torch.tensor([[10.], [0.]]), 'feature_ids': torch.tensor([1]),
                'feature_mask': torch.ones(2, 1, dtype=torch.bool), 'group_ids': torch.tensor([0, 1])}
        # Without a correspondence claim this is explicitly only a block-level objective.
        self.assertEqual(compute_virtual_block_losses(output, block, post)['expression_mean'].item(), 0.)
        post['physical_group_correspondence_declared'] = True
        result = compute_virtual_block_losses(output, block, post)
        self.assertEqual(result['expression_mean'].item(), 100.)
        result['total'].backward()
        self.assertGreater(expr.grad.abs().sum().item(), 0.)
        post['group_ids'] = torch.tensor([0, 2])
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)
        post['group_ids'] = None
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)

    def test_paired_units_cannot_change_physical_groups(self):
        output, block, post = example()
        block.metadata['unit_ids'] = ['a', 'b']
        block.group_ids = torch.tensor([0, 1])
        post = {'x': torch.ones(2, 3), 'feature_ids': block.feature_ids.clone(),
                'feature_mask': torch.ones(2, 3, dtype=torch.bool),
                'unit_ids': ['a', 'b'], 'paired_unit_correspondence_declared': True,
                'group_ids': torch.tensor([1, 0]), 'physical_group_correspondence_declared': True}
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)
        post['group_ids'] = torch.tensor([0, 1])
        self.assertIn('paired_expression_nll', compute_virtual_block_losses(output, block, post))
        post['physical_group_correspondence_declared'] = False
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)

    def test_weights_nonnegative_finite_and_active_count(self):
        output, block, post = example()
        result = compute_virtual_block_losses(output, block, post,
                    weights={'expression_mean': 2., 'expression_variance': 0.})
        self.assertEqual(result['active_tasks'], ('expression_mean',))
        self.assertAlmostEqual(result['total'].item(), 1.)
        for value in (-1., float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_virtual_block_losses(output, block, post, weights={'expression_mean': value})
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post, weights={'misspelled': 1.})

    def test_followup_random_targets_never_enter_forward(self):
        torch.manual_seed(11)
        head = VirtualTissueHead(4, 12, 2)
        z0, z1 = torch.randn(2, 4), torch.randn(2, 4)
        x = torch.randn(2, 3)
        ids = torch.tensor([11, 5, 9])
        mask = torch.ones(2, 3, dtype=torch.bool)
        block = SimpleNamespace(feature_ids=ids, metadata={}, pos=None, group_ids=None)
        before = head(z0, z1, x, ids, mask)
        for _ in range(3):
            post = {'x': torch.randn(4, 3) * 100., 'feature_ids': ids, 'feature_mask': torch.ones(4, 3, dtype=torch.bool)}
            compute_virtual_block_losses({'virtual_tissue': before, 'ecm': None}, block, post)
            after = head(z0, z1, x, ids, mask)
            self.assertTrue(torch.equal(before['expression'], after['expression']))


class VirtualTypeCompositionTests(unittest.TestCase):
    only_type = {'expression_mean': 0., 'expression_variance': 0.}

    def test_unpaired_mean_softmax_mask_weight_and_gradients(self):
        output, block, post = type_example()
        result = compute_virtual_block_losses(output, block, post)
        self.assertEqual(result['active_tasks'],
                         ('expression_mean', 'expression_variance', 'type_composition'))
        # Predicted [.625, .375] against valid labels [0, 1]: [.5, .5].
        self.assertAlmostEqual(result['type_composition'].item(), 1 / 64, places=7)
        self.assertTrue(torch.allclose(result['total'],
                        (result['expression_mean'] + result['expression_variance']
                         + result['type_composition']) / 3))
        result['total'].backward()
        for name in ('expression', 'type_logits'):
            grad = output['virtual_tissue'][name].grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)
        # A placeholder zero behind a false mask is not a real type-0 label.
        post['cell_type_ids'] = torch.tensor([0, 1, 0])
        masked_zero = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertAlmostEqual(masked_zero['type_composition'].item(), 1 / 64, places=7)
        # No row pairing: reordering or changing the number of observed cells is valid.
        post['cell_type_ids'] = torch.tensor([-1, 1, 0])
        post['cell_type_valid'] = torch.tensor([False, True, True])
        weighted = compute_virtual_block_losses(output, block, post,
                    weights={**self.only_type, 'type_composition': 2.})
        self.assertEqual(weighted['active_tasks'], ('type_composition',))
        self.assertAlmostEqual(weighted['total'].item(), 2 / 64, places=7)
        # Omitted mask means all labels are known, not that unknowns become type 0.
        post['cell_type_ids'] = torch.tensor([0, 1, 0])
        post.pop('cell_type_valid')
        all_known = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertAlmostEqual(all_known['type_composition'].item(), 1 / 576, places=7)
        post['cell_type_ids'][2] = -1
        with self.assertRaisesRegex(ValueError, 'fixed vocabulary range'):
            compute_virtual_block_losses(output, block, post, weights=self.only_type)

    def test_no_labels_or_all_masked_skip_without_fabrication_and_nan(self):
        output, block, post = type_example()
        logits = torch.full((2, 2), float('nan'), requires_grad=True)
        output['virtual_tissue']['type_logits'] = logits
        post['cell_type_ids'] = torch.tensor([-1, -1, -1])
        post['cell_type_valid'] = torch.zeros(3, dtype=torch.bool)
        # No label is observed, so type grouping is unnecessary even if declared.
        post['physical_group_correspondence_declared'] = True
        result = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertEqual(result['active_tasks'], ())
        self.assertEqual(result['total'].item(), 0.)
        result['total'].backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
        post.pop('physical_group_correspondence_declared')
        expression_grad = output['virtual_tissue']['expression'].grad
        self.assertTrue(torch.equal(expression_grad, torch.zeros_like(expression_grad)))
        post.pop('cell_type_ids')
        post.pop('cell_type_valid')
        # Baseline pi_prior and output logits must not fabricate labels.
        output['virtual_tissue']['cell_type_names'] = None
        again = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertEqual(again['active_tasks'], ())
        post['cell_type_ids'] = torch.tensor([0, 1, 0])
        output['virtual_tissue']['cell_type_names'] = ['A', 'B']
        with self.assertRaisesRegex(ValueError, 'type_logits must be finite'):
            compute_virtual_block_losses(output, block, post, weights=self.only_type)

    def test_only_cell_to_cell_activates_even_with_spot_labels(self):
        for baseline, followup in (('spot', 'cell'), ('cell', 'spot'),
                                   ('unknown', 'cell'), ('cell', None)):
            with self.subTest(baseline=baseline, followup=followup):
                output, block, post = type_example()
                block.metadata['spatial_unit'] = baseline
                post['unit'] = followup
                # No type supervision is enabled, even when names are unavailable.
                output['virtual_tissue']['cell_type_names'] = None
                result = compute_virtual_block_losses(output, block, post, weights=self.only_type)
                self.assertNotIn('type_composition', result)
                self.assertEqual(result['active_tasks'], ())
        output, block, post = type_example()
        self.assertIn('type_composition', compute_virtual_block_losses(output, block, post))

    def test_invalid_logits_vocabulary_labels_and_masks_rejected(self):
        cases = (
            ('prediction_names', None), ('prediction_names', ['A', 'A']),
            ('prediction_names', ['A']), ('prediction_names', ['', 'B']),
            ('followup_names', None), ('followup_names', ['A', 'A']),
            ('followup_names', ['B', 'A']), ('followup_names', ['A']),
            ('labels', torch.tensor([0., 1., 0.])),
            ('labels', torch.tensor([0, 1])),
            ('labels', torch.tensor([0, 2, -1])),
            ('labels', torch.tensor([-1, 1, -1])),
            ('mask', torch.tensor([1, 1, 0])),
            ('mask', torch.tensor([True, False])),
            ('logits', None), ('logits', torch.ones(3, 2)),
            ('logits', torch.ones(2, 0)), ('logits', torch.ones(2, 2, dtype=torch.long)),
        )
        for field, value in cases:
            with self.subTest(field=field, value=value):
                output, block, post = type_example()
                if field == 'prediction_names':
                    output['virtual_tissue']['cell_type_names'] = value
                elif field == 'followup_names':
                    post['cell_type_names'] = value
                elif field == 'labels':
                    post['cell_type_ids'] = value
                elif field == 'mask':
                    post['cell_type_valid'] = value
                else:
                    output['virtual_tissue']['type_logits'] = value
                with self.assertRaises(ValueError):
                    compute_virtual_block_losses(output, block, post, weights=self.only_type)
        # A disabled weight or an entirely masked set cannot bypass vocabulary checks.
        output, block, post = type_example()
        post['cell_type_names'] = ['B', 'A']
        post['cell_type_valid'] = torch.zeros(3, dtype=torch.bool)
        for weight in (0., 1.):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                compute_virtual_block_losses(output, block, post,
                        weights={**self.only_type, 'type_composition': weight})
        # An unrelated prediction tensor must not hide a missing virtual tissue.
        output, block, post = type_example()
        output['virtual_tissue'] = None
        output['response_logit'] = torch.tensor(0., requires_grad=True)
        with self.assertRaisesRegex(ValueError, 'fixed cell_type_names'):
            compute_virtual_block_losses(output, block, post, weights=self.only_type)
        block.metadata['spatial_unit'] = 'spot'
        self.assertEqual(compute_virtual_block_losses(output, block, post,
                         weights=self.only_type)['active_tasks'], ())

    def test_large_half_precision_label_count_is_finite(self):
        output, block, post = type_example()
        logits = torch.zeros((2, 2), dtype=torch.float16, requires_grad=True)
        output['virtual_tissue']['type_logits'] = logits
        count = 70000  # Exceeds the largest finite float16 value.
        post['x'] = torch.zeros((count, 3))
        post['feature_mask'] = torch.ones((count, 3), dtype=torch.bool)
        post['cell_type_ids'] = torch.zeros(count, dtype=torch.long)
        post.pop('cell_type_valid')
        result = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertAlmostEqual(result['type_composition'].item(), .25, places=7)
        result['total'].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.)

    def test_declared_groups_catch_swaps_and_require_exact_group_ids(self):
        output, block, post = type_example()
        output['virtual_tissue']['type_logits'] = torch.tensor(
            [[math.log(9.), 0.], [0., math.log(9.)]], requires_grad=True)
        block.group_ids = torch.tensor([0, 1])
        post['group_ids'] = torch.tensor([0, 1, 1])
        post['cell_type_ids'] = torch.tensor([1, 0, -1])
        # Swapped group compositions are invisible to pooled matching.
        pooled = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertAlmostEqual(pooled['type_composition'].item(), 0., places=7)
        post['physical_group_correspondence_declared'] = True
        grouped = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertAlmostEqual(grouped['type_composition'].item(), .81, places=6)
        grouped['total'].backward()
        self.assertGreater(output['virtual_tissue']['type_logits'].grad.abs().sum().item(), 0.)
        for groups in (torch.tensor([0, 2, 2]), None, torch.tensor([0., 1., 1.])):
            post['group_ids'] = groups
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                compute_virtual_block_losses(output, block, post, weights=self.only_type)
        post['group_ids'] = torch.tensor([0, 1, 1])
        block.group_ids = None
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post, weights=self.only_type)

    def test_groups_are_equal_weight_and_unobserved_group_skips_nan(self):
        output, block, post = type_example()
        output['virtual_tissue']['type_logits'] = torch.zeros((2, 2), requires_grad=True)
        block.group_ids = torch.tensor([0, 1])
        post.update(group_ids=torch.tensor([0, 1, 1]),
                    physical_group_correspondence_declared=True,
                    cell_type_ids=torch.tensor([0, 0, 1]),
                    cell_type_valid=torch.ones(3, dtype=torch.bool))
        grouped = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        # Group losses .25 and 0, irrespective of their 1:2 target cell counts.
        self.assertAlmostEqual(grouped['type_composition'].item(), .125, places=7)
        output['virtual_tissue']['type_logits'] = torch.tensor(
            [[0., 0.], [float('nan'), float('nan')]], requires_grad=True)
        post['cell_type_ids'] = torch.tensor([0, -1, -1])
        post['cell_type_valid'] = torch.tensor([True, False, False])
        result = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertAlmostEqual(result['type_composition'].item(), .25, places=7)
        result['total'].backward()
        self.assertTrue(torch.isfinite(output['virtual_tissue']['type_logits'].grad).all())
        self.assertTrue(torch.equal(output['virtual_tissue']['type_logits'].grad[1], torch.zeros(2)))

    def test_empty_prediction_or_followup_does_not_create_a_target(self):
        output, block, post = type_example()
        tissue = output['virtual_tissue']
        tissue['expression'] = torch.empty((0, 3), requires_grad=True)
        tissue['expression_mask'] = torch.empty((0, 3), dtype=torch.bool)
        tissue['expression_std'] = torch.empty((0, 3), requires_grad=True)
        tissue['type_logits'] = torch.empty((0, 2), requires_grad=True)
        result = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertEqual(result['active_tasks'], ())
        result['total'].backward()
        self.assertIsNotNone(tissue['type_logits'].grad)
        output, block, post = type_example()
        post['x'] = post['x'][:0]
        post['feature_mask'] = post['feature_mask'][:0]
        post['cell_type_ids'] = post['cell_type_ids'][:0]
        post['cell_type_valid'] = post['cell_type_valid'][:0]
        result = compute_virtual_block_losses(output, block, post, weights=self.only_type)
        self.assertEqual(result['active_tasks'], ())


class VirtualPairedTypeTests(unittest.TestCase):
    only_paired = {'expression_mean': 0., 'expression_variance': 0.,
                   'paired_expression_nll': 0., 'type_composition': 0.}

    def test_perfect_types_identity_swaps_and_independent_feature_panel(self):
        output, block, post = paired_type_example()
        logits = output['virtual_tissue']['type_logits']
        result = compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        self.assertEqual(result['active_tasks'], ('paired_type_ce',))
        self.assertLess(result['paired_type_ce'].item(), 1e-7)
        self.assertTrue(torch.allclose(result['paired_type_ce'], F.cross_entropy(logits, post['cell_type_ids'])))
        # Different panels are acceptable for type CE, but not for expression NLL.
        with self.assertRaisesRegex(ValueError, 'feature ID order'):
            compute_virtual_block_losses(output, block, post,
                                         weights={**self.only_paired, 'paired_expression_nll': 1.})
        post['cell_type_ids'] = torch.tensor([1, 0])
        swapped = compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        self.assertGreater(swapped['paired_type_ce'].item(), 20.)
        # Swapping labels preserves proportions but changes the paired row loss.
        both = {**self.only_paired, 'type_composition': 1.}
        swapped_both = compute_virtual_block_losses(output, block, post, weights=both)
        post['cell_type_ids'] = torch.tensor([0, 1])
        correct_both = compute_virtual_block_losses(output, block, post, weights=both)
        self.assertTrue(torch.equal(swapped_both['type_composition'], correct_both['type_composition']))
        self.assertGreater(swapped_both['paired_type_ce'], correct_both['paired_type_ce'])
        block.pi_prior = torch.tensor([[0., 1.], [0., 1.]])
        self.assertTrue(torch.equal(result['paired_type_ce'],
                        compute_virtual_block_losses(output, block, post, weights=self.only_paired)['paired_type_ce']))

    def test_unpaired_noncell_missing_labels_and_zero_weight_skip(self):
        output, block, post = paired_type_example()
        for flag in (False, None):
            with self.subTest(flag=flag):
                if flag is None:
                    post.pop('paired_unit_correspondence_declared', None)
                else:
                    post['paired_unit_correspondence_declared'] = flag
                post['unit_ids'] = ['wrong', 'order']
                result = compute_virtual_block_losses(output, block, post, weights=self.only_paired)
                self.assertEqual(result['active_tasks'], ())
        post['paired_unit_correspondence_declared'] = True
        post['unit_ids'] = ['cell-b', 'cell-a']
        result = compute_virtual_block_losses(output, block, post,
                    weights={**self.only_paired, 'paired_type_ce': 0.})
        self.assertEqual(result['active_tasks'], ())
        for baseline, followup in (('spot', 'cell'), ('cell', 'spot'), (None, 'cell'), ('cell', None)):
            with self.subTest(baseline=baseline, followup=followup):
                output, block, post = paired_type_example()
                block.metadata['spatial_unit'] = baseline
                post['unit'] = followup
                output['virtual_tissue']['cell_type_names'] = None
                self.assertEqual(compute_virtual_block_losses(output, block, post,
                                 weights=self.only_paired)['active_tasks'], ())
        output, block, post = paired_type_example()
        post.pop('cell_type_ids')
        output['virtual_tissue']['cell_type_names'] = None
        self.assertEqual(compute_virtual_block_losses(output, block, post,
                         weights=self.only_paired)['active_tasks'], ())
        post['paired_unit_correspondence_declared'] = 1
        with self.assertRaisesRegex(ValueError, 'must be a bool'):
            compute_virtual_block_losses(output, block, post, weights=self.only_paired)

    def test_claimed_pairing_requires_unique_ordered_ids_and_equal_counts(self):
        for case in ('reordered', 'duplicate_baseline', 'duplicate_followup', 'missing_baseline',
                     'missing_followup', 'invalid_id', 'different_counts'):
            with self.subTest(case=case):
                output, block, post = paired_type_example()
                if case == 'reordered':
                    post['unit_ids'] = ['cell-b', 'cell-a']
                elif case == 'duplicate_baseline':
                    block.metadata['unit_ids'] = ['cell-a', 'cell-a']
                elif case == 'duplicate_followup':
                    post['unit_ids'] = ['cell-a', 'cell-a']
                elif case == 'missing_baseline':
                    block.metadata.pop('unit_ids')
                elif case == 'missing_followup':
                    post.pop('unit_ids')
                elif case == 'invalid_id':
                    block.metadata['unit_ids'] = ['cell-a', '']
                else:
                    post['x'] = torch.zeros((3, 2))
                    post['feature_mask'] = torch.ones((3, 2), dtype=torch.bool)
                    post['cell_type_ids'] = torch.tensor([0, 1, 0])
                    post['cell_type_valid'] = torch.ones(3, dtype=torch.bool)
                    post['unit_ids'] = ['cell-a', 'cell-b', 'cell-c']
                with self.assertRaises(ValueError):
                    compute_virtual_block_losses(output, block, post, weights=self.only_paired)

    def test_label_mask_skips_unknown_logits_and_preserves_connected_zero(self):
        output, block, post = paired_type_example()
        logits = torch.tensor([[1., -1.], [float('nan'), float('nan')]], requires_grad=True)
        output['virtual_tissue']['type_logits'] = logits
        post['cell_type_ids'] = torch.tensor([0, -1])
        post['cell_type_valid'] = torch.tensor([True, False])
        result = compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        self.assertTrue(torch.allclose(result['paired_type_ce'], F.cross_entropy(logits[:1], torch.tensor([0]))))
        result['total'].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[0].abs().sum().item(), 0.)
        self.assertTrue(torch.equal(logits.grad[1], torch.zeros(2)))
        for invalid in (-1, 2):
            post['cell_type_ids'] = torch.tensor([invalid, -1])
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'fixed vocabulary range'):
                compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        post['cell_type_ids'] = torch.tensor([0, -1])
        post.pop('cell_type_valid')
        with self.assertRaisesRegex(ValueError, 'fixed vocabulary range'):
            compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        logits = torch.full((2, 2), float('nan'), requires_grad=True)
        output['virtual_tissue']['type_logits'] = logits
        post['cell_type_ids'] = torch.tensor([-1, 1000])
        post['cell_type_valid'] = torch.zeros(2, dtype=torch.bool)
        empty = compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        self.assertEqual(empty['active_tasks'], ())
        self.assertEqual(empty['total'].item(), 0.)
        empty['total'].backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_vocab_must_match_exactly_even_if_all_labels_masked(self):
        for side, names in (('prediction', None), ('prediction', ['A', 'A']),
                            ('prediction', ['A']), ('followup', None),
                            ('followup', ['A', 'A']), ('followup', ['B', 'A']),
                            ('followup', ['A', 'C'])):
            with self.subTest(side=side, names=names):
                output, block, post = paired_type_example()
                post['cell_type_valid'] = torch.zeros(2, dtype=torch.bool)
                if side == 'prediction':
                    output['virtual_tissue']['cell_type_names'] = names
                else:
                    post['cell_type_names'] = names
                with self.assertRaises(ValueError):
                    compute_virtual_block_losses(output, block, post, weights=self.only_paired)

    def test_multiple_groups_require_declaration_and_rowwise_correspondence(self):
        output, block, post = paired_type_example()
        block.group_ids = torch.tensor([0, 1])
        post['group_ids'] = torch.tensor([0, 1])
        post['physical_group_correspondence_declared'] = True
        self.assertIn('paired_type_ce', compute_virtual_block_losses(output, block, post,
                                                                     weights=self.only_paired))
        cases = (([0, 1], [0, 1], False), ([0, 1], [1, 0], True),
                 ([0, 1], None, True), (None, [0, 1], True),
                 ([0, 0], [1, 1], False), (None, None, True))
        for left, right, declared in cases:
            with self.subTest(left=left, right=right, declared=declared):
                output, block, post = paired_type_example()
                block.group_ids = None if left is None else torch.tensor(left)
                post['group_ids'] = None if right is None else torch.tensor(right)
                post['physical_group_correspondence_declared'] = declared
                with self.assertRaises(ValueError):
                    compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        output, block, post = paired_type_example()
        block.group_ids = torch.tensor([0., 1.])
        post['group_ids'] = torch.tensor([0, 1])
        post['physical_group_correspondence_declared'] = True
        with self.assertRaisesRegex(ValueError, 'group_ids must be long'):
            compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        # No labels cannot legitimize a false pairing declaration.
        output, block, post = paired_type_example()
        post['unit_ids'] = ['cell-b', 'cell-a']
        post['cell_type_valid'] = torch.zeros(2, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, 'identical ordered unit_ids'):
            compute_virtual_block_losses(output, block, post, weights=self.only_paired)

    def test_weights_active_count_finite_half_and_gradients(self):
        output, block, post = paired_type_example()
        logits = torch.tensor([[1.5, -.5], [-.2, .2]], dtype=torch.float16, requires_grad=True)
        output['virtual_tissue']['type_logits'] = logits
        weights = {**self.only_paired, 'paired_type_ce': 3., 'expression_mean': 2.}
        result = compute_virtual_block_losses(output, block, post, weights=weights)
        self.assertEqual(result['active_tasks'], ('expression_mean', 'paired_type_ce'))
        self.assertTrue(torch.allclose(result['total'],
                        (2 * result['expression_mean'] + 3 * result['paired_type_ce']) / 2))
        self.assertTrue(torch.isfinite(result['paired_type_ce']))
        result['total'].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
        for value in (-1., float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compute_virtual_block_losses(output, block, post,
                                             weights={**self.only_paired, 'paired_type_ce': value})
        for bad in (float('nan'), float('inf')):
            output['virtual_tissue']['type_logits'] = torch.tensor([[bad, 0.], [0., 1.]], requires_grad=True)
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'type_logits must be finite'):
                compute_virtual_block_losses(output, block, post, weights=self.only_paired)
        # Even finite logits can overflow float32 cross-entropy: do not return an infinite loss.
        output['virtual_tissue']['type_logits'] = torch.tensor([[3e38, -3e38], [0., 1.]], requires_grad=True)
        post['cell_type_ids'] = torch.tensor([1, 1])
        with self.assertRaisesRegex(ValueError, 'paired_type_ce must be finite'):
            compute_virtual_block_losses(output, block, post, weights=self.only_paired)


class VirtualGeometryAndECMTests(unittest.TestCase):
    def test_geometry_needs_registered_roi_and_real_cell_declaration(self):
        output, block, post = geo_example()
        post['coordinates_registered_declared'] = False
        self.assertFalse(any(k in compute_virtual_block_losses(output, block, post) for k in
                             ('geometry_mean', 'geometry_variance', 'expected_count')))
        post['coordinates_registered_declared'] = True
        block.metadata['spatial_unit'] = 'spot'
        self.assertNotIn('expected_count', compute_virtual_block_losses(output, block, post))
        block.metadata['spatial_unit'] = 'cell'
        result = compute_virtual_block_losses(output, block, post)
        self.assertAlmostEqual(result['expected_count'].item(), 1.)  # 2 predicted vs 3 observed
        for key in ('geometry_mean', 'geometry_variance', 'expected_count'):
            self.assertIn(key, result['active_tasks'])
        result['total'].backward()
        for key in ('predicted_position', 'birth_displacement', 'presence_logit', 'birth_logit'):
            self.assertIsNotNone(output['virtual_tissue'][key].grad)
            self.assertTrue(torch.isfinite(output['virtual_tissue'][key].grad).all())

    def test_geometry_multiple_groups_never_cross(self):
        output, block, post = geo_example()
        block.group_ids = torch.tensor([0, 1])
        post['group_ids'] = torch.tensor([0, 1, 1])
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)
        post['physical_group_correspondence_declared'] = True
        result = compute_virtual_block_losses(output, block, post)
        self.assertAlmostEqual(result['expected_count'].item(), .5)  # (1-1)^2 and (1-2)^2
        post['group_ids'] = torch.tensor([0, 2, 2])
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, post)

    def test_ecm_named_channels_reordered_and_masked(self):
        output, block, _ = example()
        pred = torch.tensor([[1., 10.], [3., float('nan')]], requires_grad=True)
        output['ecm'] = {'values': pred, 'mask': torch.tensor([[True, True], [True, False]]),
                         'channel_names': ['A', 'B']}
        post = {'registration_declared': True, 'channel_names': ['B', 'A', 'C'],
                'values': torch.tensor([[10., 2., float('nan')], [float('nan'), 4., 17.],
                                        [float('nan'), 6., 18.]]),
                'mask': torch.tensor([[True, True, False], [False, True, True], [False, True, True]])}
        result = compute_virtual_block_losses(output, block, ecm_followup=post)
        self.assertAlmostEqual(result['ecm_mean'].item(), 2.)
        self.assertAlmostEqual(result['ecm_variance'].item(), 25 / 18, places=6)
        result['total'].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(pred.grad[1, 1].item(), 0.)
        post['registration_declared'] = False
        self.assertEqual(compute_virtual_block_losses(output, block, ecm_followup=post)['active_tasks'], ())
        post['registration_declared'] = True
        post['channel_names'] = ['D', 'E', 'F']
        self.assertEqual(compute_virtual_block_losses(output, block, ecm_followup=post)['active_tasks'], ())
        post['channel_names'] = ['D', 'D', 'F']
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, ecm_followup=post)

    def test_ecm_multiple_groups_refuse_implicit_pooling(self):
        output, block, _ = example()
        output['ecm'] = {'values': torch.tensor([[1.], [9.]], requires_grad=True),
                         'mask': torch.ones(2, 1, dtype=torch.bool), 'channel_names': ['A'],
                         'group_ids': torch.tensor([0, 1])}
        post = {'registration_declared': True, 'channel_names': ['A'], 'values': torch.tensor([[9.], [1.]]),
                'mask': torch.ones(2, 1, dtype=torch.bool), 'group_ids': torch.tensor([0, 1])}
        with self.assertRaises(ValueError):
            compute_virtual_block_losses(output, block, ecm_followup=post)
        post['physical_group_correspondence_declared'] = True
        result = compute_virtual_block_losses(output, block, ecm_followup=post)
        self.assertEqual(result['ecm_mean'].item(), 64.)


class VirtualPatientTests(unittest.TestCase):
    def test_censor_before_first_bin_is_not_active_supervision(self):
        logit = torch.tensor(.4, requires_grad=True)
        hazard = torch.tensor([[.2, -.3]], requires_grad=True)
        patient = {'response_logit': logit, 'survival': {'hazard_logits': hazard}}
        result = compute_virtual_patient_losses(patient, survival_times=[.5], survival_events=[0],
                                                 time_edges=[0., 1., 2.])
        self.assertEqual(result['active_tasks'], ())
        result['total'].backward()
        self.assertTrue(torch.equal(hazard.grad, torch.zeros_like(hazard)))
        hazard = torch.tensor([[.2, -.3], [1., .1]], requires_grad=True)
        patient = {'response_logit': logit, 'survival': {'hazard_logits': hazard}}
        result = compute_virtual_patient_losses(patient, survival_times=[.5, 1.5], survival_events=[0, 1],
                                                 time_edges=[0., 1., 2.])
        expected = discrete_time_survival_nll(hazard, [.5, 1.5], [0, 1], [0., 1., 2.], mask=[False, True])
        torch.testing.assert_close(result['survival'], expected)

    def test_patient_response_survival_once_and_gradients(self):
        logit = torch.tensor(.4, requires_grad=True)
        hazard = torch.tensor([[.2, -.3], [1., .1]], requires_grad=True)
        patient = {'response_logit': logit, 'survival': {'hazard_logits': hazard},
                   'blocks': [{}, {}, {}]}
        times, events = torch.tensor([.5, 1.5]), torch.tensor([1., 0.])
        edges = [0., 1., 2.]
        result = compute_virtual_patient_losses(patient, response=1., survival_times=times,
                                                 survival_events=events, time_edges=edges)
        self.assertEqual(result['active_tasks'], ('response', 'survival'))
        self.assertTrue(torch.allclose(result['response'], F.binary_cross_entropy_with_logits(logit, torch.tensor(1.))))
        self.assertTrue(torch.allclose(result['survival'], discrete_time_survival_nll(hazard, times, events, edges)))
        self.assertTrue(torch.allclose(result['total'], (result['response'] + result['survival']) / 2))
        single_block = dict(patient, blocks=[{}])
        again = compute_virtual_patient_losses(single_block, response=1., survival_times=times,
                                               survival_events=events, time_edges=edges)
        self.assertTrue(torch.equal(result['total'], again['total']))
        result['total'].backward()
        self.assertNotEqual(logit.grad.item(), 0.)
        self.assertTrue(torch.isfinite(hazard.grad).all())
        self.assertTrue(bool((hazard.grad != 0).any()))

    def test_masked_survival_and_fail_closed_missing_head(self):
        logit = torch.tensor(0., requires_grad=True)
        patient = {'response_logit': logit, 'survival': None}
        result = compute_virtual_patient_losses(patient)
        self.assertEqual(result['active_tasks'], ())
        result['total'].backward()
        self.assertEqual(logit.grad.item(), 0.)
        with self.assertRaises(ValueError):
            compute_virtual_patient_losses(patient, survival_times=[1.], survival_events=[1.],
                                           time_edges=[0., 1.], survival_weight=0.)
        hazard = torch.zeros((1, 2), requires_grad=True)
        patient['survival'] = {'hazard_logits': hazard}
        result = compute_virtual_patient_losses(patient, survival_times=[float('nan')],
                    survival_events=[float('nan')], survival_mask=torch.tensor([False]), time_edges=[0., 1., 2.])
        self.assertEqual(result['active_tasks'], ())
        result['total'].backward()
        self.assertTrue(torch.equal(hazard.grad, torch.zeros_like(hazard)))
        result = compute_virtual_patient_losses(patient, survival_times=[float('nan')],
                    survival_events=[float('nan')], survival_mask=torch.tensor([False]))
        self.assertEqual(result['active_tasks'], ())
        with self.assertRaises(ValueError):
            compute_virtual_patient_losses(patient, survival_times=[[1.]], survival_events=[1.],
                                           survival_mask=torch.tensor([False]))
        with self.assertRaises(ValueError):
            compute_virtual_patient_losses(patient, survival_times=[1.], survival_events=[1.])
        with self.assertRaises(ValueError):
            compute_virtual_patient_losses(patient, response=2.)
        with self.assertRaises(ValueError):
            compute_virtual_patient_losses(patient, response_weight=float('nan'))


class VirtualPipelineIntegrationTests(unittest.TestCase):
    def test_real_pipeline_combined_supervision_backpropagates(self):
        from test_math_contract import make_block, make_config
        from bc_model.virtual_pipeline import VirtualBCModel
        torch.manual_seed(23)
        config = make_config()
        block = make_block(config)
        type_names = ['type-a', 'type-b', 'type-c']
        block.metadata.update(input_phase='baseline', spatial_unit='cell', cell_type_names=type_names)
        model = VirtualBCModel(config, n_ecm_features=2, ecm_channel_names=['channel-a', 'channel-b'],
                               cell_type_names=type_names,
                               survival_time_edges=[0., 1., 2.], n_survival_endpoints=2,
                               allow_cell_geometry=True)
        ecm = {'registration_declared': True, 'input_phase': 'baseline', 'patient_id': block.patient_id,
               'anchor_sample_id': block.sample_id, 'source_sample_id': 'ecm-fixture',
               'values': torch.rand(8, 2), 'mask': torch.ones(8, 2, dtype=torch.bool),
               'positions': block.pos.clone(), 'group_ids': block.group_ids.clone(),
               'anchor_indices': torch.arange(8), 'channel_names': ['channel-a', 'channel-b']}
        patient = model.forward_patient([block], ecms=[ecm])
        followup = {'x': torch.rand(5, 6), 'feature_ids': block.feature_ids.clone(),
                    'feature_mask': torch.ones(5, 6, dtype=torch.bool),
                    'unit': 'cell', 'pos': torch.tensor([[0., 0.], [1., 0.], [0., 0.], [1., 0.], [2., 2.]]),
                    'cell_type_ids': torch.tensor([0, 0, 1, 2, 1]), 'cell_type_names': type_names,
                    'group_ids': torch.tensor([10, 10, 90, 90, 90]),
                    'same_physical_roi_declared': True, 'coordinates_registered_declared': True,
                    'physical_group_correspondence_declared': True}
        ecm_post = {'registration_declared': True, 'values': torch.rand(3, 2),
                    'mask': torch.ones(3, 2, dtype=torch.bool), 'channel_names': ['channel-b', 'channel-a'],
                    'group_ids': torch.tensor([10, 90, 90]), 'physical_group_correspondence_declared': True}
        a = compute_virtual_block_losses(patient['blocks'][0], block, followup, ecm_post)
        b = compute_virtual_patient_losses(patient, response=1., survival_times=[.4, 1.6],
                                           survival_events=[1., 0.], time_edges=[0., 1., 2.])
        self.assertEqual(set(a['active_tasks']), {'expression_mean', 'expression_variance', 'ecm_mean',
                         'ecm_variance', 'geometry_mean', 'geometry_variance', 'expected_count',
                         'type_composition'})
        self.assertEqual(b['active_tasks'], ('response', 'survival'))
        (a['total'] + b['total']).backward()
        for name, param in [('expression', model.virtual_head.feature_embedding.weight),
                            ('type', model.virtual_head.type_head[-1].weight),
                            ('birth', model.virtual_head.birth_head[-1].weight),
                            ('ecm', model.ecm_head.change_readout[-1].weight),
                            ('survival', model.survival_head.conditional_head.weight)]:
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().max().item(), 0., name)


if __name__ == '__main__':
    unittest.main()
