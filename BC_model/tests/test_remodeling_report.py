"""Regressions for baseline scope, activity/weight coverage, and prediction gates."""
from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from bc_model.remodeling_report import build_remodeling_report, validate_remodeling_config


class RemodelingReportTests(unittest.TestCase):
    def make_annotation(self, unit_ids, group_ids):
        return {
            'patient_id': 'p', 'sample_id': 's', 'input_phase': 'baseline',
            'annotation_source': 'synthetic', 'unit_ids': list(unit_ids),
            'group_ids': list(group_ids),
        }

    def make_config(self, annotation=None, **overrides):
        config = {
            'coordinate_unit': 'um', 'radius_um': 1.1, 'min_gene_coverage': 1.0,
            'cytotoxic_threshold': 2.0, 'exhaustion_threshold': 1.0,
            'annotations': [] if annotation is None else [annotation],
        }
        config.update(overrides)
        return validate_remodeling_config(config)

    def build(self, config, *, before, before_mask, feature_keys, gene_sets,
              coordinates=None, group_ids=None, unit_ids=None, **kwargs):
        return build_remodeling_report(
            config, patient_id='p', sample_id='s', unit_kind='cell',
            feature_keys=feature_keys, gene_sets=gene_sets,
            before=np.asarray(before, dtype=float), before_mask=np.asarray(before_mask, dtype=bool),
            coordinates=coordinates, group_ids=group_ids, unit_ids=unit_ids, **kwargs)

    def test_annotation_group_ids_are_required_ordered_integer_vector(self):
        annotation = self.make_annotation(['a', 'b'], [0, 1])
        self.make_config(annotation)  # Explicit valid membership is accepted.
        invalid = {
            'missing': None,
            'too_short': [0],
            'too_long': [0, 1, 2],
            'boolean': [0, True],
            'float': [0, 1.0],
            'string': [0, '1'],
            'null': [0, None],
        }
        for case, groups in invalid.items():
            with self.subTest(case=case):
                candidate = copy.deepcopy(annotation)
                if case == 'missing':
                    del candidate['group_ids']
                else:
                    candidate['group_ids'] = groups
                with self.assertRaises(ValueError):
                    self.make_config(candidate)

    def test_changed_unit_group_membership_makes_spatial_unavailable(self):
        annotation = self.make_annotation(['a', 'b'], [0, 1])
        annotation.update({
            'cd8_definition': 'synthetic CD8', 'cd8_mask': [1, 1],
            'effector_mask': [1, 1],
            'groups': [
                {'group_id': 0, 'tumor_polygons': [[-1, -1], [1, -1], [1, 1], [-1, 1]]},
                {'group_id': 1, 'tumor_polygons': [[99, -1], [101, -1], [101, 1], [99, 1]]},
            ],
        })
        config = self.make_config(annotation)
        args = dict(before=[[1], [1]], before_mask=[[1], [1]], feature_keys=['RNA:A'],
                    gene_sets={}, coordinates=[[0, 0], [100, 0]], unit_ids=['a', 'b'])
        aligned = self.build(config, **args, group_ids=[0, 1])['spatial']['before']
        self.assertNotEqual(aligned['status'], 'unavailable')
        for group in aligned['groups']:
            self.assertEqual(group['immune_exclusion_distance_um']['status'], 'available')
            self.assertEqual(group['immune_exclusion_distance_um']['value'], 1)
        # Same unit ID order and same set of group IDs are not sufficient.
        mismatched = self.build(config, **args, group_ids=[1, 0])['spatial']['before']
        self.assertEqual(mismatched['status'], 'unavailable')
        self.assertIn('reason', mismatched)
        missing = self.build(config, **args, group_ids=None)['spatial']['before']
        self.assertEqual(missing['status'], 'unavailable')

    def test_weights_and_rna_derived_activity_are_both_available(self):
        annotation = self.make_annotation(['tumor', 'cd8'], [0, 0])
        annotation.update({
            'tumor_definition': 'synthetic tumor', 'cd8_definition': 'synthetic CD8',
            'tumor_mask': [1, 0], 'cd8_mask': [0, 1],
            'cd8_weights': [0, 2], 'state_valid': [True, True],
        })
        report = self.build(
            self.make_config(annotation), before=[[0, 0], [2, 0]], before_mask=[[1, 1], [1, 1]],
            feature_keys=['RNA:C', 'RNA:E'],
            gene_sets={'cytotoxicity': ['RNA:C'], 'exhaustion': ['RNA:E']},
            coordinates=[[0, 0], [1, 0]], group_ids=[0, 0], unit_ids=['tumor', 'cd8'])
        group = report['spatial']['before']['groups'][0]
        effective = group['effective_neighbor_frequency']
        weighted = group['state_weighted_enrichment']
        self.assertEqual((effective['status'], effective['value']), ('unavailable', None))
        self.assertEqual((weighted['status'], weighted['value']), ('available', 2.0))
        self.assertIsNone(report['functional']['before']['active_nonexhausted']['n_positive'])
        json.dumps(report, allow_nan=False)

    def test_rna_and_weight_observation_masks_are_independent(self):
        annotation = self.make_annotation(['t0', 'c0', 't1', 'c1'], [0, 0, 0, 0])
        annotation.update({
            'tumor_definition': 'synthetic tumor', 'cd8_definition': 'synthetic CD8',
            'tumor_mask': [1, 0, 1, 0], 'cd8_mask': [0, 1, 0, 1],
            # c0 has a valid weight; c1 has unknown weight.
            'cd8_weights': [0, 2, 0, None], 'state_valid': [True, True, True, False],
        })
        report = self.build(
            self.make_config(annotation),
            # c0 lacks one required cytotoxic gene; c1 has observed active RNA.
            before=[[0, 0, 0], [4, np.nan, 0], [0, 0, 0], [2, 2, 0]],
            before_mask=[[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]],
            feature_keys=['RNA:C', 'RNA:X', 'RNA:E'],
            gene_sets={'cytotoxicity': ['RNA:C', 'RNA:X'], 'exhaustion': ['RNA:E']},
            coordinates=[[0, 0], [1, 0], [10, 0], [11, 0]],
            group_ids=[0, 0, 0, 0], unit_ids=['t0', 'c0', 't1', 'c1'])
        group = report['spatial']['before']['groups'][0]
        effective, weighted = group['effective_neighbor_frequency'], group['state_weighted_enrichment']
        self.assertEqual(effective['status'], 'unavailable')
        self.assertIsNone(effective['value'])
        self.assertIsNone(effective['n_positive_tumor_centers'])
        # Eligible units are t0, c0, t1. Only t0 has an eligible neighbor:
        # local mean 2 / group weighted reference (2/3) = 3.
        self.assertEqual(weighted['status'], 'available')
        self.assertAlmostEqual(weighted['value'], 3.0)
        self.assertEqual(weighted['n_cd8_state_observed'], 1)
        self.assertEqual(weighted['n_cd8_state_excluded'], 1)
        json.dumps(report, allow_nan=False)

    def test_missing_activity_threshold_does_not_disable_weights(self):
        annotation = self.make_annotation(['tumor', 'cd8'], [0, 0])
        annotation.update({
            'tumor_definition': 'synthetic tumor', 'cd8_definition': 'synthetic CD8',
            'tumor_mask': [1, 0], 'cd8_mask': [0, 1],
            'cd8_weights': [0, 2], 'state_valid': [True, True],
        })
        raw = {'coordinate_unit': 'um', 'radius_um': 1.1, 'min_gene_coverage': 1.0,
               'cytotoxic_threshold': 2.0, 'annotations': [annotation]}
        report = self.build(
            validate_remodeling_config(raw), before=[[0, 0], [2, 0]], before_mask=[[1, 1], [1, 1]],
            feature_keys=['RNA:C', 'RNA:E'],
            gene_sets={'cytotoxicity': ['RNA:C'], 'exhaustion': ['RNA:E']},
            coordinates=[[0, 0], [1, 0]], group_ids=[0, 0], unit_ids=['tumor', 'cd8'])
        group = report['spatial']['before']['groups'][0]
        self.assertEqual(group['effective_neighbor_frequency']['status'], 'unavailable')
        self.assertEqual(group['state_weighted_enrichment']['status'], 'available')
        self.assertEqual(group['state_weighted_enrichment']['value'], 2.0)

    def test_after_activity_requires_explicit_paired_feature_coverage(self):
        config = self.make_config()
        args = dict(before=[[0, 0], [0, 0]], before_mask=[[1, 1], [1, 1]],
                    feature_keys=['RNA:C', 'RNA:E'],
                    gene_sets={'cytotoxicity': ['RNA:C'], 'exhaustion': ['RNA:E']},
                    after=np.array([[2, 0], [3, 0]], dtype=float),
                    after_mask=np.ones((2, 2), dtype=bool))
        without = self.build(config, **args, after_activity_mask=None)['functional']['after']
        self.assertEqual(without['gene_sets']['cytotoxicity']['status'], 'available')
        self.assertEqual(without['gene_sets']['cytotoxicity']['mean_score'], 2.5)
        self.assertEqual(without['active_nonexhausted']['status'], 'unavailable')
        self.assertIsNone(without['active_nonexhausted']['n_positive'])

        # Unit 1 has no paired coverage for exhaustion; its activity is unknown,
        # while the regular expression summary still uses the full after_mask.
        partially = self.build(config, **args, after_activity_mask=np.array([[1, 1], [1, 0]], dtype=bool))
        stage = partially['functional']['after']
        self.assertEqual(stage['gene_sets']['cytotoxicity']['n_available_units'], 2)
        self.assertEqual(stage['gene_sets']['exhaustion']['n_available_units'], 2)
        activity = stage['active_nonexhausted']
        self.assertEqual(activity['status'], 'unavailable')
        self.assertIsNone(activity['n_positive'])
        json.dumps(partially, allow_nan=False)

    def test_after_activity_mask_cannot_exceed_prediction_coverage(self):
        config = self.make_config()
        # Inconsistent provenance is rejected rather than revealing an
        # otherwise-masked predicted feature as a measured activity score.
        with self.assertRaisesRegex(ValueError, 'mask|coverage'):
            self.build(
                config, before=[[0, 0], [0, 0]], before_mask=[[1, 1], [1, 1]],
                feature_keys=['RNA:C', 'RNA:E'],
                gene_sets={'cytotoxicity': ['RNA:C'], 'exhaustion': ['RNA:E']},
                after=np.array([[2, 0], [3, 0]], dtype=float),
                after_mask=np.array([[1, 1], [1, 0]], dtype=bool),
                after_activity_mask=np.ones((2, 2), dtype=bool))


if __name__ == '__main__':
    unittest.main()
