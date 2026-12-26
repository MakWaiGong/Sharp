"""Hand-computed metrics tests; not a biological validation."""
import json
import unittest
import numpy as np
import torch
from bc_model import metrics as legacy_metrics
from bc_model.virtual_metrics import (unpaired_expression_metrics,
                                      paired_interval_coverage,
                                      harrell_c_index,
                                      patient_response_metrics,
                                      validate_response_thresholds)


class VirtualMetricsTests(unittest.TestCase):
    def test_unpaired_reorders_features_and_ignores_unmeasured_nan(self):
        predicted = [[0., 2., np.nan], [2., 4., np.nan]]
        observed = [[3., 0.], [5., 2.], [7., 4.]]
        result = unpaired_expression_metrics(predicted, [10, 20, 30],
                    [True, True, False], observed, [20, 10], [True, True])
        self.assertEqual(result['n_features'], 2)
        a, b = result['features']
        self.assertEqual(a['feature_id'], 10)
        self.assertAlmostEqual(a['mean_error'], -1.)
        self.assertAlmostEqual(a['wasserstein_1'], 1.)
        self.assertEqual(b['feature_id'], 20)
        self.assertAlmostEqual(b['mean_error'], -2.)
        self.assertAlmostEqual(b['wasserstein_1'], 2.)
        json.dumps(result, allow_nan=False)

    def test_unpaired_fully_missing_feature_is_not_zero(self):
        result = unpaired_expression_metrics([[0.]], [4], [True], [[float('nan')]], [4], [False])
        self.assertEqual(result['n_features'], 0)
        self.assertIsNone(result['mean_wasserstein_1'])
        with self.assertRaisesRegex(ValueError, 'finite'):
            unpaired_expression_metrics([[float('nan')]], [4], [True], [[0.]], [4], [True])

    def test_reject_duplicate_ids_or_invalid_mask(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            unpaired_expression_metrics([[1., 2.]], [1, 1], [True, True], [[1.]], [1], [True])
        with self.assertRaisesRegex(ValueError, 'bool'):
            unpaired_expression_metrics([[1.]], [1], [1], [[1.]], [1], [True])

    def test_torch_inputs_are_detached(self):
        x = torch.tensor([[0.], [2.]], requires_grad=True)
        result = unpaired_expression_metrics(x, torch.tensor([3]), torch.tensor([True]),
                                              torch.tensor([[1.]]), torch.tensor([3]),
                                              torch.tensor([True]))
        self.assertEqual(result['features'][0]['n_prediction'], 2)
        self.assertAlmostEqual(result['features'][0]['wasserstein_1'], 1.)

    def test_coverage_requires_explicit_pairing(self):
        with self.assertRaisesRegex(ValueError, 'correspondence'):
            paired_interval_coverage([[1.]], [[1.]], [[1.]])
        result = paired_interval_coverage([[0., 0.], [2., float('nan')]],
                    [[1., 1.], [1., float('nan')]], [[0., 3.], [3., float('nan')]],
                    [[True, True], [True, False]], correspondence_declared=True, z=1.)
        self.assertEqual(result['n_observations'], 3)
        self.assertAlmostEqual(result['coverage'], 2 / 3)
        self.assertEqual(result['mean_interval_width'], 2.)
        with self.assertRaisesRegex(ValueError, 'positive'):
            paired_interval_coverage([[1.]], [[0.]], [[1.]], correspondence_declared=True)

    def test_concordance_with_censoring_and_ties(self):
        # 1/event is comparable against 2/censor and 3/event; 2/censor
        # cannot create another comparison. One ordering is tied in risk.
        result = harrell_c_index([1., 2., 3.], [1, 0, 1], [3., 2., 3.])
        self.assertEqual(result['comparable_pairs'], 2)
        self.assertAlmostEqual(result['c_index'], .75)
        self.assertIsNone(harrell_c_index([1., 1.], [1, 1], [1., 0.])['c_index'])
        self.assertIsNone(harrell_c_index([1., 2.], [0, 0], [1., 0.])['c_index'])
        json.dumps(result, allow_nan=False)

    def test_concordance_masks_values_and_limits_pairs(self):
        result = harrell_c_index([1., 2., float('nan')], [1., 0., float('nan')],
                                 [2., 1., float('nan')], [True, True, False])
        self.assertEqual(result['n_patients'], 2)
        self.assertEqual(result['c_index'], 1.)
        with self.assertRaisesRegex(ValueError, 'pair count'):
            harrell_c_index([1., 2., 3.], [1, 0, 1], [3., 2., 1.], max_pairs=2)
        with self.assertRaisesRegex(ValueError, 'binary'):
            harrell_c_index([1.], [2.], [0.])


class PatientThresholdMetricsTests(unittest.TestCase):
    def test_hand_computed_thresholds_by_endpoint_and_legacy_metrics(self):
        labels = [1, 1, 0, 0, 1, 0, 0, 1, 1]
        probs = [.9, .5, .8, .2, .1, .5, .1, .4, .3]
        ids = ['a', 'b', 'c', 'd', 'e', 'f', 'a', 'g', 'h']
        endpoints = [0, 0, 0, 0, 0, 0, 1, 1, 2]
        legacy = legacy_metrics.patient_response_metrics(labels, probs, patient_ids=ids,
                                                          endpoint_ids=endpoints)
        self.assertEqual(patient_response_metrics(labels, probs, patient_ids=ids,
                                                  endpoint_ids=endpoints), legacy)
        report = patient_response_metrics(labels, probs, patient_ids=ids, endpoint_ids=endpoints,
                                          thresholds={0: .5, 1: .4, 3: .7})
        for key in ('n', 'n_patients', 'by_endpoint'):
            self.assertEqual(report[key], legacy[key])
        self.assertEqual(report['n_patients'], 8)  # patient a can have two endpoints
        self.assertIn('not verified', report['threshold_notice'])
        scores = report['threshold_metrics']
        self.assertEqual(set(scores), {0, 1, 3})
        score = scores[0]
        self.assertEqual(score['decision_rule'], 'probability >= threshold')
        self.assertEqual(score['threshold'], .5)
        self.assertEqual([score[k] for k in ('true_positive', 'false_positive',
                                            'true_negative', 'false_negative')], [2, 2, 1, 1])
        self.assertAlmostEqual(score['sensitivity'], 2 / 3)
        self.assertAlmostEqual(score['specificity'], 1 / 3)
        self.assertAlmostEqual(score['positive_predictive_value'], 1 / 2)
        self.assertAlmostEqual(score['negative_predictive_value'], 1 / 2)
        self.assertAlmostEqual(score['accuracy'], 1 / 2)
        self.assertAlmostEqual(score['f1'], 4 / 7)
        self.assertAlmostEqual(score['balanced_accuracy'], 1 / 2)
        self.assertEqual((scores[1]['true_positive'], scores[1]['true_negative']), (1, 1))
        self.assertEqual(scores[3]['n'], 0)
        self.assertIn('unavailable', scores[3]['status'])
        for key in ('sensitivity', 'specificity', 'positive_predictive_value',
                    'negative_predictive_value', 'accuracy', 'f1', 'balanced_accuracy'):
            self.assertIsNone(scores[3][key])
        json.dumps(report, allow_nan=False)

    def test_single_class_and_zero_denominators(self):
        for labels, probs, sensitivity, specificity, ppv, npv, brier in (
                ([1, 1], [.7, .1], .5, None, 1., 0., .45),
                ([0, 0], [.7, .1], None, .5, 0., 1., .25)):
            with self.subTest(labels=labels):
                report = patient_response_metrics(labels, probs, patient_ids=['a', 'b'],
                                                  endpoint_ids=[0, 0], thresholds={0: .5})
                old = report['by_endpoint'][0]
                score = report['threshold_metrics'][0]
                self.assertIsNone(old['auroc'])
                self.assertIsNone(old['auprc'])
                self.assertAlmostEqual(old['brier'], brier)
                self.assertEqual(score['sensitivity'], sensitivity)
                self.assertEqual(score['specificity'], specificity)
                self.assertEqual(score['positive_predictive_value'], ppv)
                self.assertEqual(score['negative_predictive_value'], npv)
                self.assertIsNone(score['balanced_accuracy'])
        no_positives = patient_response_metrics([1, 0], [.1, .2], patient_ids=['a', 'b'],
                                                endpoint_ids=[0, 0], thresholds={0: .9})['threshold_metrics'][0]
        self.assertIsNone(no_positives['positive_predictive_value'])
        self.assertEqual(no_positives['f1'], 0.)
        no_positive_labels = patient_response_metrics([0, 0], [0., 0.], patient_ids=['a', 'b'],
                                                       endpoint_ids=[0, 0], thresholds={0: 1.})['threshold_metrics'][0]
        self.assertIsNone(no_positive_labels['f1'])
        all_positive = patient_response_metrics([0, 1], [0., 1.], patient_ids=['a', 'b'],
                                                endpoint_ids=[0, 0], thresholds={0: 0.})['threshold_metrics'][0]
        self.assertEqual((all_positive['false_positive'], all_positive['true_positive']), (1, 1))
        self.assertIsNone(all_positive['negative_predictive_value'])
        self.assertEqual(all_positive['specificity'], 0.)

    def test_masked_missing_rows_and_duplicate_patient_endpoint(self):
        report = patient_response_metrics([1., 0., float('nan')], [.6, .2, float('nan')],
                                          patient_ids=['a', 'b', 'a'], endpoint_ids=[0, 0, 0],
                                          mask=[True, True, False], thresholds={0: .5})
        self.assertEqual(report['n'], 2)
        self.assertEqual(report['threshold_metrics'][0]['n'], 2)
        with self.assertRaisesRegex(ValueError, 'duplicate patient/endpoint'):
            patient_response_metrics([1, 0, 1], [.6, .2, .1], patient_ids=['a', 'b', 'a'],
                                     endpoint_ids=[0, 0, 0], thresholds={0: .5})
        with self.assertRaisesRegex(ValueError, 'masks must contain booleans'):
            patient_response_metrics([1], [.6], patient_ids=['a'], endpoint_ids=[0],
                                     mask=[1], thresholds={0: .5})
        for y, p in (([2], [.5]), ([1], [1.1]), ([1], [float('nan')])):
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                patient_response_metrics(y, p, patient_ids=['a'], endpoint_ids=[0], thresholds={0: .5})
        empty = patient_response_metrics(None, None, patient_ids=None, endpoint_ids=None, thresholds={0: .5})
        self.assertEqual((empty['n'], empty['n_patients'], empty['by_endpoint']), (0, 0, {}))
        self.assertIsNone(empty['threshold_metrics'][0]['sensitivity'])
        all_masked = patient_response_metrics([float('nan')], [float('nan')], patient_ids=[''],
                                               endpoint_ids=[-1], mask=[False], thresholds={0: .5})
        self.assertEqual(all_masked['threshold_metrics'][0]['n'], 0)
        masked_strings = patient_response_metrics([1, 'unused'], [.6, 'unused'],
                                                    patient_ids=['a', 'a'], endpoint_ids=[0, 0],
                                                    mask=[True, False], thresholds={0: .5})
        self.assertEqual(masked_strings['threshold_metrics'][0]['n'], 1)

    def test_threshold_path_rejects_non_numeric_values_and_boolean_probabilities(self):
        for labels, probs in ((['1'], [.5]), ([1], ['.5']), ([1], [True]),
                              ([1], [np.bool_(True)]), ([1], [np.complex128(.5)])):
            with self.subTest(labels=labels, probs=probs), self.assertRaises(ValueError):
                patient_response_metrics(labels, probs, patient_ids=['a'], endpoint_ids=[0],
                                         thresholds={0: .5})
        # Existing behavior is intentionally retained when thresholds are omitted.
        self.assertEqual(patient_response_metrics(['1'], ['.5'], patient_ids=['a'], endpoint_ids=[0]),
                         legacy_metrics.patient_response_metrics(['1'], ['.5'], patient_ids=['a'], endpoint_ids=[0]))

    def test_invalid_thresholds_are_rejected_without_label_data(self):
        invalid = [{}, [], '0=.5', {True: .5}, {-1: .5}, {0.: .5}, {'0': .5},
                   {0: True}, {0: '.5'}, {0: None}, {0: float('nan')},
                   {0: float('inf')}, {0: -.01}, {0: 1.01}, {0: 10 ** 1000}]
        for thresholds in invalid:
            with self.subTest(thresholds=str(thresholds)[:40]), self.assertRaises(ValueError):
                patient_response_metrics(None, None, patient_ids=None, endpoint_ids=None,
                                         thresholds=thresholds)
        self.assertEqual(validate_response_thresholds({np.int64(2): np.float32(.5)}), {2: .5})
        self.assertIsNone(validate_response_thresholds(None))

    def test_tensors_and_order_independence(self):
        labels = torch.tensor([1., 0., 1., 0.])
        probs = torch.tensor([.75, .25, .25, .75], requires_grad=True)
        ids = ['a', 'b', 'c', 'd']
        endpoints = torch.tensor([0, 0, 0, 0])
        report = patient_response_metrics(labels, probs, patient_ids=ids, endpoint_ids=endpoints,
                                          thresholds={0: .5})
        order = [3, 0, 2, 1]
        reordered = patient_response_metrics(labels[order], probs[order],
                                             patient_ids=[ids[i] for i in order],
                                             endpoint_ids=endpoints[order], thresholds={0: .5})
        self.assertEqual(report, reordered)
        self.assertEqual(report['threshold_metrics'][0]['sensitivity'], .5)
        self.assertEqual(report['threshold_metrics'][0]['specificity'], .5)


class MomentComparisonTests(unittest.TestCase):
    def test_mask_reordering_and_population_variance(self):
        from bc_model.virtual_metrics import moment_comparison
        base=np.array([[1.,100.],[3.,200.]])
        mask=np.array([[True,False],[True,False]])
        obs=np.array([[9.,2.],[9.,4.]])
        args=([5.,999.],[10,20],[True,False],base,mask,obs,[20,10],[True,True])
        mean=moment_comparison(*args,moment='mean')
        self.assertEqual(mean['n_features'],1);self.assertEqual(mean['model_mae'],2.)
        self.assertEqual(mean['no_change_mse'],1.)
        var=moment_comparison([4.,0.],*args[1:],moment='variance')
        self.assertEqual(var['model_mse'],9.);self.assertEqual(var['no_change_mse'],0.)
        self.assertNotIn('wasserstein',json.dumps(var).lower())
    def test_missing_and_invalid_moments(self):
        from bc_model.virtual_metrics import moment_comparison
        args=([1.],[1],[True],[[1.]],[True],[[2.]],[2],[True])
        self.assertEqual(moment_comparison(*args,moment='mean')['n_features'],0)
        with self.assertRaises(ValueError):moment_comparison([-1.],*args[1:],moment='variance')


if __name__ == '__main__':
    unittest.main()
