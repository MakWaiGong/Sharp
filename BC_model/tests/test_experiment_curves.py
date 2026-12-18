import unittest
from bc_model.experiment_curves import response_curve, km_curve, aggregate


class Curves(unittest.TestCase):
    def test_ties_calibration_and_ap(self):
        r = response_curve([('a', 1, .8), ('b', 0, .8), ('c', 1, .2), ('d', 0, .1)], [0, .5, 1])
        self.assertEqual(r['roc']['points'][1], {'fpr': .5, 'tpr': .5})
        self.assertAlmostEqual(r['pr']['average_precision'], 7/12)
        self.assertEqual([b['n'] for b in r['calibration']['bins']], [2, 2])
    def test_single_class_and_duplicates(self):
        self.assertIn('unavailable', response_curve([('a', 1, 1)])['roc']['status'])
        with self.assertRaises(ValueError): response_curve([('a', 1, .1), ('a', 0, .2)])
        with self.assertRaises(ValueError): response_curve([], [0, .7, .6, 1])
    def test_dataset_isolation_and_no_patient_identifiers(self):
        from types import SimpleNamespace
        records = [SimpleNamespace(dataset_id='A', patient_id='secretA'), SimpleNamespace(dataset_id='B', patient_id='secretB')]
        response = [('secretA', 0, 1, .9), ('secretB', 0, 0, .1)]
        output = aggregate(records, [], response, {}, {'calibration_edges': [0, .5, 1]})
        self.assertEqual(output['by_dataset']['A']['response_by_endpoint']['0']['n'], 1)
        self.assertEqual(output['by_dataset']['B']['response_by_endpoint']['0']['positive'], 0)
        self.assertNotIn('secretA', repr(output))
        self.assertNotIn('secretB', repr(output))
        self.assertIn('unavailable', output['by_dataset']['A']['matched_no_change']['prediction_vs_followup']['status'])
        with self.assertRaises(ValueError): aggregate(records, [], response, {}, {'km_rules': [{'dataset_id': 'A', 'endpoint': {'type':'string','value':'PFS'}, 'rule': None}]})

    def test_km_tied_censor_and_event(self):
        rule = {'threshold': .5, 'source': 'external protocol', 'bin_index': 0,
                'time_edges': [0, 1], 'terminal_definition': 'event or censor'}
        r = km_curve([('a', 2, 1, .8), ('b', 2, 0, .8), ('c', 3, 1, .2)], rule)
        self.assertEqual(r['groups']['high']['points'][0],
            {'time': 2, 'at_risk': 2, 'events': 1, 'censored': 1, 'survival': .5})
        self.assertEqual(r['groups']['low']['points'][0]['survival'], 0)
        self.assertIn('unavailable', km_curve([], None)['status'])
        with self.assertRaises(ValueError): km_curve([], {**rule, 'source': ''})
        all_censored = km_curve([('a', 1, 0, .8), ('b', 2, 0, .1)], rule)
        self.assertEqual(all_censored['groups']['high']['points'][0]['survival'], 1)
        self.assertIn('empty risk group', km_curve([('a', 1, 0, .8)], rule)['status'])

if __name__ == '__main__': unittest.main()
