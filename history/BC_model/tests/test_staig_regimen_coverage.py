import copy
import unittest
from dataclasses import replace

import torch
from bc_model.drug_encoding import V1_VERSION, V1_SHA256, V1_NAMES
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.virtual_data import VirtualRecord
from bc_model.staig_regimen_coverage import check_regimen_response_coverage


def regimen(stages=None):
    return {'scope': 'post_baseline_target', 'status': 'treated',
            'stages': [[0, 1], [2]] if stages is None else stages,
            'complete': True, 'order_confirmed': True, 'reviewed': True,
            'reviewed_by': 'reviewer', 'evidence': 'synthetic', 'non_drug_interventions': []}


def config():
    return ModelConfig(n_features=3, n_assays=2, n_unit_types=2, n_response_endpoints=2,
                       drug_vocabulary_version=V1_VERSION, drug_vocabulary_sha256=V1_SHA256,
                       drug_vocabulary_names=list(V1_NAMES))


def record(patient, sample, split, stages=None, *, pos=True):
    block = ObservationBlock(x=torch.ones((2, 3)), feature_ids=torch.tensor([0, 1, 2]),
        feature_mask=torch.ones((2, 3), dtype=torch.bool),
        pos=torch.zeros((2, 2)) if pos else None,
        patient_id=patient, sample_id=sample, transition_mode='regimen', regimen=regimen(stages),
        metadata={'input_phase': 'baseline', 'spatial_unit': 'cell',
                  'response_endpoint_names': ['response-A', 'response-B'],
                  'selected_canonical_keys': ['RNA:A', 'RNA:B', 'RNA:C'],
                  'staig_input_layer': 'counts', 'unit_ids': ['u1', 'u2']})
    return VirtualRecord(patient_id=patient, sample_id=sample, split=split, baseline=block, response=1)


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.train = record('p1', 's1', 'train')
        self.val = record('p2', 's2', 'validation', [[1, 0], [2]])

    def check(self, train=None, val=None):
        return check_regimen_response_coverage(train or [self.train], val or [self.val],
            config=config(), staig_feature_names=['RNA:A', 'RNA:B'])

    def test_same_regimen_and_distinct_patient_count(self):
        r = copy.deepcopy(self.train); r.sample_id = r.baseline.sample_id = 's3'
        report = self.check([self.train, r])
        self.assertEqual(report['status'], 'candidate_only_no_training_verified')
        self.assertIn('gradient updates', report['disclaimer'])
        self.assertEqual(report['training_patient_count'], 1)
        self.assertTrue(all(c['training_patient_count'] == 1 for c in report['checks']))
        self.assertEqual(report['checks'][0]['training_patient_ids'], ['p1'])
        self.assertEqual(len(report['checks']), 5)

    def test_different_stage_order_and_endpoint(self):
        self.val.baseline.regimen = regimen([[2], [0, 1]])
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.val.baseline.regimen = regimen()
        self.val.baseline.endpoint_id = 1
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()

    def test_missing_measured_feature_and_platform(self):
        self.train.baseline.feature_mask[:, 2] = False
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.train.baseline.feature_mask[:, 2] = True
        self.val.baseline.assay_id = 1
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.val.baseline.assay_id = 0
        self.val.baseline.unit_id = 1
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.val.baseline.unit_id = 0
        self.val.baseline.metadata['spatial_unit'] = 'spot'
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()

    def test_modality_and_no_cross_regimen_feature_union(self):
        self.val.baseline.modality = 'protein'
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.val.baseline.modality = 'rna'
        self.train.baseline.feature_mask[:, 2] = False
        other = record('p3', 's3', 'train', [[2], [0, 1]])
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check([self.train, other])

    def test_staig_feature_coverage_is_spatial_and_layer_specific(self):
        self.train.baseline.pos = None
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.train.baseline.pos = torch.zeros((2, 2))
        self.val.baseline.metadata['staig_input_layer'] = 'other'
        with self.assertRaisesRegex(ValueError, 'uncovered'): self.check()
        self.val.baseline.metadata['staig_input_layer'] = 'counts'
        self.val.baseline.feature_mask[0, 0] = False
        with self.assertRaisesRegex(ValueError, 'STAIG features'): self.check()

    def test_overlap_and_inconsistent_groups(self):
        self.val.patient_id = self.val.baseline.patient_id = 'p1'
        with self.assertRaisesRegex(ValueError, 'overlap'): self.check()
        self.val.patient_id = self.val.baseline.patient_id = 'p2'
        r = copy.deepcopy(self.train); r.sample_id = r.baseline.sample_id = 's3'; r.response = 0
        with self.assertRaisesRegex(ValueError, 'inconsistent patient'): self.check([self.train, r])

    def test_invalid_supervision_and_unknown_conditions(self):
        for field, value in [('response', None), ('response', True), ('survival', {}),
                             ('followup', {}), ('ecm', {}), ('ecm_followup', {})]:
            r = copy.deepcopy(self.val); setattr(r, field, value)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError): self.check(val=[r])
        self.val.baseline.regimen['complete'] = False
        with self.assertRaises(ValueError): self.check()

    def test_mapping_and_endpoint_declarations(self):
        self.val.baseline.metadata['selected_canonical_keys'][0] = 'RNA:OTHER'
        with self.assertRaisesRegex(ValueError, 'mapping'): self.check()
        self.val.baseline.metadata['selected_canonical_keys'][0] = 'RNA:A'
        self.val.baseline.metadata['response_endpoint_names'][0] = 'different'
        with self.assertRaisesRegex(ValueError, 'endpoint vocabulary'): self.check()


if __name__ == '__main__':
    unittest.main()
