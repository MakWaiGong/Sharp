"""Design declarations only; no patient files, fitting or clinical labels."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'src' / 'bc_model' / 'task_cli.py'
sys.path.insert(0, str(CLI.parent))
import task_protocol as protocol


def run(*args, stdin=''):
    return subprocess.run([sys.executable, '-B', '-X', 'utf8', str(CLI), *args],
                          capture_output=True, input=stdin, encoding='utf-8', timeout=10)


class ResearchTasks(unittest.TestCase):
    def setUp(self):
        self.design = json.loads((ROOT / 'configs' / 'task_protocol_draft_v2.json').read_text(encoding='utf-8'))

    def test_public_names_roles_and_evidence(self):
        result = run('list')
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = json.loads(result.stdout)
        self.assertEqual([(r['task'], r['name'], r['role']) for r in rows], [
            ('spatial_ecology', '微环境空间生态状态表征', 'auxiliary'),
            ('treatment_remodeling', '治疗条件下的微环境重塑预测', 'primary'),
            ('remodeling_assisted_response', '重塑辅助的临床响应预测', 'downstream_increment')])
        for row in rows:
            info = json.loads(run('describe', '--task', row['task']).stdout)
            self.assertEqual(json.loads(run('describe', '--task', row['name']).stdout), info)
            for key in ('question', 'inputs', 'outputs', 'supervision', 'metrics', 'controls', 'limit'):
                self.assertTrue(info[key])
        for old in ('A', 'B', 'C', 'expression_moments', 'direct_response'):
            self.assertEqual(run('describe', '--task', old).returncode, 2)
        protocol.describe_task(protocol.ECOLOGY)['controls'].clear()
        self.assertEqual(len(protocol.describe_task(protocol.ECOLOGY)['controls']), 2)

    def test_same_comparison_except_border_and_no_authorization(self):
        result = run('validate', '--manifest', '-', stdin=json.dumps(self.design))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report['executes_model'] or report['training_authorized'])
        self.assertEqual(set(report['pending']), set(protocol.TASKS))
        comparison = report['comparison']
        self.assertFalse(comparison['area_adjustment_decided'])
        self.assertEqual(comparison['target_only'], {'window': 'on_nivo', 'field': 'CD8T__cell_cluster_density__cancer_core'})
        self.assertEqual(len(comparison['simple_references']), 3)
        for area in (True, False, None):
            spec = self.design['tasks'][protocol.REMODELING]
            spec['adjust_for_baseline_area_fractions'] = area
            before = copy.deepcopy(self.design)
            features = protocol.validate_manifest(self.design)['comparison']['baseline_predictors']
            self.assertEqual(before, self.design)
            self.assertEqual(features['nonspatial_ridge'], ['CD8T__cell_cluster_density', 'planned_induction_at_baseline'])
            self.assertEqual(features['border_ridge'], features['core_ridge'] + ['CD8T__cell_cluster_density__cancer_border'])
            self.assertEqual('baseline_area_fractions' in features['core_ridge'], area is True)
        spec['treatment'] = 'single_verified_regimen'
        features = protocol.validate_manifest(self.design)['comparison']['baseline_predictors']
        self.assertNotIn('planned_induction_at_baseline', features['border_ridge'])

    def test_reject_unsafe_designs_or_unverified_cohorts(self):
        for task, changes in [
            (None, {'version': 'bc_task_protocol_v1', 'status': 'frozen', 'split_unit': 'cell',
                    'preprocessing': 'full_cohort', 'records': []}),
            (protocol.ECOLOGY, {'validation': ['masked_reconstruction'], 'controls': ['without_coordinates'],
                                'spatial_context': 'random_cells', 'input_phase': 'unknown'}),
            (protocol.REMODELING, {'input_phase': 'pre_nivo', 'target_window': 'baseline',
                 'treatment': 'completed_regimen', 'target': 'expression_mean', 'added_predictor': 'on_nivo_core',
                 'missing_region': 0, 'required_pair_evidence': ['same_patient'], 'response': True,
                 'cohort_role': 'protected', 'adjust_for_baseline_area_fractions': 1}),
            (protocol.RESPONSE, {'require_observed_followup_at_inference': True, 'endpoint': 'pCR',
                  'input_phase': 'post', 'future_area': 0, 'training_features': 'in_sample',
                  'held_out_features': 'all_patients', 'comparisons': ['predicted_remodeling']})]:
            for key, value in changes.items():
                with self.subTest(task=task, field=key), self.assertRaises(ValueError):
                    bad = copy.deepcopy(self.design)
                    target = bad if task is None else bad['tasks'][task]
                    target[key] = value
                    protocol.validate_manifest(bad)
        for source in ('hospital_tnbc_40', 'TNBC_hospital_40', 'NeoTRIP', 'TNBC_GSE246613'):
            self.design['tasks'][protocol.REMODELING]['source_id'] = source
            with self.assertRaisesRegex(ValueError, 'source_id'):
                protocol.validate_manifest(self.design)

    def test_strict_json_and_old_manifest_rejected(self):
        for text, reason in [('{"a":1,"a":2}', 'duplicate'), ('{"score":NaN}', 'nonfinite')]:
            result = run('validate', '--manifest', '-', stdin=text)
            self.assertEqual(result.returncode, 2)
            self.assertIn(reason, result.stderr)
            self.assertFalse(result.stdout)
        old = ROOT / 'configs' / 'task_protocol_draft_v1.json'
        self.assertEqual(run('validate', '--manifest', str(old)).returncode, 2)

    def test_public_status_is_not_clinical_authorization(self):
        status = run('status')
        self.assertEqual(status.returncode, 0, status.stderr)
        report = json.loads(status.stdout)
        self.assertFalse(report['executes_model'] or report['training_authorized'])
        self.assertEqual(report['matrix_version'], 'v3')
        self.assertEqual([r['technical_rows'] for r in report['tasks']], [15,6,4])
        self.assertTrue(all(r['formal_score'] is None for r in report['tasks']))
        self.assertIsNone(report['clinical_eligibility'])
        self.assertEqual(report['area_screen_only']['common_positive_area_n'],17)
        self.assertEqual(report['area_screen_only']['both_core_repeated_n'],4)


if __name__ == '__main__':
    unittest.main()
