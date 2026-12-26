"""Historical v1 protocol regression tests: synthetic, no data or training."""
import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'bc_model'))
import task_protocol_v1 as protocol


def item(status, reason='synthetic audit'):
    return {'status': status, 'reason': reason}


def record(rid, patient, split, source='cohort_a', phase='baseline', *, coords=True):
    return {'source_id': source, 'record_id': rid, 'sample_id': rid + '-sample',
            'patient_key': patient, 'identity_evidence': 'synthetic identity' if patient else None,
            'isolation_key': None if patient else 'unknown-source-isolation',
            'phase': phase, 'modality': 'rna', 'split': split, 'has_coordinates': coords,
            'response_evidence': 'synthetic outcome' if phase == 'baseline' and patient else None,
            'eligibility': {'A': item('available' if phase == 'baseline' else 'unavailable'),
                            'B': item('unavailable'),
                            'C': item('available' if phase == 'baseline' and patient else 'unavailable')}}


def source(sid, role='public', aliases=None, group=None):
    return {'source_id': sid, 'aliases': aliases or [], 'role': role, 'isolation_group': group,
            'tasks': {task: {'status': 'candidate', 'reason': 'synthetic', 'pathway': 'synthetic'}
                      for task in protocol.TASKS}}


def fixtures():
    catalog = {'version': 'fixture', 'sources': [
        source('cohort_a', aliases=['a_alias'], group='linked'),
        source('cohort_b', group='linked'),
        source(protocol.HOSPITAL, 'sealed_external', ['TNBC_hospital_40'], group='hospital')]}
    models = {'version': protocol.MODEL_VERSION, 'models': [
        {'model_id': 'synthetic-native', 'native_tasks': ['A', 'C'], 'extension_tasks': ['B'],
         'native_outputs': {'A': ['spatial_domains', 'embedding'], 'C': ['patient_response']},
         'extension_outputs': {'B': ['post_distribution']},
         'required_inputs': ['descriptive requirement, not machine proof'],
         'required_inputs_by_output': {'A': {'spatial_domains': ['spatial_coordinates', 'gene_expression']}},
         'execution_status': 'not_integrated_in_task_cli', 'evidence': ['synthetic only'], 'limitations': []},
        {'model_id': 'synthetic-STAIG-fusion', 'native_tasks': [], 'extension_tasks': ['A'],
         'native_outputs': {}, 'extension_outputs': {'A': ['embedding']},
         'required_inputs': ['synthetic'], 'execution_status': 'not_integrated_in_task_cli',
         'supports_staig_fusion': True, 'evidence': ['synthetic only'], 'limitations': []}]}
    records = [record('train', 'p1', 'train'), record('val', 'p2', 'validation'),
               record('test1', 'p3', 'test'), record('test2', 'p4', 'test'),
               record('test1-follow', 'p3', 'test', phase='post'),
               record('hospital', 'p5', 'external', source=protocol.HOSPITAL)]
    records[2]['eligibility']['B'] = item('available')
    manifest = {'version': protocol.VERSION, 'status': 'draft', 'records': records,
                'pairs': [{'baseline_record_id': 'test1', 'followup_record_id': 'test1-follow',
                           'same_organ': True, 'evidence': 'synthetic audited same-organ pair'}],
                'policy': {'validation_mode': 'required', 'preprocessing': 'synthetic train only',
                           'model_selection': 'synthetic predeclared rule', 'metrics': 'synthetic fixed metrics',
                           'overlap_audit': 'synthetic global patient mapping', 'overlap_audit_status': 'audited'},
                'common_test': {'A': ['test1', 'test2'], 'B': ['test1'], 'C': ['test1', 'test2']}}
    return manifest, catalog, models


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.draft, self.catalog, self.models = fixtures()

    def frozen(self):
        return protocol.freeze_manifest(self.draft, self.catalog, self.models)

    def test_empty_draft_is_valid_but_never_freezable(self):
        self.draft['records'] = []
        self.draft['pairs'] = []
        self.draft['common_test'] = {task: [] for task in protocol.TASKS}
        self.assertEqual(protocol.validate_manifest(self.draft, self.catalog)['records'], [])
        with self.assertRaises(ValueError):
            protocol.freeze_manifest(self.draft, self.catalog, self.models)
        with self.assertRaises(ValueError):
            protocol.build_run_plan(self.draft, self.catalog, self.models, model_id='synthetic-native',
                                    task='A', output_kind='embedding', evaluation_mode='inductive')

    def test_draft_null_split_not_assigned_or_frozen(self):
        self.draft['records'][0]['split'] = None
        self.assertIsNone(protocol.validate_manifest(self.draft, self.catalog)['records'][0]['split'])
        with self.assertRaisesRegex(ValueError, 'explicitly assigned'):
            self.frozen()

    def test_freeze_is_deterministic_detached_and_catalog_bound(self):
        before = copy.deepcopy(self.draft)
        frozen = self.frozen()
        self.assertEqual(self.draft, before)
        self.assertEqual(frozen, self.frozen())
        self.assertEqual(protocol.verify_frozen(frozen, self.catalog, self.models), frozen)
        self.assertEqual(len(frozen['digest']), 64)
        frozen['records'][0]['sample_id'] = 'altered'
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            protocol.verify_frozen(frozen, self.catalog, self.models)
        altered_models = copy.deepcopy(self.models)
        altered_models['models'][0]['native_tasks'] = ['A']
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            protocol.verify_frozen(self.frozen(), self.catalog, altered_models)
        altered_catalog = copy.deepcopy(self.catalog)
        altered_catalog['sources'][0]['role'] = 'external'
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            protocol.verify_frozen(self.frozen(), altered_catalog, self.models)

    def test_freeze_requires_explicit_policy_and_splits(self):
        for field in ('preprocessing', 'model_selection', 'metrics', 'overlap_audit'):
            candidate = copy.deepcopy(self.draft)
            candidate['policy'][field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                protocol.freeze_manifest(candidate, self.catalog, self.models)
        self.draft['policy']['overlap_audit_status'] = 'unresolved'
        with self.assertRaisesRegex(ValueError, 'overlap audit'):
            self.frozen()
        self.draft['policy']['overlap_audit_status'] = 'audited'
        self.draft['records'][1]['split'] = 'train'
        with self.assertRaises(ValueError):
            self.frozen()
        self.draft['policy']['validation_mode'] = 'fixed_hyperparameters'
        self.assertEqual(self.frozen()['status'], 'frozen')

    def test_same_patient_all_phases_and_sources_never_cross(self):
        self.draft['records'][4]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            protocol.validate_manifest(self.draft, self.catalog)
        self.draft['records'][4]['split'] = 'test'
        self.draft['records'].append(record('different-source', 'p3', 'train', source='cohort_b'))
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            protocol.validate_manifest(self.draft, self.catalog)

    def test_known_patients_may_split_within_same_isolation_group(self):
        self.draft['records'].append(record('other-source', 'p6', 'train', source='cohort_b'))
        protocol.validate_manifest(self.draft, self.catalog)
        self.assertEqual(self.frozen()['status'], 'frozen')

    def test_unknown_patient_locks_full_source_and_linked_sources(self):
        unknown = record('unknown-record', None, 'train', source='cohort_b', phase='unknown')
        self.draft['records'].append(unknown)
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            protocol.validate_manifest(self.draft, self.catalog)
        self.draft['records'][-1]['isolation_key'] = None
        with self.assertRaisesRegex(ValueError, 'isolation_key'):
            protocol.validate_manifest(self.draft, self.catalog)

    def test_shared_isolation_key_is_global(self):
        self.draft['records'][0]['isolation_key'] = 'possible-overlap'
        self.draft['records'][2]['isolation_key'] = 'possible-overlap'
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            protocol.validate_manifest(self.draft, self.catalog)

    def test_aliases_canonicalized_not_counted_as_sources(self):
        self.draft['records'][0]['source_id'] = 'a_alias'
        normalized = protocol.validate_manifest(self.draft, self.catalog)
        self.assertEqual(normalized['records'][0]['source_id'], 'cohort_a')
        self.assertEqual(self.draft['records'][0]['source_id'], 'a_alias')
        frozen = self.frozen()
        self.assertEqual(frozen['records'][0]['source_id'], 'cohort_a')
        protocol.verify_frozen(frozen, self.catalog, self.models)
        self.catalog['sources'][1]['aliases'].append('A_ALIAS')
        with self.assertRaisesRegex(ValueError, 'alias collision'):
            protocol.validate_manifest(self.draft, self.catalog)

    def test_hospital_aliases_paths_and_spoofed_catalog_are_sealed(self):
        for alias in ('hospital_tnbc_40', 'TNBC_hospital_40', 'TNBC_HOSPITAL_40',
                      '/data/yat/BC/TNBC_hospital_40', '/data/yat/BC/TNBC_hospital_40/x',
                      '/alternate/mount/TNBC_hospital_40/x'):
            bad = copy.deepcopy(self.draft)
            bad['records'][-1]['source_id'] = alias
            bad['records'][-1]['split'] = 'train'
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, 'external source'):
                protocol.validate_manifest(bad, self.catalog)
        self.catalog['sources'][0]['path'] = '/data/yat/BC/TNBC_hospital_40/../TNBC_hospital_40/x'
        with self.assertRaisesRegex(ValueError, 'hospital path'):
            protocol.validate_manifest(self.draft, self.catalog)
        del self.catalog['sources'][0]['path']
        self.catalog['sources'][0]['aliases'].append('TNBC_HOSPITAL_40')
        with self.assertRaisesRegex(ValueError, 'hospital alias'):
            protocol.validate_manifest(self.draft, self.catalog)

    def test_hospital_never_used_for_fit_selection_or_calibration(self):
        frozen = self.frozen()
        for operation in ('pretrain', 'feature_fit', 'preprocessing_fit', 'model_fit',
                          'staig_fit', 'model_selection', 'calibration', 'threshold'):
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, 'cannot access'):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                                             operation=operation, record_ids=['hospital'], task='A')
        result = protocol.authorize_operation(frozen, self.catalog, self.models,
                    operation='external_evaluation', record_ids=['hospital'],
                    evaluation_mode='transductive', task='A')
        self.assertFalse(result['executes_model'])
        self.assertEqual(result['evaluation_mode'], 'transductive')
        with self.assertRaises(ValueError):
            protocol.authorize_operation(self.draft, self.catalog, self.models,
                        operation='external_evaluation', record_ids=['hospital'],
                        evaluation_mode='inductive', task='A')

    def test_baseline_inputs_only_test_not_used_for_fitting(self):
        frozen = self.frozen()
        for operation in ('pretrain', 'feature_fit', 'preprocessing_fit', 'model_fit', 'staig_fit', 'threshold'):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                                             operation=operation, record_ids=['test1'], task='A')
        self.draft['records'].append(record('train-follow', 'p1', 'train', phase='post'))
        with self.assertRaisesRegex(ValueError, 'baseline'):
            protocol.authorize_operation(self.frozen(), self.catalog, self.models,
                operation='model_fit', record_ids=['train-follow'], task='A')

    def test_pair_requires_same_patient_phase_and_same_organ(self):
        cases = [lambda d: d['pairs'][0].update(same_organ=False),
                 lambda d: d['records'][4].update(patient_key='p7'),
                 lambda d: d['records'][4].update(phase='baseline'),
                 lambda d: d['pairs'][0].update(evidence=''),
                 lambda d: d['pairs'].clear()]
        for mutate in cases:
            candidate = copy.deepcopy(self.draft)
            mutate(candidate)
            with self.subTest(case=mutate), self.assertRaises(ValueError):
                protocol.validate_manifest(candidate, self.catalog)

    def test_b_pair_requires_same_modality_family(self):
        self.draft['records'][4]['modality'] = 'protein'
        with self.assertRaisesRegex(ValueError, 'modality mismatch'):
            protocol.validate_manifest(self.draft, self.catalog)
        self.draft['records'][4]['modality'] = 'transcriptomics'
        protocol.validate_manifest(self.draft, self.catalog)
        self.draft['records'][4]['modality'] = 'expression'
        protocol.validate_manifest(self.draft, self.catalog)

    def test_source_unavailable_cannot_be_overridden(self):
        self.catalog['sources'][0]['tasks']['C']['status'] = 'unavailable'
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            protocol.validate_manifest(self.draft, self.catalog)

    def test_response_requires_baseline_identity_outcome_and_no_label_input(self):
        for mutate in (lambda d: d['records'][0].update(response_evidence=None),
                       lambda d: d['records'][0].update(phase='post'),
                       lambda d: d['records'][0].update(response=1),
                       lambda d: d['records'][0].update(identity_evidence=None)):
            candidate = copy.deepcopy(self.draft)
            mutate(candidate)
            with self.subTest(case=mutate), self.assertRaises(ValueError):
                protocol.validate_manifest(candidate, self.catalog)

    def test_native_extension_and_no_implicit_response(self):
        route = protocol.route_capability
        self.assertEqual(route(self.models, 'synthetic-native', 'A', 'spatial_domains')['status'], 'native')
        self.assertEqual(route(self.models, 'synthetic-native', 'B', 'post_distribution')['status'], 'unavailable')
        self.assertEqual(route(self.models, 'synthetic-native', 'B', 'post_distribution', mode='extension')['status'], 'extension')
        self.assertEqual(route(self.models, 'unregistered-model', 'C', 'patient_response')['status'], 'unavailable')
        self.assertEqual(route(self.models, 'synthetic-native', 'A', 'spatial_domains', use_staig=True)['status'], 'unavailable')
        self.assertEqual(route(self.models, 'synthetic-STAIG-fusion', 'A', 'embedding', mode='extension', use_staig=True)['status'], 'extension')
        with self.assertRaises(ValueError):
            route(self.models, 'synthetic-native', 'C', 'spatial_domains')

    def test_common_test_never_model_specific_or_silently_reduced(self):
        frozen = self.frozen()
        kwargs = dict(model_id='synthetic-native', task='A', output_kind='spatial_domains', evaluation_mode='inductive')
        plan = protocol.build_run_plan(frozen, self.catalog, self.models, **kwargs)
        self.assertEqual(plan['input_record_ids'], ['test1', 'test2'])
        self.assertEqual(plan['input_audit_status'], 'pending_input_audit')
        self.assertFalse(plan['executes_model'])
        with self.assertRaisesRegex(ValueError, 'cannot be overridden'):
            protocol.build_run_plan(frozen, self.catalog, self.models, external_record_ids=['test1'], **kwargs)
        with self.assertRaisesRegex(ValueError, 'cannot change'):
            protocol.authorize_operation(frozen, self.catalog, self.models, operation='internal_evaluation',
                                         record_ids=['test1'], task='A', evaluation_mode='inductive')
        self.draft['records'][3]['has_coordinates'] = False
        self.draft['records'][3]['available_inputs'] = ['spatial_coordinates']
        plan = protocol.build_run_plan(self.frozen(), self.catalog, self.models, **kwargs)
        self.assertEqual(plan['route']['status'], 'unavailable')
        self.assertEqual(plan['input_record_ids'], ['test1', 'test2'])
        self.assertEqual(plan['missing_inputs']['test2'], ['spatial_coordinates'])

    def test_physical_outputs_require_positions_even_without_model_input_rules(self):
        self.models['models'][0]['native_outputs']['A'].append('microenvironment_metrics')
        self.draft['records'][3]['has_coordinates'] = None
        self.draft['records'][3]['available_inputs'] = ['spatial_coordinates']
        plan = protocol.build_run_plan(self.frozen(), self.catalog, self.models,
            model_id='synthetic-native', task='A', output_kind='microenvironment_metrics',
            evaluation_mode='inductive')
        self.assertEqual(plan['route']['status'], 'unavailable')
        self.assertEqual(plan['input_record_ids'], ['test1', 'test2'])
        self.assertEqual(plan['missing_inputs']['test2'], ['spatial_coordinates'])

    def test_b_followup_is_target_not_input(self):
        result = protocol.build_run_plan(self.frozen(), self.catalog, self.models, model_id='synthetic-native',
                    task='B', output_kind='post_distribution', mode='extension', evaluation_mode='inductive')
        self.assertEqual(result['input_record_ids'], ['test1'])
        self.assertEqual(result['target_record_ids'], ['test1-follow'])
        self.assertFalse(result['inductive_independence_claimed'])

    def test_gene_expression_claim_cannot_spoof_protein_as_rna(self):
        self.draft['records'][3]['modality'] = 'protein'
        self.draft['records'][3]['available_inputs'] = ['gene_expression']
        plan = protocol.build_run_plan(self.frozen(), self.catalog, self.models,
            model_id='synthetic-native', task='A', output_kind='spatial_domains', evaluation_mode='inductive')
        self.assertEqual(plan['route']['status'], 'unavailable')
        self.assertEqual(plan['input_record_ids'], ['test1', 'test2'])
        self.assertIn('gene_expression', plan['missing_inputs']['test2'])

    def test_b_fixed_common_cannot_mix_modality_families(self):
        baseline = self.draft['records'][3]
        baseline['modality'] = 'protein'
        baseline['eligibility']['B'] = item('available')
        follow = record('test2-follow', 'p4', 'test', phase='post')
        follow['modality'] = 'protein'
        self.draft['records'].append(follow)
        self.draft['pairs'].append({'baseline_record_id': 'test2', 'followup_record_id': 'test2-follow',
                                    'same_organ': True, 'evidence': 'synthetic paired specimen'})
        self.draft['common_test']['B'].append('test2')
        frozen = self.frozen()
        plan = protocol.build_run_plan(frozen, self.catalog, self.models, model_id='synthetic-native',
                    task='B', output_kind='post_distribution', mode='extension', evaluation_mode='inductive')
        self.assertEqual(plan['route']['status'], 'unavailable')
        self.assertIn('mixed modality', plan['route']['reason'])
        self.assertEqual(plan['input_record_ids'], ['test1', 'test2'])
        self.assertEqual(plan['target_record_ids'], ['test1-follow', 'test2-follow'])
        with self.assertRaisesRegex(ValueError, 'mixed modality'):
            protocol.authorize_operation(frozen, self.catalog, self.models, operation='internal_evaluation',
                record_ids=['test1', 'test2'], task='B', evaluation_mode='inductive')
        baseline['modality'], follow['modality'] = 'transcriptomics', 'expression'
        frozen = self.frozen()
        plan = protocol.build_run_plan(frozen, self.catalog, self.models, model_id='synthetic-native',
                    task='B', output_kind='post_distribution', mode='extension', evaluation_mode='inductive')
        self.assertEqual(plan['route']['status'], 'extension')
        self.assertEqual(plan['input_record_ids'], ['test1', 'test2'])
        protocol.authorize_operation(frozen, self.catalog, self.models, operation='internal_evaluation',
            record_ids=['test1', 'test2'], task='B', evaluation_mode='inductive')

    def test_b_external_mixed_modalities_stay_separate(self):
        hospital = self.draft['records'][-1]
        hospital['eligibility']['B'] = item('available')
        h1_follow = record('hospital-follow', 'p5', 'external', protocol.HOSPITAL, 'post')
        h2 = record('hospital2', 'p6', 'external', protocol.HOSPITAL)
        h2['modality'] = 'protein'
        h2['eligibility']['B'] = item('available')
        h2_follow = record('hospital2-follow', 'p6', 'external', protocol.HOSPITAL, 'post')
        h2_follow['modality'] = 'protein'
        self.draft['records'].extend([h1_follow, h2, h2_follow])
        self.draft['pairs'].extend([
            {'baseline_record_id': 'hospital', 'followup_record_id': 'hospital-follow',
             'same_organ': True, 'evidence': 'synthetic paired specimen'},
            {'baseline_record_id': 'hospital2', 'followup_record_id': 'hospital2-follow',
             'same_organ': True, 'evidence': 'synthetic paired specimen'}])
        frozen = self.frozen()
        plan = protocol.build_run_plan(frozen, self.catalog, self.models, model_id='synthetic-native',
                    task='B', output_kind='post_distribution', mode='extension', scope='external',
                    external_record_ids=['hospital', 'hospital2'], evaluation_mode='inductive')
        self.assertEqual(plan['route']['status'], 'unavailable')
        self.assertEqual(plan['input_record_ids'], ['hospital', 'hospital2'])
        with self.assertRaisesRegex(ValueError, 'mixed modality'):
            protocol.authorize_operation(frozen, self.catalog, self.models, operation='external_evaluation',
                record_ids=['hospital', 'hospital2'], task='B', evaluation_mode='inductive')

    def test_b_supervised_fit_and_selection_reject_mixed_modalities(self):
        self.draft['records'][0]['eligibility']['B'] = item('available')
        train_follow = record('train-follow', 'p1', 'train', phase='post')
        train2 = record('train2', 'p7', 'train')
        train2['modality'] = 'protein'
        train2['eligibility']['B'] = item('available')
        train2_follow = record('train2-follow', 'p7', 'train', phase='post')
        train2_follow['modality'] = 'protein'
        self.draft['records'].extend([train_follow, train2, train2_follow])
        self.draft['pairs'].extend([
            {'baseline_record_id': 'train', 'followup_record_id': 'train-follow',
             'same_organ': True, 'evidence': 'synthetic paired specimen'},
            {'baseline_record_id': 'train2', 'followup_record_id': 'train2-follow',
             'same_organ': True, 'evidence': 'synthetic paired specimen'}])
        frozen = self.frozen()
        for operation in ('model_fit', 'model_selection', 'calibration', 'threshold'):
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, 'mixed modality'):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                    operation=operation, record_ids=['train', 'train2'], task='B')
        # Patient response is a different endpoint; multimodal C is not automatically forbidden.
        protocol.authorize_operation(frozen, self.catalog, self.models,
            operation='model_fit', record_ids=['train', 'train2'], task='C')

    def test_freeze_cannot_silently_omit_eligible_test_records(self):
        self.draft['common_test']['A'].remove('test2')
        protocol.validate_manifest(self.draft, self.catalog)
        with self.assertRaisesRegex(ValueError, 'cover all eligible test IDs'):
            self.frozen()
        self.draft['common_test'] = {task: [] for task in protocol.TASKS}
        protocol.validate_manifest(self.draft, self.catalog)
        with self.assertRaisesRegex(ValueError, 'cover all eligible test IDs'):
            self.frozen()

    def test_explicit_exclusions_are_auditable_and_frozen(self):
        self.draft['common_test']['A'].remove('test2')
        self.draft['common_exclusions'] = {'A': [{'record_id': 'test2', 'reason': 'predeclared synthetic QC criterion'}],
                                            'B': [], 'C': []}
        frozen = self.frozen()
        plan = protocol.build_run_plan(frozen, self.catalog, self.models, model_id='synthetic-native',
                    task='A', output_kind='spatial_domains', evaluation_mode='inductive')
        self.assertEqual(plan['input_record_ids'], ['test1'])
        self.assertEqual(plan['eligible_test_record_ids'], ['test1', 'test2'])
        self.assertEqual(plan['excluded_test_records'], self.draft['common_exclusions']['A'])
        changed = copy.deepcopy(frozen)
        changed['common_exclusions']['A'][0]['reason'] = 'changed later'
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            protocol.verify_frozen(changed, self.catalog, self.models)

    def test_invalid_exclusion_cannot_be_frozen(self):
        cases = [[{'record_id': 'test2', 'reason': ''}],
                 [{'record_id': 'test1', 'reason': 'overlap'}],
                 [{'record_id': 'train', 'reason': 'wrong split'}],
                 [{'record_id': 'missing-id', 'reason': 'not a record'}],
                 [{'record_id': 'test2', 'reason': 'first'}, {'record_id': 'test2', 'reason': 'again'}]]
        for exclusions in cases:
            draft = copy.deepcopy(self.draft)
            draft['common_test']['A'].remove('test2')
            draft['common_exclusions'] = {'A': exclusions, 'B': [], 'C': []}
            with self.subTest(exclusions=exclusions), self.assertRaises(ValueError):
                protocol.freeze_manifest(draft, self.catalog, self.models)

    def test_supervised_requires_task_and_eligible_inputs(self):
        self.draft['records'][0]['eligibility']['C'] = item('unavailable')
        self.draft['records'].append(record('train2', 'p7', 'train'))
        frozen = self.frozen()
        for operation in ('model_fit', 'model_selection', 'calibration', 'threshold'):
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, 'explicit task'):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                    operation=operation, record_ids=['train'])
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, 'task-eligible'):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                    operation=operation, record_ids=['train'], task='C')
        protocol.authorize_operation(frozen, self.catalog, self.models,
            operation='model_fit', record_ids=['train'], task='A')
        protocol.authorize_operation(frozen, self.catalog, self.models,
            operation='model_fit', record_ids=['train2'], task='C')
        for operation in ('pretrain', 'feature_fit', 'preprocessing_fit', 'staig_fit'):
            protocol.authorize_operation(frozen, self.catalog, self.models,
                operation=operation, record_ids=['train'])
            with self.assertRaisesRegex(ValueError, 'task-eligible'):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                    operation=operation, record_ids=['train'], task='C')
            with self.assertRaisesRegex(ValueError, 'invalid task'):
                protocol.authorize_operation(frozen, self.catalog, self.models,
                    operation=operation, record_ids=['train'], task='D')

    def test_external_requires_frozen_explicit_ids_and_evaluation_mode(self):
        frozen = self.frozen()
        base = dict(model_id='synthetic-native', task='A', output_kind='embedding', scope='external')
        with self.assertRaises(ValueError):
            protocol.build_run_plan(frozen, self.catalog, self.models, **base)
        with self.assertRaises(ValueError):
            protocol.build_run_plan(frozen, self.catalog, self.models, external_record_ids=['hospital'], **base)
        plan = protocol.build_run_plan(frozen, self.catalog, self.models, external_record_ids=['hospital'],
                                       evaluation_mode='transductive', **base)
        self.assertEqual(plan['evaluation_mode'], 'transductive')
        self.assertFalse(plan['executes_model'])

    def test_cli_reads_stdin_writes_only_stdout(self):
        process = subprocess.run([sys.executable, '-B', str(ROOT / 'src' / 'bc_model' / 'task_cli_v1.py'),
                                  'validate', '--manifest', '-'], input=json.dumps(self.draft),
                                 capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)['status'], 'draft')
        bad = subprocess.run([sys.executable, '-B', str(ROOT / 'src' / 'bc_model' / 'task_cli_v1.py'),
                              'validate', '--manifest', '-'], input='{"bad": NaN}',
                             capture_output=True, text=True, check=False)
        self.assertEqual(bad.returncode, 2)
        self.assertIn('nonfinite', bad.stderr)


if __name__ == '__main__':
    unittest.main()
