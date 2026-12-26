"""Static contracts for the fixed v1 catalogues; no patient data are opened."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / 'configs' / name).read_text(encoding='utf-8'))


class TaskCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load('task_sources_v1.json')
        self.sources = {s['source_id']: s for s in self.catalog['sources']}
        self.registry = load('task_models_v1.json')
        self.models = {m['model_id']: m for m in self.registry['models']}

    def test_all_formal_directories_are_registered_once(self):
        self.assertEqual(len(self.sources), 19)
        self.assertEqual(len(self.catalog['sources']), 19)
        expected = {
            'GSE111672', 'braf_gbm_nuclei_spatial', 'cscc_cosmx',
            'hcc_spacial_multimodal', 'hnscc_geomx', 'melanoma_slideseq',
            'pancancer_immunotherapy', 'sthelar_multitissue', 'tnbc_4739739',
            'tnbc_chemo_geomx', 'tnbc_singlecell_tcr_spacial', 'tnbc_tonic_imaging',
            'gynecologic_cancer_GSE338696', 'lung_cancer_GSE249568',
            'lung_cancer_GSE302960', 'breast_cancer_GSE296517',
            'hcc_gse238642', 'hnscc_s-BIAD4011', 'TNBC_hospital_40'}
        self.assertEqual({Path(s['path']).name for s in self.sources.values()}, expected)

    def test_source_states_and_evidence_are_explicit(self):
        alias_owner = {}
        for source in self.sources.values():
            self.assertEqual(set(source['tasks']), {'A', 'B', 'C'})
            for task in source['tasks'].values():
                self.assertIn(task['status'], {'candidate', 'exploratory', 'unavailable'})
                self.assertTrue(task['reason'])
                self.assertTrue(task['pathway'])
            self.assertTrue(source['identity_status'])
            self.assertTrue(source['limitations'])
            self.assertTrue(source['evidence'])
            for evidence in source['evidence']:
                self.assertTrue(evidence['path'])
                self.assertTrue(evidence['note'])
                # Archive/array evidence has no meaningful text line number.
                self.assertTrue(evidence['lines'] is None or
                                (isinstance(evidence['lines'], str) and evidence['lines'].strip()))
            for alias in [source['source_id']] + source['aliases']:
                key = alias.casefold()
                self.assertIn(alias_owner.get(key), (None, source['source_id']))
                alias_owner[key] = source['source_id']

    def test_hospital_is_sealed_and_not_assumed_labelled(self):
        sealed = [s for s in self.sources.values() if s['role'] == 'sealed_external']
        self.assertEqual([s['source_id'] for s in sealed], ['hospital_tnbc_40'])
        self.assertIn('TNBC_hospital_40', sealed[0]['aliases'])
        self.assertTrue(all(t['status'] == 'unavailable' for t in sealed[0]['tasks'].values()))

    def test_posttreatment_hcc_is_not_baseline_response_training(self):
        source = self.sources['HCC_GSE238264']
        self.assertEqual(source['tasks']['B']['status'], 'unavailable')
        self.assertEqual(source['tasks']['C']['status'], 'unavailable')
        self.assertTrue(source['path'].endswith('hcc_gse238642'))

    def test_smart_expression_does_not_imply_patient_supervision(self):
        source = self.sources['SMART_GSE331245_S_BIAD3655']
        self.assertEqual(source['tasks']['A']['status'], 'candidate')
        self.assertEqual(source['tasks']['B']['status'], 'unavailable')
        self.assertEqual(source['tasks']['C']['status'], 'unavailable')

    def test_all_local_baselines_have_explicit_nonexecution_status(self):
        self.assertEqual(len(self.models), 16)
        self.assertEqual(len(self.registry['models']), 16)
        for model in self.models.values():
            self.assertTrue(model['execution_status'])
            self.assertTrue(model['evidence'])
            self.assertTrue(model['limitations'])
            self.assertEqual(set(model['native_tasks']), set(model['native_outputs']))
            self.assertEqual(set(model['extension_tasks']), set(model['extension_outputs']))
            self.assertFalse(set(model['native_tasks']) & set(model['extension_tasks']))

    def test_baselines_do_not_gain_native_response_or_transition_heads(self):
        for name, model in self.models.items():
            if name not in {'BCModel', 'BCModel_STAIG'}:
                self.assertEqual(model['native_tasks'], ['A'])
                self.assertEqual(model['extension_tasks'], [])
                self.assertNotIn('B', model['native_outputs'])
                self.assertNotIn('C', model['native_outputs'])

    def test_composition_and_superresolution_do_not_claim_spatial_domains(self):
        for name in ('Tangram', 'cell2location', 'SPOTlight', 'RCTD', 'istar', 'Thor'):
            self.assertNotIn('spatial_domains', self.models[name]['native_outputs']['A'])
        for name in ('Tangram', 'cell2location', 'SPOTlight', 'RCTD'):
            self.assertEqual(self.models[name]['native_outputs']['A'], ['cell_composition'])

    def test_staig_fusion_is_extension_only(self):
        fusion = self.models['BCModel_STAIG']
        self.assertEqual(fusion['native_tasks'], [])
        self.assertEqual(fusion['native_outputs'], {})
        self.assertEqual(fusion['extension_tasks'], ['A', 'B', 'C'])

    def test_output_specific_requirements_do_not_conflate_tasks(self):
        for name in ('STAIG', 'GraphST', 'STAGATE', 'SpaGCN', 'conST', 'DeepST', 'SiGra'):
            requirements = self.models[name]['required_inputs_by_output']['A']['embedding']
            self.assertIn('spatial_coordinates', requirements)
            self.assertIn('gene_expression', requirements)
        self.assertIn('single_cell_reference', self.models['GraphST']['required_inputs_by_output']['A']['cell_composition'])
        self.assertIn('single_cell_reference', self.models['Tangram']['required_inputs_by_output']['A']['cell_composition'])
        self.assertIn('registered_histology', self.models['istar']['required_inputs_by_output']['A']['expression_superresolution'])

    def test_real_split_is_not_preselected(self):
        draft = load('task_protocol_draft_v1.json')
        self.assertEqual(draft['status'], 'draft')
        self.assertEqual(draft['records'], [])
        self.assertEqual(draft['pairs'], [])
        self.assertEqual(draft['common_test'], {'A': [], 'B': [], 'C': []})
        for name in ('preprocessing', 'model_selection', 'metrics', 'overlap_audit'):
            self.assertIsNone(draft['policy'][name])


if __name__ == '__main__':
    unittest.main()
