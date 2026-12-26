"""Synthetic end-to-end: reviewed regimen, prediction, evaluation and figures."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import test_drug_encoding as drug_fixture


@unittest.skipUnless(drug_fixture.VOCAB.is_file(), 'frozen handoff vocabulary not available')
class RegimenPublicationEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # This fixture creates only artificial inputs and trains a tiny CPU model.
        drug_fixture.DrugEndToEndTests.setUpClass()
        cls.fixture = drug_fixture.DrugEndToEndTests
        root = cls.fixture.root
        doc = copy.deepcopy(cls.fixture.doc)
        doc['records'] = [r for r in doc['records'] if r['split'] == 'train']
        record = cls.fixture.row('test', 'test-paper', [[0]])
        record['baseline'] = {'path': 'base_cell.npz', 'input_phase': 'baseline', 'unit': 'cell'}
        record['response'] = 0
        record['post'] = {'path': 'post_cell.npz', 'input_phase': 'post', 'unit': 'cell',
                          'sample_id': 'post-test-paper', 'same_physical_roi_declared': True,
                          'coordinates_registered_declared': True,
                          'physical_group_correspondence_declared': True}
        doc['records'].append(record)
        cls.manifest = root / 'paper-figure-manifest.json'
        cls.manifest.write_text(json.dumps(doc), encoding='utf-8')
        cls.analysis_spec = root / 'paper-figure-analysis.json'
        spec = {'selected_features': ['RNA:B', 'RNA:MISSING'],
                'gene_sets': {'cytotoxicity': ['RNA:A'], 'exhaustion': ['RNA:B']},
                'remodeling': {'coordinate_unit': 'um', 'radius_um': 1.5, 'min_gene_coverage': 1.0,
                    'cytotoxic_threshold': 1.0, 'exhaustion_threshold': 5.0,
                    'annotations': [{'patient_id': 'test-paper', 'sample_id': 'test-paper-sample',
                        'input_phase': 'baseline', 'annotation_source': 'synthetic test labels',
                        'unit_ids': ['synthetic-unit-0', 'synthetic-unit-1', 'synthetic-unit-2'],
                        'group_ids': [0, 0, 1], 'tumor_definition': 'synthetic tumor',
                        'cd8_definition': 'synthetic CD8', 'tumor_mask': [1, 0, 0],
                        'cd8_mask': [0, 1, 1], 'effector_mask': [0, 1, 1],
                        'immune_mask': [0, 1, 1], 'region_labels': ['core', 'stroma', 'stroma'],
                        'groups': [{'group_id': 0,
                            'tumor_polygons': [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
                            'region_areas_um2': {'core': 100, 'stroma': 100}}]}]}}
        cls.analysis_spec.write_text(json.dumps(spec), encoding='utf-8')

    def test_drug_predict_and_evaluate_create_real_figures(self):
        root = self.fixture.root
        prediction, evaluation = root / 'paper-prediction', root / 'paper-evaluation'
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', OMP_NUM_THREADS='2')
        repo = Path(__file__).resolve().parents[1]
        env['PYTHONPATH'] = str(repo / 'src')
        common = [sys.executable, '-m', 'bc_model.virtual_cli']
        cmd = common + ['predict', '--checkpoint', str(self.fixture.checkpoint), '--manifest', str(self.manifest),
            '--registry', str(self.fixture.registry_path), '--drug-vocabulary', str(drug_fixture.VOCAB), '--trust-checkpoint',
            '--split', 'test', '--output', str(prediction), '--analysis-spec', str(self.analysis_spec),
            '--figure-formats', 'svg', '--figure-dpi', '72', '--figure-max-features', '1', '--figure-synthetic']
        result = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        overview = json.loads((prediction / 'overview.json').read_text())
        patient = json.loads((prediction / overview['patient_reports'][0]).read_text())
        self.assertEqual(patient['regimen_drug_names_by_stage'], [['nivolumab']])
        self.assertEqual(patient['treatment_condition']['regimen']['stages'], [[0]])
        sample = json.loads((prediction / patient['sample_reports'][0]).read_text())
        self.assertEqual(sample['selected_features'], ['RNA:B', 'RNA:MISSING'])
        figure_manifest = json.loads((prediction / 'publication_figures' / 'manifest.json').read_text())
        self.assertTrue(figure_manifest['synthetic'])
        self.assertTrue(any(f.get('metric') == 'neighborhood_enrichment' for f in figure_manifest['figures']))
        feature_maps = [f for f in figure_manifest['figures'] if f.get('kind') == 'spatial_feature']
        self.assertTrue(feature_maps)
        self.assertTrue(all(f['feature_or_program'] == 'Feature: RNA:B' for f in feature_maps))
        self.assertTrue(all((prediction / 'publication_figures' / p).is_file()
                            for figure in figure_manifest['figures'] for p in figure['files']))
        cmd = common + ['evaluate', '--prediction-dir', str(prediction), '--manifest', str(self.manifest),
            '--registry', str(self.fixture.registry_path), '--checkpoint', str(self.fixture.checkpoint),
            '--drug-vocabulary', str(drug_fixture.VOCAB), '--trust-checkpoint', '--split', 'test', '--output', str(evaluation),
            '--response-threshold', '0=0.5', '--figure-formats', 'svg', '--figure-dpi', '72', '--figure-synthetic']
        result = subprocess.run(cmd, cwd=repo, env=env, text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((evaluation / 'evaluation.json').read_text())
        self.assertEqual(report['counts']['patients'], 1)
        figures = json.loads((evaluation / 'publication_figures' / 'manifest.json').read_text())
        self.assertTrue(figures['synthetic'])
        self.assertTrue(any(f['kind'] == 'patient_response_evaluation' for f in figures['figures']))


if __name__ == '__main__':
    unittest.main()
