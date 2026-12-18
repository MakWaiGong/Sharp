"""Small artificial fixtures: no patient observations or external data are used."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bc_model import publication_plots as plots


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)


def make_synthetic_fixture(destination, *, unit='cell', mean_supervised=True, with_remodeling=True):
    """Create an explicitly SYNTHETIC prediction fixture in a NEW directory.

    Public only to make the documentation's reproducible artificial demo easy.
    """
    root = Path(destination)
    root.mkdir()
    notice = 'SYNTHETIC | RESEARCH ONLY | NOT CLINICAL'
    overview = {'notice': notice, 'split': 'validation', 'hashes': {'checkpoint_sha256': 'artificial-checkpoint'},
                'patient_reports': ['patient_0000.json'], 'patient_count': 1, 'sample_count': 1}
    _write_json(root / 'overview.json', overview)
    patient = {'patient_id': 'synthetic-patient', 'notice': notice,
               'eligible_tasks_for_condition': ['block:expression_mean'] if mean_supervised else ['block:expression_variance'],
               'sample_reports': ['sample_0000.json']}
    _write_json(root / 'patient_0000.json', patient)
    x = np.array([[1., 2.], [3., 9.], [2., 4.]])
    mask = np.array([[True, True], [True, False], [True, True]])
    np.savez_compressed(root / 'sample_0000.npz', feature_keys=np.array(['RNA:A', 'RNA:B']),
        baseline_expression=x, predicted_expression=x + 1, feature_mask=mask,
        predicted_expression_mask=mask, group_ids=np.array([7, 7, 7]), unit_mask=np.ones(3, dtype=bool),
        spatial_unit=np.array(unit), baseline_coordinates=np.array([[0., 0.], [2., 1.], [3., 2.]]))
    entry = {'status': 'partial', 'mean_score': 2.25, 'n_units': 3, 'n_available_units': 2,
             'coverage_min': 0.5, 'coverage_max': 1.0, 'gene_set_feature_ids': ['RNA:A', 'RNA:B'],
             'matched_feature_ids': ['RNA:A', 'RNA:B'], 'gene_set_size': 2, 'min_gene_coverage': 1.0}
    after = dict(entry, mean_score=3.25)
    unavailable = {'status': 'unavailable', 'value': None, 'reason': 'not supplied in synthetic data'}
    if unit == 'cell':
        group = {'group_id': 7, 'n_units': 3,
                 'neighborhood_enrichment': {'status': 'available', 'value': 1.5, 'n_tumor_centers': 1,
                                             'n_cd8_cells': 1, 'n_centers_with_valid_neighbors': 1, 'radius_um': 50},
                 'tumor_nest_proximity_um': {'status': 'available', 'value': 2.0, 'n_query_cells': 1},
                 'immune_exclusion_distance_um': unavailable,
                 'core_stroma_density_ratio': unavailable,
                 'state_weighted_enrichment': unavailable,
                 'effective_neighbor_frequency': {'status': 'available', 'value': 0.0, 'n_tumor_centers': 1,
                                                  'n_resolved_tumor_centers': 1, 'n_unresolved_tumor_centers': 0},
                 'sibi': unavailable}
        spatial = {'status': 'partial', 'groups': [group], 'coordinate_basis': 'baseline, declared micrometres'}
    else:
        spatial = {'status': 'unavailable', 'reason': 'Cell-level spatial metrics cannot be computed from spots.'}
    rem = {'functional': {'before': {'status': 'partial', 'gene_sets': {'synthetic program': entry}},
                          'after': {'status': 'partial', 'gene_sets': {'synthetic program': after}}},
           'spatial': {'before': spatial, 'after': {'status': 'unavailable'}}}
    detail = {'notice': notice, 'patient_id': 'synthetic-patient', 'sample_id': 'synthetic-sample',
              'sample_number': 0, 'spatial_unit': unit, 'npz': 'sample_0000.npz',
              'availability': {'predicted_expression': True, 'predicted_geometry': False},
              'analysis': {'remodeling': rem} if with_remodeling else {}}
    _write_json(root / 'sample_0000.json', detail)
    return root


def make_synthetic_evaluation(destination, prediction):
    root = Path(destination)
    root.mkdir()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(prediction).iterdir() if p.is_file()}
    _write_json(root / 'evaluation.json', {
        'notice': 'SYNTHETIC', 'split': 'validation', 'validation_status': 'synthetic fixture',
        'source_hashes': {'prediction_checkpoint_sha256': 'artificial-checkpoint',
                          'prediction_artifacts_sha256': hashes},
        'response': {'status': 'available', 'by_endpoint': {'0': {'n': 2, 'auroc': 1.0,
                                                                 'auprc': 1.0, 'brier': None}},
                     'threshold_metrics': {'0': {'status': 'available', 'n': 2, 'threshold': 0.5,
                                                 'sensitivity': 1.0, 'specificity': None}}},
        'survival': {'by_endpoint_bin': [{'status': 'available', 'endpoint': {'type': 'str', 'value': 'synthetic'},
            'bin_index': 0, 'bin_start': 0, 'bin_end': 1, 'n_patients': 2,
            'comparable_pairs': 1, 'c_index': 1.0}]},
        'by_dataset': {'synthetic': {'response': {'patients': [{'patient_id': 'do-not-read',
                         'response_label': 1, 'survival_label': 'do-not-use'}]}}}})
    return root


class PublicationPlotsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='bc_publication_test_')
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_png_pdf_svg_and_no_overwrite(self):
        prediction = make_synthetic_fixture(self.root / 'prediction')
        before = {p.name: p.read_bytes() for p in prediction.iterdir()}
        report = plots.generate_publication_figures(prediction, formats=('png', 'pdf', 'svg'),
                                                    dpi=72, max_features=1, max_gene_sets=1)
        self.assertTrue(report['synthetic'])
        self.assertGreater(len(report['figures']), 0)
        out = Path(report['output_directory'])
        for entry in report['figures']:
            self.assertEqual(len(entry['files']), 3)
            self.assertTrue(entry['source_files'])
            for filename in entry['files']:
                self.assertTrue((out / filename).is_file())
                if filename.endswith('.png'):
                    self.assertEqual((out / filename).read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
                if filename.endswith('.pdf'):
                    self.assertTrue((out / filename).read_bytes().startswith(b'%PDF'))
                if filename.endswith('.svg'):
                    self.assertIn(b'<svg', (out / filename).read_bytes()[:2000])
        self.assertEqual(before, {p.name: p.read_bytes() for p in prediction.iterdir() if p.is_file()})
        self.assertTrue(any(x['kind'] == 'remodeling_sibi' for x in report['skipped']))
        self.assertTrue(any(x['kind'] == 'remodeling_after' for x in report['skipped']))
        metrics = [x['metric'] for x in report['figures'] if x['kind'] == 'remodeling_metric']
        self.assertIn('effective_neighbor_frequency', metrics)  # an observed zero, not missing
        self.assertNotIn('state_weighted_enrichment', metrics)
        f = [x for x in report['figures'] if x['kind'] == 'functional_means']
        self.assertTrue(all('not CD8-specific' in x['limitations'] for x in f))
        self.assertTrue(any('n_unresolved_tumor_centers' in r['evidence'][0] for r in report['figures']
                            if r.get('metric') == 'effective_neighbor_frequency'))
        maps = [x for x in report['figures'] if x.get('feature_or_program') == 'Feature: RNA:A']
        self.assertEqual(len(maps), 2)
        self.assertEqual(maps[0]['color_range'], maps[1]['color_range'])
        self.assertEqual(maps[0]['fov_group_id'], 7)
        self.assertEqual(report['feature_selection'][0]['selected_features'], ['RNA:A'])
        self.assertIn('NPZ order', report['feature_selection'][0]['selection_basis'])
        self.assertIn('fixed baseline coordinates', maps[1]['coordinate_basis'])
        self.assertEqual(json.loads((out / 'manifest.json').read_text())['figures'], report['figures'])
        with self.assertRaises(FileExistsError):
            plots.generate_publication_figures(prediction, dpi=72)

    def test_long_sample_names_and_fov_evidence_fit_fixed_canvas(self):
        sample_id = 'synthetic-' + 'WIDE_SAMPLE_IDENTIFIER_' * 14
        patient_id = 'patient-' + 'ANOTHER_LONG_IDENTIFIER_' * 7
        evidence = ('tumor_centers=123, cd8_cells=87, centers_with_valid_neighbors=101, '
                    'resolved_tumor_centers=99, unresolved_tumor_centers=24, '
                    'cd8_state_excluded=12, radius_um=50')
        rows = [{'group_id': i, 'n_units': 100 + i, 'value': i / 10,
                 'evidence': {'n_tumor_centers': 123, 'n_cd8_cells': 87,
                              'n_resolved_tumor_centers': 99, 'n_unresolved_tumor_centers': 24,
                              'n_cd8_state_excluded': 12, 'radius_um': 50},
                 'label': f'FOV {i} | n={100 + i}\n' + evidence} for i in range(3)]
        detail = {'sample_id': sample_id, 'patient_id': patient_id}
        manifest = {'synthetic': True, 'figures': [], 'skipped': []}
        observations = {}
        real_save = plots._save
        def inspect_layout(fig, *args, **kwargs):
            self.assertIsNone(getattr(fig, '_publication_layout_error', None))
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax = fig.axes[0]
            labels = ax.get_yticklabels()
            footer = fig.texts[-1]
            bbox = fig.get_tightbbox(renderer)
            width, height = fig.get_size_inches()
            observations.update(width=width, height=height, footer=footer.get_text(),
                                labels=[label.get_text() for label in labels])
            self.assertGreaterEqual(bbox.x0, -0.01)
            self.assertLessEqual(bbox.x1, width + .01)
            self.assertGreaterEqual(bbox.y0, -0.01)
            self.assertLessEqual(bbox.y1, height + .01)
            label_boxes = [label.get_window_extent(renderer) for label in labels]
            self.assertTrue(all(not a.overlaps(b) for i, a in enumerate(label_boxes)
                                for b in label_boxes[i + 1:]))
            self.assertLessEqual(footer.get_window_extent(renderer).y1,
                                 min([ax.xaxis.label.get_window_extent(renderer).y0]
                                     + [box.y0 for box in label_boxes]))
            return real_save(fig, *args, **kwargs)
        with patch.object(plots, '_save', side_effect=inspect_layout):
            plots._group_metric_figure(self.root, manifest, 'long_layout', ('png', 'svg'), 300,
                                       rows, 'Synthetic remodeling metric', 'ratio (unitless)', detail,
                                       ['synthetic sample.json'], 'neighborhood_enrichment')
        self.assertEqual(len(manifest['figures']), 1, manifest['skipped'])
        self.assertEqual(observations['width'], 8.0)
        self.assertGreater(observations['height'], 4.6)
        self.assertLess(observations['height'], 20.0)
        self.assertIn(sample_id, observations['footer'].replace('\n', ''))
        self.assertIn(patient_id, observations['footer'].replace('\n', ''))
        self.assertIn('SYNTHETIC | RESEARCH ONLY', observations['footer'].replace('\n', ''))
        self.assertIn(plots.EDGE, observations['footer'].replace('\n', ''))
        for original, wrapped in zip(rows, observations['labels']):
            self.assertEqual(wrapped.replace('\n', ''), original['label'].replace('\n', ''))
        png = (self.root / 'long_layout.png').read_bytes()
        pixel_width, pixel_height = struct.unpack('>II', png[16:24])
        self.assertEqual(pixel_width, 2400)  # exactly 8 inches at 300 dpi, no tight-bbox expansion
        self.assertLess(pixel_height, 6000)
        self.assertEqual(manifest['figures'][0]['evidence'][0]['n_unresolved_tumor_centers'], 24)

    def test_excessive_text_is_skipped_without_truncation_or_giant_canvas(self):
        sample_id = 'S' * 30000
        rows = [{'group_id': 7, 'n_units': 3, 'value': 1.0,
                 'evidence': {'n_unresolved_tumor_centers': 2}, 'label': 'FOV 7 | n=3'}]
        manifest = {'synthetic': True, 'figures': [], 'skipped': []}
        plots._group_metric_figure(self.root, manifest, 'unrenderable', ('png',), 300, rows,
                                   'Synthetic', 'ratio', {'sample_id': sample_id, 'patient_id': 'test'},
                                   ['synthetic sample.json'], 'neighborhood_enrichment')
        self.assertFalse(manifest['figures'])
        self.assertFalse((self.root / 'unrenderable.png').exists())
        skip = next(row for row in manifest['skipped'] if row['kind'] == 'figure_layout')
        self.assertIn('30-inch', skip['reason'])
        self.assertEqual(skip['figure_metadata']['sample_id'], sample_id)
        self.assertEqual(skip['figure_metadata']['evidence'][0]['n_unresolved_tumor_centers'], 2)

    def test_explicit_selected_features_override_npz_order(self):
        prediction = make_synthetic_fixture(self.root / 'selection')
        detail_path = prediction / 'sample_0000.json'
        detail = json.loads(detail_path.read_text())
        detail['selected_features'] = ['RNA:missing', 'RNA:B', 'RNA:A']
        detail_path.write_text(json.dumps(detail))
        npz_path = prediction / 'sample_0000.npz'
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays['feature_mask'][:, 0] = False
        arrays['predicted_expression_mask'][:, 0] = False
        np.savez_compressed(npz_path, **arrays)
        result = plots.generate_publication_figures(prediction, formats=('svg',), dpi=72,
                                                    max_features=1, max_gene_sets=0)
        maps = [row for row in result['figures'] if row['kind'] == 'spatial_feature']
        self.assertTrue(maps, result['skipped'])
        self.assertTrue(all(row['feature_or_program'] == 'Feature: RNA:B' for row in maps))
        self.assertTrue(all('selected_features order' in row['selection_basis'] for row in maps))
        self.assertEqual(result['feature_selection'][0]['selected_features'], ['RNA:B'])
        skipped = {row.get('feature'): row['reason'] for row in result['skipped'] if row['kind'] == 'selected_feature'}
        self.assertIn('absent', skipped['RNA:missing'])
        self.assertIn('no measured', skipped['RNA:A'])

    def test_metric_and_functional_pages_preserve_all_rows(self):
        summary = {'status': 'available', 'value': 1.1, 'n_tumor_centers': 1,
                   'n_cd8_cells': 1, 'n_centers_with_valid_neighbors': 1, 'radius_um': 50}
        groups = [{'group_id': i, 'n_units': 3, 'neighborhood_enrichment': dict(summary)} for i in range(13)]
        entry = {'status': 'available', 'mean_score': 1.25, 'n_units': 3,
                 'n_available_units': 3, 'min_gene_coverage': 1.0}
        programs = {f'synthetic_program_{i:02d}': dict(entry) for i in range(13)}
        detail = {'patient_id': 'synthetic-patient', 'sample_id': 'synthetic-sample',
                  'spatial_unit': 'cell', '_mean_supervised': False,
                  'analysis': {'remodeling': {'spatial': {'before': {'status': 'partial', 'groups': groups}},
                      'functional': {'before': {'status': 'available', 'gene_sets': programs}}}}}
        manifest = {'synthetic': True, 'figures': [], 'skipped': []}
        plots._remodeling(self.root, manifest, detail, 0, ('svg',), 72, ['synthetic report'])
        metric = [row for row in manifest['figures'] if row.get('metric') == 'neighborhood_enrichment']
        function = [row for row in manifest['figures'] if row['kind'] == 'functional_means']
        self.assertEqual([row['page'] for row in metric], [1, 2], manifest['skipped'])
        self.assertEqual([row['page'] for row in function], [1, 2], manifest['skipped'])
        self.assertTrue(all(row['total_pages'] == 2 and row['total_rows'] == 13 for row in metric + function))
        self.assertEqual([fov for row in metric for fov in row['fov_group_ids']], list(range(13)))
        self.assertEqual([item['name'] for row in function for item in row['programs']], sorted(programs))
        self.assertTrue(all(len(row['fov_group_ids']) <= 10 for row in metric))
        with patch.object(plots, 'MAX_PAGES_PER_CHART', 1):
            limited = {'skipped': []}
            pages = list(plots._pages(list(range(13)), limited, 'test_page_limit'))
        self.assertEqual(len(pages), 1)
        self.assertEqual(limited['skipped'][0]['skipped_rows'], 3)
        self.assertEqual(limited['skipped'][0]['first_skipped_page'], 2)

    def test_program_requires_per_unit_full_coverage(self):
        features = ['RNA:A', 'RNA:B']
        x = np.array([[1., 3.], [2., 999.], [5., 7.]])
        mask = np.array([[True, True], [True, False], [False, False]])
        entry = {'status': 'partial', 'gene_set_feature_ids': features,
                 'gene_set_size': 2, 'min_gene_coverage': 1.0}
        value, available, threshold, _ = plots._program_values(x, mask, features, entry)
        self.assertEqual(available.tolist(), [True, False, False])
        self.assertEqual(value[0], 2.0)
        self.assertEqual(threshold, 1.0)
        self.assertIsNone(plots._program_values(x, mask, features, dict(entry, min_gene_coverage=None)))
        self.assertIsNone(plots._program_values(x, mask, features, dict(entry, status='unavailable')))
        entry = dict(entry, gene_set_feature_ids=['RNA:A', 'RNA:B', 'RNA:C'], gene_set_size=3)
        self.assertFalse(plots._program_values(x, mask, features, entry)[1].any())

    def test_variance_only_cannot_make_predicted_expression_color_or_function(self):
        prediction = make_synthetic_fixture(self.root / 'variance', mean_supervised=False)
        result = plots.generate_publication_figures(prediction, formats=('svg',), dpi=72,
                                                    max_features=1, max_gene_sets=1)
        self.assertFalse(any(x.get('stage') in ('Predicted expression', 'after') for x in result['figures']))
        self.assertTrue(any('variance-only' in x['reason'] for x in result['skipped']))
        self.assertTrue(any(x['kind'] == 'functional_after' for x in result['skipped']))

    def test_variance_only_geometry_uses_fixed_baseline_coordinates(self):
        prediction = make_synthetic_fixture(self.root / 'geometry')
        patient_path = prediction / 'patient_0000.json'
        patient = json.loads(patient_path.read_text())
        patient['eligible_tasks_for_condition'].append('block:geometry_variance')
        patient_path.write_text(json.dumps(patient))
        detail_path = prediction / 'sample_0000.json'
        detail = json.loads(detail_path.read_text())
        detail['availability']['predicted_geometry'] = True
        detail_path.write_text(json.dumps(detail))
        npz_path = prediction / 'sample_0000.npz'
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays['predicted_coordinates'] = arrays['baseline_coordinates'] + 100.0
        np.savez_compressed(npz_path, **arrays)
        result = plots.generate_publication_figures(prediction, formats=('svg',), dpi=72,
                                                    max_features=1, max_gene_sets=0)
        predicted = [x for x in result['figures'] if x.get('stage') == 'Predicted expression']
        self.assertTrue(predicted)
        self.assertTrue(all('fixed baseline coordinates' in x['coordinate_basis'] for x in predicted))
        self.assertTrue(any(x['kind'] == 'predicted_geometry' for x in result['skipped']))

    def test_spot_and_missing_remodeling_do_not_become_cells(self):
        prediction = make_synthetic_fixture(self.root / 'spot', unit='spot', with_remodeling=False)
        result = plots.generate_publication_figures(prediction, formats=('svg',), dpi=72,
                                                    max_features=1, max_gene_sets=1)
        maps = [x for x in result['figures'] if x['kind'] == 'spatial_feature']
        self.assertTrue(maps)
        self.assertTrue(all(x['unit_kind'] == 'spot' for x in maps))
        self.assertTrue(all(x['coordinate_unit'] == 'source unit unspecified' for x in maps))
        self.assertFalse(any(x['kind'] == 'remodeling_metric' for x in result['figures']))
        self.assertTrue(any(x['kind'] == 'spatial_programs' for x in result['skipped']))

    def test_optional_evaluation_bound_aggregate_only(self):
        prediction = make_synthetic_fixture(self.root / 'prediction')
        evaluation = make_synthetic_evaluation(self.root / 'evaluation', prediction)
        result = plots.generate_evaluation_figures(prediction, evaluation, formats=('svg',), dpi=72)
        kinds = [r['kind'] for r in result['figures']]
        self.assertIn('patient_response_evaluation', kinds)
        self.assertIn('patient_survival_evaluation', kinds)
        self.assertIn('patient_threshold_evaluation', kinds)
        self.assertTrue(any(row['kind'] == 'patient_roc_pr_km_curves' for row in result['skipped']))
        self.assertNotIn('do-not-read', json.dumps(result))
        self.assertEqual(result['figures'][0]['n_patients'], 2)
        sample_path = prediction / 'sample_0000.json'
        sample_path.write_text(sample_path.read_text() + ' ')
        other = plots.generate_evaluation_figures(prediction, evaluation, self.root / 'mismatch', formats=('svg',), dpi=72)
        self.assertFalse(other['figures'])
        self.assertTrue(any('not bound' in x['reason'] for x in other['skipped']))

    def test_training_history_is_separate_and_missing_not_imputed(self):
        training = self.root / 'training'
        training.mkdir()
        _write_json(training / 'history.json', {'mode': 'synthetic', 'notice': 'SYNTHETIC', 'rounds': [
            {'round': 1, 'mean_patient_loss': 4.0, 'max_gradient_norm': 2.0, 'optimizer_steps': 3},
            {'round': 2, 'mean_patient_loss': 3.0, 'max_gradient_norm': 1.5, 'optimizer_steps': 3,
             'validation': {'score': 0.7}}]})
        result = plots.generate_training_figures(training, formats=('svg',), dpi=72)
        self.assertEqual({r['metric'] for r in result['figures']},
                         {'mean_patient_loss', 'max_gradient_norm', 'validation.score'})
        val = next(r for r in result['figures'] if r['metric'] == 'validation.score')
        self.assertEqual(val['n_recorded_rounds'], 1)
        self.assertTrue(result['synthetic'])
        unknown = self.root / 'unknown'
        unknown.mkdir()
        _write_json(unknown / 'history.json', {'mode': 'real', 'notice': 'unspecified', 'rounds': []})
        forced = plots.generate_training_figures(unknown, formats=('svg',), dpi=72, synthetic=True)
        self.assertTrue(forced['synthetic'])

    def test_bounded_json_and_npz_reject_unsafe_inputs(self):
        too_big = self.root / 'large.json'
        too_big.write_text('{"value":"' + ('x' * 200) + '"}')
        with patch.object(plots, 'MAX_JSON_BYTES', 64):
            with self.assertRaises(ValueError):
                plots._read_json(too_big)
        compressed = io.BytesIO()
        np.savez_compressed(compressed, x=np.zeros(4096, dtype=np.float64))
        self.assertLess(len(compressed.getvalue()), 1024)
        with patch.object(plots, 'MAX_NPZ_BYTES', 1024):
            with self.assertRaises(ValueError):
                plots._preflight_npz(compressed.getvalue())
        objects = io.BytesIO()
        np.savez(objects, bad=np.array([{'unsafe': True}], dtype=object))
        with self.assertRaises(ValueError):
            plots._preflight_npz(objects.getvalue())

    def test_missing_prediction_npz_produces_skip_manifest(self):
        prediction = make_synthetic_fixture(self.root / 'missing', with_remodeling=False)
        npz = prediction / 'sample_0000.npz'
        self.assertTrue(npz.is_file())
        self.assertEqual(npz.parent, prediction)
        npz.unlink()  # A file created by this test in its private temporary directory.
        result = plots.generate_publication_figures(prediction, formats=('svg',), dpi=72)
        self.assertFalse(result['figures'])
        self.assertTrue(any(x['kind'] == 'spatial_maps' and 'missing' in x['reason'] for x in result['skipped']))
        self.assertTrue((prediction / 'publication_figures' / 'manifest.json').is_file())

    def test_cli_and_missing_coordinates_produce_manifest(self):
        prediction = make_synthetic_fixture(self.root / 'cli', unit='spot', with_remodeling=False)
        cmd = [sys.executable, '-m', 'bc_model.publication_plots', str(prediction), '--formats', 'svg',
               '--dpi', '72', '--max-features', '0', '--max-gene-sets', '0']
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((prediction / 'publication_figures' / 'manifest.json').is_file())
        result = json.loads(run.stdout)
        self.assertEqual(result['figures'], 0)
        self.assertGreater(result['skipped'], 0)


if __name__ == '__main__':
    unittest.main()
