"""Command integration for optional publication-style figure generation."""
import contextlib
import io
import json
import unittest
from unittest import mock

from bc_model import virtual_cli


def manifest(path):
    return {'output_directory': path + '/publication_figures', 'formats': ['svg'],
            'figures': [{'id': 'synthetic'}], 'skipped': [{'reason': 'unavailable'}]}


class PublicationCLITests(unittest.TestCase):
    def invoke(self, args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = virtual_cli.main(args)
        return code, out.getvalue(), err.getvalue()

    def test_predict_automatically_generates_figures(self):
        args = ['predict', '--checkpoint', 'cp', '--manifest', 'manifest', '--registry', 'registry',
                '--drug-vocabulary', 'vocab', '--output', 'new-output', '--split', 'test', '--trust-checkpoint',
                '--figure-formats', 'svg', '--figure-dpi', '120', '--figure-synthetic',
                '--figure-max-features', '2', '--figure-max-gene-sets', '4']
        with mock.patch('bc_model.virtual_predict.run_predict', return_value={'sample_count': 1}) as run, \
             mock.patch('bc_model.publication_plots.generate_publication_figures',
                        return_value=manifest('new-output')) as render:
            code, out, err = self.invoke(args)
        self.assertEqual(code, 0, err)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.kwargs['drug_vocabulary_path'], 'vocab')
        render.assert_called_once_with('new-output', max_features=2, max_gene_sets=4,
                                       formats=('svg',), dpi=120, style='clean', synthetic=True)
        result = json.loads(out.split(': ', 1)[1])
        self.assertEqual(result['publication_figures']['figures'], 1)
        self.assertEqual(result['publication_figures']['skipped'], 1)
        self.assertEqual(result['publication_figures']['status'], 'generated')

    def test_fit_can_disable_figures_without_changing_fit_contract(self):
        args = ['fit', '--manifest', 'manifest', '--registry', 'registry', '--config', 'cfg',
                '--output', 'new-output', '--no-publication-figures']
        with mock.patch.object(virtual_cli, 'run_fit', return_value={'output': 'new-output'}) as run, \
             mock.patch('bc_model.publication_plots.generate_training_figures') as render:
            code, out, err = self.invoke(args)
        self.assertEqual(code, 0, err)
        self.assertEqual(run.call_count, 1)
        render.assert_not_called()
        self.assertNotIn('publication_figures', json.loads(out.split(': ', 1)[1]))

    def test_invalid_figure_settings_fail_before_training(self):
        args = ['fit', '--manifest', 'manifest', '--registry', 'registry', '--config', 'cfg',
                '--output', 'new-output', '--figure-dpi', '10']
        with mock.patch.object(virtual_cli, 'run_fit') as run:
            code, _, err = self.invoke(args)
        self.assertEqual(code, 2)
        self.assertIn('dpi', err.lower())
        run.assert_not_called()

    def test_evaluate_generates_separate_figures_from_existing_report(self):
        report = {'split': 'test', 'validation_status': 'synthetic', 'counts': {'patients': 1},
                  'response': {'status': 'available'}, 'survival': {'status': 'unavailable'}}
        args = ['evaluate', '--prediction-dir', 'pred', '--manifest', 'manifest', '--registry', 'registry',
                '--checkpoint', 'cp', '--drug-vocabulary', 'vocab', '--trust-checkpoint',
                '--output', 'eval', '--split', 'test', '--figure-formats', 'svg']
        with mock.patch('bc_model.virtual_evaluate.run_evaluate', return_value=report) as evaluate, \
             mock.patch('bc_model.publication_plots.generate_evaluation_figures', return_value=manifest('eval')) as render:
            code, out, err = self.invoke(args)
        self.assertEqual(code, 0, err)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(evaluate.call_args.kwargs['checkpoint_path'], 'cp')
        self.assertEqual(evaluate.call_args.kwargs['drug_vocabulary_path'], 'vocab')
        self.assertIs(evaluate.call_args.kwargs['trust_checkpoint'], True)
        render.assert_called_once_with('pred', 'eval', formats=('svg',), dpi=300, style='clean', synthetic=False)
        self.assertEqual(json.loads(out.split(': ', 1)[1])['publication_figures']['status'], 'generated')

    def test_plot_failure_reports_saved_primary_results(self):
        args = ['fit', '--manifest', 'manifest', '--registry', 'registry', '--config', 'cfg',
                '--output', 'new-output', '--figure-formats', 'svg']
        with mock.patch.object(virtual_cli, 'run_fit', return_value={'output': 'new-output'}), \
             mock.patch('bc_model.publication_plots.generate_training_figures', side_effect=OSError('disk full')):
            code, _, err = self.invoke(args)
        self.assertEqual(code, 2)
        self.assertIn('results were saved to new-output', err)
        self.assertIn('figure generation failed', err)


if __name__ == '__main__':
    unittest.main()
