"""Offline checks on aggregate source rows, never predictions or model code."""
from collections import Counter
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from analysis.references import reported
from data_pipeline import local


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'benchmarks' / 'evidence'


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = reported(ROOT)
        cls.rows = cls.report['records']

    def test_partition_and_provenance(self):
        expected = dict(paper_current=217, paper_internal=265, author_prediction=16, task_reference=9,
                        spatial_supplement=28, clinical_context=2, hest=26, gene_imputation=120,
                        cellworld=187, openproblems=71)
        self.assertEqual(self.report['counts'], expected)
        self.assertEqual(self.report['count'], 941)
        self.assertEqual(len({r['record_id'] for r in self.rows}), 941)
        self.assertTrue(self.report['reference_only'])
        self.assertFalse(self.report['rankable'] or self.report['scored'] or self.report['directly_comparable'])
        self.assertTrue(all(not r['rankable'] and not r['directly_comparable'] and
                            r['local_model_execution'] is False for r in self.rows))
        self.assertEqual({r['perf_id'] for r in self.rows if r.get('perf_id')},
                         {f'MPP{i:03}' for i in range(1, 66)})
        index = json.loads((EVIDENCE / 'index.json').read_bytes())
        self.assertEqual(len(index['sources']), 14)
        self.assertEqual(len(index['entries']), 36)
        self.assertEqual(sum(e['task_key'] is None for e in index['entries'].values()), 15)
        for row in self.rows:
            self.assertTrue(row['evidence_type'] and row['limitation'])
            self.assertIn(int(row['snapshot_row']), range(2, index['sources'][row['snapshot_file']]['rows'] + 2))
        text = json.dumps([index, self.report], ensure_ascii=False, allow_nan=False)
        self.assertNotRegex(text, r'/(?:data|home|root|mnt|tmp)/|[A-Za-z]:\\\\|\.\./')

    def test_paper_union_and_shared_scopes(self):
        paper = reported(ROOT, kind='paper')
        self.assertEqual(paper['count'], 482)
        self.assertEqual({int(r['pool_row']) for r in paper['records']}, set(range(2, 484)))
        active = [r for r in paper['records'] if r['kind'] == 'paper_current']
        links = Counter(e for r in active for e in r['entry_ids'])
        self.assertEqual((len(links), sum(links.values())), (19, 227))
        self.assertEqual(len({r['score_id'] for r in active}), 217)
        one = reported(ROOT, entry_id='response_melanoma_prcr')['records']
        self.assertEqual(one, reported(ROOT, entry_id='response_melanoma_hugo')['records'])
        self.assertEqual({r['value'] for r in one}, {'0.88', '0.87'})
        self.assertTrue(all(r['entry_ids'] == ['response_melanoma_prcr', 'response_melanoma_hugo'] and len(r['linked_protocol_ids']) == 2
                            and r['evidence_type'] == 'shared_scope' for r in one))
        self.assertEqual(reported(ROOT, entry_id='response_nsclc_immunotherapy', task_key='pfs_risk_prediction')['count'], 0)
        self.assertEqual(reported(ROOT, entry_id='pfs_nsclc_immunotherapy', task_key='pfs_risk_prediction')['count'], 3)
        self.assertFalse(reported(ROOT, entry_id='input_tonic_imaging')['entry_links']['input_tonic_imaging']['task_key'])

    def test_aggregate_is_not_a_single_dataset_measurement(self):
        self.assertEqual(reported(ROOT, entry_id='response_urothelial_compass')['count'], 0)
        overall = reported(ROOT, kind='task_reference')['records']
        self.assertTrue(all(not r['entry_ids'] and not r['linked_protocol_ids'] for r in overall))
        self.assertEqual(Counter(r['model'] for r in overall), dict(COMPASS=2, UCE=6, MultiVI=1))
        for entry, count, label in [('batch_integration_lung', 68, 'atlas_composite'), ('rna_to_adt_citeseq', 22, 'different_endpoint'),
                                    ('frozen_embedding_wmc', 1, 'descriptive')]:
            rows = reported(ROOT, entry_id=entry)['records']
            self.assertEqual(Counter(r['evidence_type'] for r in rows), {label: count})
        self.assertEqual(sum(r['evidence_type'] == 'atlas_composite' for r in self.rows), 307)

    def test_disjoint_perturbation_scopes_and_denominators(self):
        rows = reported(ROOT, task_key='perturbation_distribution_prediction')['records']
        self.assertEqual(len(rows), 81)
        self.assertEqual(Counter((r['evidence_type'], r['n_source_rows']) for r in rows if 'perturbation_sciplex' in r['entry_ids']),
                         {('outside_scope_4i', '350'): 21, ('supplement_aggregate', '190'): 18})
        self.assertTrue(all(r['sd'] and (r['evidence_type'] == 'outside_scope_4i') ==
                            r['experiment_setting'].startswith('4i-') for r in rows))
        self.assertEqual(Counter(r['n_source_rows'] for r in rows if 'perturbation_gbm' in r['entry_ids']), {'70': 30, '20': 6})
        self.assertEqual({r['method_variant'] for r in rows},
                         {'average', 'cae', 'cellot', 'identity', 'popalign', 'random', 'scgen'})

    def test_author_scores_stay_per_unit(self):
        report = reported(ROOT, entry_id='response_deeppt')
        self.assertEqual(report['counts']['author_prediction'], report['count'])
        rows = report['records']
        self.assertEqual(len({r['unit_id'] for r in rows}), 8)
        for unit in {r['unit_id'] for r in rows}:
            pair = [r for r in rows if r['unit_id'] == unit]
            self.assertEqual({r['metric'] for r in pair}, {'roc_auc', 'average_precision'})
            self.assertEqual(len({r['n_samples'] for r in pair}), 1)
        self.assertTrue(all(r['source_location'].startswith('#/summary/') and
                            'does not declare a protocol_id' in r['association_basis'] and
                            r['linked_protocol_ids'] == [r['protocol_id']] for r in rows))
        self.assertEqual({r['metric']: r['value'] for r in rows if r['unit_id'] == 'Trastuzumab_1'},
                         {'roc_auc': '0.6362573099415205', 'average_precision': '0.5640409904110106'})

    def test_original_precision_and_candidates(self):
        result = reported(ROOT, task_key='spatial_domain_identification')
        self.assertEqual(result['entry_links']['spatial_domain_dlpfc']['version'], '0.1.0')
        self.assertEqual(result['counts']['spatial_supplement'], 11)
        by_id = {r['perf_id']: r for r in result['records'] if r['perf_id']}
        self.assertEqual((by_id['MPP001']['value'], by_id['MPP007']['value']), ('0.60', '0.538'))
        self.assertIn('0.742', by_id['MPP017']['reported_extra'])
        self.assertEqual(sum(r.get('value') == '0' and r.get('model') == 'CaSTLe' for r in self.rows), 2)
        hest = [r for r in self.rows if r['kind'] == 'hest']
        cols = 'Average IDC PRAD PAAD SKCM COAD READ CCRCC LUNG LYMPH_IDC'.split()
        self.assertEqual(sum(bool(r[k]) for k in cols for r in hest), 260)
        self.assertEqual(sum(r['evidence_type'] == 'preprint' for r in self.rows), 307)
        op = [r for r in self.rows if r['kind'] == 'openproblems']
        self.assertEqual(len({(r['task'], r['release'], r['method'], r['paramset_name']) for r in op}), 71)
        self.assertEqual(sum(r['method_type'] == 'control_method' for r in op), 14)
        self.assertEqual(sum(int(r['n_missing_cells_zero']) > 0 for r in op), 36)

    def test_filter_validation_and_read_boundary(self):
        for query in (dict(kind='ranking'), dict(kind='../truth'), dict(entry_id='missing_scope'),
                      dict(task_key=''), dict(entry_id=False)):
            with self.assertRaises(ValueError):
                reported(ROOT, **query)
        with patch.object(local, 'regular', wraps=local.regular) as opened:
            reported(ROOT, kind='author_prediction')
            self.assertEqual([call.args[0] for call in opened.call_args_list],
                             [EVIDENCE / 'index.json', EVIDENCE / 'author_prediction.tsv'])

    def test_reject_tampering_even_if_filtered_out(self):
        for name in ('index.json', 'paper_current.tsv'):
            def changed(path):
                return io.BytesIO(path.read_bytes() + (b' ' if path.name == name else b''))

            with patch.object(local, 'regular', side_effect=changed), self.assertRaisesRegex(ValueError, 'digest'):
                reported(ROOT, kind='paper_current', entry_id='response_urothelial_compass')
