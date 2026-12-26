"""Synthetic-only parser/identity tests; never open real source outcomes."""
import copy
import gzip
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

MODULE = Path(__file__).resolve().parents[1] / 'tools/prepare_joint_fusion_panel.py'
spec = importlib.util.spec_from_file_location('prepare_joint_fusion_panel', MODULE)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


class FusionPanelTests(unittest.TestCase):
    def select(self, symbols, ids=None, **kwargs):
        return panel.select_features(symbols, ids, source='test', matrix='synthetic',
                                     member='features', basis='exact original symbol', **kwargs)

    def test_fixed_union_and_order(self):
        self.assertEqual(len(panel.IMMUNE36), 36)
        self.assertEqual(len(panel.HCC32), 32)
        self.assertEqual(len(panel.CANDIDATES), 54)
        self.assertEqual(panel.CANDIDATES[:36], panel.IMMUNE36)
        self.assertEqual(self.select(['PRF1', 'GNLY', 'NKG7'])['symbols'], ['NKG7', 'GNLY', 'PRF1'])

    def test_duplicate_symbol_excluded_not_aggregated(self):
        result = self.select(['GNLY', 'NKG7', 'NKG7'], ['a', 'b', 'c'])
        self.assertEqual(result['symbols'], ['GNLY'])
        audit = next(a for a in result['candidate_audit'] if a['symbol'] == 'NKG7')
        self.assertEqual(audit['status'], 'ambiguous')
        self.assertEqual(audit['matching_columns'], [1, 2])

    def test_duplicate_raw_id_excluded(self):
        self.assertEqual(self.select(['NKG7', 'GNLY'], ['same', 'same'])['symbols'], [])

    def test_exact_single_symbols_only(self):
        result = self.select(['NKG7;GNLY', 'NKG7///GNLY', ' nkg7', 'NKG7 ', 'NKG7-1', 'GNLY'])
        self.assertEqual(result['symbols'], ['GNLY'])
        self.assertFalse(result['features'][0]['reference_verified'])

    def test_raw_index_name_id_preserved(self):
        result = self.select(['GNLY'], ['ENSG001'], raw_indices=[92], raw_names=['GNLY'])
        entry = result['features'][0]
        self.assertEqual((entry['raw_id'], entry['raw_name'], entry['raw_feature_index']), ('ENSG001', 'GNLY', 92))
        self.assertEqual(entry['feature_key'], 'RNA:JOINT_SYMBOL_V1:GNLY')
        self.assertEqual(panel.key('A/B'), 'RNA:JOINT_SYMBOL_V1:A%2FB')

    def mapping(self, **changes):
        row = dict(source_feature_id='ENSG001', source_feature_name='NKG7', hgnc_symbol='NKG7',
                   ensembl_gene_id='ENSG001', hgnc_id='HGNC:1', modality='RNA', feature_type='gene_symbol',
                   mapping_status='ensembl_id_direct', source_file='source')
        row.update(changes)
        return row

    def test_braf_multiple_targets_block_even_exact_status(self):
        rows = [self.mapping(), self.mapping(hgnc_symbol='GNLY', hgnc_id='HGNC:2')]
        blocked, evidence = panel.braf_conflicts(['ENSG001'], ['NKG7'], rows)
        self.assertIn('NKG7', blocked)
        self.assertEqual(len(evidence['ENSG001']['hgnc_symbol']), 2)
        self.assertEqual(self.select(['NKG7'], ['ENSG001'], blocked=blocked)['symbols'], [])

    def test_braf_name_id_conflict_and_absent_evidence_block(self):
        blocked, _ = panel.braf_conflicts(['ENSG001'], ['NKG7'], [self.mapping(source_feature_name='GNLY')])
        self.assertIn('NKG7', blocked)
        blocked, _ = panel.braf_conflicts(['ENSG001'], ['NKG7'], [])
        self.assertIn('NKG7', blocked)

    def test_braf_alias_previous_and_ensembl_fallback_rejected(self):
        for status in ('alias_unique', 'previous_symbol', 'alias_ambiguous'):
            blocked, _ = panel.braf_conflicts(['ENSG001'], ['NKG7'], [self.mapping(mapping_status=status)])
            self.assertIn('NKG7', blocked)
        blocked, _ = panel.braf_conflicts(['ENSG001'], ['NKG7'],
            [self.mapping(mapping_status='exact_approved_symbol', ensembl_gene_id='ENSG002')])
        self.assertIn('NKG7', blocked)

    def test_braf_exact_unique_declaration_not_reference_verified(self):
        blocked, _ = panel.braf_conflicts(['ENSG001'], ['NKG7'], [self.mapping()])
        self.assertEqual(blocked, {})
        self.assertFalse(self.select(['NKG7'], ['ENSG001'], blocked=blocked)['features'][0]['reference_verified'])

    def test_unit_join_preserves_requested_order_and_rejects_duplicates(self):
        np.testing.assert_array_equal(panel.unique_indices(['b', 'a', 'c'], ['c', 'b']), [2, 0])
        with self.assertRaises(ValueError):
            panel.unique_indices(['b', 'b'], ['b'])
        with self.assertRaises(ValueError):
            panel.unique_indices(['b'], ['a'])

    def test_braf_unit_join_is_sample_scoped_csr(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.h5ad'
            with h5py.File(path, 'w') as f:
                obs = f.create_group('obs')
                obs.create_dataset('_index', data=np.asarray(['same', 'same', 'unique'], dtype='S'))
                obs.create_dataset('sample_id', data=np.asarray(['a', 'b', 'b'], dtype='S'))
                x = f.create_group('X'); x.attrs['encoding-type'] = 'csr_matrix'
                x.create_dataset('indptr', data=[0, 1, 2, 3]); x.create_dataset('indices', data=[0, 0, 0]); x.create_dataset('data', data=[1, 2, 3])
            record = {'source_id': panel.public.BRAF, 'sample_id': 'b', 'provenance': {'selected_row_indices': [2, 1]}}
            x, evidence = panel.h5_extract(record, {'matrix': str(path), 'indices': [0]}, ['unique', 'same'])
            np.testing.assert_array_equal(x, [[3], [2]])
            self.assertEqual(evidence['selected_row_indices'], [2, 1])

    def test_magic_safe_mtx_plain_or_gzip_and_true_zero(self):
        content = b'%%MatrixMarket matrix coordinate integer general\n% test\n3 3 3\n1 1 9\n3 3 7\n2 1 5\n'
        for data in (content, gzip.compress(content)):
            with panel.public.text_magic(io.BytesIO(data)) as stream:
                x = panel.public.read_mtx_slice(stream, 3, 3, [2, 0], [2, 0])
            np.testing.assert_array_equal(x, [[7, 0], [0, 9]])

    def test_value_transform_applied_once_from_source(self):
        x = np.asarray([[0, 3]], dtype=np.float32)
        np.testing.assert_allclose(panel.apply_transform(x, 'log1p(sourceX);raw_counts_not_proven'), [[0, np.log(4)]])
        np.testing.assert_array_equal(panel.apply_transform(x, 'sourceX_scale_unknown_preserved'), x)
        np.testing.assert_array_equal(panel.apply_transform(x, 'existing_input_X_preserved_no_second_log'), x)
        with self.assertRaises(ValueError):
            panel.apply_transform([[-1]], 'log1p(counts)')
        with self.assertRaises(ValueError):
            panel.apply_transform(x, 'guess_counts')

    def test_split_assignment_change_stops(self):
        old = {'base_assignments': {'a': 'train'}, 'runs': [{'run_id': 'f0', 'assignments': {'a': 'test'}}], 'records_sha256': 'x'}
        new = copy.deepcopy(old)
        self.assertTrue(panel.compare_plans(old, new)['all_run_assignments_identical'])
        new['runs'][0]['assignments']['a'] = 'train'
        with self.assertRaises(ValueError):
            panel.compare_plans(old, new)

    def test_existing_output_refused_before_manifest_read(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                panel.prepare('/nonexistent/manifest', '/nonexistent/plan', directory)

    def test_panel_intersects_every_spatial_rna_excludes_probe_and_no_pos(self):
        rows = [{'record_id': 'h', 'source_id': panel.public.HCC},
                {'record_id': 'b', 'source_id': panel.public.BRAF},
                {'record_id': 'p', 'source_id': panel.public.PCR},
                {'record_id': 'q', 'source_id': panel.public.HNSCC}]
        specs = {panel.public.HCC: {'symbols': ['NKG7', 'GNLY', 'PRF1']},
                 panel.public.BRAF: {'symbols': ['GNLY', 'NKG7']},
                 panel.public.PCR: {'symbols': []}}
        payloads = {'h': {'pos': np.zeros((2, 2))}, 'b': {'pos': np.zeros((2, 2))},
                    'p': {}, 'q': {'pos': np.zeros((2, 2))}}
        result = panel.panel_document({'observations': rows}, specs, payloads, [])
        self.assertEqual(result['feature_keys'], [panel.key('NKG7'), panel.key('GNLY')])
        self.assertEqual(result['spatial_record_ids'], ['h', 'b'])
        self.assertFalse(result['native_encoder_static_eligible'])
        failed = panel.panel_document({'observations': rows}, specs, payloads, [{'error': 'failed'}])
        self.assertEqual(failed['feature_keys'], [])
        self.assertFalse(failed['native_encoder_static_eligible'])

    def test_safe_relative_payload_path(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(panel.safe_path(directory, 'namespace_probe_v2/file.npz'), Path(directory) / 'namespace_probe_v2/file.npz')
            with self.assertRaises(ValueError):
                panel.safe_path(directory, '../escape.npz')


if __name__ == '__main__':
    unittest.main()
