import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location('prepare_basic_geo', Path(__file__).resolve().parents[1] / 'tools' / 'prepare_basic_geo.py')
geo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(geo)


def fixture(rows=None, accession='GSE249568', ids=('GSM1', 'GSM2')):
    if rows is None:
        rows = [('A/B', '1.5', '0'), ('Negative Probe', '2', '3'), ('Custom Negative Probe', '4', '5'), ('gene %', '6', '7')]
    return ('!Series_geo_accession\t"' + accession + '"\n'
            '!Sample_geo_accession\t' + '\t'.join(ids) + '\n'
            '!Sample_title\t"Pre-treatment, ROI 001"\t"Post-treatment, ROI 002"\n'
            '!Sample_label_ch1\tTumor\tPeriphery\n'
            '!series_matrix_table_begin\nID_REF\t' + '\t'.join(ids) + '\n' +
            ''.join('\t'.join(row) + '\n' for row in rows) + '!series_matrix_table_end\n')


class TestGeo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'matrix.gz'
        self.output = self.root / 'result.npz'

    def source_text(self, text):
        with gzip.open(self.source, 'wt', encoding='utf-8', newline='') as f:
            f.write(text)

    def test_full_reconstruction_and_subset(self):
        self.source_text(fixture())
        self.assertEqual(geo.prepare(self.source, self.output), (2, 2))
        with np.load(self.output, allow_pickle=False) as f:
            self.assertEqual(f['sample_ids'].tolist(), ['GSM1', 'GSM2'])
            self.assertEqual(f['sample_titles'].tolist(), ['Pre-treatment, ROI 001', 'Post-treatment, ROI 002'])
            self.assertEqual(f['sample_labels'].tolist(), ['Tumor', 'Periphery'])
            self.assertEqual(f['feature_keys'].tolist(), ['RNA:GSE249568_PANEL:A%2FB', 'RNA:GSE249568_PANEL:gene%20%25'])
            self.assertEqual(f['feature_original_ids'].tolist(), ['A/B', 'gene %'])
            np.testing.assert_array_equal(f['feature_mask'], [True, True])
            rebuilt = np.empty((2, 4))
            rebuilt[:, f['feature_source_indices']] = f['x']
            rebuilt[:, f['control_source_indices']] = f['control_x']
            np.testing.assert_array_equal(rebuilt, [[1.5, 2, 4, 6], [0, 3, 5, 7]])
            meta = json.loads(str(f['metadata']))
            self.assertEqual(meta['unit'], 'roi')
            self.assertEqual(meta['scale'], 'unknown')
            self.assertNotIn('pos', f.files)
            self.assertNotIn('group_ids', f.files)
            self.assertFalse(meta['roi_subset'])
        with self.assertRaises(FileExistsError):
            geo.prepare(self.source, self.output)
        other = self.root / 'subset.npz'
        geo.prepare(self.source, other, ['GSM2'])
        with np.load(other, allow_pickle=False) as f:
            self.assertEqual(f['sample_ids'].tolist(), ['GSM2'])
            self.assertEqual(f['sample_titles'].tolist(), ['Post-treatment, ROI 002'])
            self.assertTrue(json.loads(str(f['metadata']))['roi_subset'])
            np.testing.assert_array_equal(f['control_x'], [[3, 5]])

    def test_reject_invalid(self):
        examples = [fixture(rows=[('G', '1', 'NA')]), fixture(rows=[('G', '1', 'nan')]),
                    fixture(rows=[('G', '1', 'inf')]), fixture(rows=[('G', '1', '2'), ('G', '3', '4')]),
                    fixture(rows=[('G', '1')]), fixture(ids=('GSM1', 'GSM1')),
                    fixture(accession='GSE302960'), fixture().replace('!series_matrix_table_end', '!missing'),
                    fixture().replace('!Sample_geo_accession\tGSM1\tGSM2', '!Sample_geo_accession\tGSM2\tGSM1')]
        for text in examples:
            with self.subTest(text=text):
                self.source_text(text)
                with self.assertRaises(ValueError):
                    geo.prepare(self.source, self.output)
                self.assertFalse(self.output.exists())
        self.source_text(fixture())
        for selection in (['GSM3'], ['GSM1', 'GSM1'], []):
            with self.assertRaises(ValueError):
                geo.prepare(self.source, self.output, selection)

    def test_size_bound(self):
        self.source_text(fixture())
        original = geo.MAX_TEXT
        try:
            geo.MAX_TEXT = 20
            with self.assertRaises(ValueError):
                geo.prepare(self.source, self.output)
        finally:
            geo.MAX_TEXT = original


if __name__ == '__main__':
    unittest.main()
