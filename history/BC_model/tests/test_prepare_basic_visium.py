import gzip
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import numpy as np
from bc_model.basic_input import load_basic

spec = importlib.util.spec_from_file_location('visium', Path(__file__).resolve().parents[1] / 'tools/prepare_basic_visium.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
PREFIX = 'GSM1_sample_spatial'
BASE = {
    'features.tsv.gz': 'id1\tA\tGene Expression\nid2\tB\tGene Expression\nid3\tC\tGene Expression\n',
    'barcodes.tsv.gz': 'b1\nb2\nb3\n',
    'tissue_positions.csv.gz': 'barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nb3,1,5,6,50,60\nb1,1,1,2,10,20\nb2,0,3,4,30,40\n',
    'matrix.mtx.gz': '%%MatrixMarket matrix coordinate integer general\n% test\n3 3 4\n1 1 2\n3 1 4\n2 2 9\n2 3 3\n',
}
def make_tar(path, parts=None, duplicate=None):
    with tarfile.open(path, 'w') as tar:
        for suffix, text in (parts or BASE).items():
            data = gzip.compress(text.encode())
            info = tarfile.TarInfo(PREFIX + '_' + suffix)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            if suffix == duplicate:
                tar.addfile(info, io.BytesIO(data))

class TestVisium(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tar = self.root / 'in.tar'
        self.out = self.root / 'out.npz'
    def test_hand_calculated_and_loader(self):
        make_tar(self.tar)
        meta = v.prepare(self.tar, PREFIX, self.out, 2, 2, 0, 1)
        data = load_basic(self.out)
        np.testing.assert_array_equal(data.x, [[0,4],[3,0]])
        self.assertTrue(data.feature_mask.all())
        self.assertEqual(data.feature_keys, ('RNA:GSE302960_PANEL:id2','RNA:GSE302960_PANEL:id3'))
        np.testing.assert_array_equal(data.pos, [[10,20],[50,60]])
        self.assertEqual(data.group_ids.tolist(), [PREFIX, PREFIX])
        self.assertEqual(meta['patient'], 'unknown')
        with np.load(self.out, allow_pickle=False) as f:
            self.assertEqual(f['barcodes'].tolist(), ['b1','b3'])
            np.testing.assert_array_equal(f['array_pos'], [[1,2],[5,6]])
        with self.assertRaises(FileExistsError):
            v.prepare(self.tar, PREFIX, self.out)
    def test_offset_block(self):
        make_tar(self.tar)
        v.prepare(self.tar, PREFIX, self.out, 1, 1, 1, 1)
        np.testing.assert_array_equal(load_basic(self.out).x, [[3]])
    def test_reject_corrupt(self):
        cases = [
            ('features.tsv.gz', BASE['features.tsv.gz'].replace('id2', 'id1')),
            ('barcodes.tsv.gz', 'b1\nb1\nb3\n'),
            ('tissue_positions.csv.gz', BASE['tissue_positions.csv.gz'].replace('b3,1', 'b4,1')),
            ('matrix.mtx.gz', BASE['matrix.mtx.gz'].replace('3 3 4', '4 3 4')),
            ('matrix.mtx.gz', BASE['matrix.mtx.gz'].replace('3 1 4', '1 1 4')),
            ('matrix.mtx.gz', BASE['matrix.mtx.gz'].replace('3 3 4', '3 3 5')),
        ]
        for suffix, content in cases:
            with self.subTest(suffix=suffix, content=content):
                parts = dict(BASE); parts[suffix] = content
                make_tar(self.tar, parts)
                with self.assertRaises(ValueError): v.prepare(self.tar, PREFIX, self.out)
                self.assertFalse(self.out.exists())
    def test_extra_outside_tissue_only(self):
        parts = dict(BASE)
        parts['tissue_positions.csv.gz'] += 'extra,0,7,8,70,80\n'
        make_tar(self.tar, parts)
        meta = v.prepare(self.tar, PREFIX, self.out, 2, 2)
        self.assertEqual(meta['position_audit']['extra_position_rows'], 1)
        np.testing.assert_array_equal(load_basic(self.out).x, [[2,0],[0,3]])
        self.out.unlink()
        parts['tissue_positions.csv.gz'] = parts['tissue_positions.csv.gz'].replace('extra,0', 'extra,1')
        make_tar(self.tar, parts)
        with self.assertRaises(ValueError): v.prepare(self.tar, PREFIX, self.out)
        self.assertFalse(self.out.exists())
    def test_duplicate_tar_member(self):
        make_tar(self.tar, duplicate='matrix.mtx.gz')
        with self.assertRaises(ValueError): v.prepare(self.tar, PREFIX, self.out)
        self.assertFalse(self.out.exists())
    def test_limits(self):
        make_tar(self.tar)
        with self.assertRaises(ValueError): v.prepare(self.tar, PREFIX, self.out, 2048, 50000)
        old = v.MAX_ANNOTATION
        try:
            v.MAX_ANNOTATION = 5
            with self.assertRaises(ValueError): v.prepare(self.tar, PREFIX, self.out)
        finally: v.MAX_ANNOTATION = old
        self.assertFalse(self.out.exists())
if __name__ == '__main__': unittest.main()
