import importlib.util
import json
from collections import defaultdict
from pathlib import Path
import unittest

ROOT=Path('/home/yat/BC_model')
OUT=Path('/data/yat/BC/output/three_cohort_preparation/v2/tonic_ready')
spec=importlib.util.spec_from_file_location('prep',ROOT/'tools/prepare_three_cohorts.py')
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)

class PreparationTests(unittest.TestCase):
    def test_split_is_patient_stable_and_unstratified(self):
        ids=['p'+str(i) for i in range(54)]
        a=p.split_patients(ids); self.assertEqual(a,p.split_patients(reversed(ids)))
        self.assertEqual([list(a.values()).count(s) for s in ['train','validation','test']],[38,8,8])
        with self.assertRaises(ValueError):p.split_patients(['p'])
    def test_real_package_integrity(self):
        status=json.loads((OUT/'status.json').read_text()); manifest=json.loads((OUT/'manifest.json').read_text())
        self.assertEqual(status['enabled'],['tonic']);self.assertEqual(set(status['disabled']),{'hcc','hnscc'})
        patients=defaultdict(set);sampleids=set()
        for r in manifest['records']:
            patients[r['patient_id']].add(r['split']);self.assertIsNone(r['response'])
            self.assertNotIn(r['sample_id'],sampleids);sampleids.add(r['sample_id'])
            self.assertFalse(r['post']['paired_unit_correspondence_declared'])
            self.assertFalse(r['post']['physical_group_correspondence_declared'])
            self.assertTrue((OUT/r['baseline']['path']).is_file());self.assertTrue((OUT/r['post']['path']).is_file())
        self.assertTrue(all(len(v)==1 for v in patients.values()))
        self.assertEqual(len(patients),54)
        self.assertFalse(status['training_performed']);self.assertFalse(status['forward_performed'])
    def test_refuses_existing_output(self):
        with self.assertRaises(FileExistsError):p.prepare()

if __name__=='__main__':unittest.main()
