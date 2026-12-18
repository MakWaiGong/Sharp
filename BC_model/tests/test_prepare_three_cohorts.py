import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prep',ROOT/'tools/prepare_three_cohorts.py')
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)

class PreparationTests(unittest.TestCase):
    def test_split_is_patient_stable_and_unstratified(self):
        ids=['p'+str(i) for i in range(54)]
        a=p.split_patients(ids); self.assertEqual(a,p.split_patients(reversed(ids)))
        self.assertEqual([list(a.values()).count(s) for s in ['train','validation','test']],[38,8,8])
        with self.assertRaises(ValueError):p.split_patients(['p'])
    def test_retired_preparation_cannot_open_or_repartition_real_records(self):
        with patch('builtins.open', side_effect=AssertionError('unexpected file IO')), \
             patch.object(Path,'open',side_effect=AssertionError('unexpected file IO')), \
             patch.object(p,'split_patients',side_effect=AssertionError('unexpected re-split')):
            with self.assertRaisesRegex(PermissionError, 'Archived'):
                p.prepare()

if __name__=='__main__':unittest.main()
