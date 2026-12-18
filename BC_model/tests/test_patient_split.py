import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from bc_model.patient_split import create_split


def fixture():
    cohorts = [{'dataset_id': 'hcc', 'role': 'development'}, {'dataset_id': 'tonic', 'role': 'development'}, {'dataset_id': 'BRAF', 'role': 'external'}]
    rows = []
    for cohort in ('hcc', 'tonic'):
        for i in range(20):
            for t in range(2):
                rows.append({'dataset_id': cohort, 'patient_id': str(i), 'sample_id': str(i) + '-' + str(t), 'stratum': 'AB'[i % 2]})
    rows.append({'dataset_id': 'BRAF', 'patient_id': '0', 'sample_id': '0-0', 'stratum': None})
    return {'cohorts': cohorts, 'records': rows}


class TestPatientSplit(unittest.TestCase):
    def test_counts_stability_and_leakage(self):
        data = fixture()
        out = create_split(data, 7)
        reverse = copy.deepcopy(data)
        reverse['records'].reverse()
        reverse['cohorts'].reverse()
        self.assertEqual(out, create_split(reverse, 7))
        self.assertEqual(out, create_split(data, 7))
        self.assertEqual(out['cohorts']['hcc']['splits'], {'train': 14, 'validation': 3, 'test': 3})
        for group in out['cohorts']['hcc']['strata']:
            self.assertTrue(all(group['splits'][s] >= 1 for s in ('train', 'validation', 'test')))
        seen = {}
        for r in out['records']:
            self.assertEqual(seen.setdefault(r['patient_id'], r['split']), r['split'])
        a = next(r for r in out['records'] if r['dataset_id'] == 'hcc')
        b = next(r for r in out['records'] if r['dataset_id'] == 'tonic')
        self.assertNotEqual(a['patient_id'], b['patient_id'])
        self.assertNotEqual(a['sample_id'], b['sample_id'])
        self.assertEqual(out['cohorts']['BRAF']['splits'], {'train': 0, 'validation': 0, 'test': 1})

    def test_actual_aliases_and_unknown_development(self):
        for name in ('tnbc_4739739', 'pancancer_immunotherapy', 'braf_gbm_nuclei_spatial', 'melanoma_slideseq', 'GSE111672', 'sthelar_multitissue', 'tnbc_chemo_geomx', 'SMART', 'unknown_cohort'):
            d = fixture(); d['cohorts'][0]['dataset_id'] = name
            with self.subTest(name=name), self.assertRaises(ValueError): create_split(d, 7)
        for name in ('tnbc_4739739', 'pancancer_immunotherapy'):
            d = fixture(); d['cohorts'][2]['dataset_id'] = name; d['records'][-1]['dataset_id'] = name
            result = create_split(d, 7)
            self.assertEqual(result['cohorts'][name]['splits'], {'train': 0, 'validation': 0, 'test': 1})
        for name in ('sthelar_multitissue', 'tnbc_chemo_geomx'):
            d = fixture(); d['cohorts'][2]['dataset_id'] = name
            with self.assertRaises(ValueError): create_split(d, 7)
        d = fixture(); d['cohorts'][1]['dataset_id'] = 'hcc_spacial_multimodal'
        with self.assertRaisesRegex(ValueError, 'duplicate cohort aliases'): create_split(d, 7)

    def test_hcc_synthetic_5_6(self):
        d = {'cohorts': [{'dataset_id': 'hcc', 'role': 'development'}], 'records': []}
        for label, size in [('R', 5), ('NR', 6)]:
            for i in range(size):
                d['records'].append({'dataset_id': 'hcc', 'patient_id': label + str(i), 'sample_id': label + str(i), 'stratum': label})
        output = create_split(d, 8)
        self.assertEqual(output['cohorts']['hcc']['splits'], {'train': 7, 'validation': 2, 'test': 2})
        for group in output['cohorts']['hcc']['strata']:
            self.assertTrue(all(group['splits'][x] >= 1 for x in ('train', 'validation', 'test')))

    def test_invalid(self):
        for kind in ('missing', 'empty', 'conflict', 'duplicate', 'short', 'external', 'excluded', 'identity', 'placeholder', 'long'):
            d = fixture()
            if kind == 'placeholder': d['records'][0]['stratum'] = 'unknown'
            if kind == 'long': d['records'][0]['sample_id'] = 'x' * 1024
            if kind == 'missing': del d['records'][0]['stratum']
            if kind == 'empty': d['records'][0]['patient_id'] = ''
            if kind == 'conflict': d['records'][1]['stratum'] = 'B'
            if kind == 'duplicate': d['records'].append(copy.deepcopy(d['records'][0]))
            if kind == 'identity':
                r = copy.deepcopy(d['records'][0]); r['patient_id'] = 'other'; d['records'].append(r)
            if kind == 'short': d['records'] = [r for r in d['records'] if r['dataset_id'] != 'hcc' or r['patient_id'] in ('0', '1')]
            if kind == 'external': d['cohorts'][2]['role'] = 'development'
            if kind == 'excluded': d['cohorts'][2]['dataset_id'] = 'SMART'
            with self.subTest(kind=kind), self.assertRaises(ValueError): create_split(d, 7)

    def test_cli_exclusive_output(self):
        with tempfile.TemporaryDirectory() as d:
            source = os.path.join(d, 'input.json'); output = os.path.join(d, 'output.json')
            with open(source, 'w') as f: json.dump(fixture(), f)
            cmd = [sys.executable, '-m', 'bc_model.patient_split', '--input', source, '--output', output, '--seed', '7']
            first = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            with open(output, 'rb') as f: before = f.read()
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            with open(output, 'rb') as f: self.assertEqual(before, f.read())


if __name__ == '__main__': unittest.main()
