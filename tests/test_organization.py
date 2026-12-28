import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from data_pipeline.local import mapping, read
from data_pipeline.registry import organization
from data_pipeline.schemas import MatrixView, TissueView
from experiments.planning import preview_fields
from tme_lab import Lab
import test_local_api as fixtures


ROOT = Path(__file__).resolve().parents[1]


class Discovery(unittest.TestCase):
    def setUp(self):
        case = fixtures.LocalAPI()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.case, self.lab = case, case.lab
        self.path = case.data / 'manifests/organization.json'
        self.index = dict(schema=1, version=case.version, catalog_sha256=case.cfg['catalog_sha256'],
                          studies=[dict(dataset_id='toy', canonical_id='toy_vocabulary', products=['sc_v1'],
                                        scope_review=False)])
        self.publish()

    def publish(self):
        self.case.cfg['organization_sha256'] = fixtures.dump(self.path, self.index)
        fixtures.dump(self.case.config, self.case.cfg)

    def test_legacy_queries_do_not_gain_new_fields_or_permissions(self):
        version = self.case.version
        self.assertEqual(self.lab.list(search='toy_vocabulary')['count'], 0)
        self.assertEqual(self.lab.data.search(platform='ARRAY', search='toy_vocabulary')['count'], 1)
        self.assertEqual(self.lab.data.describe('toy_vocabulary', version=version)['dataset_id'], 'toy')
        self.assertNotIn('canonical_id', self.lab.show('toy', version=version))
        with self.assertRaisesRegex(ValueError, 'unknown dataset'):
            self.lab.tasks.inputs(**{**self.case.opts, 'dataset_id': 'toy_vocabulary'})
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.lab.data.describe('toy', version='different')
        self.case.cfg.pop('organization_sha256')
        fixtures.dump(self.case.config, self.case.cfg)
        self.assertEqual(self.lab.list(), self.lab.data.search())

    def test_wrong_pin_missing_row_or_additional_data_rejected(self):
        self.path.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.lab.data.search()
        row = self.index['studies'][0]
        for change in [[], [row, row], [dict(row, path='not-permitted')], [dict(row, products=['../x'])]]:
            self.index['studies'] = change
            self.publish()
            with self.assertRaises(ValueError):
                self.lab.data.search()
        self.index['studies'] = [row]
        self.index['version'] = 'wrong'
        self.publish()
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.lab.data.search()

    def test_restricted_and_cross_id_edges(self):
        with self.assertRaisesRegex(ValueError, 'restricted'):
            organization(self.case.cfg, self.case.version, {'toy': {'scope': 'restricted'}})
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            organization(self.case.cfg, self.case.version, dict.fromkeys(['toy','toy_vocabulary'], {'scope': 'test'}))

    def test_status_detects_extra_root_and_bad_config_without_writing(self):
        c = self.case
        release = c.tmp / 'release'
        for name in ['data', 'weights', 'runs']:
            (release / name).mkdir(parents=True)
        for name in ('README.md', 'index.html'):
            (release / name).touch()
        from shutil import copytree
        copytree(c.data / 'manifests', release / 'data/manifests')
        for name in ('processed', 'downloads', 'targets', 'references', 'splits', 'raw', 'restricted'):
            (release / 'data' / name).mkdir()
        c.cfg.update(data_root=str(release/'data'), weights_root=str(release/'weights'),run_root=str(release/'runs'))
        fixtures.dump(c.config, c.cfg)
        self.assertTrue(self.lab.data.status()['root_layout_ok'])
        other = release / 'busy'
        other.mkdir()
        self.assertFalse(self.lab.data.status()['root_layout_ok'])
        self.assertTrue(other.exists())
        c.cfg['run_root'] = c.cfg['data_root']
        fixtures.dump(c.config, c.cfg)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.lab.data.status()

    def test_namespaced_submission_and_revocation_use_v1(self):
        c = self.case
        result = self.lab.runs.submit(**c.opts, predictions=c.pred, run_id='demo')
        self.assertFalse(result['scored'])
        self.assertEqual(result['sha256'], hashlib.sha256((c.runs/'demo/submission.json').read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, 'reserved'):
            self.lab.submit(**c.opts, run_id='demo', predictions=c.pred)
        c.cfg['views'] = []
        fixtures.dump(c.config, c.cfg)
        with self.assertRaisesRegex(ValueError, 'grant'):
            self.lab.tasks.inputs(**c.opts)
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            self.lab.weights.resolve('dummy', version='1')

    def test_cli_alias_metadata(self):
        cmd = [sys.executable, '-B', '-m', 'tme_lab', '--config', str(self.case.config)]
        item = json.loads(subprocess.check_output(cmd+['describe', 'toy_vocabulary','--version',self.case.version], cwd=ROOT))
        self.assertEqual(item['products'], ['sc_v1'])
        self.assertNotIn('clinical', item)


class ObservationAndPlanning(unittest.TestCase):
    def test_keyed_alignment_and_missingness(self):
        mat = MatrixView('rna', 'cell', 'counts', 'count', ['c2','c1'], ['g'], [[0],[None]])
        common = dict(scene_id='s1', version='v1', matrix=mat, frame='slide', length_unit='pixel')
        t = TissueView(**common, coordinates=[('c1',1,2), ('c2',3,4)])
        self.assertEqual(t.matrix(assay='rna', unit='cell', layer='counts').values, ((0,), (None,)))
        self.assertEqual(t.coordinates(unit='cell', frame='slide', length_unit='pixel')[0], ('c2',3,4))
        for unit, frame, length in [('spot','slide','pixel'), ('cell','adjacent','pixel'), ('cell','slide','um')]:
            with self.assertRaises(ValueError):
                t.coordinates(unit=unit, frame=frame, length_unit=length)
        for points in [[('c1',0,1)], [('c1',0,1), ('c1',1,1)], [('c1',0,1), ('c3',1,1)]]:
            with self.assertRaises(ValueError):
                TissueView(**common, coordinates=points)
        with self.assertRaises(ValueError):
            MatrixView('rna','cell','counts','count',['c1','c1'],['g'],[[0],[1]])

    def test_fig4_scopes_by_variant_fold_and_stage(self):
        plan = mapping(read(ROOT/'experiments/paper/fig4/extra_spatial_value.yaml'))
        task = mapping(read(ROOT/'benchmarks/forecasting/early_localization_v1.yaml'))
        methods = mapping(read(ROOT/'methods/registry.yaml'))['methods']
        lab = Lab(config=ROOT/'not-read.yaml')
        def preview(fold, stage):
            return lab.tasks.preview(plan, task, methods, fold=fold, stage=stage)
        preview0 = preview('0','test')
        self.assertTrue(preview0['preview_only'])
        self.assertEqual(preview0['task_status'], 'pending')
        entries = preview0['entries']
        keys = {e['preview_id'] for f in ('0','1') for role in ('train','test') for e in preview(f,role)['entries']}
        self.assertEqual(len(keys), 12)
        baseline, extra, permuted = entries
        self.assertEqual(set(extra['features']) - set(baseline['features']), {'H0'})
        self.assertNotIn('H0', permuted['features'])
        fields = {f: 1 for row in entries for f in row['features']}
        for e in entries:
            self.assertEqual(preview_fields(e, dict(fields, J1=0)), preview_fields(e, dict(fields, J1=2)))
        self.assertEqual(preview_fields(baseline,fields),preview_fields(baseline,dict(fields,H0=3)))
        self.assertNotEqual(preview_fields(extra,fields),preview_fields(extra,dict(fields,H0=3)))
        for label in ('j1','truth','Outcome','J0'):
            unsafe = copy.deepcopy(plan)
            unsafe['variants'][0]['features'].append(label)
            with self.assertRaises(ValueError):
                lab.tasks.preview(unsafe,task,methods,fold='0',stage='test')

    def test_method_contracts_do_not_enable_training(self):
        configs = ROOT/'methods/tme_jepa/configs'
        for stage in ('stage1', 'stage2', 'stage3'):
            spec = mapping(read(configs/(stage+'.yaml')))
            self.assertEqual(spec['status'], 'planned')
            self.assertIs(spec['training_authorized'], False)
