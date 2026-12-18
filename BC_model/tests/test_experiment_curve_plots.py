import copy
import tempfile
import unittest
from pathlib import Path
from bc_model.experiment_curves import response_curve, km_curve
from bc_model.experiment_curve_plots import render_curves


def fixture():
    response = response_curve([('a',1,.8),('b',0,.8),('c',1,.3),('d',0,.1)], [0,.2,.5,.75,1])
    rule = {'threshold':.5,'source':'synthetic protocol','bin_index':0,'time_edges':[0,10], 'terminal_definition':'synthetic event'}
    km = km_curve([('a',1,1,.1),('b',2,0,.2),('c',1,0,.7),('d',3,1,.8)],rule)
    km.update(endpoint={'type':'string','value':'PFS'},bin_index=0,time_edges=[0,10])
    comparison = {'status':'available','samples_total':4,'samples_evaluable':3,'patients_evaluable':2,'aggregation':'equal matched sample weight; same feature mask','metrics':{'mean_absolute_mean_error':{'model':.2,'no_change':.3}}}
    return {'schema_version':1,'by_dataset':{'synthetic/../cohort':{'response_by_endpoint':{'response':response},'survival_by_endpoint_bin':[km],'matched_no_change':{'prediction_vs_followup':comparison}}}}


class PlotTests(unittest.TestCase):
    def test_all_formats_and_collision(self):
        with tempfile.TemporaryDirectory() as d:
            a=fixture(); result=render_curves(a,d,dpi=80)
            self.assertEqual({x['kind'] for x in result['figures']},{'roc','pr','calibration','km','no_change'})
            self.assertEqual(result['skipped'],[])
            for fig in result['figures']:
                self.assertEqual(len(fig['files']),3)
                for f in fig['files']:
                    self.assertEqual(Path(f).parent,Path(d)); self.assertGreater(Path(f).stat().st_size,100)
            before=Path(result['figures'][0]['files'][0]).read_bytes()
            with self.assertRaises(FileExistsError): render_curves(a,d,dpi=80)
            self.assertEqual(before,Path(result['figures'][0]['files'][0]).read_bytes())
    def test_missing_single_class_empty_group(self):
        a=fixture(); d=next(iter(a['by_dataset'].values()))
        d['response_by_endpoint']['single']=response_curve([('x',1,.5)],None)
        d['survival_by_endpoint_bin'][0]['status']='unavailable: empty risk group'
        with tempfile.TemporaryDirectory() as path:
            r=render_curves(a,path,formats=('svg',))
        reasons=[x['reason'] for x in r['skipped']]
        self.assertTrue(any('both classes' in x for x in reasons)); self.assertTrue(any('no fixed' in x for x in reasons)); self.assertTrue(any('empty risk' in x for x in reasons))
    def test_km_safe_projection_and_private_text(self):
        for projected in (True, False):
            a = fixture()
            item = next(iter(a['by_dataset'].values()))['survival_by_endpoint_bin'][0]
            rule = item['rule']
            if projected:
                del rule['source']
                del rule['terminal_definition']
            else:
                rule['source'] = 'SECRET_SOURCE_7ac'
                rule['terminal_definition'] = 'SECRET_TERMINAL_7ac'
            with tempfile.TemporaryDirectory() as path:
                r = render_curves(a, path, formats=('svg',))
                km = [f for f in r['figures'] if f['kind'] == 'km']
                self.assertEqual(len(km), 1)
                svg = Path(km[0]['files'][0]).read_text()
                self.assertIn('event definition: see frozen configuration', svg)
                self.assertIn('Threshold 0.5', svg)
                self.assertIn('censored=', svg)
                for secret in ('SECRET_SOURCE_7ac', 'SECRET_TERMINAL_7ac'):
                    self.assertNotIn(secret, svg)
                    self.assertNotIn(secret, repr(r))

    def test_verified_binding_to_plots_and_rejection(self):
        from types import SimpleNamespace
        from test_experiment_binding import BindingTests, put, digest
        from bc_model import experiment_curves
        from bc_model.experiment_binding import verify_context
        b = BindingTests(methodName='test_valid_and_lexical_skip')
        b.setUp()
        self.addCleanup(b.doCleanups)
        rule = {'threshold': .5, 'source': 'PRIVATE_SOURCE_735', 'bin_index': 0,
                'time_edges': [0, 10], 'terminal_definition': 'PRIVATE_TERMINAL_735'}
        config = {'calibration_edges': [0, .5, 1], 'km_rules': [
            {'dataset_id': 'cohort', 'endpoint': {'type': 'string', 'value': 'OS'}, 'rule': rule}]}
        records = [SimpleNamespace(dataset_id='cohort', patient_id='p1'),
                   SimpleNamespace(dataset_id='cohort', patient_id='p2')]
        metric = {'status': 'available', 'mean_absolute_mean_error': .2,
                  'mean_absolute_variance_error': .3, 'mean_wasserstein_1': .4}
        baseline = dict(metric, mask_basis='same as prediction')
        samples = [{'dataset_id': 'cohort', 'patient_id': 'p1',
                    'prediction_vs_followup': metric, 'no_change_vs_followup': baseline,
                    'ecm_vs_followup': {'status': 'unavailable'},
                    'ecm_no_change_vs_followup': {'status': 'unavailable'}}]
        aggregate = experiment_curves.aggregate(records, samples,
            [('p1', 0, 0, .2), ('p2', 0, 1, .8)],
            {('string', 'OS', 0, (0, 10)): [('p1', 2, 1, .2), ('p2', 3, 0, .8)]}, config)
        put(b.config, config)
        aggregate['binding'] = b.report['experiment_aggregates']['binding']
        aggregate['binding']['config_sha256'] = digest(b.config)
        aggregate['config'] = config
        b.report['samples'] = [{'private': 'PRIVATE_PATIENT_735'}]
        b.report['by_dataset'] = {'private': 'PRIVATE_PATIENT_735'}
        b.report['experiment_aggregates'] = aggregate
        put(b.evaluation, b.report)
        report_digest = digest(b.evaluation)
        def verify(split='test'):
            return verify_context(b.pred, b.evaluation, b.manifest, b.registry, b.config,
                                  expected_split=split, expected_report_sha256=report_digest)
        verified = verify()
        self.assertTrue(verified['ok'], verified)
        out = b.root / 'figures'
        rendered = render_curves(verified['aggregate'], out, formats=('svg',))
        self.assertEqual({x['kind'] for x in rendered['figures']},
                         {'roc', 'pr', 'calibration', 'km', 'no_change'})
        texts = repr(verified) + repr(rendered) + ''.join(
            Path(path).read_text() for f in rendered['figures'] for path in f['files'])
        for secret in ('PRIVATE_PATIENT_735', 'PRIVATE_SOURCE_735', 'PRIVATE_TERMINAL_735'):
            self.assertNotIn(secret, texts)
        for altered in ('split', 'config'):
            with self.subTest(altered=altered):
                if altered == 'config':
                    b.config.write_bytes(b.config.read_bytes() + b' ')
                refused = verify('train' if altered == 'split' else 'test')
                self.assertFalse(refused['ok'])
                self.assertIsNone(refused['aggregate'])
                blocked_output = b.root / ('blocked_' + altered)
                with self.assertRaises(ValueError):
                    render_curves(refused['aggregate'], blocked_output, formats=('svg',))
                self.assertFalse(blocked_output.exists())

    def test_invalid_data_and_arguments(self):
        a=fixture(); d=next(iter(a['by_dataset'].values()))
        d['response_by_endpoint']['response']['roc']['points'][1]['fpr']=float('nan')
        d['survival_by_endpoint_bin'][0]['groups']['low']['points'][0]['at_risk']=100
        with tempfile.TemporaryDirectory() as path:
            r=render_curves(a,path,formats=('svg',))
            self.assertEqual({x['kind'] for x in r['skipped']},{'roc','km'})
            with self.assertRaises(ValueError): render_curves({},path)
            with self.assertRaises(ValueError): render_curves(a,path,formats=('png','png'))
            with self.assertRaises(ValueError): render_curves(a,path,dpi=0)

if __name__ == '__main__': unittest.main()

