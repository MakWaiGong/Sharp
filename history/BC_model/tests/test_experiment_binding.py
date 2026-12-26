import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bc_model.experiment_binding import verify_context
from bc_model.feature_registry import FeatureRegistry
from bc_model import publication_plots


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def put(p, x):
    p.write_text(json.dumps(x), encoding='utf-8')


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pred = self.root / 'pred'
        self.pred.mkdir()
        self.manifest = self.root / 'manifest.json'
        self.registry = self.root / 'registry.json'
        self.config = self.root / 'config.json'
        self.evaluation = self.root / 'evaluation.json'
        self.payload = self.root / 'payload.npz'
        self.payload.write_bytes(b'synthetic payload')
        put(self.manifest, {'records': [{'split': 'test', 'sample_id': 'synthetic', 'baseline': {'path': 'payload.npz'}}]})
        registry = FeatureRegistry.from_training_keys(['RNA:TP53'], 'test')
        registry.save(self.registry)
        put(self.config, {})
        (self.pred / 'sample_0000.npz').write_bytes(b'synthetic prediction')
        put(self.pred / 'sample_0000.json', {'npz': 'sample_0000.npz'})
        put(self.pred / 'patient_0000.json', {'sample_reports': ['sample_0000.json']})
        self.overview = {'split': 'test', 'hashes': {'manifest_sha256': digest(self.manifest), 'registry_sha256': registry.sha256, 'registry_file_sha256': digest(self.registry), 'checkpoint_sha256': 'a'*64}, 'patient_reports': ['patient_0000.json']}
        put(self.pred / 'overview.json', self.overview)
        artifacts = {p.name: digest(p) for p in self.pred.iterdir()}
        binding = {'split': 'test', 'manifest_sha256': digest(self.manifest), 'registry_sha256': registry.sha256, 'config_sha256': digest(self.config), 'prediction_checkpoint_sha256': 'a'*64, 'prediction_artifacts_sha256': artifacts, 'selected_payload_sha256': [{'kind': 'baseline', 'sha256': digest(self.payload)}]}
        self.report = {'split': 'test', 'samples': [{'private': 'DO_NOT_DECODE'}], 'by_dataset': {'private': 'DO_NOT_DECODE'}, 'experiment_aggregates': {'schema_version': 1, 'by_dataset': {}, 'binding': binding, 'config': {}}}
        put(self.evaluation, self.report)

    def verify(self):
        return verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split='test', expected_report_sha256=digest(self.evaluation))

    def test_valid_and_lexical_skip(self):
        original = json.JSONDecoder.raw_decode
        def guard(decoder, text, idx=0):
            result, end = original(decoder, text, idx)
            if 'DO_NOT_DECODE' in str(result):
                raise AssertionError('private fields decoded')
            return result, end
        with mock.patch.object(json.JSONDecoder, 'raw_decode', guard):
            result = self.verify()
        self.assertTrue(result['ok'], result)
        self.assertNotIn('DO_NOT_DECODE', str(result))

    def test_modified_inputs(self):
        for path in [self.manifest, self.registry, self.config, self.payload, self.pred / 'sample_0000.npz', self.pred / 'sample_0000.json', self.pred / 'patient_0000.json', self.pred / 'overview.json']:
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(before + b' ')
                self.assertFalse(self.verify()['ok'])
                path.write_bytes(before)

    def test_missing_and_split(self):
        self.assertFalse(verify_context(self.pred, self.evaluation, self.manifest, self.registry, None, expected_split='test', expected_report_sha256=digest(self.evaluation))['ok'])
        self.config.unlink()
        self.assertFalse(self.verify()['ok'])
        put(self.config, {})
        self.report['split'] = 'train'
        put(self.evaluation, self.report)
        self.assertFalse(self.verify()['ok'])

    def test_expected_split_and_unexpected_fields(self):
        self.assertFalse(verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split='train', expected_report_sha256=digest(self.evaluation))['ok'])
        self.assertFalse(verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split=None, expected_report_sha256=digest(self.evaluation))['ok'])
        with self.assertRaises(TypeError):
            verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config)
        self.report['experiment_aggregates']['private'] = {'patient_id': 'hidden'}
        put(self.evaluation, self.report)
        result = self.verify()
        self.assertFalse(result['ok'])
        self.assertNotIn('hidden', str(result))

    def test_generated_nonempty_projection(self):
        from types import SimpleNamespace
        from bc_model import experiment_curves
        records = [SimpleNamespace(dataset_id='cohort', patient_id='p1'), SimpleNamespace(dataset_id='cohort', patient_id='p2')]
        samples = [{'dataset_id': 'cohort', 'patient_id': 'p1', 'prediction_vs_followup': {'status': 'unavailable'}, 'no_change_vs_followup': {'status': 'unavailable'}, 'ecm_vs_followup': {'status': 'unavailable'}, 'ecm_no_change_vs_followup': {'status': 'unavailable'}}]
        aggregate = experiment_curves.aggregate(records, samples, [('p1', 0, 0, .2), ('p2', 0, 1, .8)], {}, {'calibration_edges': [0, .5, 1]})
        aggregate['binding'] = self.report['experiment_aggregates']['binding']
        aggregate['config'] = {'calibration_edges': [0, .5, 1]}
        put(self.config, aggregate['config'])
        aggregate['binding']['config_sha256'] = digest(self.config)
        self.report['experiment_aggregates'] = aggregate
        put(self.evaluation, self.report)
        result = self.verify()
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['aggregate']['by_dataset']['cohort']['response_by_endpoint']['0']['roc']['status'], 'available')
        projected = result['aggregate']['by_dataset']['cohort']['matched_no_change']['prediction_vs_followup']
        self.assertEqual(projected['aggregation'], 'equal matched sample weight; same feature mask')
        aggregate['by_dataset']['cohort']['matched_no_change']['prediction_vs_followup']['aggregation'] = 'private injected content'
        put(self.evaluation, self.report)
        self.assertFalse(self.verify()['ok'])
        aggregate['by_dataset']['cohort']['matched_no_change']['prediction_vs_followup']['aggregation'] = 'equal matched sample weight; same feature mask'
        self.report['experiment_aggregates']['by_dataset']['cohort']['response_by_endpoint']['0']['roc']['points'][0]['patient_id'] = 'hidden'
        put(self.evaluation, self.report)
        self.assertFalse(self.verify()['ok'])

    def test_km_projection(self):
        from types import SimpleNamespace
        from bc_model import experiment_curves
        records = [SimpleNamespace(dataset_id='cohort', patient_id='p1'), SimpleNamespace(dataset_id='cohort', patient_id='p2')]
        rule = {'threshold': .5, 'source': 'fixed', 'bin_index': 0, 'time_edges': [0, 10], 'terminal_definition': 'fixed'}
        config = {'km_rules': [{'dataset_id': 'cohort', 'endpoint': {'type': 'string', 'value': 'OS'}, 'rule': rule}]}
        aggregate = experiment_curves.aggregate(records, [], [], {('string', 'OS', 0, (0, 10)): [('p1', 2, 1, .2), ('p2', 3, 0, .8)]}, config)
        aggregate['binding'] = self.report['experiment_aggregates']['binding']
        aggregate['config'] = config
        put(self.config, config)
        aggregate['binding']['config_sha256'] = digest(self.config)
        self.report['experiment_aggregates'] = aggregate
        put(self.evaluation, self.report)
        result = self.verify()
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['aggregate']['by_dataset']['cohort']['survival_by_endpoint_bin'][0]['groups']['high']['points'][0]['censored'], 1)
        self.assertNotIn('source', str(result['aggregate']))

    def test_optional_patient_moments_are_validated_not_mixed_into_curve_projection(self):
        from types import SimpleNamespace
        from bc_model import experiment_curves, virtual_evaluate
        records = [SimpleNamespace(dataset_id='cohort', patient_id='p1')]
        unavailable = {'status':'unavailable'}
        samples = [dict(dataset_id='cohort', patient_id='p1', prediction_vs_followup=unavailable,
                        no_change_vs_followup=unavailable, ecm_vs_followup=unavailable, ecm_no_change_vs_followup=unavailable)]
        aggregate = experiment_curves.aggregate(records, samples, [], {}, {})
        aggregate.update(binding=self.report['experiment_aggregates']['binding'], config={})
        item = dict(status='available', model_mae=1., model_mse=1., no_change_mae=0., no_change_mse=0.)
        rows = [dict(dataset_id='cohort', patient_id='p1',
                     moment_comparisons={'mean': item, 'variance': {'status':'unavailable'}})]
        branch = virtual_evaluate._aggregate_moments(rows)
        aggregate['moment_comparisons_by_dataset'] = branch
        self.report['experiment_aggregates'] = aggregate
        put(self.evaluation, self.report)
        good = self.verify()
        self.assertTrue(good['ok'])
        self.assertNotIn('moment_comparisons_by_dataset', good['aggregate'])
        controls = good['aggregate']['by_dataset']['cohort']['patient_moment_controls']
        self.assertEqual(controls['mean']['metrics']['mae'], {'model':1., 'no_change':0.})
        self.assertIsNone(controls['variance']['metrics']['mae']['model'])
        for key, value in [('patients_evaluable', 2), ('patient_id','PRIVATE'), ('aggregation','raw')]:
            corrupt = json.loads(json.dumps(self.report))
            corrupt['experiment_aggregates']['moment_comparisons_by_dataset']['cohort']['mean'][key] = value
            put(self.evaluation, corrupt)
            self.assertFalse(self.verify()['ok'])
        branch['cohort']['mean']['metrics']['mae']['ratio'] = 0
        put(self.evaluation, self.report)
        self.assertFalse(self.verify()['ok'])

    def test_independent_report_digest(self):
        expected = digest(self.evaluation)
        self.assertTrue(verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split='test', expected_report_sha256=expected)['ok'])
        for bad in (None, '', 'A' * 64, 'z' * 64):
            self.assertFalse(verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split='test', expected_report_sha256=bad)['ok'])
        with self.assertRaises(TypeError):
            verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split='test')
        self.report['experiment_aggregates']['schema_version'] = 2
        put(self.evaluation, self.report)
        with mock.patch.object(publication_plots, '_evaluation_top_level', side_effect=AssertionError('decoded before digest')):
            result = verify_context(self.pred, self.evaluation, self.manifest, self.registry, self.config, expected_split='test', expected_report_sha256=expected)
        self.assertFalse(result['ok'])
        self.assertIsNone(result['aggregate'])

    def test_old_file_hash_cannot_stand_in_for_registry_digest(self):
        self.report['experiment_aggregates']['binding']['registry_sha256'] = digest(self.registry)
        put(self.evaluation, self.report)
        self.assertFalse(self.verify()['ok'])

if __name__ == '__main__':
    unittest.main()
