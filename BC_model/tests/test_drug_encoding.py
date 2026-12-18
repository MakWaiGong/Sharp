"""Purely synthetic regimen tests; vocabulary is read-only external handoff."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from bc_model.drug_encoding import (DrugVocabulary, RegimenEncoder, normalize_regimen,
    regimen_key, condition_key, V1_VERSION, V1_SHA256, V1_NAMES)
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, normalize_checkpoint_config
from bc_model.virtual_data import load_virtual_manifest
from bc_model.virtual_pipeline import VirtualBCModel
from bc_model.virtual_training import run_fit
from bc_model.virtual_predict import run_predict
from bc_model.virtual_evaluate import run_evaluate

VOCAB = Path(os.environ.get('BC_DRUG_VOCAB', '/data/yat/BC/drug_mapping_v1/drug_vocabulary.json'))
LEGACY = Path(os.environ.get('BC_LEGACY_CHECKPOINT', '/home/yat/BC_model/artifacts/virtual_tissue_demo_final_20261205/checkpoint.pt'))


def binding():
    return dict(drug_vocabulary_version=V1_VERSION, drug_vocabulary_sha256=V1_SHA256,
                drug_vocabulary_names=list(V1_NAMES))


def regimen(stages, status='treated'):
    return {'scope': 'post_baseline_target', 'status': status, 'stages': stages, 'complete': True, 'order_confirmed': True,
            'reviewed': True, 'reviewed_by': 'synthetic_reviewer', 'evidence': 'synthetic_only',
            'non_drug_interventions': []}


class DrugEncodingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(**binding()).validate()

    def test_mask_gradient_id_zero_and_order(self):
        torch.manual_seed(4)
        enc = RegimenEncoder(10, 8)
        self.assertIsNone(enc.drug_embedding.padding_idx)
        ids = torch.tensor([[0, 1]])
        enc.encode_stages(ids, torch.tensor([[False, True]])).sum().backward()
        self.assertEqual(float(enc.drug_embedding.weight.grad[0].abs().sum()), 0.)
        self.assertGreater(float(enc.drug_embedding.weight.grad[1].abs().sum()), 0.)
        enc.zero_grad(set_to_none=True)
        enc(regimen([[0]])).sum().backward()
        self.assertGreater(float(enc.drug_embedding.weight.grad[0].abs().sum()), 0.)
        a = normalize_regimen(regimen([[0, 1], [3]]), self.cfg, require_complete=True)
        b = normalize_regimen(regimen([[1, 0], [3]]), self.cfg, require_complete=True)
        c = normalize_regimen(regimen([[3], [0, 1]]), self.cfg, require_complete=True)
        self.assertEqual(regimen_key(a), regimen_key(b))
        self.assertTrue(torch.equal(enc(a), enc(b)))
        self.assertNotEqual(regimen_key(a), regimen_key(c))
        self.assertFalse(torch.allclose(enc(a), enc(c)))

    def test_unknown_untreated_alternatives_and_interventions(self):
        u = regimen([], 'untreated')
        self.assertEqual(regimen_key(normalize_regimen(u, self.cfg, require_complete=True)), ('untreated', ()))
        for status in ('unknown', 'unobserved'):
            x = {'scope': 'post_baseline_target', 'status': status, 'stages': None, 'complete': False, 'order_confirmed': False,
                 'reviewed': False, 'reviewed_by': None, 'evidence': None, 'non_drug_interventions': None}
            self.assertEqual(regimen_key(normalize_regimen(x, self.cfg)), (status, None))
            with self.assertRaises(ValueError): normalize_regimen(x, self.cfg, require_complete=True)
        for bad in [regimen([[0, 0]]), {**regimen([[3, 4], [5]]), 'order_confirmed': False},
                    {**regimen([[2]]), 'non_drug_interventions': ['radiotherapy']},
                    {**regimen([[5, 6]]), 'complete': False},
                    {**regimen([[0]]), 'reviewed': False, 'reviewed_by': None, 'evidence': None},
                    {**regimen([[0]]), 'scope': 'baseline_exposure'},
                    {**regimen([[0]]), 'dose': 20}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_regimen(bad, self.cfg, require_complete=True)

    @unittest.skipUnless(VOCAB.is_file(), 'frozen handoff vocabulary not available')
    def test_frozen_vocabulary_rejects_same_version_rewrite_and_hash(self):
        vocab = DrugVocabulary.load(VOCAB)
        self.assertTrue(vocab.matches(self.cfg))
        doc = json.loads(VOCAB.read_text(encoding='utf-8'))
        doc['drugs'][0]['canonical_name'], doc['drugs'][1]['canonical_name'] = doc['drugs'][1]['canonical_name'], doc['drugs'][0]['canonical_name']
        p = Path(tempfile.mkdtemp(prefix='bc-fake-vocab-')) / 'vocab.json'
        p.write_text(json.dumps(doc), encoding='utf-8')
        with self.assertRaises(ValueError): DrugVocabulary.load(p)
        bad_cfg = {**binding(), 'drug_vocabulary_names': list(reversed(V1_NAMES))}
        with self.assertRaises(ValueError): ModelConfig(**bad_cfg).validate()

    @unittest.skipUnless(LEGACY.is_file(), 'pre-drug legacy checkpoint not available')
    def test_actual_legacy_checkpoint_loads_without_drug_encoder(self):
        if hashlib.sha256(LEGACY.read_bytes()).hexdigest() != 'f444fa33339bcc16ff52c7caae84521030ccec22f8bea3da4985bed28624fa85':
            self.skipTest('legacy fixture differs from the independently identified synthetic artifact')
        old = torch.load(LEGACY, map_location='cpu', weights_only=True)
        meta = old['metadata']
        self.assertNotIn('drug_vocabulary_sha256', meta['config'])
        cfg = ModelConfig(**normalize_checkpoint_config(meta['config'])).validate()
        self.assertIsNone(cfg.drug_vocabulary_names)
        endpoints = meta['survival_endpoints']
        model = VirtualBCModel(cfg, n_ecm_features=meta['n_ecm_features'], ecm_channel_names=meta['ecm_channel_names'],
            cell_type_names=meta['cell_type_names'], condition_names=meta['condition_names'],
            response_endpoint_names=meta['response_endpoint_names'], survival_time_edges=meta['time_edges'],
            n_survival_endpoints=max(1, len(endpoints)), survival_endpoint_names=endpoints or None,
            allow_cell_geometry=meta['allow_cell_geometry'])
        model.load_state_dict(old['model_state'], strict=True)
        self.assertIsNone(model.core.backbone.regimen_encoder)
        self.assertIn('core.backbone.condition_embedding.weight', model.state_dict())
        new_cfg = ModelConfig(**{**cfg.to_dict(), **binding()}).validate()
        new_model = VirtualBCModel(new_cfg, n_ecm_features=meta['n_ecm_features'], ecm_channel_names=meta['ecm_channel_names'],
            cell_type_names=meta['cell_type_names'], condition_names=meta['condition_names'],
            response_endpoint_names=meta['response_endpoint_names'], survival_time_edges=meta['time_edges'],
            n_survival_endpoints=max(1, len(endpoints)), survival_endpoint_names=endpoints or None,
            allow_cell_geometry=meta['allow_cell_geometry'])
        with self.assertRaises(RuntimeError):
            new_model.load_state_dict(old['model_state'], strict=True)


@unittest.skipUnless(VOCAB.is_file(), 'frozen handoff vocabulary not available')
class DrugEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix='bc-synthetic-drug-e2e-'))
        cls.registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B'], 'synthetic-only-v1')
        cls.registry_path = cls.root / 'registry.json'
        cls.registry.save(cls.registry_path)
        cls.config_path = cls.root / 'config.json'
        cls.config_path.write_text(json.dumps({'n_features': 2, 'n_cell_types': 2, 'n_phenotypes': 2,
            'd_model': 8, 'n_regions': 2, 'n_layers_base': 1, 'n_layers_transition': 1,
            'n_conditions': 2, 'n_programs': 2, 'n_spatial_stats': 2, 'n_distribution_points': 4,
            'u_dim': 0, 'k_neighbors': 1, 'dropout': 0.0}), encoding='utf-8')
        np.savez(cls.root / 'base.npz', x=np.array([[1., 2.], [2., 3.], [3., 4.]], np.float32),
                 feature_keys=np.array(['RNA:A', 'RNA:B']), feature_mask=np.array([True, True]),
                 unit_ids=np.array(['synthetic-unit-0', 'synthetic-unit-1', 'synthetic-unit-2']))
        np.savez(cls.root / 'post.npz', x=np.array([[2., 3.], [3., 4.], [4., 5.]], np.float32),
                 feature_keys=np.array(['RNA:A', 'RNA:B']), feature_mask=np.array([True, True]),
                 unit_ids=np.array(['synthetic-unit-0', 'synthetic-unit-1', 'synthetic-unit-2']))
        np.savez(cls.root / 'post_a.npz', x=np.array([[2., 0.], [3., 0.], [4., 0.]], np.float32),
                 feature_keys=np.array(['RNA:A', 'RNA:B']), feature_mask=np.array([True, False]),
                 unit_ids=np.array(['synthetic-unit-0', 'synthetic-unit-1', 'synthetic-unit-2']))
        for filename, shift in [('base_cell.npz', 0.), ('post_cell.npz', 1.)]:
            extras = {} if filename == 'base_cell.npz' else {'cell_type_ids': np.array([0, 1, 1])}
            np.savez(cls.root / filename, x=np.array([[1., 2.], [2., 3.], [3., 4.]], np.float32) + shift,
                feature_keys=np.array(['RNA:A', 'RNA:B']), feature_mask=np.array([True, True]),
                unit_ids=np.array(['synthetic-unit-0', 'synthetic-unit-1', 'synthetic-unit-2']),
                pos=np.array([[0., 0.], [1., 0.], [0., 1.]], np.float32), group_ids=np.array([0, 0, 1]), **extras)
        rows = []
        definitions = [('single', [[0]]), ('single_two', [[2]]), ('paired_partial', [[6]]), ('combo', [[0, 1]]),
                       ('combo_unpaired', [[0, 1]]), ('sequence', [[3, 4], [5]]), ('untreated', [])]
        for name, stages in definitions:
            r = cls.row('train', 'train-' + name, stages, status='untreated' if name == 'untreated' else 'treated')
            r.update(response=1, survival={'endpoint': 'PFS', 'time': .5 if name == 'single' else 1.5, 'event': 1},
                     post={'path': 'post_a.npz' if name in ('combo', 'single_two', 'paired_partial') else 'post.npz', 'input_phase': 'post',
                           'unit': 'spot', 'sample_id': 'post-train-' + name,
                           'paired_unit_correspondence_declared': name in ('combo', 'paired_partial')})
            rows.append(r)
        cell = cls.row('train', 'train-cell', [[0]])
        cell['baseline'] = {'path': 'base_cell.npz', 'input_phase': 'baseline', 'unit': 'cell'}
        cell.update(response=1, survival={'endpoint': 'PFS', 'time': .5, 'event': 1},
                    post={'path': 'post_cell.npz', 'input_phase': 'post', 'unit': 'cell', 'sample_id': 'post-train-cell',
                          'same_physical_roi_declared': True, 'coordinates_registered_declared': True,
                          'physical_group_correspondence_declared': True})
        rows.append(cell)
        for name, stages, status, endpoint in [('single', [[0]], 'treated', 0), ('single_two', [[2]], 'treated', 0), ('paired_partial', [[6]], 'treated', 0), ('combo', [[1, 0]], 'treated', 0),
                ('sequence', [[4, 3], [5]], 'treated', 0), ('untreated', [], 'untreated', 0),
                ('unseen_combo', [[0, 2]], 'treated', 0), ('reverse', [[5], [3, 4]], 'treated', 0),
                ('unseen_endpoint', [[0]], 'treated', 1)]:
            r = cls.row('test', 'test-' + name, stages, status=status, endpoint=endpoint)
            r.update(response=0, survival={'endpoint': 'PFS', 'time': 1.5, 'event': 1},
                     post={'path': 'post.npz', 'input_phase': 'post', 'unit': 'spot', 'sample_id': 'post-test-' + name})
            rows.append(r)
        cls.doc = {'response_endpoint_names': ['synthetic_R0', 'synthetic_R1'],
                   'cell_type_names': ['synthetic_T', 'synthetic_B'], 'records': rows}
        cls.manifest = cls.root / 'manifest.json'
        cls.manifest.write_text(json.dumps(cls.doc), encoding='utf-8')
        cls.out = cls.root / 'fit'
        run_fit(cls.manifest, cls.registry_path, cls.config_path, cls.out, epochs=1,
                survival_edges=[0, 1, 3], drug_vocabulary_path=VOCAB, allow_cell_geometry=True, device='cpu')
        cls.checkpoint = cls.out / 'checkpoint.pt'
        cls.pred = cls.root / 'prediction'
        run_predict(cls.checkpoint, cls.manifest, cls.registry_path, cls.pred, split='test',
                    trust_checkpoint=True, drug_vocabulary_path=VOCAB)
        overview = json.loads((cls.pred / 'overview.json').read_text())
        cls.patients = {}
        for filename in overview['patient_reports']:
            obj = json.loads((cls.pred / filename).read_text())
            cls.patients[obj['patient_id']] = (filename, obj)

    @staticmethod
    def row(split, name, stages, status='treated', endpoint=0):
        result = {'patient_id': name, 'sample_id': name + '-sample', 'split': split, 'endpoint_id': endpoint,
                  'condition_id': -1, 'transition_mode': 'regimen', 'regimen': regimen(stages, status),
                  'baseline': {'path': 'base.npz', 'input_phase': 'baseline', 'unit': 'spot'}}
        if split == 'train':
            result['training_authorization'] = {'authorized': True, 'authorized_by': 'synthetic_authorizer',
                'evidence': 'synthetic_training_permission', 'source_policy': 'independent_nonrestricted_manifest'}
        return result

    def test_exact_regimen_coverage_and_features(self):
        meta = torch.load(self.checkpoint, map_location='cpu', weights_only=True)['metadata']
        self.assertEqual(meta['drug_vocabulary']['sha256'], V1_SHA256)
        self.assertEqual(meta['drug_vocabulary']['names'][0], 'nivolumab')
        for name in ('single', 'single_two', 'combo', 'sequence', 'untreated'):
            p = self.patients['test-' + name][1]
            self.assertEqual(p['response']['status'], 'available')
            self.assertTrue(p['eligible_tasks_for_condition'])
        for name in ('unseen_combo', 'reverse'):
            p = self.patients['test-' + name][1]
            self.assertEqual(p['eligible_tasks_for_condition'], [])
            self.assertIsNone(p['response']['probability'])
            detail = json.loads((self.pred / p['sample_reports'][0]).read_text())
            self.assertFalse(detail['availability']['predicted_expression'])
            self.assertIsNone(p['survival'][0]['risk'])
        self.assertIsNone(self.patients['test-unseen_endpoint'][1]['response']['probability'])
        single = self.patients['test-single'][1]
        self.assertEqual(single['survival'][0]['supervised_bin_indices'], [0])
        self.assertIsNone(single['survival'][0]['risk'][1])
        combo = self.patients['test-combo'][1]
        self.assertEqual(combo['treatment_condition']['regimen']['stages'], [[0, 1]])
        detail = json.loads((self.pred / combo['sample_reports'][0]).read_text())
        with np.load(self.pred / detail['npz']) as arr:
            self.assertEqual(arr['predicted_expression_mask'].any(axis=0).tolist(), [True, True])
            self.assertEqual(arr['predicted_expression_std_mask'].any(axis=0).tolist(), [True, False])
        single_two = self.patients['test-single_two'][1]
        single_detail = json.loads((self.pred / single_two['sample_reports'][0]).read_text())
        self.assertTrue(single_detail['availability']['predicted_moment_mean'])
        self.assertTrue(single_detail['availability']['predicted_moment_variance'])
        self.assertFalse(single_detail['availability']['predicted_expression'])
        self.assertFalse(single_detail['availability']['predicted_expression_std'])
        with np.load(self.pred / single_detail['npz']) as arr:
            self.assertEqual(arr['predicted_moment_mask'].tolist(), [True, False])
            self.assertIn('predicted_moment_mean', arr.files)
            self.assertIn('predicted_moment_variance', arr.files)
            for key in ('predicted_expression', 'predicted_expression_delta', 'predicted_expression_mask',
                        'predicted_expression_std', 'predicted_expression_std_mask'):
                self.assertNotIn(key, arr.files)
        paired = self.patients['test-paired_partial'][1]
        paired_detail = json.loads((self.pred / paired['sample_reports'][0]).read_text())
        self.assertTrue(paired_detail['availability']['predicted_expression'])
        with np.load(self.pred / paired_detail['npz']) as arr:
            self.assertEqual(arr['predicted_expression_mask'].any(axis=0).tolist(), [True, False])

    def test_vocabulary_required_and_validation_rejected(self):
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            run_predict(self.checkpoint, self.manifest, self.registry_path, self.root / 'missing-vocab',
                        split='test', trust_checkpoint=True)
        with self.assertRaisesRegex(ValueError, 'validation'):
            run_fit(self.manifest, self.registry_path, self.config_path, self.root / 'bad-validation',
                    drug_vocabulary_path=VOCAB, validation_config_path=self.root / 'unused.json', device='cpu')

    def test_global_preflight_and_patient_blocks(self):
        cfg = ModelConfig(n_features=2, feature_registry_sha256=self.registry.sha256, n_cell_types=2,
                          n_phenotypes=2, d_model=8, n_regions=2, n_layers_base=1, n_layers_transition=1,
                          n_conditions=2, n_programs=2, n_spatial_stats=2, n_distribution_points=4,
                          u_dim=0, k_neighbors=1, **binding()).validate()
        doc = copy.deepcopy(self.doc)
        doc['records'][0]['baseline']['path'] = 'missing_must_not_open.npz'
        doc['records'][-1]['regimen']['stages'] = [[999]]
        p = self.root / 'global-invalid.json'; p.write_text(json.dumps(doc), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'drug ID'):
            load_virtual_manifest(p, self.registry, cfg, split='train')
        handoff = copy.deepcopy(self.doc)
        handoff['records'][0]['automatic_training_allowed'] = False
        handoff_path = self.root / 'handoff-not-training.json'
        handoff_path.write_text(json.dumps(handoff), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unknown fields'):
            load_virtual_manifest(handoff_path, self.registry, cfg, split='train')
        for stages, should_fail in [([[1, 0]], False), ([[0]], True), ([[5], [3, 4]], True)]:
            doc = copy.deepcopy(self.doc)
            first = copy.deepcopy(next(row for row in doc['records'] if row['patient_id'] == 'train-combo'))
            first['sample_id'] = 'synthetic-extra-' + str(should_fail) + str(stages)
            first['post']['sample_id'] = first['sample_id'] + '-post'
            first['regimen']['stages'] = stages
            doc['records'].append(first)
            p = self.root / ('multi-' + str(should_fail) + str(len(stages)) + '.json')
            p.write_text(json.dumps(doc), encoding='utf-8')
            if should_fail:
                with self.assertRaises(ValueError): load_virtual_manifest(p, self.registry, cfg, split='train')
            else:
                load_virtual_manifest(p, self.registry, cfg, split='train')

    def test_disabled_blocks_do_not_erase_unknown_interventions(self):
        cfg = ModelConfig(n_features=2, n_cell_types=2, feature_registry_sha256=self.registry.sha256, **binding()).validate()
        doc = copy.deepcopy(self.doc)
        first = self.row('test', 'test-unknown', None, status='unknown')
        first['transition_mode'] = 'disabled'
        first['regimen'].update(complete=False, order_confirmed=False, reviewed=False,
                                reviewed_by=None, evidence=None, non_drug_interventions=None)
        second = copy.deepcopy(first)
        second['sample_id'] = 'test-unknown-second'
        second['regimen']['non_drug_interventions'] = ['radiotherapy']
        doc['records'].extend([first, second])
        p = self.root / 'unknown-conflicting-interventions.json'; p.write_text(json.dumps(doc), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'patient records disagree'):
            load_virtual_manifest(p, self.registry, cfg, split='test')

    def test_explicit_training_authorization_and_source_flags(self):
        cfg = ModelConfig(n_features=2, feature_registry_sha256=self.registry.sha256, n_cell_types=2,
                          n_phenotypes=2, d_model=8, n_regions=2, n_layers_base=1, n_layers_transition=1,
                          n_conditions=2, n_programs=2, n_spatial_stats=2, n_distribution_points=4,
                          u_dim=0, k_neighbors=1, **binding()).validate()
        cases = []
        for label, change in [('missing', lambda r: r.pop('training_authorization')),
                              ('false', lambda r: r['training_authorization'].update(authorized=False)),
                              ('integer', lambda r: r['training_authorization'].update(authorized=1)),
                              ('reviewer', lambda r: r['training_authorization'].update(authorized_by='unknown')),
                              ('evidence', lambda r: r['training_authorization'].update(evidence='unknown')),
                              ('policy', lambda r: r['training_authorization'].update(source_policy='unknown')),
                              ('nested-false', lambda r: r.update(provenance={'source': {'automatic_training_allowed': False}})),
                              ('nested-true', lambda r: r['baseline'].update(provenance={'automatic_training_allowed': True}))]:
            doc = copy.deepcopy(self.doc)
            change(doc['records'][0])
            p = self.root / ('bad-authorization-' + label + '.json')
            p.write_text(json.dumps(doc), encoding='utf-8')
            with self.subTest(label=label), self.assertRaises(ValueError):
                load_virtual_manifest(p, self.registry, cfg, split='train', for_training=True)
        # Authorization is neither required nor a model input during prediction.
        doc = copy.deepcopy(self.doc)
        doc['records'][0].pop('training_authorization')
        p = self.root / 'prediction-without-training-auth.json'; p.write_text(json.dumps(doc), encoding='utf-8')
        records = load_virtual_manifest(p, self.registry, cfg, split='test', include_followup=False)
        self.assertTrue(records)
        self.assertNotIn('training_authorization', records[0].baseline.metadata)
        self.assertIsNone(records[0].baseline.targets.get('training_authorization'))
        bad_manifest = self.root / 'bad-authorization-nested-false.json'
        rejected_out = self.root / 'source-flag-fit'
        with self.assertRaisesRegex(ValueError, 'automatic_training_allowed'):
            run_fit(bad_manifest, self.registry_path, self.config_path, rejected_out, drug_vocabulary_path=VOCAB, device='cpu')
        self.assertFalse(rejected_out.exists())

    def test_direct_model_rejects_patient_regimen_conflict(self):
        saved = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        meta = saved['metadata']
        cfg = ModelConfig(**meta['config']).validate()
        model = VirtualBCModel(cfg, registry=self.registry, response_endpoint_names=meta['response_endpoint_names'],
                               cell_type_names=meta['cell_type_names'], allow_cell_geometry=meta['allow_cell_geometry'],
                               survival_time_edges=meta['time_edges'], n_survival_endpoints=len(meta['survival_endpoints']),
                               survival_endpoint_names=meta['survival_endpoints'])
        model.load_state_dict(saved['model_state'], strict=True)
        records = load_virtual_manifest(self.manifest, self.registry, cfg, split='test', include_followup=False)
        from dataclasses import replace
        base = next(r.baseline for r in records if r.patient_id == 'test-combo')
        equivalent = replace(base, sample_id='second-equivalent', regimen=regimen([[1, 0]]))
        with torch.no_grad():
            model.forward_patient([base, equivalent])
        conflict = replace(base, sample_id='second-conflict', regimen=regimen([[0]]))
        with self.assertRaisesRegex(ValueError, 'disagree'):
            model.forward_patient([base, conflict])

    def test_legacy_format_predicts_without_reinterpreting_conditions(self):
        doc = copy.deepcopy(self.doc)
        doc['condition_names'] = ['legacy_condition_A', 'legacy_condition_B']
        for record in doc['records']:
            record.pop('regimen'); record.pop('training_authorization', None)
            record['condition_id'] = 0; record['transition_mode'] = 'drug'
            # Caller-provided clinical prose is not a checkpoint binding.
            record['provenance'] = {'regimen': 'synthetic cohort label',
                                    'drug_vocabulary_path': 'synthetic clinical note only'}
        path = self.root / 'legacy-manifest.json'; path.write_text(json.dumps(doc), encoding='utf-8')
        output = self.root / 'legacy-fit'
        run_fit(path, self.registry_path, self.config_path, output, epochs=1, survival_edges=[0, 1, 3],
                allow_cell_geometry=True, device='cpu')
        cp = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=True)
        for name in ('drug_vocabulary_version', 'drug_vocabulary_sha256', 'drug_vocabulary_names'):
            cp['metadata']['config'].pop(name)
            cp['model_state']['_extra_state']['model_config'].pop(name)
        cp['metadata'].pop('drug_vocabulary', None)
        legacy_cp = self.root / 'legacy-pre-drug-format.pt'
        torch.save(cp, legacy_cp)
        out = self.root / 'legacy-predict'
        overview = run_predict(legacy_cp, path, self.registry_path, out, split='test', trust_checkpoint=True)
        patient = json.loads((out / overview['patient_reports'][0]).read_text())
        self.assertEqual(patient['treatment_condition']['condition_id'], 0)
        self.assertEqual(patient['treatment_condition']['condition_name'], 'legacy_condition_A')
        self.assertIsNone(patient['regimen_declaration'])
        self.assertIsNone(overview['drug_vocabulary'])
        report = run_evaluate(out, path, self.registry_path, self.root / 'legacy-evaluation', split='test')
        self.assertEqual(report['split'], 'test')
        for kwargs in ({'checkpoint_path': legacy_cp, 'trust_checkpoint': True}, {'trust_checkpoint': True}):
            with self.assertRaisesRegex(ValueError, 'does not use a checkpoint'):
                run_evaluate(out, path, self.registry_path, self.root / ('legacy-rejected-' + str(len(kwargs))),
                             split='test', **kwargs)
        # A genuinely old report may omit all newly added fields.
        old_out = self.root / 'legacy-old-report'; shutil.copytree(out, old_out)
        old_overview = json.loads((old_out / 'overview.json').read_text())
        old_overview.pop('drug_vocabulary', None)
        for field in ('drug_vocabulary_version', 'drug_vocabulary_sha256', 'drug_vocabulary_names'):
            old_overview['model_config'].pop(field, None)
        old_overview['hashes'].pop('drug_vocabulary_sha256', None)
        for filename in old_overview['patient_reports']:
            patient_path = old_out / filename
            old_patient = json.loads(patient_path.read_text())
            old_patient['hashes'].pop('drug_vocabulary_sha256', None)
            for field in ('regimen_declaration', 'regimen_semantics', 'regimen_drug_names_by_stage'):
                old_patient.pop(field, None)
            patient_path.write_text(json.dumps(old_patient), encoding='utf-8')
        (old_out / 'overview.json').write_text(json.dumps(old_overview), encoding='utf-8')
        old_report = run_evaluate(old_out, path, self.registry_path, self.root / 'legacy-old-evaluation', split='test')
        self.assertEqual(old_report['split'], 'test')
        with self.assertRaisesRegex(ValueError, 'legacy checkpoint'):
            run_predict(legacy_cp, path, self.registry_path, self.root / 'legacy-with-vocab',
                        split='test', trust_checkpoint=True, drug_vocabulary_path=VOCAB)

    def test_drug_checkpoint_cannot_be_downgraded_to_legacy_evaluation(self):
        # The checkpoint has only regimen response supervision. This separate
        # prediction manifest deliberately requests an unsupervised baseline-only
        # split, like a legitimate mixed-mode consumer of a drug-bound model.
        record = self.row('test', 'synthetic-legacy-only', [[0]])
        record.pop('regimen')
        record['transition_mode'] = 'disabled'; record['condition_id'] = -1
        record['response'] = 1
        manifest = self.root / 'mixed-legacy-only.json'
        manifest.write_text(json.dumps({'records': [record], 'cell_type_names': ['synthetic_T', 'synthetic_B'],
                                       'response_endpoint_names': ['synthetic_R0', 'synthetic_R1']}), encoding='utf-8')
        prediction = self.root / 'mixed-legacy-prediction'
        overview = run_predict(self.checkpoint, manifest, self.registry_path, prediction, split='test',
                               trust_checkpoint=True, drug_vocabulary_path=VOCAB)
        filename = overview['patient_reports'][0]
        patient = json.loads((prediction / filename).read_text())
        self.assertTrue(patient['response']['status'].startswith('unavailable'))
        self.assertIsNone(patient['response']['probability'])
        for case in ('both-markers', 'only-hash', 'only-vocab', 'patient-regimen', 'condition-vocab',
                     'nested-path', 'nested-hash'):
            copydir = self.root / ('mixed-downgrade-' + case)
            shutil.copytree(prediction, copydir)
            attack = copy.deepcopy(overview)
            for field in ('drug_vocabulary_version', 'drug_vocabulary_sha256', 'drug_vocabulary_names'):
                attack['model_config'][field] = None
            if case in ('only-hash', 'patient-regimen', 'condition-vocab', 'nested-path', 'nested-hash'):
                attack['drug_vocabulary'] = None
            if case in ('only-vocab', 'patient-regimen', 'condition-vocab', 'nested-path', 'nested-hash'):
                attack['hashes']['drug_vocabulary_sha256'] = None
            forged = copy.deepcopy(patient)
            forged['response']['status'] = 'available'; forged['response']['probability'] = .5
            source = forged['checkpoint_training_source']['source']
            original_path = source['drug_vocabulary_path']
            original_hash = source['drug_vocabulary_file_sha256']
            self.assertIsNotNone(original_path); self.assertEqual(original_hash, V1_SHA256)
            source['drug_vocabulary_path'] = original_path if case == 'nested-path' else None
            source['drug_vocabulary_file_sha256'] = original_hash if case == 'nested-hash' else None
            # Keep patient hashes aligned to show that a remaining binding,
            # rather than an unrelated hash mismatch, rejects each attack.
            forged['hashes'] = attack['hashes']
            if case == 'patient-regimen':
                forged['regimen_declaration'] = regimen([[0]])
            if case == 'condition-vocab':
                forged['treatment_condition']['drug_vocabulary_sha256'] = V1_SHA256
            (copydir / 'overview.json').write_text(json.dumps(attack), encoding='utf-8')
            (copydir / filename).write_text(json.dumps(forged), encoding='utf-8')
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'conflicts with drug'):
                run_evaluate(copydir, manifest, self.registry_path, self.root / ('mixed-rejected-' + case), split='test')

    def test_cell_count_requires_geometry_flag_and_real_groups(self):
        from bc_model.drug_evaluation import load_coverage, validate_sample
        overview = json.loads((self.pred / 'overview.json').read_text())
        cfg = ModelConfig(**overview['model_config']).validate()
        contract = load_coverage(overview, self.registry, cfg, self.checkpoint, VOCAB, True)
        record = next(r for r in load_virtual_manifest(self.manifest, self.registry, cfg, split='train')
                      if r.patient_id == 'train-cell')
        key = condition_key(record.baseline)
        eligible = {t for t in contract['tasks'] if key in contract['task_conditions'].get(t, set())}
        self.assertIn('block:expected_count', eligible)
        _, patient = self.patients['test-single']
        detail = json.loads((self.pred / patient['sample_reports'][0]).read_text())
        with np.load(self.pred / detail['npz']) as data:
            arrays = {name: data[name] for name in data.files}
        detail['availability']['expected_count'] = True
        detail['expected_count']['groups'] = [
            {'group_id': 0, 'input_unit_count': 2, 'model_upper_bound': 4, 'soft_expected_count': 1.},
            {'group_id': 1, 'input_unit_count': 1, 'model_upper_bound': 2, 'soft_expected_count': 1.}]
        coverage = contract['coverage'][key]
        validate_sample(detail, arrays, record, eligible, coverage, contract)
        bad = copy.deepcopy(detail); bad['expected_count']['groups'][0]['group_id'] = 999
        with self.assertRaises(ValueError): validate_sample(bad, arrays, record, eligible, coverage, contract)
        bad = copy.deepcopy(detail); bad['expected_count']['groups'][0]['input_unit_count'] = 3
        with self.assertRaises(ValueError): validate_sample(bad, arrays, record, eligible, coverage, contract)
        disabled = {**contract, 'allow_cell_geometry': False}
        with self.assertRaises(ValueError): validate_sample(detail, arrays, record, eligible, coverage, disabled)
        bad = copy.deepcopy(detail); bad['availability']['conditional_region_latent'] = True
        bad_arrays = {**arrays, 'conditional_region_soft_assignments': np.ones((3, 1), np.float32)}
        with self.assertRaisesRegex(ValueError, 'region assignments'):
            validate_sample(bad, bad_arrays, record, eligible, coverage, contract)

    def test_ecm_requires_registered_matching_channel_and_mask(self):
        from dataclasses import replace
        from bc_model.drug_evaluation import load_coverage, validate_sample
        overview = json.loads((self.pred / 'overview.json').read_text())
        cfg = ModelConfig(**overview['model_config']).validate()
        contract = load_coverage(overview, self.registry, cfg, self.checkpoint, VOCAB, True)
        record = next(r for r in load_virtual_manifest(self.manifest, self.registry, cfg, split='train')
                      if r.patient_id == 'train-cell')
        key = condition_key(record.baseline)
        eligible = {t for t in contract['tasks'] if key in contract['task_conditions'].get(t, set())} | {'block:ecm_mean'}
        _, patient = self.patients['test-single']
        detail = json.loads((self.pred / patient['sample_reports'][0]).read_text())
        with np.load(self.pred / detail['npz']) as data:
            arrays = {name: data[name] for name in data.files}
        detail['availability']['predicted_ecm'] = True
        ecm = {'registration_declared': True, 'channel_names': ['COL1'],
               'mask': torch.tensor([[True], [False], [True]]), 'values': torch.tensor([[1.], [2.], [3.]])}
        record = replace(record, ecm=ecm)
        arrays.update(predicted_ecm=np.array([[1.], [0.], [2.]], np.float32),
                      ecm_mask=np.array([[True], [False], [True]]), ecm_channel_names=np.array(['COL1']))
        expression, uncertainty, _ = contract['coverage'][key]
        coverage = (expression, uncertainty, {'COL1'})
        contract = {**contract, 'ecm_channel_names': ['COL1']}
        validate_sample(detail, arrays, record, eligible, coverage, contract)
        bad = {**arrays, 'ecm_mask': np.ones((3, 1), bool)}
        with self.assertRaisesRegex(ValueError, 'ECM values or mask'):
            validate_sample(detail, bad, record, eligible, coverage, contract)
        bad = {**arrays, 'ecm_channel_names': np.array(['OTHER'])}
        with self.assertRaisesRegex(ValueError, 'ECM values or mask'):
            validate_sample(detail, bad, record, eligible, coverage, contract)
        bad_record = replace(record, ecm={**ecm, 'registration_declared': False})
        with self.assertRaisesRegex(ValueError, 'registered'):
            validate_sample(detail, arrays, bad_record, eligible, coverage, contract)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            validate_sample(detail, arrays, record, eligible, (expression, uncertainty, set()), contract)

    def test_evaluation_rejects_forged_unpaired_unit_expression(self):
        copied = self.root / 'forged-unpaired-expression'
        shutil.copytree(self.pred, copied)
        _, patient = self.patients['test-single_two']
        self.assertIn('block:expression_mean', patient['eligible_tasks_for_condition'])
        self.assertNotIn('block:paired_expression_nll', patient['eligible_tasks_for_condition'])
        detail_path = copied / patient['sample_reports'][0]
        detail = json.loads(detail_path.read_text())
        self.assertFalse(detail['availability']['predicted_expression'])
        npz = copied / detail['npz']
        with np.load(npz) as data:
            arrays = {name: data[name] for name in data.files}
        mask = np.zeros_like(arrays['feature_mask'], dtype=bool)
        mask[:, 0] = True
        arrays['predicted_expression_mask'] = mask
        arrays['predicted_expression'] = np.where(mask, arrays['baseline_expression'], 0)
        arrays['predicted_expression_delta'] = np.zeros_like(arrays['baseline_expression'])
        np.savez_compressed(npz, **arrays)
        detail['availability']['predicted_expression'] = True
        detail_path.write_text(json.dumps(detail), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'predicted_expression lacks task supervision for the exact regimen'):
            run_evaluate(copied, self.manifest, self.registry_path, self.root / 'forged-unpaired-eval', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)

    def test_evaluation_rechecks_checkpoint_and_regimen(self):
        with self.assertRaisesRegex(ValueError, 'trust'):
            run_evaluate(self.pred, self.manifest, self.registry_path, self.root / 'eval-untrusted', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB)
        report = run_evaluate(self.pred, self.manifest, self.registry_path, self.root / 'evaluation', split='test',
                              checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        self.assertEqual(report['split'], 'test')
        copied = self.root / 'tampered-prediction'
        shutil.copytree(self.pred, copied)
        filename, patient = self.patients['test-unseen_combo']
        patient = copy.deepcopy(patient)
        patient['response']['status'] = 'available'
        patient['response']['probability'] = .5
        (copied / filename).write_text(json.dumps(patient), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'not supervised'):
            run_evaluate(copied, self.manifest, self.registry_path, self.root / 'tamper-eval', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        feature_copy = self.root / 'tampered-feature'
        shutil.copytree(self.pred, feature_copy)
        _, restricted_single = self.patients['test-paired_partial']
        detail = json.loads((feature_copy / restricted_single['sample_reports'][0]).read_text())
        npz = feature_copy / detail['npz']
        with np.load(npz) as data:
            arrays = {name: data[name] for name in data.files}
        arrays['predicted_expression_mask'][:, 1] = True
        arrays['predicted_expression'][:, 1] = arrays['baseline_expression'][:, 1]
        np.savez_compressed(npz, **arrays)
        with self.assertRaisesRegex(ValueError, 'feature lacks'):
            run_evaluate(feature_copy, self.manifest, self.registry_path, self.root / 'feature-eval', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        delta_copy = self.root / 'tampered-delta'
        shutil.copytree(self.pred, delta_copy)
        _, delta_patient = self.patients['test-combo']
        delta_detail = json.loads((delta_copy / delta_patient['sample_reports'][0]).read_text())
        delta_npz = delta_copy / delta_detail['npz']
        with np.load(delta_npz) as data:
            delta_arrays = {name: data[name] for name in data.files}
        delta_arrays['predicted_expression_delta'][:, 0] += 10.
        np.savez_compressed(delta_npz, **delta_arrays)
        with self.assertRaisesRegex(ValueError, 'delta or mask'):
            run_evaluate(delta_copy, self.manifest, self.registry_path, self.root / 'delta-eval', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        std_copy = self.root / 'tampered-std'
        shutil.copytree(self.pred, std_copy)
        _, combo = self.patients['test-combo']
        detail = json.loads((std_copy / combo['sample_reports'][0]).read_text())
        npz = std_copy / detail['npz']
        with np.load(npz) as data:
            arrays = {name: data[name] for name in data.files}
        arrays['predicted_expression_std_mask'][:, 1] = True
        arrays['predicted_expression_std'][:, 1] = .5
        np.savez_compressed(npz, **arrays)
        with self.assertRaisesRegex(ValueError, 'uncertainty feature lacks'):
            run_evaluate(std_copy, self.manifest, self.registry_path, self.root / 'std-eval', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        for field in ('hazards', 'survival_probability'):
            copied = self.root / ('tampered-' + field)
            shutil.copytree(self.pred, copied)
            filename, patient = self.patients['test-single']
            patient = copy.deepcopy(patient)
            patient['survival'][0][field][1] = .5
            (copied / filename).write_text(json.dumps(patient), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unsupervised survival'):
                run_evaluate(copied, self.manifest, self.registry_path, self.root / ('eval-' + field), split='test',
                             checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        # Hidden arrays cannot bypass availability flags for an unseen regimen.
        hidden = self.root / 'tampered-hidden'
        shutil.copytree(self.pred, hidden)
        _, unseen = self.patients['test-unseen_combo']
        detail = json.loads((hidden / unseen['sample_reports'][0]).read_text())
        npz = hidden / detail['npz']
        with np.load(npz) as data:
            arrays = {name: data[name] for name in data.files}
        arrays['predicted_expression_std'] = np.ones((3, 2), dtype=np.float32)
        arrays['predicted_expression_std_mask'] = np.ones((3, 2), dtype=bool)
        np.savez_compressed(npz, **arrays)
        with self.assertRaisesRegex(ValueError, 'std availability'):
            run_evaluate(hidden, self.manifest, self.registry_path, self.root / 'hidden-eval', split='test',
                         checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        for key in ('coordinates', 'region', 'delta', 'count'):
            tampered = self.root / ('tampered-hidden-' + key)
            shutil.copytree(self.pred, tampered)
            detail_name = unseen['sample_reports'][0]
            detail_path = tampered / detail_name
            detail = json.loads(detail_path.read_text())
            if key == 'count':
                detail['expected_count']['groups'] = [{'group_id': 0, 'input_unit_count': 3,
                    'model_upper_bound': 6, 'soft_expected_count': 1.0}]
                detail_path.write_text(json.dumps(detail), encoding='utf-8')
            else:
                npz = tampered / detail['npz']
                with np.load(npz) as data:
                    arrays = {name: data[name] for name in data.files}
                names = {'coordinates': 'predicted_coordinates', 'region': 'conditional_region_soft_assignments',
                         'delta': 'predicted_expression_delta'}
                arrays[names[key]] = np.zeros((3, 2), dtype=np.float32)
                np.savez_compressed(npz, **arrays)
            with self.assertRaises(ValueError):
                run_evaluate(tampered, self.manifest, self.registry_path, self.root / ('eval-hidden-' + key), split='test',
                             checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        # [0] has genuine cell-level count/type/geometry supervision, but the
        # held-out [0] record is a spot without coordinates. Forged outputs fail.
        for key in ('count', 'geometry', 'type', 'region'):
            tampered = self.root / ('tampered-covered-' + key)
            shutil.copytree(self.pred, tampered)
            _, covered = self.patients['test-single']
            detail_path = tampered / covered['sample_reports'][0]
            detail = json.loads(detail_path.read_text())
            npz = tampered / detail['npz']
            with np.load(npz) as data:
                arrays = {name: data[name] for name in data.files}
            if key == 'count':
                detail['availability']['expected_count'] = True
                detail['expected_count']['groups'] = [{'group_id': 999, 'input_unit_count': 1,
                    'model_upper_bound': 2, 'soft_expected_count': 1.}]
            elif key == 'geometry':
                detail['availability']['predicted_geometry'] = True
                arrays['predicted_coordinates'] = np.zeros((3, 2), np.float32)
            elif key == 'region':
                detail['availability']['conditional_region_latent'] = True
                arrays['conditional_region_soft_assignments'] = np.full((3, 2), .5, np.float32)
            else:
                detail['availability']['predicted_cell_type'] = True
                arrays['predicted_type_probabilities'] = np.full((3, 2), .5, np.float32)
                arrays['cell_type_names'] = np.array(['synthetic_T', 'synthetic_B'])
            detail_path.write_text(json.dumps(detail), encoding='utf-8')
            np.savez_compressed(npz, **arrays)
            with self.assertRaises(ValueError):
                run_evaluate(tampered, self.manifest, self.registry_path, self.root / ('eval-covered-' + key), split='test',
                             checkpoint_path=self.checkpoint, drug_vocabulary_path=VOCAB, trust_checkpoint=True)
        other_cp = self.root / 'wrong-checkpoint.pt'
        other_cp.write_bytes(b'not the checkpoint')
        with self.assertRaises(ValueError):
            run_evaluate(self.pred, self.manifest, self.registry_path, self.root / 'wrong-cp-eval', split='test',
                         checkpoint_path=other_cp, drug_vocabulary_path=VOCAB, trust_checkpoint=True)


if __name__ == '__main__':
    unittest.main()
