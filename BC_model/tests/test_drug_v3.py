"""Reviewed vocabulary identity and migration boundaries; no clinical claims."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch

from bc_model.drug_encoding import (DrugVocabulary, RegimenEncoder, normalize_regimen,
    V1_VERSION, V1_SHA256, V1_NAMES, V3_VERSION, V3_SHA256, V3_NAMES)
from bc_model.schemas import ModelConfig
from bc_model.virtual_predict import _contract

ROOT = Path('/data/yat/BC')
V1 = ROOT / 'drug_mapping_v1/drug_vocabulary.json'
V2 = ROOT / 'drug_mapping_v2/drug_vocabulary.json'
V3 = ROOT / 'drug_mapping_v3/drug_vocabulary.json'


def binding(version, digest, names):
    return dict(drug_vocabulary_version=version, drug_vocabulary_sha256=digest,
                drug_vocabulary_names=list(names))


def regimen(stages, status='treated', interventions=None):
    return dict(scope='post_baseline_target', status=status, stages=stages,
                complete=True, order_confirmed=True, reviewed=True, reviewed_by='reviewer',
                evidence='synthetic', non_drug_interventions=[] if interventions is None else interventions)


class DrugV3Tests(unittest.TestCase):
    @unittest.skipUnless(V3.is_file() and V2.is_file(), 'external reviewed v2/v3 files unavailable')
    def test_real_v3_and_exact_v2_prefix(self):
        raw = V3.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), V3_SHA256)
        v3 = json.loads(raw)
        v2 = json.loads(V2.read_bytes())
        self.assertEqual(v3['drugs'][:11], v2['drugs'])
        self.assertEqual([d['drug_id'] for d in v3['drugs']], list(range(15)))
        self.assertEqual(tuple(d['canonical_name'] for d in v3['drugs']), V3_NAMES)
        self.assertEqual(V3_NAMES[11:], ('lenvatinib', 'durvalumab', 'tepotinib', 'gemcitabine'))
        vocab = DrugVocabulary.load(V3)
        self.assertTrue(vocab.matches(ModelConfig(**binding(V3_VERSION, V3_SHA256, V3_NAMES)).validate()))
        with self.assertRaises(ValueError):
            DrugVocabulary.load(V2)

    @unittest.skipUnless(V1.is_file() and V3.is_file(), 'external reviewed files unavailable')
    def test_v1_still_loads_and_v3_rewrites_rejected(self):
        self.assertTrue(DrugVocabulary.load(V1).matches(ModelConfig(**binding(V1_VERSION, V1_SHA256, V1_NAMES)).validate()))
        doc = json.loads(V3.read_bytes())
        variants = []
        changed = json.loads(json.dumps(doc)); changed['drugs'][11]['canonical_name'] = 'fake'; variants.append(changed)
        changed = json.loads(json.dumps(doc)); changed['drugs'][10]['drug_id'] = 11; variants.append(changed)
        changed = json.loads(json.dumps(doc)); changed['drugs'][11], changed['drugs'][12] = changed['drugs'][12], changed['drugs'][11]; variants.append(changed)
        variants.append(doc)  # semantically identical reserialization still changes raw bytes
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'vocabulary.json'
            for variant in variants:
                p.write_text(json.dumps(variant), encoding='utf-8')
                with self.subTest(variant=variant['drugs'][11]), self.assertRaises(ValueError):
                    DrugVocabulary.load(p)

    def test_config_binding_and_weight_shape_never_auto_expand(self):
        cfg = ModelConfig(**binding(V3_VERSION, V3_SHA256, V3_NAMES)).validate()
        for bad in (binding(V3_VERSION, V1_SHA256, V3_NAMES),
                    binding(V1_VERSION, V3_SHA256, V1_NAMES),
                    binding(V3_VERSION, V3_SHA256, V1_NAMES),
                    binding(V3_VERSION, V3_SHA256, V3_NAMES[:-1] + ('FUS',))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ModelConfig(**bad).validate()
        self.assertEqual(len(cfg.drug_vocabulary_names), 15)
        with self.assertRaises(RuntimeError):
            RegimenEncoder(15, 8).load_state_dict(RegimenEncoder(10, 8).state_dict(), strict=True)

    def test_checkpoint_metadata_mismatch_rejected_before_model_loading(self):
        cfg = ModelConfig(**binding(V3_VERSION, V3_SHA256, V3_NAMES)).validate()
        cfg.feature_registry_sha256 = 'a' * 64
        registry = SimpleNamespace(sha256='a' * 64, n_features=cfg.n_features)
        required = {'n_ecm_features', 'ecm_channel_names', 'cell_type_names', 'condition_names',
                    'response_endpoint_names', 'time_edges', 'survival_endpoints', 'allow_cell_geometry',
                    'trained_tasks', 'trained_response_endpoint_ids', 'trained_response_endpoints_by_stage',
                    'trained_survival_endpoints_by_stage', 'trained_expression_feature_ids',
                    'trained_uncertainty_feature_ids', 'trained_ecm_channel_names', 'trained_conditions_by_task',
                    'trained_feature_coverage_by_condition', 'trained_response_contexts',
                    'trained_survival_contexts', 'trained_survival_bins_by_context'}
        meta = {key: None for key in required}
        meta.update(config=cfg.to_dict(), registry_sha256=registry.sha256, registry_n_features=registry.n_features)
        for field, value in [('version', V1_VERSION), ('sha256', V1_SHA256), ('names', list(V1_NAMES))]:
            drug = {'version': V3_VERSION, 'sha256': V3_SHA256, 'names': list(V3_NAMES)}
            drug[field] = value
            meta['drug_vocabulary'] = drug
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'metadata differs from config'):
                _contract(meta, registry)

    def test_unknown_and_non_drug_are_never_drug_ids(self):
        cfg = ModelConfig(**binding(V3_VERSION, V3_SHA256, V3_NAMES)).validate()
        for drug_id in range(15):
            self.assertEqual(normalize_regimen(regimen([[drug_id]]), cfg, require_complete=True)['stages'], [[drug_id]])
        for bad in ([[15]], [['FUS']], [[None]]):
            with self.assertRaises(ValueError):
                normalize_regimen(regimen(bad), cfg, require_complete=True)
        for intervention in ('radiotherapy', 'FUS'):
            with self.assertRaises(ValueError):
                normalize_regimen(regimen([[14]], interventions=[intervention]), cfg, require_complete=True)
        unknown = dict(regimen(None, 'unknown'), complete=False, order_confirmed=False,
                       reviewed=False, reviewed_by=None, evidence=None, non_drug_interventions=None)
        self.assertIsNone(normalize_regimen(unknown, cfg)['stages'])
        with self.assertRaises(ValueError):
            normalize_regimen(unknown, cfg, require_complete=True)
        self.assertNotIn('FUS', V3_NAMES)
        self.assertNotIn('radiotherapy', V3_NAMES)


if __name__ == '__main__':
    unittest.main()
