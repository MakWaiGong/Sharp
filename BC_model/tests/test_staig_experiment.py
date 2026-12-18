"""Fully synthetic fail-closed regression tests; not clinical evidence."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from staig.model import STAIGNet
from bc_model.data.synthetic import make_synthetic
from bc_model.schemas import ModelConfig
from bc_model.staig_context import STAIGContext
from bc_model.staig_experiment import run_staig_experiment
from bc_model.staig_preprocessing import STAIGPreprocessor
from bc_model.staig_virtual_bridge import STAIGVirtualBCModel
from bc_model.virtual_training import _Record


def fixture(*, missing_coords=False):
    torch.manual_seed(321)
    cfg = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3, d_model=8,
                      n_regions=3, n_layers_base=1, n_layers_transition=1,
                      n_programs=3, n_spatial_stats=2, n_distribution_points=5,
                      n_comm=2, u_dim=4, dropout=0.)
    names = [f'RNA:G{i}' for i in range(12)]
    def record(patient, seed):
        b = make_synthetic(cfg, seed=seed, n_units=9, patient_id=patient)
        b = replace(b, feature_mask=torch.ones_like(b.feature_mask, dtype=torch.bool),
                    pos=None if missing_coords else b.pos,
                    metadata={**b.metadata, 'input_phase': 'baseline', 'spatial_unit': 'cell',
                              'selected_canonical_keys': names, 'staig_input_layer': 'synthetic-layer',
                              'unit_ids': [f'cell-{i}' for i in range(b.n_obs)]})
        return _Record(b.patient_id, b.sample_id, b, response=1.)
    tr, va = record('train-patient', 3), record('validation-patient', 4)
    block = tr.baseline
    ids = [json.dumps([block.patient_id, block.sample_id, u], ensure_ascii=False, separators=(',', ':'))
           for u in block.metadata['unit_ids']]
    pre = STAIGPreprocessor.fit_train(block.x[:, :3].numpy(), feature_names=names[:3],
        sample_ids=ids, group_ids=[block.patient_id] * block.n_obs, layer='synthetic-layer')
    model = STAIGVirtualBCModel(cfg, survival_time_edges=[0., 1., 3.], allow_cell_geometry=True)
    adapter = STAIGContext(STAIGNet(3, hidden_dim=4, proj_dim=4), names[:3],
                           pre.preprocessing_id, cfg.d_model, n_neighbors=1)
    optimizer = torch.optim.SGD(list(model.parameters()) + list(adapter.parameters()), lr=.05)
    return model, adapter, pre, tr, va, optimizer


def run(obj, path):
    model, adapter, pre, train, val, optimizer = obj
    return run_staig_experiment(model, adapter, pre, [train], [val], optimizer,
        output_dir=path, seed=17, epochs=2, architecture_id='synthetic-net-v1')


class ExperimentTests(unittest.TestCase):
    def test_all_tasks_rejected_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for missing in (False, True):
                obj = fixture(missing_coords=missing)
                # Every variant fails closed regardless of superficially shared tasks.
                variants = [obj[4], replace(obj[4], response=None),
                            replace(obj[4], followup={'synthetic_target_feature': 'B'}),
                            replace(obj[4], ecm_followup={'synthetic_channel': 'B'}),
                            replace(obj[4], survival={'synthetic_endpoint': 'B'}),
                            replace(obj[4], baseline=replace(obj[4].baseline,
                                metadata={**obj[4].baseline.metadata, 'selected_canonical_keys': ['other-platform-feature']}))]
                for val in variants:
                    path = Path(tmp) / 'must-not-exist'
                    current = (*obj[:4], val, obj[5])
                    state = copy.deepcopy(obj[0].state_dict())
                    rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
                    with patch.object(obj[5], 'step', side_effect=AssertionError('optimizer called')):
                        with self.assertRaisesRegex(ValueError, 'validation disabled'):
                            run(current, path)
                    self.assertFalse(path.exists())
                    self.assertEqual(random.getstate(), rng)
                    self.assertEqual(np_rng[0], np.random.get_state()[0])
                    np.testing.assert_array_equal(np_rng[1], np.random.get_state()[1])
                    self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
                    for key, value in state.items():
                        if isinstance(value, torch.Tensor):
                            torch.testing.assert_close(value, obj[0].state_dict()[key], rtol=0, atol=0)
                        else:
                            self.assertEqual(value, obj[0].state_dict()[key])

    def test_expression_feature_a_to_b_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj = fixture()
            train = replace(obj[3], response=None, followup={'synthetic_target_feature': 'A'})
            validation = replace(obj[4], response=None, followup={'synthetic_target_feature': 'B'})
            path = Path(tmp) / 'uncovered-expression'
            with self.assertRaisesRegex(ValueError, 'validation disabled'):
                run((*obj[:3], train, validation, obj[5]), path)
            self.assertFalse(path.exists())

    def test_existing_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'existing'
            path.mkdir()
            marker = path / 'report.json'
            marker.write_text('untouched')
            with self.assertRaisesRegex(ValueError, 'validation disabled'):
                run(fixture(), path)
            self.assertEqual(marker.read_text(), 'untouched')
            self.assertEqual([p.name for p in path.iterdir()], ['report.json'])

    def test_drug_model_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj = fixture()
            path = Path(tmp) / 'drug'
            with patch.object(obj[0].config, 'drug_vocabulary_names', ['synthetic-drug']):
                with self.assertRaisesRegex(ValueError, 'not regimen-gated'):
                    run(obj, path)
            self.assertFalse(path.exists())

    def test_overlap_empty_and_fitted_validation_group_rejected_without_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, a, pre, tr, va, opt = fixture(missing_coords=True)
            path = Path(tmp) / 'never'
            for train, val in [([tr], [tr]), ([], [va]), ([tr], [])]:
                with self.assertRaises(ValueError):
                    run_staig_experiment(m, a, pre, train, val, opt, output_dir=path,
                        seed=1, epochs=1, architecture_id='test')
                self.assertFalse(path.exists())
            va = replace(va, patient_id=tr.patient_id,
                         baseline=replace(va.baseline, patient_id=tr.patient_id))
            tr = replace(tr, patient_id='other', baseline=replace(tr.baseline, patient_id='other'))
            with self.assertRaisesRegex(ValueError, 'fitted groups'):
                run_staig_experiment(m, a, pre, [tr], [va], opt, output_dir=path,
                    seed=2, epochs=1, architecture_id='test')
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
