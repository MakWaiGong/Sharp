"""Synthetic tests of the independent joint checkpoint contract."""
import copy
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bc_model.data.synthetic import make_synthetic
from bc_model.schemas import ModelConfig
from bc_model.staig_context import STAIGContext
from bc_model.staig_virtual_bridge import STAIGVirtualBCModel
from bc_model.staig_checkpoint import save_joint_checkpoint, load_joint_checkpoint


torch.set_num_threads(2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        # STAIGContext expects [features, output] for the encoder matrices.
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.randn(3, 4))
        self.layers = nn.ModuleList([layer])


class FakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.fc2 = nn.Linear(4, 4)

    def forward(self, x, edge_index):
        z = x @ self.encoder.layers[0].weight
        return z, self.fc2(z)


def setup(names=('a', 'b', 'c'), preprocessing='prep-v1', reverse=False):
    config = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3, d_model=8,
                         n_regions=3, n_layers_base=1, n_layers_transition=1,
                         n_programs=3, n_spatial_stats=2, n_distribution_points=5,
                         n_comm=2, u_dim=4, dropout=0.)
    model = STAIGVirtualBCModel(config, survival_time_edges=[0., 1., 3.])
    context = STAIGContext(FakeNet(), names, preprocessing, 8, n_neighbors=1)
    params = list(model.parameters()) + list(context.parameters())
    opt = torch.optim.Adam(list(reversed(params)) if reverse else params, lr=0.002)
    return model, context, opt


def save(path, objects, **kwargs):
    return save_joint_checkpoint(path, *objects, architecture_id=kwargs.get('arch', 'fake-architecture-v1'),
                                 preprocessing_id=kwargs.get('prep', 'prep-v1'), seed=42, epoch=3)


def load(path, objects, **kwargs):
    return load_joint_checkpoint(path, *objects, architecture_id=kwargs.get('arch', 'fake-architecture-v1'),
                                 preprocessing_id=kwargs.get('prep', 'prep-v1'))


def advance(objects):
    model, context, opt = objects
    opt.zero_grad()
    # Every parameter receives state, including heads not exercised by one block.
    loss = sum(p.square().sum() for p in list(model.parameters()) + list(context.parameters()))
    loss.backward()
    opt.step()


def nested_equal(case, a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    elif isinstance(a, dict):
        case.assertEqual(set(a), set(b))
        for key in a:
            nested_equal(case, a[key], b[key])
    elif isinstance(a, (list, tuple)):
        case.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            nested_equal(case, x, y)
    else:
        case.assertEqual(a, b)


class JointCheckpointTests(unittest.TestCase):
    def test_roundtrip_training_validation_and_rng(self):
        torch.manual_seed(7); np.random.seed(7); random.seed(7)
        source = setup()
        advance(source)
        source[1].mark_trained()
        source[0].eval(); source[1].train()
        source[0].core.train()  # mixed module modes are meaningful
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'joint.pt'
            save(path, source)
            expected_random = (random.random(), np.random.random(), torch.rand(2))
            target = setup()
            self.assertEqual(load(path, target), {'seed': 42, 'epoch': 3})
            actual_random = (random.random(), np.random.random(), torch.rand(2))
            nested_equal(self, expected_random, actual_random)
            for a, b in zip(source[:2], target[:2]):
                nested_equal(self, a.state_dict(), b.state_dict())
                self.assertEqual([m.training for m in a.modules()], [m.training for m in b.modules()])
                for p, q in zip(a.parameters(), b.parameters()):
                    nested_equal(self, p.grad, q.grad)
            nested_equal(self, source[2].state_dict(), target[2].state_dict())
            block = make_synthetic(source[0].config, seed=3, n_units=9, patient_id='synth')
            source[0].eval(); target[0].eval()
            x = torch.tensor([[1., 2., 3.]]).expand(9, -1)
            with torch.no_grad():
                outs = []
                for model, adapter, _ in (source, target):
                    z, _ = adapter.net(x, None)
                    outs.append(model(block, unit_context=adapter.projection(z))['virtual_tissue']['expression'])
                torch.testing.assert_close(*outs, rtol=0, atol=0)
            advance(source); advance(target)
            for a, b in zip(source[:2], target[:2]):
                nested_equal(self, a.state_dict(), b.state_dict())
            nested_equal(self, source[2].state_dict(), target[2].state_dict())

    def test_real_staig_joint_training_and_validation(self):
        from staig.model import STAIGNet
        from dataclasses import replace
        def real(activation='prelu'):
            model, _, _ = setup()
            context = STAIGContext(STAIGNet(3, 4, 4, n_layers=2, activation=activation),
                                   ['a', 'b', 'c'], 'prep-v1', 8, n_neighbors=1)
            optimizer = torch.optim.Adam(list(model.parameters()) + list(context.parameters()), lr=0.001)
            return model, context, optimizer
        source = real()
        block = make_synthetic(source[0].config, seed=4, n_units=9, patient_id='synth')
        ids = [str(i) for i in range(9)]
        x = np.arange(27, dtype=np.float32).reshape(9, 3) / 20
        coords = np.column_stack((np.arange(9), np.arange(9) ** 2)).astype(float)
        block = replace(block, pos=torch.tensor(coords, dtype=torch.float32))
        args = (x, coords, ids, ids, ['a', 'b', 'c'], 'prep-v1', None)
        source[2].zero_grad()
        embedded = source[1].training_context(*args)
        source[0](block, unit_context=embedded)['virtual_tissue']['expression'].square().mean().backward()
        self.assertIsNotNone(source[1].projection.weight.grad)
        source[2].step(); source[1].mark_trained()
        source[0].eval(); source[1].eval()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'joint.pt'; save(path, source)
            restored = real(); load(path, restored)
            with torch.no_grad():
                a = source[0](block, unit_context=source[1].infer(*args))['virtual_tissue']['expression']
                b = restored[0](block, unit_context=restored[1].infer(*args))['virtual_tissue']['expression']
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'contract'):
                load(path, real('relu'))

    def test_reject_contract_mismatch_and_no_mutation(self):
        source = setup(); advance(source)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'joint.pt'; save(path, source)
            for obj, kwargs in ((setup(names=('b', 'a', 'c')), {}),
                                (setup(preprocessing='prep-v2'), {'prep': 'prep-v2'}),
                                (setup(), {'arch': 'different'}), (setup(reverse=True), {})):
                before = copy.deepcopy((obj[0].state_dict(), obj[1].state_dict(), obj[2].state_dict()))
                with self.assertRaisesRegex(ValueError, 'contract'):
                    load(path, obj, **kwargs)
                for a, b in zip(before, (obj[0].state_dict(), obj[1].state_dict(), obj[2].state_dict())):
                    nested_equal(self, a, b)

    def test_no_overwrite_and_source_output_independent(self):
        source = setup(); advance(source)
        with tempfile.TemporaryDirectory() as td:
            first, second = Path(td) / 'source.pt', Path(td) / 'output.pt'
            save(first, source); original = first.read_bytes()
            target = setup(); load(first, target); advance(target); save(second, target)
            self.assertEqual(original, first.read_bytes())
            output = second.read_bytes()
            with self.assertRaises(FileExistsError): save(second, target)
            with self.assertRaises(FileExistsError): save(first, target)
            self.assertEqual(output, second.read_bytes()); self.assertEqual(original, first.read_bytes())
            third = setup(); load(second, third)
            nested_equal(self, target[0].state_dict(), third[0].state_dict())


if __name__ == '__main__':
    unittest.main()
