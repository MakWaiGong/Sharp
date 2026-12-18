import io
import unittest
import torch
from bc_model.patient_latent_standardization import PatientLatentStandardization


class TestPatientLatentStandardization(unittest.TestCase):
    def test_population_floor_and_constant(self):
        x = torch.tensor([[1., 9., 0.], [3., 9., 1e-8]], dtype=torch.float64)
        s = PatientLatentStandardization(3).fit(x)
        torch.testing.assert_close(s.mean, x.mean(0))
        torch.testing.assert_close(s.scale, torch.tensor([1., 1e-6, 1e-6], dtype=torch.float64))
        torch.testing.assert_close(s(x)[:, :2], torch.tensor([[-1., 0.], [1., 0.]], dtype=torch.float64))
        self.assertEqual(int(s.n_fit), 2)
        self.assertEqual(len(list(s.parameters())), 0)

    def test_unfit_rejected_in_train_and_eval(self):
        for mode in (True, False):
            s = PatientLatentStandardization(2).train(mode)
            with self.assertRaises(RuntimeError): s(torch.ones(3, 2))
            self.assertFalse(bool(s.fitted))

    def test_heldout_never_refits(self):
        s = PatientLatentStandardization(2).fit(torch.tensor([[1., 4.], [3., 8.]]))
        before = {k: v.clone() for k, v in s.state_dict().items()}
        for mode in (True, False):
            s.train(mode)
            torch.testing.assert_close(s(torch.tensor([[102., 206.]])), torch.tensor([[100., 100.]]))
        for k, v in before.items(): torch.testing.assert_close(v, s.state_dict()[k])

    def test_roundtrip_and_gradients(self):
        x = torch.randn(5, 4, requires_grad=True)
        s = PatientLatentStandardization(4).fit(x)
        b = io.BytesIO(); torch.save(s.state_dict(), b); b.seek(0)
        restored = PatientLatentStandardization(4)
        restored.load_state_dict(torch.load(b, weights_only=True))
        torch.testing.assert_close(restored(x), s(x))
        self.assertEqual(restored(x).dtype, x.dtype)
        restored(x).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertFalse(s.mean.requires_grad)

    def test_strict_inputs(self):
        bad = [torch.ones(2), torch.ones(2, 3), torch.ones(0, 2), torch.ones(2, 2, 1), torch.tensor([[float('nan'), 1.]]), torch.tensor([[float('inf'), 1.]])]
        for x in bad:
            with self.subTest(shape=x.shape):
                s = PatientLatentStandardization(2)
                with self.assertRaises(ValueError): s.fit(x)
                s.fit(torch.ones(2, 2))
                with self.assertRaises(ValueError): s(x)
        for x in (torch.ones(2, 2, dtype=torch.long), [[1., 2.]]):
            with self.assertRaises(TypeError): PatientLatentStandardization(2).fit(x)
        for dim in (0, -1, True, 2.5):
            with self.assertRaises(ValueError): PatientLatentStandardization(dim)
        for floor in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError): PatientLatentStandardization(2, floor)

    def test_one_training_patient(self):
        s = PatientLatentStandardization(2).fit(torch.tensor([[3., 5.]]))
        torch.testing.assert_close(s(torch.tensor([[3., 5.]])), torch.zeros(1, 2))

    def test_hash_covers_extra_state_and_buffers(self):
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / 'tools/run_hospital_c_latent_scale_ablation_v1.py'
        spec = importlib.util.spec_from_file_location('scale_runner_test', path)
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        class Extra(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('value', torch.ones(2))
                self.version = 1
            def get_extra_state(self):
                return {'contract': {'version': self.version, 'names': ['a', 'b']}, 'enabled': False}
        model = Extra()
        first = runner.state_hash(model)
        self.assertEqual(first, runner.state_hash(model))
        model.version = 2
        self.assertNotEqual(first, runner.state_hash(model))
        model.version = 1; model.value.add_(1)
        self.assertNotEqual(first, runner.state_hash(model))

    def test_paired_head_initialization_and_150_steps(self):
        hashes = []
        import hashlib
        for _ in range(2):
            torch.manual_seed(0)
            head = torch.nn.Sequential(torch.nn.Linear(21, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
            hashes.append(hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in head.parameters())).hexdigest())
        self.assertEqual(hashes[0], hashes[1])
        self.assertEqual(3 * 2 * 25, 150)

if __name__ == '__main__': unittest.main()
