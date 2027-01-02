import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from methods.tme_jepa.src.artifacts import read_checkpoint
from methods.tme_jepa.src.config import METHOD, recipe
from methods.tme_jepa.src.training import load_for_inference, run_synthetic


class Entry(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cfg = recipe(steps=2, draws=2, width=12)

    def cli(self, *args):
        return subprocess.run([sys.executable, '-B', '-m', 'methods.tme_jepa.scripts.train', *args],
                              cwd=METHOD.parents[1], env={**os.environ, 'TME_LAB_CONFIG': 'not-a-config'},
                              capture_output=True, text=True, timeout=60)

    def test_real_cli_and_refuse_unapproved_data(self):
        out = self.root / 'run'
        args = ['--stage', 'all', '--output', str(out), '--steps', '2']
        for options in ([], ['--synthetic', '--data', '/private'], ['--synthetic', '--stage', '4']):
            self.assertEqual(self.cli(*args, *options).returncode, 2)
            self.assertFalse(out.exists())
        result = self.cli(*args, '--synthetic')
        self.assertEqual(result.returncode, 0, result.stderr)
        stages = json.loads(result.stdout)['stages']
        self.assertEqual([r['stage'] for r in stages], [1, 2, 3])
        self.assertEqual(len(stages[-1]['inner_fits']), 2)
        for i, r in enumerate(stages):
            folder = out / f'stage{i+1}'
            self.assertEqual(json.loads((folder/'receipt.json').read_bytes()), r)
            self.assertEqual(len((folder/'loss.jsonl').read_bytes().splitlines()), 2)
            self.assertEqual(r['purpose'], 'synthetic')
            self.assertTrue(r['readback_verified'] and not r['scored'] and not r['rankable'])
            self.assertGreater(r['parameter_delta_l2'], 0.)
            plan = json.loads((folder/'plan.json').read_bytes())
            self.assertEqual(plan['parent_sha256'], stages[i-1]['checkpoint_sha256'] if i else None)
            models = load_for_inference(folder/'checkpoint.npz', r['checkpoint_sha256'])
            self.assertEqual(len(models), i+1)
            self.assertTrue(all(not p.requires_grad for net in models.values() for p in net.parameters()))

    def test_resume_all_three_matches_continuous_fit_including_optimizer(self):
        parent = None
        rng = torch.random.get_rng_state().clone()
        for stage in (1, 2, 3):
            def run(name, steps, **kw):
                cfg = recipe(steps=steps, draws=2, width=12)
                path = self.root / f'{stage}-{name}'
                row, = run_synthetic(stage, path, cfg, **kw)
                return (path/'checkpoint.npz', row['checkpoint_sha256'])

            short = run('short', 2, parent=parent)
            resumed = read_checkpoint(*run('resumed', 4, resume=short))
            parent = run('straight', 4, parent=parent)
            straight = read_checkpoint(*parent)
            self.assertEqual(resumed['meta']['start_step'], 2)
            for index, tensors in straight['models'].items():
                for name, value in tensors.items():
                    self.assertTrue(torch.equal(value, resumed['models'][index][name]), (stage, index, name))
            for index, tensors in straight['optimizer']['state'].items():
                for name, value in tensors.items():
                    self.assertTrue(torch.equal(value, resumed['optimizer']['state'][index][name]), (stage, index, name))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_refuse_reuse_tampering_mismatched_parent_and_budget(self):
        out = self.root / 'once'
        receipt, = run_synthetic(1, out, self.cfg)
        file = out / 'checkpoint.npz'
        pin = receipt['checkpoint_sha256']
        with self.assertRaises(FileExistsError):
            run_synthetic(1, out, self.cfg)
        for stage, cfg, kwargs in [(3, self.cfg, {'parent': (file, pin)}), (2, self.cfg, {}),
                                   (1, self.cfg, {'resume': (file, pin)}),
                                   (1, recipe(width=12, draws=2, seed=3), {'resume': (file, pin)}),
                                   (2, self.cfg, {'parent': (file, '0'*64)})]:
            with self.assertRaises(ValueError):
                run_synthetic(stage, self.root/'invalid', cfg, **kwargs)
            self.assertFalse((self.root/'invalid').exists())
        with file.open('ab') as stream:
            stream.write(b'tampered')
        with self.assertRaisesRegex(ValueError, 'digest'):
            load_for_inference(file, pin)

    def test_interrupted_run_uses_verified_intermediate_not_as_parent(self):
        out = self.root / 'stop'
        from methods.tme_jepa.src.encoders import StageOne
        original = StageOne.update_teacher

        def interrupt(net, decay):
            if (out/'step-1.json').exists():
                raise RuntimeError('forced interruption')
            original(net, decay)

        with patch.object(StageOne, 'update_teacher', interrupt), self.assertRaisesRegex(RuntimeError, 'forced'):
            run_synthetic(1, out, self.cfg, checkpoint_at=1)
        self.assertFalse((out/'receipt.json').exists())
        sidecar = json.loads((out/'step-1.json').read_bytes())
        source = out/'step-1.npz', sidecar['checkpoint_sha256']
        with self.assertRaisesRegex(ValueError, 'incomplete parent'):
            run_synthetic(2, self.root/'next', self.cfg, parent=source)
        continued, = run_synthetic(1, self.root/'continued', self.cfg, resume=source)
        full, = run_synthetic(1, self.root/'full', self.cfg)
        self.assertEqual(continued['updates'], 1)
        self.assertEqual(continued['final_loss'], full['final_loss'])
        resumed = read_checkpoint(self.root/'continued/checkpoint.npz', continued['checkpoint_sha256'])
        straight = read_checkpoint(self.root/'full/checkpoint.npz', full['checkpoint_sha256'])
        for key, value in straight['models'][1].items():
            self.assertTrue(torch.equal(value, resumed['models'][1][key]), key)

    def test_no_write_to_project_or_symlinks_and_fail_fast(self):
        link = self.root / 'link'
        link.symlink_to(self.root, target_is_directory=True)
        for unsafe in (link/'run', METHOD/'unsafe-output', Path('relative'), self.root/'missing'/'run'):
            with self.assertRaises(ValueError):
                run_synthetic(1, unsafe, self.cfg)
        for change in (dict(steps=0), dict(batch_size=True), dict(mask_fraction=1.),
                       dict(learning_rate=float('nan')), dict(training_authorized=True)):
            with self.assertRaises(ValueError):
                recipe(**change)
        out = self.root / 'bad'
        with patch('methods.tme_jepa.src.training.fit_static', side_effect=ValueError('broken fixture')):
            with self.assertRaisesRegex(ValueError, 'broken'):
                run_synthetic('all', out, self.cfg)
        self.assertTrue((out/'stage1/failure.json').exists())
        self.assertFalse((out/'stage1/receipt.json').exists() or (out/'stage2').exists())
