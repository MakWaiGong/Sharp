from dataclasses import replace
import unittest

import torch

from methods.tme_jepa.src.config import check_design, recipe
from methods.tme_jepa.src.encoders import StageOne, sample_mask
from methods.tme_jepa.src.inputs import Field, Panel, Scope
from methods.tme_jepa.src.optimization import fit_static, seeded
from methods.tme_jepa.src.synthetic import AXES, auxiliary, example


class Static(unittest.TestCase):
    def setUp(self):
        self.cfg = recipe(steps=3, batch_size=8)
        self.net = seeded(lambda: StageOne(AXES, self.cfg.width, self.cfg.radius_um), 17)
        self.field = example('p1', 1).field

    def test_no_hidden_or_unmeasured_leak_via_neighbors(self):
        f = self.field
        hidden = sample_mask(f, .5, torch.Generator().manual_seed(17))
        changed = {}
        for name, p in f.panels.items():
            self.assertFalse((hidden[name] & ~p.measured).any())
            changed[name] = replace(p, values=p.values.masked_fill(hidden[name] | ~p.measured, 10000.))
        z = self.net.online(f, hidden)
        self.assertTrue(torch.equal(z, self.net.online(replace(f, panels=changed), hidden)))
        self.assertFalse(torch.equal(self.net.teacher(f), self.net.teacher(replace(f, panels=changed))))
        clean = {k: replace(p, values=p.values.nan_to_num()) for k, p in f.panels.items()}
        self.assertTrue(torch.equal(self.net.online(f), self.net.online(replace(f, panels=clean))))
        full = {k: replace(p, measured=torch.ones_like(p.measured)) for k, p in clean.items()}
        self.assertFalse(torch.equal(self.net.online(f), self.net.online(replace(f, panels=full))))

    def test_absolute_distance_reverses_near_far_and_feature_identity(self):
        # Two disjoint two-cell fields. Each center has exactly one possible neighbor in both scenarios.
        def pair(marker, distance):
            x = torch.tensor([[0., 1., 0., 0.], [marker, 0., 1., 0.]])
            p = Panel(Scope('p', 'l', 's', 'f', 'cell', 'baseline'), ('a', 'b'), AXES['spatial_protein'],
                      x, torch.ones_like(x, dtype=torch.bool))
            return Field({'spatial_protein': p}, torch.tensor([[0., 0.], [distance, 0.]]), 'um')

        enc = self.net.online
        near, far = pair(1., 5.), pair(1., 80.)
        self.assertFalse(torch.allclose(enc(near)[0], enc(far)[0]))
        first = enc(near)[0] + enc(pair(0., 80.))[0]
        second = enc(far)[0] + enc(pair(0., 5.))[0]
        self.assertFalse(torch.allclose(first, second))
        p = near.first
        swapped = replace(p, values=p.values[:, [1, 0, 2, 3]])
        self.assertFalse(torch.allclose(enc(near), enc(replace(near, panels={'spatial_protein': swapped}))))
        with self.assertRaisesRegex(ValueError, 'feature order'):
            enc(replace(near, panels={'spatial_protein': replace(p, features=p.features[::-1])}))
        with self.assertRaisesRegex(ValueError, 'um'):
            enc(replace(near, length_unit='pixel'))

    def test_pairing_and_phase(self):
        enc, f = self.net.online, self.field
        with self.assertRaisesRegex(ValueError, 'unverified'):
            enc(replace(f, correspondence_verified=False))
        p = f.panels['image']
        for other in (replace(p, scope=replace(p.scope, specimen='other')), replace(p, ids=p.ids[::-1])):
            with self.assertRaisesRegex(ValueError, 'unmatched'):
                enc(replace(f, panels={**f.panels, 'image': other}))
        with self.assertRaisesRegex(ValueError, 'phase'):
            enc(example('p1', 1, future=True).field)
        with self.assertRaisesRegex(ValueError, 'membership'):
            fit_static(self.net, [f], ['p2'], self.cfg)

    def test_five_encoders_update_and_teacher_is_detached(self):
        check_design(1)
        before = {k: v.clone() for k, v in self.net.state_dict().items()}
        fields = [self.field, auxiliary('p1', 2, 'bulk_rna'), auxiliary('p1', 3, 'single_cell')]
        history, _ = fit_static(self.net, fields, ['p1'], self.cfg)
        self.assertEqual(len(history), 3)
        for name in AXES:
            key = 'online.panels.' + name + '.0.weight'
            self.assertFalse(torch.equal(before[key], self.net.state_dict()[key]), name)
        self.assertFalse(torch.equal(before['teacher.shared.0.weight'], self.net.teacher.shared[0].weight))
        self.assertTrue(all(p.grad is None for p in self.net.teacher.parameters()))
        self.assertTrue(all(r['grad_norm'] > 0 and r['reconstruction'] > 0 for r in history))

    def test_absent_modality_no_supervision_and_no_invalid_targets(self):
        f = example('p2', 3).field
        fit_static(self.net, [f], ['p2'], self.cfg)
        self.assertIsNone(self.net.decoders['bulk_rna'].weight.grad)
        self.assertIsNone(self.net.online.panels['image'][0].weight.grad)
        p = f.first
        one = torch.zeros_like(p.measured)
        one[:, 0] = True
        with self.assertRaisesRegex(ValueError, 'maskable'):
            self.net.loss(replace(f, panels={'spatial_protein': replace(p, measured=one)}),
                          self.cfg, torch.Generator())
