from dataclasses import replace
import unittest

import torch

from methods.tme_jepa.src.config import VARIANTS, check_design, recipe
from methods.tme_jepa.src.encoders import TissueEncoder
from methods.tme_jepa.src.forecasting import Forecast, fit_forecast
from methods.tme_jepa.src.optimization import seeded
from methods.tme_jepa.src.readouts import Readouts, cross_fit, features, fit_readouts
from methods.tme_jepa.src.synthetic import AXES, INNER, PRETRAIN, TRAIN, example, paired_fields


class Longitudinal(unittest.TestCase):
    def setUp(self):
        self.cfg = recipe(steps=2, draws=3, batch_size=8)
        self.encoder = seeded(lambda: TissueEncoder(AXES, self.cfg.width, radius_um=30), 1).requires_grad_(False)
        self.factory = lambda: Forecast(self.cfg, 2, AXES['spatial_protein'], 2)
        self.net = seeded(self.factory, 2)
        self.base, self.future = paired_fields()

    def test_forecast_updates_without_changing_static_or_reading_followup(self):
        check_design(2)
        before = {k: p.clone() for k, p in self.encoder.named_parameters()}
        initial = {k: p.clone() for k, p in self.net.named_parameters()}
        history, _ = fit_forecast(self.net, self.encoder, self.base, self.future, TRAIN, self.cfg)
        self.assertEqual(len(history), 2)
        self.assertTrue(all(torch.equal(before[k], p) for k, p in self.encoder.named_parameters()))
        for k, p in self.net.named_parameters():
            self.assertFalse(torch.equal(initial[k], p), k)
        new = example('unseen', 30)
        d = self.net(self.encoder, new)
        for forbidden in ('observed_followup_area', 'followup_cell_count', 'followup_coordinates',
                          'residual_disease', 'outcome', 'predictions'):
            with self.assertRaises(TypeError):
                self.net(self.encoder, new, **{forbidden: 1})
        with self.assertRaisesRegex(ValueError, 'phase'):
            self.net(self.encoder, replace(new, field=self.future[TRAIN[0]].field))
        draws = self.net.sample(d, new.plan.window_um, draws=10, seed=12)
        self.assertGreater(len({len(x.types) for x in draws}), 1)
        for s in draws:
            self.assertEqual(s.xy_um.shape, (len(s.types), 2))
            self.assertEqual(s.markers.shape, (len(s.types), 4))
            self.assertTrue(((s.xy_um > 0) & (s.xy_um < new.plan.window_um)).all())

    def test_followup_is_an_unordered_set_not_cell_tracking(self):
        base, future = self.base[TRAIN[0]], self.future[TRAIN[0]]
        f = future.field
        p = f.first
        rev = replace(p, ids=p.ids[::-1], values=p.values.flip(0), measured=p.measured.flip(0))
        field = replace(f, panels={'spatial_protein': rev}, xy=f.xy.flip(0))
        alt = replace(future, field=field, types=future.types.flip(0))
        a, b = (self.net.loss(self.encoder, base, x) for x in (future, alt))
        for k in a:
            torch.testing.assert_close(a[k], b[k])
        # Same marginals, broken joint attributes.
        c = self.net.loss(self.encoder, base, replace(future, field=replace(f, xy=f.xy.flip(0))))
        self.assertNotAlmostEqual(a['joint'].item(), c['joint'].item(), places=6)
        for invalid in (self.future[TRAIN[1]], replace(future, day=16)):
            with self.assertRaisesRegex(ValueError, 'unmatched'):
                self.net.loss(self.encoder, base, invalid)
        with self.assertRaisesRegex(ValueError, 'membership'):
            fit_forecast(self.net, self.encoder, self.base, self.future, TRAIN[:-1], self.cfg)
        before = self.net.count.weight.clone()
        wrong = {**self.future, TRAIN[-1]: replace(self.future[TRAIN[-1]], day=15)}
        with self.assertRaisesRegex(ValueError, 'window'):
            fit_forecast(self.net, self.encoder, self.base, wrong, TRAIN, recipe(batch_size=1, steps=1))
        self.assertTrue(torch.equal(self.net.count.weight, before))

    def test_oof_prediction_is_invariant_to_held_target_changes(self):
        check_design(3)
        def run(targets, folds=INNER, pre=PRETRAIN):
            return cross_fit(self.encoder, self.factory, self.base, targets, TRAIN, folds, pre, self.cfg)

        rows, audit = run(self.future)
        self.assertEqual(len(rows), 8)
        self.assertEqual([r['n_fit'] for r in audit], [4, 4])
        altered = {k: replace(t, types=1-t.types) if k in INNER[0] else t for k,t in self.future.items()}
        changed, _ = run(altered)
        for k in INNER[0]:
            self.assertTrue(torch.equal(rows[k]['combined'], changed[k]['combined']))
        self.assertTrue(any(not torch.equal(rows[k]['combined'], changed[k]['combined']) for k in INNER[1]))
        for folds, pre in ((INNER, TRAIN), ((TRAIN[:5], TRAIN[4:]), PRETRAIN), ((TRAIN[:3], TRAIN[4:]), PRETRAIN)):
            with self.assertRaisesRegex(ValueError, 'holdouts'):
                run(self.future, folds, pre)
        net = seeded(lambda: Readouts({k: len(v) for k, v in rows[TRAIN[0]].items()}), 3)
        before = {k: head.weight.clone() for k, head in net.heads.items()}
        labels = {k: i % 2 for i, k in enumerate(TRAIN)}
        h, _ = fit_readouts(net, rows, labels, TRAIN, self.cfg)
        self.assertEqual(len(h), 2)
        for k in VARIANTS:
            self.assertFalse(torch.equal(before[k], net.heads[k].weight))
        with self.assertRaisesRegex(ValueError, 'endpoint'):
            fit_readouts(net, rows, {**labels, 'unknown': 1}, TRAIN, self.cfg)
        x = features(self.encoder, self.net, example('new', 40), draws=3, seed=1)
        self.assertEqual(set(net(x)), set(VARIANTS))
