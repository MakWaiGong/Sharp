"""Stage II: conditional marked point sets, not cell tracking or a registered spatial grid."""
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .inputs import Baseline, Followup, require
from .optimization import mean_losses, optimize


class Distribution(NamedTuple):
    state: Tensor
    count_logits: Tensor
    mixture_logits: Tensor
    type_logits: Tensor
    position: Tensor
    markers: Tensor


class Sample(NamedTuple):
    xy_um: Tensor
    types: Tensor
    markers: Tensor


class Forecast(nn.Module):
    """Each cell uses one shared component for its position, type and measured markers."""
    def __init__(self, cfg, treatment_width, markers, n_types):
        super().__init__()
        self.treatment_width, self.n_types = treatment_width, n_types
        self.markers, self.mixtures = markers, cfg.mixtures
        self.transition = nn.Sequential(nn.Linear(cfg.width + treatment_width + 3, cfg.width),
                                        nn.GELU(), nn.Linear(cfg.width, cfg.width))
        # Positive counts only: this model targets a nonempty measured sampling window.
        self.count = nn.Linear(cfg.width, cfg.max_cells)
        self.components = nn.Linear(cfg.width, cfg.mixtures * (3 + n_types + len(markers)))

    def forward(self, encoder, baseline: Baseline):
        require(type(baseline) is Baseline, 'expected baseline only')
        plan = baseline.plan.vector(self.treatment_width)
        z0 = encoder(baseline.field).mean(0)
        z1 = z0 + self.transition(torch.cat((z0, plan)))
        parts = self.components(z1).reshape(self.mixtures, -1)
        logits, types, xy, markers = parts.split((1, self.n_types, 2, len(self.markers)), dim=1)
        return Distribution(z1, self.count(z1), logits.squeeze(1), types, xy.sigmoid(), markers)

    def validate_pair(self, encoder, baseline, target: Followup):
        require(type(baseline) is Baseline and type(target) is Followup, 'expected a baseline and a measured target')
        baseline.field.check(encoder.axes)
        baseline.plan.vector(self.treatment_width)
        target.field.check(encoder.axes, phase='early_on_treatment')
        base, follow = baseline.field.first.scope, target.field.first.scope
        require((base.patient, base.lesion) == (follow.patient, follow.lesion)
                and base.specimen != follow.specimen and type(target.day) is int and baseline.plan.day == target.day,
                'unmatched patient, lesion, specimen or window')
        require(set(target.field.panels) == {'spatial_protein'} and follow.level == 'cell',
                'expected measured cell target panel')
        panel = target.field.first
        n = len(panel.ids)
        require(panel.features == self.markers and n <= self.count.out_features, 'target axis or count outside support')
        require(target.types.dtype == torch.long and target.types.shape == (n,)
                and ((target.types >= 0) & (target.types < self.n_types)).all(), 'invalid measured types')
        xy = target.field.xy / baseline.plan.window_um
        require(((xy > 0) & (xy < 1)).all(), 'target outside planned open window')
        return xy

    def loss(self, encoder, baseline, target: Followup):
        """Targets enter the loss only. Joint log likelihood is invariant to target row order."""
        xy = self.validate_pair(encoder, baseline, target)
        d = self(encoder, baseline)
        with torch.no_grad():
            state = encoder(target.field, phase='early_on_treatment').mean(0)
        panel = target.field.first
        # Beta coordinates in the planned frame; fixed variance Gaussian markers.
        xy_dist = self._positions(d)
        xy_ll = xy_dist.log_prob(xy[:, None, :]).sum(-1)
        type_ll = d.type_logits.log_softmax(-1)[:, target.types].T
        value = torch.where(panel.measured, panel.values, 0.)
        marker_ll = torch.distributions.Normal(d.markers, .5).log_prob(value[:, None, :])
        marker_ll = torch.where(panel.measured[:, None, :], marker_ll, 0.).sum(-1)
        joint = d.mixture_logits.log_softmax(0) + xy_ll + type_ll + marker_ll
        return dict(state=F.mse_loss(d.state, state), count=-d.count_logits.log_softmax(0)[len(panel.ids)-1],
                    joint=-torch.logsumexp(joint, dim=1).mean())

    @staticmethod
    def _positions(d):
        return torch.distributions.Beta(1. + 8. * d.position, 1. + 8. * (1. - d.position))

    @torch.no_grad()
    def sample(self, d, window_um, *, draws, seed):
        # Use an isolated stream; do not consume the optimization/masking RNG.
        require(type(draws) is int and draws > 0, 'invalid draw count')
        results = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            sizes = torch.distributions.Categorical(logits=d.count_logits).sample((draws,)) + 1
            positions = self._positions(d)
            for n in sizes.tolist():
                k = torch.distributions.Categorical(logits=d.mixture_logits).sample((n,))
                types = torch.distributions.Categorical(logits=d.type_logits[k]).sample()
                xy = torch.distributions.Beta(positions.concentration1[k], positions.concentration0[k]).sample()
                results.append(Sample(xy * window_um, types, torch.normal(d.markers[k], .5)))
        return results


def fit_forecast(net, encoder, baselines, targets, train_ids, cfg, **options):
    require(not any(p.requires_grad for p in encoder.parameters()), 'freeze the reference encoder')
    require(train_ids and len(set(train_ids)) == len(train_ids) and baselines.keys() == targets.keys() == set(train_ids),
            'paired training membership mismatch')
    for key in train_ids:
        require(baselines[key].field.first.scope.patient == key == targets[key].field.first.scope.patient,
                'miskeyed patient')
        net.validate_pair(encoder, baselines[key], targets[key])

    def losses(indices, generator):
        return mean_losses([net.loss(encoder, baselines[train_ids[i]], targets[train_ids[i]]) for i in indices])

    return optimize(net, cfg, len(train_ids), losses, **options)
