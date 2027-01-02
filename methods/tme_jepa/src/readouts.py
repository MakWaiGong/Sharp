"""Stage III: four separate binary heads. OOF features are constructed here, never imported."""
import torch
from torch import nn
from torch.nn import functional as F

from .config import VARIANTS
from .inputs import require
from .forecasting import fit_forecast
from .optimization import optimize, seeded


def check_folds(train_ids, folds, pretraining_ids):
    flat = [k for group in folds for k in group]
    require(len(folds) >= 2 and all(folds) and len(flat) == len(train_ids) == len(set(train_ids))
            and set(flat) == set(train_ids) and not set(pretraining_ids).intersection(train_ids),
            'invalid inner holdouts or overlapping pretraining')


def summarize(sample, n_types):
    """Generic per-draw summaries, not protocol-specific J, D, F or Q."""
    fractions = F.one_hot(sample.types, n_types).float().mean(0)
    return torch.cat((sample.markers.new_tensor([len(sample.types)]).log1p(), fractions,
                      sample.markers.mean(0), sample.xy_um.std(0, unbiased=False) / 100))


@torch.no_grad()
def features(encoder, forecast, baseline, *, draws, seed):
    z0 = encoder(baseline.field).mean(0)
    static = torch.cat((z0, baseline.plan.vector(forecast.treatment_width)))
    dist = forecast(encoder, baseline)
    samples = forecast.sample(dist, baseline.plan.window_um, draws=draws, seed=seed)
    phenotype = torch.stack([summarize(s, forecast.n_types) for s in samples]).mean(0)
    delta = dist.state - z0
    return {'static_baseline': static, 'predicted_state': torch.cat((static, delta)),
            'predicted_phenotypes': torch.cat((static, phenotype)), 'combined': torch.cat((static, delta, phenotype))}


def cross_fit(encoder, factory, baselines, targets, train_ids, folds, pretraining_ids, cfg, *, draws=None):
    """Fit fresh forecasters on each complement. Never initialize from the full-cohort fit."""
    check_folds(train_ids, folds, pretraining_ids)
    require(baselines.keys() == targets.keys() == set(train_ids), 'unexpected patient inventory')
    rows, audit = {}, []
    for number, held in enumerate(folds):
        fit = tuple(k for k in train_ids if k not in held)
        net = seeded(factory, cfg.seed + number + 1)
        history, _ = fit_forecast(net, encoder, {k: baselines[k] for k in fit},
                                  {k: targets[k] for k in fit}, fit, cfg)
        for i, k in enumerate(held):
            require(baselines[k].field.first.scope.patient == k, 'miskeyed baseline')
            rows[k] = features(encoder, net, baselines[k], draws=cfg.draws if draws is None else draws,
                               seed=cfg.seed + i + 1000)
        audit.append(dict(inner=number, n_fit=len(fit), n_held=len(held), updates=len(history)))
    return rows, audit


class Readouts(nn.Module):
    def __init__(self, widths):
        super().__init__()
        require(set(widths) == set(VARIANTS), 'missing readout')
        self.heads = nn.ModuleDict({name: nn.Linear(widths[name], 1) for name in VARIANTS})

    def forward(self, inputs):
        return {name: head(inputs[name]).squeeze(-1) for name, head in self.heads.items()}


def fit_readouts(net, rows, labels, train_ids, cfg, **options):
    require(set(train_ids) == rows.keys() == labels.keys() and len(train_ids) == len(rows)
            and all(type(v) is int and v in (0, 1) for v in labels.values()) and set(labels.values()) == {0, 1},
            'incomplete training set or binary endpoint')
    x = {v: torch.stack([rows[k][v] for k in train_ids]).detach() for v in VARIANTS}
    y = torch.tensor([labels[k] for k in train_ids], dtype=torch.float32)

    def losses(indices, generator):
        logits = net({name: values[indices] for name, values in x.items()})
        return {name: F.binary_cross_entropy_with_logits(pred, y[indices]) for name, pred in logits.items()}

    return optimize(net, cfg, len(train_ids), losses, **options)
