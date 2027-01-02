"""Stage I. Mask before any spatial mixing. One encoder per modality, not per platform."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .config import MODALITIES
from .inputs import Field, keys, require


class TissueEncoder(nn.Module):
    def __init__(self, axes, width, *, radius_um):
        super().__init__()
        self.axes, self.width = dict(axes), width
        require(self.axes and self.axes.keys() <= set(MODALITIES) and all(keys(names) for names in self.axes.values()),
                'invalid feature dictionary')
        self.panels = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(2 * len(names), width), nn.GELU(), nn.Linear(width, width))
            for name, names in self.axes.items()})
        self.register_buffer('radius_um', torch.tensor(float(radius_um)))
        require(torch.isfinite(self.radius_um) and self.radius_um > 0, 'invalid distance scale')
        self.shared = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))

    def forward(self, field: Field, hidden=None, *, phase='baseline'):
        field.check(self.axes, phase)
        if hidden is not None:
            require(hidden.keys() == field.panels.keys(), 'mask modalities mismatch')
        tokens, present = [], []
        for name, panel in field.panels.items():
            visible = panel.measured
            if hidden is not None:
                h = hidden[name]
                require(h.dtype == torch.bool and h.shape == visible.shape and not (h & ~visible).any(),
                        'only measured features can be hidden')
                visible = visible & ~h
            x = torch.where(visible, panel.values, 0.)
            token = self.panels[name](torch.cat((x, visible.float()), dim=1))
            valid = visible.any(1, keepdim=True)
            tokens.append(torch.where(valid, token, 0.))
            present.append(valid)
        count = torch.stack(present).sum(0)
        require((count > 0).all(), 'no visible context')
        z = torch.stack(tokens).sum(0) / count
        neighborhood = torch.zeros_like(z)
        if field.xy is not None and len(z) > 1:
            # Absolute scale, not normalized by the field mean or by a single neighbor's weight.
            # Chunk the distance calculation; no edges across patient, specimen or field.
            start = 0
            for xy in field.xy.split(256):
                distance = torch.cdist(xy, field.xy, compute_mode='donot_use_mm_for_euclid_dist')
                weights = torch.exp(-distance / self.radius_um)
                weights[:, start:start + len(xy)].fill_diagonal_(0.)
                neighborhood[start:start + len(xy)] = weights @ z / (1 + weights.sum(1, keepdim=True))
                start += len(xy)
        return self.shared(torch.cat((z, neighborhood), dim=1))


def sample_mask(field, fraction, generator):
    """Keep at least one observed feature per row. Singletons serve as context only."""
    require(0 < fraction < 1, 'invalid mask fraction')
    panels = list(field.panels.values())
    measured = torch.cat([p.measured for p in panels], dim=1)
    counts = measured.sum(1, keepdim=True)
    size = (counts * fraction).round().long().clamp_min(1).minimum(counts - 1)
    require((size > 0).any(), 'field has no maskable measurements')
    scores = torch.rand(measured.shape, device=measured.device, generator=generator)
    ranks = scores.masked_fill(~measured, 2.).argsort(1).argsort(1)
    hidden = (ranks < size).split([len(p.features) for p in panels], dim=1)
    return dict(zip(field.panels, hidden, strict=True))


class StageOne(nn.Module):
    def __init__(self, axes, width, radius_um):
        super().__init__()
        self.online = TissueEncoder(axes, width, radius_um=radius_um)
        self.teacher = deepcopy(self.online).requires_grad_(False)
        self.mask_queries = nn.ModuleDict({k: nn.Linear(len(v), width, bias=False) for k, v in axes.items()})
        self.predictor = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.decoders = nn.ModuleDict({k: nn.Linear(width, len(v)) for k, v in axes.items()})

    def loss(self, field, cfg, generator, *, phase='baseline'):
        field.check(self.online.axes, phase)
        hidden = sample_mask(field, cfg.mask_fraction, generator)
        context = self.online(field, hidden, phase=phase)
        with torch.no_grad():
            target = self.teacher(field, phase=phase)
        # Only deliberately hidden positions generate a prediction query; missing entries do not.
        query = sum(self.mask_queries[k](mask.float()) for k, mask in hidden.items())
        predicted = context + self.predictor(context + query)
        masked = torch.cat(list(hidden.values()), dim=1).any(1)
        latent = F.mse_loss(predicted[masked], target[masked])
        errors = []
        for name, h in hidden.items():
            if h.any():
                errors.append(self.decoders[name](predicted)[h] - field.panels[name].values[h])
        reconstruction = torch.cat(errors).square().mean()
        return {'latent': latent, 'reconstruction': cfg.reconstruction_weight * reconstruction}

    @torch.no_grad()
    def update_teacher(self, decay):
        for target, source in zip(self.teacher.parameters(), self.online.parameters(), strict=True):
            target.lerp_(source, 1. - decay)
