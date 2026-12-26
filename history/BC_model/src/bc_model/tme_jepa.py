"""TME-JEPA v0.2. No EMA, stop-gradient or cross-sample normalization.

Input dictionaries carry co-registered units at ONE scale only. Do not mix
unpaired cells. Pairing, legal acquisition times and fold membership must be
checked by the dataset adapter before any tensor reaches this module.
"""
from __future__ import annotations

from typing import NamedTuple
import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .basic_input import masked_view


class State(NamedTuple):
    shared: Tensor
    private: Tensor


class SIGReg(nn.Module):
    """Projected empirical characteristic-function penalty on observed codes.

    Last axes are independent examples and latent dimensions respectively.
    Leading dimensions are separate strata (not independent examples).
    """
    def __init__(self, projections=128, knots=17):
        super().__init__()
        if projections < 1 or knots < 2:
            raise ValueError('invalid quadrature')
        self.projections = projections
        t = torch.linspace(0., 3., knots)
        self.register_buffer('t', t)
        self.register_buffer('normal', torch.exp(-0.5 * t.square()))
        w = torch.full_like(t, 6. / (knots - 1))
        w[0] *= .5
        w[-1] *= .5
        self.register_buffer('weight', w * self.normal)

    def forward(self, z: Tensor, *, generator=None):
        if z.ndim < 2 or z.shape[-2] < 2 or not z.shape[-1] or not z.is_floating_point():
            raise ValueError('SIGReg needs at least two observed examples')
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            a = torch.randn(z.size(-1), self.projections, device=z.device, generator=generator)
            arg = (z @ F.normalize(a, dim=0)).unsqueeze(-1) * self.t
            err = (arg.cos().mean(-3) - self.normal).square() + arg.sin().mean(-3).square()
            return z.size(-2) * (err @ self.weight).mean()


class Panel(nn.Module):
    """A fixed, ordered assay dictionary; absent != measured zero."""
    def __init__(self, width: int, d: int):
        super().__init__()
        self.width = width
        self.trunk = nn.Sequential(nn.Linear(2*width, 2*d), nn.LayerNorm(2*d), nn.GELU(),
                                   nn.Linear(2*d, 2*d), nn.LayerNorm(2*d), nn.GELU())
        self.semantic = nn.Linear(2*d, d)
        self.private = nn.Linear(2*d, d)

    def forward(self, x, visible):
        if x.shape != visible.shape or x.shape[-1] != self.width or visible.dtype != torch.bool:
            raise ValueError('assay or mask mismatch')
        v = torch.where(visible, x, 0.)
        h = self.trunk(torch.cat((v, visible.to(x.dtype)), -1))
        return State(self.semantic(h), self.private(h))


class ImageCrop(nn.Module):
    """Aligned instance crop encoder, not a segmentation model."""
    def __init__(self, channels, d):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2*channels, d, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1), nn.GELU())
        self.proj = nn.Linear(d, 2*d)

    def forward(self, x, visible, instance):
        if x.ndim != 4 or visible.shape != x.shape or instance.shape != x[:, :1].shape:
            raise ValueError('image [batch,channel,H,W], instance [batch,1,H,W] required')
        if visible.dtype != torch.bool or instance.dtype != torch.bool or not (visible & instance).flatten(1).any(1).all():
            raise ValueError('unmeasured instance')
        h = self.conv(torch.cat((torch.where(visible, x, 0.), visible.to(x.dtype)), 1))
        h = (h*instance).sum((2,3)) / instance.sum((2,3))
        return State(*self.proj(h).chunk(2, -1))


class SlotPool(nn.Module):
    """K queries over visible keys. Never normalize an empty row."""
    def __init__(self, d, slots=2):
        super().__init__()
        self.query = nn.Parameter(torch.randn(slots, d) / math.sqrt(d))
        self.key, self.value = nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d*slots, d)

    def forward(self, x, valid=None):
        if x.ndim != 3 or x.size(1) == 0:
            raise ValueError('expected nonempty [B,S,D]')
        if valid is not None:
            if valid.dtype != torch.bool or valid.shape != x.shape[:-1] or not valid.any(-1).all():
                raise ValueError('no visible token for at least one unit')
            x = torch.where(valid[..., None], x, 0.)
        logits = self.key(x) @ self.query.T / math.sqrt(x.shape[-1])
        if valid is not None:
            logits = logits.masked_fill(~valid[..., None], -torch.inf)
        pool = logits.softmax(1).transpose(1,2) @ self.value(x)
        return self.out(pool.flatten(1))


class Predictor(nn.Module):
    """One target query at a time, jointly differentiable source and target."""
    def __init__(self, d, modalities, condition_dim):
        super().__init__()
        self.queries = nn.ParameterDict({k: nn.Parameter(torch.randn(d)/math.sqrt(d))
                                         for k in ('masked','cross','future')})
        self.target = nn.ParameterDict({k: nn.Parameter(torch.randn(d)/math.sqrt(d)) for k in modalities})
        self.condition = nn.Linear(condition_dim, 2*d) if condition_dim else None
        if self.condition is not None:
            nn.init.zeros_(self.condition.weight)
            nn.init.zeros_(self.condition.bias)
        self.block = nn.Sequential(nn.Linear(2*d, 2*d), nn.GELU(), nn.Linear(2*d, d))
        self.out = nn.ModuleDict({k: nn.Linear(d, d) for k in modalities})
        self.norm = nn.LayerNorm(d)

    def forward(self, context, kind, target, condition=None):
        q = self.queries[kind] + self.target[target]
        x = self.norm(context)
        if kind == 'future':
            if self.condition is None or condition is None or condition.shape != (len(x), self.condition.in_features):
                raise ValueError('known plan/window required for conditional future query')
            if not torch.isfinite(condition).all():
                raise ValueError('nonfinite plan')
            scale, shift = self.condition(condition).chunk(2, -1)
            x = x*(1+scale) + shift
        elif condition is not None:
            raise ValueError('static query cannot read a treatment')
        delta = self.out[target](self.block(torch.cat((x, q.expand_as(x)), -1)))
        return delta if kind == 'cross' else context + delta


class TMEJEPA(nn.Module):
    """Aligned panel inputs, missingness-aware fixed query fusion and local geometry.

    `local` expects centers and (optionally) complete within-field graph rows;
    the caller supplies edges computed BEFORE sampling training centers.
    `fuse` does not use a missing or generated modality as observed evidence.
    """
    def __init__(self, widths: dict[str, int], *, d=32, classes=7, condition_dim=0,
                 projections=128, image_channels=0):
        super().__init__()
        if not widths or not all(n>0 for n in widths.values()) or d<2 or 'image' in widths:
            raise ValueError('positive ordered panel widths required')
        self.d = d
        self.panels = nn.ModuleDict({k: Panel(w, d) for k,w in widths.items()})
        self.image = ImageCrop(image_channels,d) if image_channels else None
        self.modalities = tuple(widths) + (('image',) if image_channels else ())
        self.id_embed = nn.ParameterDict({k: nn.Parameter(torch.randn(d)/math.sqrt(d)) for k in self.modalities})
        self.local_pool, self.scale_pool, self.fusion = (SlotPool(d) for _ in range(3))
        self.mix = nn.Sequential(nn.Linear(2*d,d), nn.GELU(), nn.Linear(d,d))
        self.predictor = Predictor(d,self.modalities,condition_dim)
        self.sigreg = SIGReg(projections)
        self.decoder = nn.ModuleDict({k: nn.Linear(d,w) for k,w in widths.items()})
        self.classifier = nn.Sequential(nn.Linear(3*d,2*d), nn.LayerNorm(2*d), nn.GELU(), nn.Linear(2*d,classes))

    def fuse(self, observed: dict[str,State], present: dict[str,Tensor], *, required=()):
        if not observed or observed.keys()!=present.keys() or not set(observed)<=set(self.modalities):
            raise ValueError('missing or unknown modality')
        if not set(required)<=set(observed) or any(not present[k].all() for k in required):
            raise ValueError('required modality missing')
        keys = [k for k in self.modalities if k in observed]
        tokens = torch.stack([observed[k].shared+self.id_embed[k] for k in keys],1)
        valid = torch.stack([present[k] for k in keys],1)
        return self.fusion(tokens, valid)

    def local(self, name, x, visible, neighbors=None, *, context_present=None):
        if x.ndim != 2 or not visible.any(-1).all():
            raise ValueError('missing required center measurements')
        center = self.panels[name](x, visible)
        if neighbors is None:
            spatial = torch.zeros_like(center.shared)
        else:
            values, measured = neighbors
            if values.ndim != 3 or values.size(0)!=x.size(0):
                raise ValueError('neighbor dimension mismatch')
            spatial = self.local_pool(self.panels[name](values,measured).shared, measured.any(-1))
        if context_present is not None:
            if neighbors is None or context_present.shape!=(len(x),) or context_present.dtype!=torch.bool:
                raise ValueError('invalid neighborhood availability')
            spatial = torch.where(context_present[:,None],spatial,0.)
        shared = center.shared + self.mix(torch.cat([center.shared, spatial],dim=-1))
        # Single observed modality: identity gate; do not activate absent panel encoders.
        return State(shared,center.private), spatial

    def classify(self, state, spatial):
        return self.classifier(torch.cat((state.shared,state.private,spatial),-1))

    def masked_objective(self, name, x, measured, neighbors=None, *, generator=None,
                         probability=.3, sig_weight=.02, reconstruction=.1, context_present=None,
                         ema_control=None):
        # Geometry is fixed by coordinates alone. No target-derived cell labels or
        # center features are supplied on neighbor edges (no self edges).
        ctx, visible, hidden = masked_view(x,measured,probability,generator)
        src,_ = self.local(name,ctx,visible,neighbors,context_present=context_present)
        tgt,spatial = self.local(name,x,measured,neighbors)
        pred = self.predictor(src.shared,'masked',name)
        if ema_control is None:
            loss = F.mse_loss(pred,tgt.shared)
            reg = self.sigreg(torch.stack([src.shared,tgt.shared]),generator=generator)
        else:
            with torch.no_grad():
                teacher,_ = ema_control.local(name,x,measured,neighbors)
            loss = F.mse_loss(pred,teacher.shared)
            reg = x.new_zeros(())
        err = torch.where(hidden,self.decoder[name](pred)-torch.where(measured,x,0.),0.)
        recon = (err.square().sum(-1)/hidden.sum(-1).clamp_min(1)).sum()/hidden.any(-1).sum()
        total = loss+sig_weight*reg+reconstruction*recon
        return total,tgt,spatial,torch.stack([loss,reg,recon]).detach()

    def paired_objective(self, source, present, *, target_name, target: State, paired,
                         kind, condition=None, sig_weight=.02, generator=None):
        if kind not in {'cross','future'} or (kind=='cross' and target_name in source):
            raise ValueError('forbidden target in cross-modal context')
        if paired.dtype!=torch.bool or paired.shape!=(len(target.shared),) or paired.sum()<2:
            raise ValueError('insufficient real pairs for joint SIGReg')
        src = self.fuse(source,present)[paired]
        tgt = target.shared[paired]
        pred = self.predictor(src,kind,target_name,None if condition is None else condition[paired])
        return F.mse_loss(pred,tgt)+sig_weight*self.sigreg(torch.stack((src,tgt)),generator=generator)

    def subset_objective(self, observed, present, *, generator=None, **kwargs):
        """Whole-modality dropout on a batch of verified co-measured units.

        Never simulate a target from a naturally missing input; choose a single
        retained subset per minibatch so the forward graph cannot read its peers.
        """
        target_name = kwargs['target_name']
        keys = sorted(set(observed)-{target_name})
        if not keys:
            raise ValueError('no source for cross prediction')
        device = observed[keys[0]].shared.device
        keep = torch.rand(len(keys),device=device,generator=generator) >= .5
        if not keep.any():
            keep[torch.randint(len(keys),(1,),device=device,generator=generator)] = True
        chosen = [k for k,ok in zip(keys,keep.tolist()) if ok]
        return self.paired_objective({k:observed[k] for k in chosen},{k:present[k] for k in chosen},
                                     generator=generator,kind='cross',**kwargs)
