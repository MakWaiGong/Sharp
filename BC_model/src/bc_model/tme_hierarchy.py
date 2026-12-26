"""Optional v0.2 multiscale and pairing path, not used in the static score runs.

Inputs are per-specimen blocks: the adapter, not the model, must establish
baseline eligibility, patient identity, timestamps and measurement provenance.
Use a separate block per time and assay; never infer a pairing from array order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from .tme_jepa import State, TMEJEPA


class RadialContext(nn.Module):
    """Relative within-field distance, no absolute tissue position or future grid."""
    def __init__(self,d,n_basis=8):
        super().__init__()
        self.register_buffer('knots',torch.linspace(0.,2.,n_basis))
        self.bias=nn.Linear(n_basis,1,bias=False)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.out=nn.Linear(d,d,bias=False)

    def forward(self,z: Tensor,xy: Tensor,edges: Tensor):
        # One complete field per call; indices must be local to this field.
        if (z.ndim!=2 or xy.shape!=(len(z),2) or not torch.isfinite(xy).all() or not len(z)
                or edges.ndim!=2 or len(edges)!=len(z) or not edges.size(1) or edges.dtype!=torch.long
                or edges.min()<0 or edges.max()>=len(z)
                or (edges==torch.arange(len(z),device=z.device)[:,None]).any()
                or (edges.sort(1).values.diff(dim=1)==0).any()):
            raise ValueError('invalid local geometry')
        dist=(xy[edges]-xy[:,None]).norm(dim=-1).to(z.dtype)
        scale=dist.mean()
        if not torch.isfinite(scale) or scale<=0:
            raise ValueError('invalid field length scale')
        basis=torch.exp(-((dist[...,None]/scale-self.knots)*2).square())
        q,k,v=self.qkv(z).chunk(3,-1)
        logits=(q[:,None]*k[edges]).sum(-1)/math.sqrt(z.size(-1))+self.bias(basis).squeeze(-1)
        return z+self.out((logits.softmax(1)[...,None]*v[edges]).sum(1))


@dataclass(frozen=True)
class Hierarchy:
    fields: Tensor
    regions: dict[str,Tensor]
    specimen: Tensor


def summarize_specimen(net:TMEJEPA,units:list[Tensor],regions:dict[str,list[Tensor]]) -> Hierarchy:
    """Full fields get one vote each. No region is inferred from an absent one.

    Cells contribute to the specimen only through their field, not once more
    for every overlapping region. Empty regions have no token or density.
    """
    if not units or any(x.ndim!=2 or not len(x) or x.size(1)!=net.d or not torch.isfinite(x).all() for x in units):
        raise ValueError('expected nonempty fields')
    fields=torch.stack([x.mean(0) for x in units])
    by_region={}
    for key,masks in regions.items():
        if len(masks)!=len(units) or any(m.dtype!=torch.bool or m.shape!=(len(x),) for x,m in zip(units,masks)):
            raise ValueError('invalid region membership')
        parts=[x[m].mean(0) for x,m in zip(units,masks) if m.any()]
        if parts:
            by_region[key]=torch.stack(parts).mean(0)
    return Hierarchy(fields,by_region,net.scale_pool(fields[None])[0])


def future_loss(net:TMEJEPA,baseline:dict[str,dict[str,Tensor]],future:dict[str,Tensor],
                known_plan:dict[str,Tensor],*,target_name:str,train_keys:set[str],generator=None):
    """One target per paired training patient, formed by verified keys, never zip.

    The future mapping contains *measured* states only. Absent follow-up cases
    have no penalty, not a pseudo-target. Use only for already audited pairs.
    """
    if not (set(baseline)|set(future)|set(known_plan))<=train_keys:
        raise ValueError('nontraining exposure')
    keys=sorted(set(baseline)&set(future))
    if len(keys)<2 or not set(keys)<=set(known_plan) or any(not baseline[k] for k in keys):
        raise ValueError('insufficient paired patients, baseline or known plans')
    target=torch.stack([future[k] for k in keys])
    if target.shape!=(len(keys),net.d) or not torch.isfinite(target).all():
        raise ValueError('invalid measured target')
    source,present={},{}
    for mod in sorted(set().union(*(baseline[k] for k in keys))):
        mask=torch.tensor([mod in baseline[k] for k in keys],device=target.device)
        s=torch.stack([baseline[k].get(mod,target.new_zeros(net.d)) for k in keys])
        if s.shape!=target.shape or not torch.isfinite(s).all():
            raise ValueError('invalid observed context')
        source[mod],present[mod]=State(s,torch.zeros_like(s)),mask
    return net.paired_objective(source,present,target_name=target_name,target=State(target,torch.zeros_like(target)),
            paired=torch.ones(len(keys),device=target.device,dtype=torch.bool),kind='future',
            condition=torch.stack([known_plan[k] for k in keys]),generator=generator)
