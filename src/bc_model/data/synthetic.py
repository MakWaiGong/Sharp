"""Deterministic synthetic observations for engineering tests, never patient evidence."""
from __future__ import annotations
import math
import torch
from ..schemas import ModelConfig, ObservationBlock


def make_synthetic(config: ModelConfig, seed: int = 0, n_units: int = 32, n_post: int = 24,
                   with_pi: bool = True, spatial: bool = True, condition_id: int = 0,
                   patient_id: str = 'synthetic') -> ObservationBlock:
    config.validate()
    if n_units < 1 or n_post < 1:
        raise ValueError('synthetic observation counts must be positive')
    gen = torch.Generator().manual_seed(int(seed))
    n, f, k = n_units, config.n_features, config.n_cell_types
    side = max(1, math.ceil(math.sqrt(n)))
    idx = torch.arange(n)
    pos = torch.stack(((idx % side).float(), (idx // side).float()), dim=1)
    pos = pos + 0.03 * torch.rand((n, 2), generator=gen)
    type_id = ((idx % side) * k // side).clamp(max=k-1)
    true_pi = 0.85 * torch.nn.functional.one_hot(type_id, k).float() + 0.15 / k
    signatures = 0.2 + 2.0 * torch.rand((k, f), generator=gen)
    rate = (true_pi @ signatures) * (3.0 + torch.rand((n, 1), generator=gen))
    counts = torch.poisson(rate, generator=gen)
    x = torch.log1p(1e4 * counts / counts.sum(1, keepdim=True).clamp_min(1))
    measured = torch.ones(f, dtype=torch.bool)
    if f >= 8:
        measured[::7] = False
    x[:, ~measured] = 0.0  # placeholder ONLY; measured mask preserves its meaning
    programs = []
    observed_ids = torch.where(measured)[0]
    for j in range(config.n_programs):
        cols = observed_ids[j::config.n_programs]
        if len(cols) == 0:
            cols = observed_ids[:1]
        programs.append(x[:, cols].mean(1))
    program_matrix = torch.stack(programs, dim=1)
    effect = (condition_id + 1) / max(1, config.n_conditions) if condition_id >= 0 else 0.5
    direction = torch.linspace(-0.5, 0.5, config.n_programs)
    post_programs = program_matrix.mean(0) + effect * direction
    post_distribution = post_programs[None,:] + 0.1 * torch.randn((n_post,config.n_programs), generator=gen)
    post_composition = torch.softmax(true_pi.mean(0).clamp_min(1e-6).log() + effect*torch.linspace(-0.4,0.4,k),dim=0)
    synthetic_area = float(side * side)
    density = post_composition * (n / synthetic_area) * (1 - 0.1 * effect)
    targets = {
        'region_labels': (((idx % side) * config.n_regions) // side).clamp(max=config.n_regions-1),
        'phenotype': type_id % config.n_phenotypes,
        'composition_base': true_pi,
        'post_composition': post_composition,
        'post_programs': post_programs,
        'post_distribution': post_distribution,
        'response': torch.tensor(float(seed % 2)),
    }
    masks = {key: True for key in targets}
    # The same pi cannot be both input and ground-truth test of its own estimator.
    masks['composition_base'] = not with_pi
    if spatial:
        targets['post_density'] = density
        targets['post_counts'] = density * synthetic_area
        targets['post_spatial'] = torch.linspace(0.1,0.8,config.n_spatial_stats) + effect*0.1
        masks.update({'post_density':True,'post_counts':True,'post_spatial':True})
    else:
        masks['region_labels'] = False
    pi = true_pi.clone() if with_pi else None
    # Artificial LR-compatibility fixture is independent of composition. It is
    # only for exercising the optional branch, never a biological LR prior.
    lr = torch.rand((n,k,k),generator=gen) if with_pi else None
    if with_pi:
        targets['communication_delta'] = effect*torch.linspace(-0.3,0.4,config.n_comm)
        masks['communication_delta'] = True
    u = torch.randn((n,config.u_dim), generator=gen) * 0.1 if config.u_dim else None
    block = ObservationBlock(
        x=x,feature_ids=torch.arange(f),feature_mask=measured,
        pos=pos if spatial else None,group_ids=torch.zeros(n,dtype=torch.long),
        sample_id=f'synthetic_{seed}',patient_id=patient_id,
        pi_prior=pi,pi_valid=torch.ones(n,dtype=torch.bool) if with_pi else None,
        pi_source='synthetic_known_mixture' if with_pi else 'unavailable',
        pi_kind='synthetic_mixture_fraction' if with_pi else 'unavailable',
        lr_prior=lr,lr_valid=torch.ones(n,dtype=torch.bool) if with_pi else None,
        u=u,condition_id=condition_id,horizon=1.0,horizon_known=True,
        transition_mode='drug' if condition_id>=0 else 'cohort',
        density_enabled=spatial,target_area=synthetic_area if spatial else None,
        targets=targets,target_masks=masks,
        metadata={'synthetic':True,'generator':'bc-toy-v1','clinical_patient_verified':False,'input_phase':'baseline',
                  'coordinate_unit':'synthetic_grid','density_unit':'cells_per_synthetic_area',
                  'claim':'engineering smoke targets only; not biological or clinical evidence'},
    )
    return block.validate(config)
