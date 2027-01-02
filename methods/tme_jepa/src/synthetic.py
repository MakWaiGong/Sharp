"""Reproducible test data. No path arguments, downloads or platform configuration."""
import torch

from .inputs import Baseline, Field, Followup, Panel, Plan, Scope


AXES = {'single_cell': ('r1', 'r2', 'r3'), 'spatial_rna': ('s1', 's2', 's3'),
        'spatial_protein': ('p1', 'p2', 'p3', 'p4'), 'bulk_rna': ('b1', 'b2', 'b3'),
        'image': ('patch1', 'patch2', 'patch3')}
TRAIN = tuple('toy' + str(i) for i in range(8))
INNER = (TRAIN[:4], TRAIN[4:])  # supplied membership, not selected with outcomes
PRETRAIN = tuple('pre' + str(i) for i in range(4))  # separate cohort: never fit on an inner holdout


def static_fields():
    fields = [example(k, 90 + i).field for i, k in enumerate(PRETRAIN)]
    fields += [auxiliary(PRETRAIN[0], 121, 'single_cell'), auxiliary(PRETRAIN[1], 122, 'bulk_rna')]
    return fields


def paired_fields():
    return ({k: example(k, i) for i, k in enumerate(TRAIN)},
            {k: example(k, i, future=True) for i, k in enumerate(TRAIN)})


def example(patient, seed, *, future=False):
    """One synthetic field. Distinct specimens and row IDs across time points."""
    gen = torch.Generator().manual_seed(seed + (10000 if future else 0))
    n = int(torch.randint(5, 11, (), generator=gen))
    phase = 'early_on_treatment' if future else 'baseline'
    scope = Scope(patient, patient + '_lesion', patient + '_' + phase, 'f1', 'cell', phase)
    ids = tuple(f'{scope.specimen}_{i}' for i in range(n))
    xy = 1 + torch.rand(n, 2, generator=gen) * 98
    types = torch.randint(2, (n,), generator=gen)
    panels = {}
    names = ['spatial_protein'] if future or seed % 3 == 0 else ['spatial_protein', 'spatial_rna', 'image']
    for name in names:
        values = torch.rand((n, len(AXES[name])), generator=gen)
        values[:, 0] += 0.5 * types
        values[:, 1] += xy[:, 0] / 100
        measured = torch.ones_like(values, dtype=torch.bool)
        measured[0, -1] = False
        values[0, -1] = float('nan')
        panels[name] = Panel(scope, ids, AXES[name], values, measured)
    field = Field(panels, xy, 'um', correspondence_verified=True)
    if future:
        return Followup(field, 14, types)
    plan = Plan(torch.tensor([float(seed % 2), float(1 - seed % 2)]), 14, torch.tensor([100., 100.]))
    return Baseline(field, plan)


def auxiliary(patient, seed, modality):
    """Unpaired static observations never fused with the spatial rows."""
    bulk = modality == 'bulk_rna'
    scope = Scope(patient, patient + '_lesion', patient + '_' + modality, 'f2',
                  'specimen' if bulk else 'cell', 'baseline')
    ids = tuple(f'{patient}_{modality}_{i}' for i in range(1 if bulk else 6))
    x = torch.rand(len(ids), len(AXES[modality]), generator=torch.Generator().manual_seed(seed))
    return Field({modality: Panel(scope, ids, AXES[modality], x, torch.ones_like(x, dtype=torch.bool))})
