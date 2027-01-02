"""Small projected fields, never file paths, task handles or evaluator objects."""
from dataclasses import dataclass

import torch
from torch import Tensor


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(items):
    return (isinstance(items, tuple) and bool(items) and all(type(k) is str and k.strip() for k in items)
            and len(set(items)) == len(items))


@dataclass(frozen=True)
class Scope:
    patient: str | None
    lesion: str | None
    specimen: str | None
    field: str
    level: str
    phase: str


@dataclass(frozen=True)
class Panel:
    scope: Scope
    ids: tuple[str, ...]
    features: tuple[str, ...]
    values: Tensor
    measured: Tensor


@dataclass(frozen=True)
class Field:
    panels: dict[str, Panel]
    xy: Tensor | None = None
    length_unit: str | None = None
    correspondence_verified: bool = False

    @property
    def first(self):
        require(bool(self.panels), 'empty field')
        return next(iter(self.panels.values()))

    def check(self, axes, phase='baseline'):
        ref = self.first
        scope, n = ref.scope, len(ref.ids)
        require(scope.phase == phase and type(scope.field) is str and scope.field.strip(), 'wrong phase or field')
        if phase == 'unassigned':
            require(scope.patient is scope.lesion is scope.specimen is None and scope.level == 'cell'
                    and self.xy is None and set(self.panels) == {'single_cell'}, 'expected nonspatial source batch')
        else:
            require(phase in ('baseline', 'early_on_treatment') and scope.level in ('cell', 'spot', 'specimen', 'patch')
                    and all(type(s) is str and s.strip() for s in (scope.patient, scope.lesion, scope.specimen)),
                    'wrong phase or incomplete field identity')
        require(keys(ref.ids) and self.panels.keys() <= axes.keys(), 'invalid IDs or unknown modality')
        require(len(self.panels) == 1 or self.correspondence_verified is True, 'unverified correspondence')
        visible = torch.zeros(n, dtype=torch.bool, device=ref.values.device)
        for name, panel in self.panels.items():
            require(panel.scope == scope and panel.ids == ref.ids, 'unmatched tissue or row identities')
            require(panel.features == axes[name], 'feature order mismatch')
            x, m = panel.values, panel.measured
            require(x.dtype == torch.float32 and x.shape == m.shape == (n, len(panel.features))
                    and m.dtype == torch.bool and x.device == m.device == visible.device,
                    'invalid panel shape, dtype or device')
            require(torch.isfinite(x[m]).all(), 'nonfinite measured value')
            visible |= m.any(1)
        require(visible.all(), 'unit with no measurements')
        if 'bulk_rna' in self.panels:
            require(scope.level == 'specimen' and n == 1, 'bulk requires a single specimen')
        if 'single_cell' in self.panels:
            require(scope.level == 'cell', 'single-cell resolution required')
        if self.xy is None:
            require(self.length_unit is None and not {'spatial_rna', 'spatial_protein'} & self.panels.keys(),
                    'missing spatial coordinates')
        else:
            require(self.length_unit == 'um' and self.xy.dtype == torch.float32 and self.xy.shape == (n, 2)
                    and self.xy.device == visible.device and torch.isfinite(self.xy).all(),
                    'expected calibrated within-field coordinates in um')


@dataclass(frozen=True)
class Plan:
    """Known at baseline: treatment vector, planned day and sampling window (micrometres)."""
    treatment: Tensor
    day: int
    window_um: Tensor

    def vector(self, width):
        require(type(self.day) is int and self.day > 0 and self.treatment.shape == (width,)
                and self.window_um.shape == (2,) and (self.window_um > 0).all()
                and self.treatment.dtype == self.window_um.dtype == torch.float32,
                'invalid prespecified plan')
        x = torch.cat((self.treatment, self.treatment.new_tensor([self.day / 30]), self.window_um / 100))
        require(torch.isfinite(x).all(), 'nonfinite plan')
        return x


@dataclass(frozen=True)
class Baseline:
    field: Field
    plan: Plan


@dataclass(frozen=True)
class Followup:
    """Training target only; types index the rows of this measured field, not baseline rows."""
    field: Field
    day: int
    types: Tensor
