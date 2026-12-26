"""Explicit train-only patient latent standardization; callers own fold isolation."""
import math
import torch
from torch import nn


class PatientLatentStandardization(nn.Module):
    """Fit a nonempty [patients, features] training matrix, never forward inputs.

    Caller MUST enforce train/heldout isolation. No IDs or split inference occurs.
    Population standard deviation is clamped below at ``floor`` (default 1e-6).
    Statistics and fitted status persist in state_dict; forward preserves input dtype.
    """
    def __init__(self, n_features: int, floor: float = 1e-6):
        super().__init__()
        if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
            raise ValueError('n_features must be a positive integer')
        if not math.isfinite(floor) or floor <= 0:
            raise ValueError('floor must be finite and positive')
        self.n_features = n_features
        self.register_buffer('mean', torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer('scale', torch.ones(n_features, dtype=torch.float64))
        self.register_buffer('std_floor', torch.tensor(floor, dtype=torch.float64))
        self.register_buffer('fitted', torch.tensor(False))
        self.register_buffer('n_fit', torch.tensor(0, dtype=torch.int64))

    def _validate(self, x):
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            raise TypeError('input must be a floating-point torch.Tensor')
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != self.n_features:
            raise ValueError('expected nonempty [patients, n_features] matrix')
        if not torch.isfinite(x).all():
            raise ValueError('input must be finite')
        if x.device != self.mean.device:
            raise ValueError('input and module must be on the same device')

    @torch.no_grad()
    def fit(self, training_matrix):
        self._validate(training_matrix)
        x = training_matrix.detach().to(torch.float64)
        mean = x.mean(dim=0)
        scale = x.std(dim=0, correction=0).clamp_min(self.std_floor)
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
            raise ValueError('nonfinite fitted statistics')
        self.mean.copy_(mean)
        self.scale.copy_(scale)
        self.n_fit.fill_(x.shape[0])
        self.fitted.fill_(True)
        return self

    def forward(self, x):
        if not bool(self.fitted):
            raise RuntimeError('explicit fit(training_matrix) required before forward')
        self._validate(x)
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all() or not (self.scale > 0).all():
            raise ValueError('invalid stored statistics')
        out = ((x.to(torch.float64) - self.mean) / self.scale).to(x.dtype)
        if not torch.isfinite(out).all():
            raise ValueError('nonfinite transformed matrix')
        return out
