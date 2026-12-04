"""Coordinate-only sparse graphs. Group IDs denote physically separate scopes."""
from __future__ import annotations
from typing import Optional
import math
import numpy as np
import torch
from scipy.spatial import cKDTree


def build_spatial_graph(pos: Optional[torch.Tensor], group_ids: Optional[torch.Tensor] = None,
                        k: int = 4, max_distance: Optional[float] = None) -> torch.Tensor:
    if pos is None:
        device = group_ids.device if group_ids is not None else 'cpu'
        return torch.empty((2, 0), dtype=torch.long, device=device)
    if pos.ndim != 2 or pos.shape[1] != 2 or not torch.isfinite(pos).all():
        raise ValueError('pos must be finite [N,2] real spatial coordinates')
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError('k must be a nonnegative integer')
    if max_distance is not None and (not math.isfinite(max_distance) or max_distance <= 0):
        raise ValueError('max_distance must be finite and positive')
    n = pos.shape[0]
    if group_ids is None:
        group_ids = torch.zeros(n, dtype=torch.long, device=pos.device)
    if group_ids.dtype != torch.long or tuple(group_ids.shape) != (n,):
        raise ValueError('group_ids must be long [N]')
    if k == 0 or n < 2:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    coords = pos.detach().cpu().numpy()
    groups = group_ids.detach().cpu().numpy()
    edges: set[tuple[int, int]] = set()
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        if len(indices) < 2:
            continue
        tree = cKDTree(coords[indices])
        distances, neighbors = tree.query(coords[indices], k=min(k + 1, len(indices)))
        if distances.ndim == 1:
            distances, neighbors = distances[:, None], neighbors[:, None]
        for local_i in range(len(indices)):
            for dist, local_j in zip(distances[local_i], neighbors[local_i]):
                i, j = int(indices[local_i]), int(indices[int(local_j)])
                # Coincident coordinates have no measured spatial separation.
                if i == j or not np.isfinite(dist) or dist <= 0:
                    continue
                if max_distance is not None and dist > max_distance:
                    continue
                edges.add((i, j)); edges.add((j, i))
    if not edges:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    return torch.tensor(sorted(edges), dtype=torch.long, device=pos.device).t().contiguous()
