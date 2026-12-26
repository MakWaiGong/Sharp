"""Explicit STAIG-to-BCModel core context adapter.

Only already-preprocessed STAIG input is accepted. The caller is responsible for
persisting and applying the *same fitted* preprocessing transform used for STAIG
training; feature names and preprocessing_id are checks, not that transform.
This adapter does not integrate with VirtualBCModel's ECM context.
"""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import torch
from torch import nn


class STAIGContext(nn.Module):
    """Map a fitted STAIG.net embedding into BCModel's [N, d_model] context.

    Pass the network of an already fitted STAIG instance, not an unfitted model.
    A new bias-free projection must be trained jointly with the downstream task
    via ``training_context`` before explicitly calling ``mark_trained``. The latter
    is an attestation by the training caller, not proof of optimization. Rows,
    coordinates and batch labels must correspond to the BCModel block. If batches
    is None all rows are assumed to belong to one slice; multiple slices require
    explicit batch labels. No graph is built without coordinates.
    """

    def __init__(self, net: nn.Module, feature_names: Sequence[str], preprocessing_id: str,
                 d_model: int, *, embedding: str = "encoder", n_neighbors: int = 5):
        super().__init__()
        names = tuple(feature_names)
        if not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError("feature_names must be unique nonempty strings")
        if not isinstance(preprocessing_id, str) or not preprocessing_id.strip():
            raise ValueError("preprocessing_id is required")
        if embedding not in ("encoder", "projection") or n_neighbors < 1 or d_model < 1:
            raise ValueError("invalid embedding, n_neighbors, or d_model")
        if net is None or not hasattr(net, "encoder") or not hasattr(net, "fc2"):
            raise ValueError("provide the net of a fitted STAIG model")
        if net.encoder.layers[0].weight.shape[0] != len(names):
            raise ValueError("feature count does not match STAIG network")
        self.net = net
        self.feature_names = names
        self.preprocessing_id = preprocessing_id
        self.embedding = embedding
        self.n_neighbors = int(n_neighbors)
        self.d_model = int(d_model)
        width = int(net.encoder.layers[-1].weight.shape[1]) if embedding == "encoder" else int(net.fc2.out_features)
        parameter = next(net.parameters())
        self.projection = nn.Linear(width, d_model, bias=False).to(device=parameter.device, dtype=parameter.dtype)
        self.register_buffer("_trained", torch.tensor(False, dtype=torch.bool))

    def mark_trained(self) -> None:
        """Caller attests the adapter projection has been trained on training data."""
        self._trained.fill_(True)

    def _context(self, x, coords, unit_ids, expected_unit_ids, feature_names, preprocessing_id, batches):
        if tuple(feature_names) != self.feature_names or preprocessing_id != self.preprocessing_id:
            raise ValueError("features/order or preprocessing contract differs from training")
        unit_ids, expected_unit_ids = tuple(unit_ids), tuple(expected_unit_ids)
        if unit_ids != expected_unit_ids or len(set(unit_ids)) != len(unit_ids):
            raise ValueError("unit IDs must be unique and match BCModel order")
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape != (len(unit_ids), len(self.feature_names)) or not np.isfinite(x).all():
            raise ValueError("x must be finite [N, features] with matching units")
        if not len(unit_ids):
            raise ValueError("empty units are not supported")
        if coords is None:
            raise ValueError("spatial coordinates are required; graph cannot be fabricated")
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[0] != len(unit_ids) or coords.shape[1] < 2 or not np.isfinite(coords[:, :2]).all():
            raise ValueError("coordinates must be finite [N, >=2] in unit order")
        if batches is not None and (len(batches) != len(unit_ids) or any(v is None or v != v for v in batches)):
            raise ValueError("batches must be nonmissing and aligned to units")
        try:
            import anndata as ad
            import scipy.sparse as sp
            from staig.graph import spatial_neighbors
        except ImportError as exc:
            raise ImportError("STAIG, anndata, scipy and their dependencies are required; add the STAIG checkout to PYTHONPATH") from exc
        # Build using STAIG itself: symmetric kNN, batch-isolated and original indices.
        data = ad.AnnData(X=x)
        data.obsm["spatial"] = coords
        if batches is not None:
            data.obs["_adapter_batch"] = list(batches)
        spatial_neighbors(data, n_neighbors=self.n_neighbors, batch_key="_adapter_batch" if batches is not None else None)
        upper = sp.triu(data.obsp["spatial_connectivities"], k=1).tocoo()
        parameter = next(self.net.parameters())
        r = torch.as_tensor(upper.row.astype(np.int64), device=parameter.device)
        c = torch.as_tensor(upper.col.astype(np.int64), device=parameter.device)
        edge_index = torch.stack((torch.cat((r, c)), torch.cat((c, r))))
        tensor = torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device)
        z, h = self.net(tensor, edge_index)
        result = self.projection(z if self.embedding == "encoder" else h)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("nonfinite context")
        return result

    def training_context(self, *args, **kwargs):
        """Differentiable training path; optimizer ownership belongs to the caller."""
        if not self.training:
            raise RuntimeError("training_context requires train mode")
        return self._context(*args, **kwargs)

    @torch.no_grad()
    def infer(self, *args, **kwargs):
        """Inference only: no fit, optimizer step, or preprocessing estimation."""
        if not bool(self._trained):
            raise RuntimeError("adapter projection has not been marked trained")
        was_training = self.training
        try:
            self.eval()
            return self._context(*args, **kwargs)
        finally:
            self.train(was_training)

    def save(self, path):
        """Save state and contract; caller must supply matching STAIG architecture on load."""
        if not bool(self._trained):
            raise RuntimeError("refusing to save an untrained projection")
        torch.save({"version": 1, "feature_names": list(self.feature_names),
                    "preprocessing_id": self.preprocessing_id, "d_model": self.d_model,
                    "embedding": self.embedding, "n_neighbors": self.n_neighbors,
                    "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, net, *, map_location="cpu"):
        """Load trusted checkpoint; architecture must match the originally trained net."""
        ck = torch.load(path, map_location=map_location, weights_only=True)
        if ck["version"] != 1:
            raise ValueError("unsupported adapter checkpoint")
        obj = cls(net, ck["feature_names"], ck["preprocessing_id"], ck["d_model"],
                  embedding=ck["embedding"], n_neighbors=ck["n_neighbors"])
        obj.load_state_dict(ck["state_dict"], strict=True)
        if not bool(obj._trained):
            raise ValueError("checkpoint is not marked trained")
        return obj
