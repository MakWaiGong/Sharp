"""Exploratory measured-feature reconstruction; never a clinical predictor.

Only explicit measurement masks are accepted. No patient, position, treatment or
label is inferred. Training records share a frozen canonical feature registry.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import torch
from torch import nn
from .encoders import FeatureEncoder
from .feature_registry import FeatureRegistry, _collect_keys
from .schemas import ModelConfig

MAX_CELLS = 4_000_000
MAX_BYTES = 128 * 1024 * 1024
MAX_N = 100_000
MAX_F = 50_000

@dataclass
class BasicData:
    x: np.ndarray
    feature_mask: np.ndarray
    feature_keys: tuple[str, ...]
    unit: str
    pos: np.ndarray | None
    group_ids: np.ndarray | None
    metadata: dict


def inspect_basic_size(path):
    """Preflight all consumed NPY headers and payload lengths without allocation.

    Extra ZIP members are not read; they may hold adapter control data. The
    aggregate declared uncompressed byte limit still includes those members.
    """
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > 16 or sum(i.file_size for i in infos) > MAX_BYTES:
            raise ValueError('input archive exceeds size limits')
        if len({i.filename for i in infos}) != len(infos):
            raise ValueError('duplicate archive members')
        members = {i.filename: i for i in infos}
        required = {'x.npy', 'feature_keys.npy', 'feature_mask.npy', 'metadata.npy'}
        if not required.issubset(members):
            raise ValueError('x, feature_keys, feature_mask and metadata are required')
        headers = {}
        for name in ('x.npy', 'feature_keys.npy', 'feature_mask.npy', 'metadata.npy', 'pos.npy', 'group_ids.npy'):
            if name not in members:
                continue
            member = members[name]
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version in ((2, 0), (3, 0)):
                    shape, _, dtype = np.lib.format._read_array_header(stream, version)
                else:
                    raise ValueError('unsupported NPY version')
                header_bytes = stream.tell()
            if dtype.hasobject or dtype.itemsize <= 0:
                raise ValueError('object, pickle and zero-sized dtypes are not supported')
            if any(not isinstance(dim, int) or dim < 0 for dim in shape):
                raise ValueError('invalid NPY shape')
            payload_bytes = math.prod(shape) * dtype.itemsize
            if payload_bytes > MAX_BYTES or header_bytes + payload_bytes != member.file_size:
                raise ValueError('NPY header shape and ZIP member size differ: ' + name)
            headers[name] = (shape, dtype)
        shape, dtype = headers['x.npy']
        if (len(shape) != 2 or dtype.kind != 'f' or not 0 < shape[0] <= MAX_N
                or not 0 < shape[1] <= MAX_F or shape[0] * shape[1] > MAX_CELLS):
            raise ValueError('x must be a bounded nonempty dense floating [N,F] array')
        return shape[0] * shape[1]


def load_basic(path: str | Path) -> BasicData:
    inspect_basic_size(path)
    with np.load(path, allow_pickle=False) as f:
        required = {'x', 'feature_keys', 'feature_mask', 'metadata'}
        if not required.issubset(f.files):
            raise ValueError('x, feature_keys, feature_mask and metadata are required')
        x, keys, mask, raw = (f[k] for k in ('x', 'feature_keys', 'feature_mask', 'metadata'))
        if x.ndim != 2 or x.dtype.kind != 'f' or not (0 < x.shape[0] <= MAX_N and 0 < x.shape[1] <= MAX_F) or x.size > MAX_CELLS:
            raise ValueError('x must be a bounded nonempty dense floating [N,F] array')
        if keys.ndim != 1 or keys.dtype.kind != 'U' or len(keys) != x.shape[1]:
            raise ValueError('feature_keys must be Unicode [F]')
        keys = tuple(_collect_keys(keys.tolist(), allow_duplicates=False))
        namespaces = {key.split(':', 1)[0] for key in keys}
        if len(namespaces) != 1 or not namespaces <= {'RNA', 'PROTEIN', 'IMAGE_EMBEDDING'}:
            raise ValueError('one supported feature modality per input is required; PROBE is not inferred')
        if mask.dtype != np.bool_ or mask.shape not in (x.shape, (x.shape[1],)):
            raise ValueError('explicit boolean feature_mask must be [F] or [N,F]')
        mask = np.broadcast_to(mask, x.shape).copy()
        if not mask.any(axis=1).all() or not np.isfinite(x[mask]).all():
            raise ValueError('every row needs finite explicitly measured values')
        if raw.shape != () or raw.dtype.kind != 'U':
            raise ValueError('metadata must be scalar Unicode JSON')
        metadata = json.loads(str(raw.item()))
        if not isinstance(metadata, dict) or metadata.get('unit') not in ('cell', 'spot', 'roi'):
            raise ValueError('metadata.unit must be cell, spot or roi')
        pos = f['pos'] if 'pos' in f.files else None
        if pos is not None and (pos.ndim != 2 or pos.shape[0] != x.shape[0] or pos.shape[1] not in (2, 3) or pos.dtype.kind != 'f' or not np.isfinite(pos).all()):
            raise ValueError('pos must be finite floating [N,2] or [N,3]')
        group = f['group_ids'] if 'group_ids' in f.files else None
        if group is not None and (group.shape != (x.shape[0],) or group.dtype.kind != 'U' or any(not v.strip() or v.strip().lower() in ('unknown', 'none', 'na', 'nan') for v in group.tolist())):
            raise ValueError('group_ids must be known nonempty Unicode identifiers [N]')
        with np.errstate(over='ignore', invalid='ignore'):
            converted = x.astype(np.float32)
        if not np.isfinite(converted[mask]).all():
            raise ValueError('measured values must remain finite in float32')
        return BasicData(converted, mask, keys, metadata['unit'], pos, group, metadata)


def masked_view(x: torch.Tensor, measured: torch.Tensor, probability: float = 0.3, generator=None):
    """Mask only measured entries; preserve one visible in every row.

    Input to the network is zeroed at *all* hidden/missing positions. A row
    with only one measurement contributes no reconstruction target.
    """
    if not 0 < probability < 1 or measured.dtype != torch.bool or measured.shape != x.shape:
        raise ValueError('invalid masking parameters')
    if not measured.any(dim=1).all():
        raise ValueError('rows must have measured features')
    eligible = measured.sum(1) >= 2
    if not eligible.any():
        raise ValueError('no possible masked reconstruction targets')
    target = (torch.rand(x.shape, generator=generator, device=x.device) < probability) & measured & eligible[:, None]
    # Independently select a uniformly random measured feature for each repair.
    scores = torch.rand(x.shape, generator=generator, device=x.device).masked_fill(~measured, -1)
    chosen = scores.argmax(dim=1)
    none = eligible & ~target.any(dim=1)
    all_masked = eligible & (target.sum(dim=1) == measured.sum(dim=1))
    rows = torch.arange(x.shape[0], device=x.device)
    target[rows[none], chosen[none]] = True
    target[rows[all_masked], chosen[all_masked]] = False
    visible = measured & ~target
    return torch.where(visible, x, torch.zeros_like(x)), visible, target


def build_edges(data: BasicData, k: int = 4):
    """Directed spatial kNN within explicit groups, never across records/groups.

    Coordinates without groups are not assumed to share a coordinate system.
    ROI edges are ROI-level only, never cell-level measurements.
    """
    if data.pos is None or data.group_ids is None:
        return torch.empty((2, 0), dtype=torch.long)
    edges = []
    groups = {}
    for index, group in enumerate(data.group_ids.tolist()):
        groups.setdefault(group, []).append(index)
    for indices_list in groups.values():
        indices = np.asarray(indices_list, dtype=np.int64)
        if len(indices) > 2048:
            raise ValueError('spatial group exceeds 2048 observations')
        if len(indices) < 2:
            continue
        pos = torch.as_tensor(data.pos[indices], dtype=torch.float64)
        distances = torch.cdist(pos, pos)
        if not torch.isfinite(distances).all():
            raise ValueError('coordinates cause nonfinite distances')
        distances.fill_diagonal_(float('inf'))
        nearest = distances.argsort(dim=1, stable=True)[:, :min(k, len(indices)-1)]
        ids = torch.as_tensor(indices, dtype=torch.long)
        dest = ids.repeat_interleave(nearest.shape[1])
        src = ids[nearest.reshape(-1)]
        edges.append(torch.stack((src, dest)))
    return torch.cat(edges, dim=1) if edges else torch.empty((2, 0), dtype=torch.long)


class BasicReconstructor(nn.Module):
    """One registry-aligned encoder and decoder shared across all unit types."""
    def __init__(self, registry: FeatureRegistry, d_model: int = 32):
        super().__init__()
        if registry.n_features > MAX_F:
            raise ValueError('registry exceeds feature limit')
        if isinstance(d_model, bool) or not isinstance(d_model, int) or not 1 <= d_model <= 32:
            raise ValueError('shared encoder width must be an integer from 1 to 32')
        self.registry = registry
        self.encoder = FeatureEncoder(ModelConfig(n_features=registry.n_features, d_model=d_model))
        self.spatial_message = nn.Linear(d_model, d_model, bias=False)
        self.decoder = nn.Linear(d_model, registry.n_features)
        self.register_buffer('target_counts', torch.zeros((3, registry.n_features), dtype=torch.long))
        self.register_buffer('visible_counts', torch.zeros((3, registry.n_features), dtype=torch.long))

    def forward(self, x, visible, data: BasicData):
        return self._forward_with_edges(x, visible, data, build_edges(data))

    def _forward_with_edges(self, x, visible, data, edges):
        ids = torch.tensor(self.registry.encode(data.feature_keys), device=x.device, dtype=torch.long)
        safe = torch.where(visible, x, torch.zeros_like(x))
        modality = {'RNA': 'rna', 'PROTEIN': 'protein', 'IMAGE_EMBEDDING': 'image_embedding'}[data.feature_keys[0].split(':', 1)[0]]
        block = SimpleNamespace(x=safe, feature_mask=visible, feature_ids=ids,
                                modality=modality, assay_id=0,
                                unit_id={'cell': 0, 'spot': 1, 'roi': 2}[data.unit])
        z = self.encoder(block)
        edges = edges.to(x.device)
        if edges.numel():
            src, dst = edges
            total = torch.zeros_like(z).index_add(0, dst, z[src])
            count = z.new_zeros(z.shape[0]).index_add(0, dst, z.new_ones(dst.numel()))
            z = z + self.spatial_message(total / count.clamp_min(1).unsqueeze(1))
        # Decode only observed panel's IDs, not unmeasured registry columns.
        return torch.nn.functional.linear(z, self.decoder.weight.index_select(0, ids),
                                          self.decoder.bias.index_select(0, ids))


def train_basic(data, *, epochs: int = 10, lr: float = 0.001, seed: int = 0):
    records = [data] if isinstance(data, BasicData) else list(islice(iter(data), 33))
    if (not records or len(records) > 32 or any(not isinstance(d, BasicData) for d in records)
            or sum(d.x.size for d in records) > MAX_CELLS
            or not isinstance(epochs, int) or not 1 <= epochs <= 10000 or not 0 < lr <= 1):
        raise ValueError('invalid training records or parameters')
    records = [d for d in records if (d.feature_mask.sum(axis=1) >= 2).any()]
    if not records:
        raise ValueError('no possible masked reconstruction targets')
    registry = FeatureRegistry.from_training_keys([key for d in records for key in d.feature_keys], reference_version='basic-input-v1')
    if registry.n_features > MAX_F or sum(d.x.size for d in records) > MAX_CELLS:
        raise ValueError('combined training data exceeds size limits')
    prepared = []
    for d in records:
        x = torch.as_tensor(np.where(d.feature_mask, d.x, 0), dtype=torch.float32)
        mask = torch.as_tensor(d.feature_mask, dtype=torch.bool)
        edges = build_edges(d)
        prepared.append((d, x, mask, edges))
    if not prepared:
        raise ValueError('no possible masked reconstruction targets')
    torch.manual_seed(seed)
    model = BasicReconstructor(registry)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for d, x, measured, edges in prepared:
            inputs, visible, target = masked_view(x, measured)
            prediction = model._forward_with_edges(inputs, visible, d, edges)
            loss = (prediction[target] - x[target]).square().mean() / len(prepared)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            loss.backward()
            with torch.no_grad():
                ids = torch.tensor(registry.encode(d.feature_keys), dtype=torch.long)
                unit = {'cell': 0, 'spot': 1, 'roi': 2}[d.unit]
                model.target_counts[unit].index_add_(0, ids, target.sum(0))
                model.visible_counts[unit].index_add_(0, ids, visible.sum(0))
            epoch_loss += float(loss.detach())
        optimizer.step()
        losses.append(epoch_loss)
    return model, losses


def predict_with_mask(model: BasicReconstructor, data: BasicData):
    ids = torch.as_tensor(model.registry.encode(data.feature_keys), dtype=torch.long)
    unit = {'cell': 0, 'spot': 1, 'roi': 2}[data.unit]
    supervised = model.target_counts[unit].index_select(0, ids).cpu().numpy() > 0
    x = torch.as_tensor(np.where(data.feature_mask, data.x, 0), dtype=torch.float32)
    with torch.no_grad():
        values = model(x, torch.as_tensor(data.feature_mask), data).cpu().numpy()
    values[:, ~supervised] = np.nan
    return values, supervised


def predict_basic(model: BasicReconstructor, data: BasicData):
    return predict_with_mask(model, data)[0]


def transfer_encoder_to_bc_model(source: BasicReconstructor, destination):
    """Copy only the shared feature encoder into a registry-bound BCModel.

    Caller must audit pretraining and split provenance independently. Registry
    equality is not proof of provenance, normalization compatibility, or absence
    of patient leakage. Recreate/reset any destination optimizer after copying.
    """
    from .model import BCModel
    if not isinstance(source, BasicReconstructor) or not isinstance(destination, BCModel):
        raise TypeError('expected BasicReconstructor source and BCModel destination')
    src_reg, dst_reg = source.registry, destination.registry
    if not isinstance(src_reg, FeatureRegistry) or not isinstance(dst_reg, FeatureRegistry):
        raise ValueError('both models require frozen feature registries')
    if (src_reg.sha256 != dst_reg.sha256 or src_reg.keys != dst_reg.keys
            or destination.config.feature_registry_sha256 != dst_reg.sha256):
        raise ValueError('feature registry hash and exact keys must match')
    src_encoder, dst_encoder = source.encoder, destination.backbone.encoder
    if type(src_encoder) is not FeatureEncoder or type(dst_encoder) is not FeatureEncoder:
        raise ValueError('both encoders must be the expected FeatureEncoder type')
    # These are all ModelConfig fields consumed by FeatureEncoder, including
    # dropout and chunking even though they do not change tensor shapes.
    fields = ('n_features', 'd_model', 'n_assays', 'n_unit_types',
              'feature_chunk_size', 'dropout')
    for field in fields:
        src_value = getattr(src_encoder.config, field)
        if src_value != getattr(dst_encoder.config, field) or src_value != getattr(destination.config, field):
            raise ValueError('incompatible encoder configuration: ' + field)
    src_state, dst_state = src_encoder.state_dict(), dst_encoder.state_dict()
    if src_state.keys() != dst_state.keys():
        raise ValueError('incompatible encoder state keys')
    for name in src_state:
        if src_state[name].shape != dst_state[name].shape or src_state[name].dtype != dst_state[name].dtype:
            raise ValueError('incompatible encoder tensor: ' + name)
        if not torch.isfinite(src_state[name]).all():
            raise ValueError('nonfinite encoder tensor: ' + name)
    # Preflight is complete before touching the target; state_dict contains only
    # the FeatureEncoder's parameters/buffers, not graph/heads or optimizer state.
    dst_encoder.load_state_dict(src_state, strict=True)
    return {'transferred': 'backbone.encoder', 'registry_sha256': src_reg.sha256,
            'excluded': ['spatial_message', 'decoder', 'backbone_hierarchy', 'task_heads'],
            'provenance': 'caller_must_audit_patient_split_and_pretraining',
            'coverage_note': 'encoder transferred regardless of coverage; inspect source target_counts and visible_counts by unit and registry ID; no per-feature training guarantee'}
