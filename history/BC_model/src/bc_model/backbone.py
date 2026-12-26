"""Differentiable, group-isolated two-stage hierarchical backbone.

Each spatial layer learns a fresh soft partition.  The *actual* soft matrix
pools region tokens, forms S.T @ A @ S, gates region messages, and returns
messages to units and optional type slots.  Region IDs remain exchangeable
latent slots; no physical regions are invented when positions are unavailable.
The type branch uses sender-pi-weighted nonself sigmoid messages and pi-prior
unit-query attention.  This is not a claim of complete manuscript equivalence:
condition context is injected at the transition seed, not by an explicit
condition input/gate at every layer, and the encoder remains the engineering
scalar-value/presence aggregation described in encoders.py.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from .encoders import FeatureEncoder
from .schemas import ModelConfig, ObservationBlock, StageOutput


def _ffn(dimension: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dimension, 2 * dimension), nn.SiLU(),
                         nn.Dropout(dropout), nn.Linear(2 * dimension, dimension))


def _neighbor_mean(values: Tensor, edges: Tensor) -> Tensor:
    """Sparse source -> destination aggregation; isolated nodes get zero."""
    source, destination = edges
    total = torch.zeros_like(values).index_add(0, destination, values[source])
    degree = values.new_zeros(values.shape[0]).index_add(
        0, destination, values.new_ones(destination.numel()))
    return total / degree.clamp_min(1).unsqueeze(-1)


def _pool_regions(s: Tensor, z: Tensor, edges: Tensor,
                  group_indices: list[Tensor]):
    """Return soft means, masses, and raw grouped S.T A S (including diagonal)."""
    source, destination = edges
    a_s = torch.zeros_like(s).index_add(0, destination, s[source])
    token_parts, mass_parts, graph_parts = [], [], []
    for indices in group_indices:
        group_s = s.index_select(0, indices)
        group_mass = group_s.sum(dim=0)
        token_parts.append((group_s.transpose(0, 1) @ z.index_select(0, indices))
                           / group_mass.clamp_min(1e-8).unsqueeze(-1))
        mass_parts.append(group_mass)
        graph_parts.append(group_s.transpose(0, 1) @ a_s.index_select(0, indices))
    return torch.stack(token_parts), torch.stack(mass_parts), torch.stack(graph_parts)


class _HierarchyLayer(nn.Module):
    """One local-type -> unit -> region -> unit -> local-type layer."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.d_model
        self.tau = config.tau
        self.scale = math.sqrt(d)
        self.dropout = nn.Dropout(config.dropout)
        self.type_q = nn.Linear(d, d, bias=False)
        self.type_k = nn.Linear(d, d, bias=False)
        self.type_v = nn.Linear(d, d, bias=False)
        self.type_out = nn.Linear(d, d, bias=False)
        self.type_norm = nn.LayerNorm(d)
        self.lr_logit_scale = nn.Parameter(torch.tensor(0.1))
        self.lr_observed_logit_bias = nn.Parameter(torch.tensor(0.1))
        self.type_message_epsilon = 1e-8
        self.unit_type_query = nn.Linear(d, d, bias=False)
        self.unit_type_key = nn.Linear(d, d, bias=False)
        self.type_to_unit = nn.Linear(d, d, bias=False)
        self.type_unit_norm = nn.LayerNorm(d)
        self.unit_message = nn.Linear(d, d, bias=False)
        self.unit_norm = nn.LayerNorm(d)
        self.partition_z = nn.Sequential(nn.Linear(d, d), nn.SiLU(),
                                         nn.Linear(d, config.n_regions))
        self.partition_neighbor = nn.Linear(d, config.n_regions, bias=False)
        self.partition_u = nn.Linear(config.u_dim, config.n_regions, bias=False)
        self.region_q = nn.Linear(d, d, bias=False)
        self.region_k = nn.Linear(d, d, bias=False)
        self.region_v = nn.Linear(d, d, bias=False)
        self.region_out = nn.Linear(d, d, bias=False)
        self.region_norm = nn.LayerNorm(d)
        self.region_ffn = _ffn(d, config.dropout)
        self.region_ffn_norm = nn.LayerNorm(d)
        self.region_to_unit = nn.Linear(d, d, bias=False)
        self.region_unit_norm = nn.LayerNorm(d)
        self.unit_to_type = nn.Linear(d, d, bias=False)
        self.back_type_norm = nn.LayerNorm(d)
        self.type_ffn = _ffn(d, config.dropout)
        self.type_ffn_norm = nn.LayerNorm(d)
        self.unit_ffn = _ffn(d, config.dropout)
        self.unit_ffn_norm = nn.LayerNorm(d)

    def _type_messages(self, h: Tensor, pi: Tensor,
                       lr_values: Optional[Tensor] = None,
                       lr_observed: Optional[Tensor] = None) -> Tensor:
        """Receiver k gets sum(j!=k) pi_j sigmoid(g_jk) Vh_j / (eps+sum pi_j).

        Pair tensors inside this method are [N, receiver, sender].  Supplied
        LR tensors follow the public [N, sender, receiver] convention and are
        transposed explicitly.  Presence is a gate feature, not an invented
        LR value or an extra message.  Residual self-state is handled outside
        this method; diagonal interaction messages are exactly zero.
        """
        logits = self.type_q(h) @ self.type_k(h).transpose(-1, -2) / self.scale
        if lr_values is not None:
            if lr_observed is None:
                raise ValueError("LR values require an explicit observed mask internally")
            safe_lr = torch.where(lr_observed.bool(), lr_values, torch.zeros_like(lr_values))
            logits = logits + self.lr_logit_scale * safe_lr.transpose(-1, -2)
            logits = logits + self.lr_observed_logit_bias * lr_observed.transpose(-1, -2)
        off_diagonal = ~torch.eye(h.shape[1], dtype=torch.bool, device=h.device)
        sender_mass = pi.unsqueeze(1) * off_diagonal.to(dtype=pi.dtype)
        weights = sender_mass * torch.sigmoid(logits)
        # Keep epsilon representable even if the module is explicitly cast to
        # a low-precision dtype.  Float32/64 use an engineering epsilon of 1e-8.
        epsilon = max(self.type_message_epsilon, torch.finfo(h.dtype).tiny)
        denominator = sender_mass.sum(dim=-1, keepdim=True) + epsilon
        return (weights @ self.type_v(h)) / denominator

    def _type_to_unit_summary(self, z: Tensor, h: Tensor, pi: Tensor) -> Tensor:
        """sum_j alpha_j h_j, alpha_j proportional to pi_j exp(q_z dot k_hj).

        The following type_to_unit linear map supplies the value projection;
        linearity makes projecting before/after this weighted sum equivalent.
        No extra sqrt(D) scale is inserted into the specified attention logits.
        Log-space evaluation avoids exp overflow, and an all-zero pi row is
        explicitly zero rather than a fabricated uniform type distribution.
        """
        logits = (self.unit_type_query(z).unsqueeze(1) * self.unit_type_key(h)).sum(dim=-1)
        positive = pi > 0
        safe_pi = torch.where(positive, pi, torch.ones_like(pi))
        logits = (logits + safe_pi.log()).masked_fill(~positive, -torch.inf)
        available = positive.any(dim=-1, keepdim=True)
        safe_logits = torch.where(available, logits, torch.zeros_like(logits))
        attention = torch.softmax(safe_logits, dim=-1) * positive.to(dtype=h.dtype)
        return (h * attention.unsqueeze(-1)).sum(dim=1)

    def partition(self, z: Tensor, edges: Tensor, u: Optional[Tensor]) -> Tensor:
        logits = self.partition_z(z) + self.partition_neighbor(_neighbor_mean(z, edges))
        if u is not None:
            logits = logits + self.partition_u(u.to(dtype=z.dtype))
        return torch.softmax(logits / self.tau, dim=-1)

    def forward(
        self, z: Tensor, h: Optional[Tensor], edges: Tensor,
        group_indices: list[Tensor], spatial: bool, u: Optional[Tensor],
        pi: Optional[Tensor], pi_gate: Optional[Tensor],
        lr_values: Optional[Tensor], lr_observed: Optional[Tensor],
    ):
        if h is not None:
            gate = pi_gate[:, None, None]
            message = self._type_messages(h, pi, lr_values, lr_observed)
            h = self.type_norm(h + self.dropout(self.type_out(message))) * gate
            type_summary = self._type_to_unit_summary(z, h, pi)
            type_z = self.type_unit_norm(z + self.dropout(self.type_to_unit(type_summary)))
            z = z + pi_gate[:, None] * (type_z - z)

        s = tokens = mass = region_graph = None
        if spatial:
            neighbor = _neighbor_mean(z, edges)
            z = self.unit_norm(z + self.dropout(self.unit_message(neighbor)))
            s = self.partition(z, edges, u)
            tokens, mass, region_graph = _pool_regions(s, z, edges, group_indices)
            # Raw graph retains its diagonal for inspection; propagation uses
            # only inter-region edges, with the identity path in the residual.
            gate_logits = self.region_q(tokens) @ self.region_k(tokens).transpose(-1, -2)
            off_diagonal = 1 - torch.eye(s.shape[1], device=z.device, dtype=z.dtype)
            gated_graph = region_graph * off_diagonal * torch.sigmoid(gate_logits / self.scale)
            weights = gated_graph / gated_graph.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            region_message = weights @ self.region_v(tokens)
            tokens = self.region_norm(tokens + self.dropout(self.region_out(region_message)))
            tokens = self.region_ffn_norm(tokens + self.dropout(self.region_ffn(tokens)))
            # A numerically empty slot must not become a synthetic token from
            # LayerNorm or FFN biases.  Soft positive masses stay differentiable.
            tokens = tokens * (mass > 0).unsqueeze(-1).to(dtype=z.dtype)
            flow_parts = [s.index_select(0, indices) @ tokens[group_number]
                          for group_number, indices in enumerate(group_indices)]
            restore_order = torch.argsort(torch.cat(group_indices))
            backflow = torch.cat(flow_parts, dim=0).index_select(0, restore_order)
            z = self.region_unit_norm(z + self.dropout(self.region_to_unit(backflow)))

        if h is not None:
            h = self.back_type_norm(h + self.dropout(self.unit_to_type(z)).unsqueeze(1))
            h = self.type_ffn_norm(h + self.dropout(self.type_ffn(h)))
            h = h * pi_gate[:, None, None]
        z = self.unit_ffn_norm(z + self.dropout(self.unit_ffn(z)))
        return z, h, s, tokens, mass, region_graph


class HierarchicalBackbone(nn.Module):
    """Frozen public API: forward(block) -> baseline/conditional StageOutputs."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        if config.tau <= 0:
            raise ValueError("tau must be positive")
        if config.n_layers_base < 1 or config.n_layers_transition < 1:
            raise ValueError("both hierarchical stacks require at least one layer")
        self.encoder = FeatureEncoder(config)
        self.type_embedding = nn.Parameter(torch.empty(config.n_cell_types, config.d_model))
        nn.init.normal_(self.type_embedding, std=0.02)
        self.pi_embedding = nn.Linear(1, config.d_model, bias=False)
        self.type_initial_norm = nn.LayerNorm(config.d_model)
        self.base_layers = nn.ModuleList([_HierarchyLayer(config)
                                         for _ in range(config.n_layers_base)])
        self.transition_layers = nn.ModuleList([_HierarchyLayer(config)
                                               for _ in range(config.n_layers_transition)])
        self.condition_embedding = nn.Embedding(config.n_conditions, config.d_model)
        if config.drug_vocabulary_names is not None:
            from .drug_encoding import RegimenEncoder
            self.regimen_encoder = RegimenEncoder(len(config.drug_vocabulary_names), config.d_model)
        else:
            self.regimen_encoder = None
        self.unknown_condition = nn.Parameter(torch.zeros(config.d_model))
        self.transition_mode_embedding = nn.Embedding(2, config.d_model)
        # availability(condition), availability(horizon), masked signed log time
        self.condition_metadata = nn.Linear(3, config.d_model, bias=False)
        self.condition_norm = nn.LayerNorm(config.d_model)
        self.transition_seed_norm = nn.LayerNorm(config.d_model)
        self.condition_to_type = nn.Linear(config.d_model, config.d_model, bias=False)

    def _type_inputs(self, block: ObservationBlock, z: Tensor):
        """Sanitize missing evidence before any nonlinear/arithmetic operation."""
        if not self.config.use_pi_branch or block.pi_prior is None:
            return None, None, None, None, None
        n = z.shape[0]
        expected = (n, self.config.n_cell_types)
        if tuple(block.pi_prior.shape) != expected:
            raise ValueError("pi_prior must be [N,n_cell_types]")
        valid = (torch.ones(n, dtype=torch.bool, device=z.device)
                 if block.pi_valid is None else block.pi_valid)
        if valid.shape != (n,) or valid.dtype != torch.bool:
            raise ValueError("pi_valid must be boolean [N]")
        pi = torch.where(valid[:, None], block.pi_prior.to(dtype=z.dtype),
                         torch.zeros_like(block.pi_prior, dtype=z.dtype))
        if not torch.isfinite(pi).all():
            raise ValueError("valid pi rows must be finite")
        gate = valid.to(dtype=z.dtype)
        if block.pi_confidence is not None:
            confidence = torch.where(valid, block.pi_confidence.to(dtype=z.dtype),
                                     torch.zeros_like(gate))
            gate = gate * confidence
        h = z.unsqueeze(1) + self.type_embedding.unsqueeze(0) + self.pi_embedding(pi.unsqueeze(-1))
        h = self.type_initial_norm(h) * gate[:, None, None]

        lr_values = lr_observed = None
        if block.lr_prior is not None:
            expected_lr = (n, self.config.n_cell_types, self.config.n_cell_types)
            if tuple(block.lr_prior.shape) != expected_lr:
                raise ValueError("lr_prior must be [N,K,K]")
            lr_mask = block.lr_valid
            if lr_mask is None:
                lr_mask = torch.ones(expected_lr, dtype=torch.bool, device=z.device)
            elif lr_mask.shape == (n,):
                lr_mask = lr_mask[:, None, None].expand(expected_lr)
            elif tuple(lr_mask.shape) != expected_lr:
                raise ValueError("lr_valid must be boolean [N] or [N,K,K]")
            if lr_mask.dtype != torch.bool:
                raise ValueError("lr_valid must be boolean")
            lr_mask = lr_mask & valid[:, None, None]
            raw_lr = block.lr_prior.to(dtype=z.dtype)
            lr_values = torch.where(lr_mask, raw_lr, torch.zeros_like(raw_lr))
            if not torch.isfinite(lr_values).all():
                raise ValueError("observed LR prior values must be finite")
            lr_observed = lr_mask.to(dtype=z.dtype)
        return h, pi, gate, lr_values, lr_observed

    def _stage(self, layers: nn.ModuleList, z: Tensor, h: Optional[Tensor],
               edges: Tensor, group_values: Tensor, group_indices: list[Tensor],
               spatial: bool, block: ObservationBlock, pi: Optional[Tensor],
               pi_gate: Optional[Tensor], lr_values: Optional[Tensor],
               lr_observed: Optional[Tensor]) -> StageOutput:
        assignments = []
        s = tokens = mass = region_graph = None
        for layer in layers:
            z, h, s, tokens, mass, region_graph = layer(
                z, h, edges, group_indices, spatial, block.u,
                pi, pi_gate, lr_values, lr_observed)
            if s is not None:
                assignments.append(s)
        if spatial:
            # Reporting/readout is aligned to *final* z, not the pre-backflow
            # state.  Layer assignments above are the S used in computation.
            s = layers[-1].partition(z, edges, block.u)
            tokens, mass, region_graph = _pool_regions(s, z, edges, group_indices)
        pooled = torch.stack([z.index_select(0, indices).mean(dim=0)
                              for indices in group_indices]).mean(dim=0)
        return StageOutput(z=z, h=h, s=s, pooled=pooled, edge_index=edges,
                           region_tokens=tokens, region_mass=mass,
                           region_graph=region_graph, group_values=group_values,
                           layer_assignments=assignments, spatial_enabled=spatial)

    def _condition_context(self, block: ObservationBlock, z: Tensor) -> Tensor:
        if block.transition_mode == 'regimen':
            from .drug_encoding import normalize_regimen
            if self.regimen_encoder is None:
                raise ValueError('regimen encoder is not configured')
            regimen = normalize_regimen(block.regimen, self.config, require_complete=True)
            condition = self.regimen_encoder(regimen)
            known = True
        else:
            known = block.condition_id >= 0
            if known:
                if block.condition_id >= self.config.n_conditions:
                    raise ValueError("condition_id outside configured vocabulary")
                condition = self.condition_embedding.weight[block.condition_id]
            else:
                if block.transition_mode == "drug":
                    raise ValueError("drug transition requires a known condition")
                condition = self.unknown_condition
        # Never even read the unavailable horizon's numeric value.
        horizon = float(block.horizon) if block.horizon_known else 0.0
        time_value = math.copysign(math.log1p(abs(horizon)), horizon)
        metadata = z.new_tensor([float(known), float(block.horizon_known), time_value])
        mode_index = 1 if block.transition_mode in ("drug", "regimen") else 0
        context = condition + self.condition_metadata(metadata)
        context = context + self.transition_mode_embedding.weight[mode_index]
        return self.condition_norm(context)

    def forward(self, block: ObservationBlock, *, unit_context: Optional[Tensor] = None) -> dict[str, Optional[StageOutput]]:
        from .data.graphs import build_spatial_graph

        # Nothing on this path accesses condition, horizon, mode, or targets.
        # Optional context must be a caller-validated BASELINE-only covariate;
        # the numeric tensor alone cannot prove its provenance.
        z = self.encoder(block)
        if unit_context is not None:
            if not isinstance(unit_context, Tensor) or unit_context.shape != z.shape:
                raise ValueError('unit_context must have shape [N,d_model]')
            if unit_context.dtype != z.dtype or unit_context.device != z.device:
                raise ValueError('unit_context must use the encoded model dtype and device')
            if not bool(torch.isfinite(unit_context).all()):
                raise ValueError('unit_context must contain finite values')
            z = z + unit_context
            if not bool(torch.isfinite(z).all()):
                raise ValueError('unit_context overflowed the baseline representation')
        groups = (torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
                  if block.group_ids is None else block.group_ids)
        if groups.shape != (z.shape[0],) or groups.dtype != torch.long:
            raise ValueError("group_ids must be long [N]")
        group_values = torch.unique(groups, sorted=True)
        group_indices = [torch.nonzero(groups == group, as_tuple=False).flatten()
                         for group in group_values]
        spatial = block.pos is not None
        edges = build_spatial_graph(block.pos, groups, k=self.config.k_neighbors,
                                    max_distance=self.config.max_distance)
        edges = edges.to(device=z.device, dtype=torch.long)
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("spatial graph must have shape [2,E]")
        if edges.numel() and (groups[edges[0]] != groups[edges[1]]).any():
            raise ValueError("spatial graph contains forbidden cross-group edges")
        h, pi, pi_gate, lr_values, lr_observed = self._type_inputs(block, z)
        baseline = self._stage(self.base_layers, z, h, edges, group_values,
                               group_indices, spatial, block, pi, pi_gate,
                               lr_values, lr_observed)

        if block.transition_mode == "disabled":
            return {"baseline": baseline, "conditional": None}
        if block.transition_mode not in ("cohort", "drug", "regimen"):
            raise ValueError("transition_mode must be disabled, cohort, drug, or regimen")
        context = self._condition_context(block, baseline.z)
        transition_z = self.transition_seed_norm(baseline.z + context.unsqueeze(0))
        transition_h = baseline.h
        if transition_h is not None:
            transition_h = transition_h + self.condition_to_type(context)[None, None, :] * pi_gate[:, None, None]
        conditional = self._stage(self.transition_layers, transition_z, transition_h,
                                  edges, group_values, group_indices, spatial,
                                  block, pi, pi_gate, lr_values, lr_observed)
        return {"baseline": baseline, "conditional": conditional}
