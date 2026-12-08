"""Optional native STAIG fusion. No data IO, implicit fit, or invented coordinates.

STAIG imports are lazy; BC-only checkpoints never require the dependency.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import re
import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn

FORMAT = "bc-joint-staig-v1"
MASK_POLICY = "source-complete-panel; A-same-masked-x-visible-mask; BC-baseline-full; no-embedding-cache"
_CONFIG_KEYS = {"in_dim", "hidden_dim", "proj_dim", "n_layers", "activation"}


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def parameter_sha(net):
    digest = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _native_model():
    try:
        from staig.model import STAIGNet
    except ImportError as exc:
        raise ImportError("Native STAIG dependencies required for enabled fusion; prepare the STAIG checkout on PYTHONPATH") from exc
    return STAIGNet


def _source_contract():
    model_module = importlib.import_module("staig.model")
    root = Path(model_module.__file__).resolve().parent
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
             for name in ("model.py", "train.py", "loss.py", "augment.py", "graph.py", "_config.py")}
    project = (root.parent / "pyproject.toml").read_text()
    version = re.search(r'^version\s*=\s*"([^\"]+)"', project, flags=re.MULTILINE)
    if version is None:
        raise ValueError("native checkout must declare its source version")
    return {"implementation": "staig.STAIGNet", "version": version.group(1), "source_files_sha256": files,
            "source_sha256": _sha(files)}


def _config(config, width):
    result = {"in_dim": width, "hidden_dim": 64, "proj_dim": 64, "n_layers": 1, "activation": "prelu"}
    if config is not None:
        if not isinstance(config, dict) or set(config) - _CONFIG_KEYS:
            raise ValueError("only registered STAIGNet constructor fields are accepted")
        result.update(config)
    if result["in_dim"] != width or any(type(result[k]) is not int or result[k] < 1
                                       for k in ("in_dim", "hidden_dim", "proj_dim", "n_layers")):
        raise ValueError("invalid native network dimensions")
    if result["activation"] not in ("prelu", "relu"):
        raise ValueError("unsupported native activation")
    return result


def native_graph(x, pos, group_ids, n_neighbors):
    """Official STAIG spatial graph, using real positions and explicit groups."""
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp
    from staig.graph import spatial_neighbors
    data = ad.AnnData(X=x.detach().cpu().numpy())
    data.obsm["spatial"] = pos.detach().cpu().numpy()
    data.obs["_joint_group"] = [str(v) for v in group_ids.detach().cpu().tolist()]
    spatial_neighbors(data, n_neighbors=n_neighbors, batch_key="_joint_group")
    adj = sp.csr_matrix(data.obsp["spatial_connectivities"])
    adj.sort_indices()
    upper = sp.triu(adj, k=1).tocoo()
    r = torch.as_tensor(upper.row.astype(np.int64), device=x.device)
    c = torch.as_tensor(upper.col.astype(np.int64), device=x.device)
    edges = torch.stack((torch.cat((r, c)), torch.cat((c, r))))
    if edges.numel() and not torch.equal(group_ids[edges[0]], group_ids[edges[1]]):
        raise RuntimeError("native graph crossed physical group boundary")
    return adj, edges


class JointSTAIGAdapter(nn.Module):
    def __init__(self, feature_names, preprocessing_sha256, d_model, *, net_config=None,
                 n_neighbors=5):
        super().__init__()
        names = tuple(feature_names)
        if not names or len(set(names)) != len(names) or any(not isinstance(k, str) or not k.startswith("RNA:") for k in names):
            raise ValueError("feature_names must be unique canonical RNA keys in panel order")
        if not isinstance(preprocessing_sha256, str) or len(preprocessing_sha256) != 64 or any(c not in "0123456789abcdef" for c in preprocessing_sha256):
            raise ValueError("train-fit preprocessing SHA256 required")
        if type(d_model) is not int or d_model < 1 or type(n_neighbors) is not int or n_neighbors < 1:
            raise ValueError("invalid adapter dimensions/neighbors")
        self.feature_names = names
        self.preprocessing_sha256 = preprocessing_sha256
        self.d_model, self.n_neighbors = d_model, n_neighbors
        self.net_config = _config(net_config, len(names))
        self.net = _native_model()(**self.net_config)
        self.projection = nn.Linear(self.net_config["hidden_dim"], d_model, bias=False)
        self.source = _source_contract()
        self.fit_record = {"status": "untrained", "successful_steps": 0, "record_ids": [], "patient_ids": [],
                           "isolation_keys": [], "unit_ids_sha256": None}
        self.projection_consumed_steps = 0
        self._freeze()

    def _freeze(self):
        self.net.requires_grad_(False)
        self.net.eval()

    def train(self, mode=True):
        super().train(mode)
        self._freeze()
        return self

    def contract(self):
        return copy.deepcopy({"format": FORMAT, "factory": "staig.model.STAIGNet",
            "net_config": self.net_config, "feature_names": list(self.feature_names),
            "n_features": len(self.feature_names), "preprocessing_sha256": self.preprocessing_sha256,
            "d_model": self.d_model, "n_neighbors": self.n_neighbors, "embedding": "encoder",
            "source": self.source, "feature_mask_policy": MASK_POLICY, "pretraining": self.fit_record,
            "frozen": True, "projection_consumed_steps": self.projection_consumed_steps,
            "net_parameters_sha256": getattr(self, "_expected_net_sha", None) or parameter_sha(self.net)})

    @classmethod
    def from_contract(cls, contract):
        if contract.get("factory") != "staig.model.STAIGNet" or contract.get("format") != FORMAT:
            raise ValueError("unregistered STAIG factory")
        obj = cls(contract["feature_names"], contract["preprocessing_sha256"], contract["d_model"],
                  net_config=contract["net_config"], n_neighbors=contract["n_neighbors"])
        if obj.source != contract["source"]:
            raise ValueError("native STAIG source hash mismatch")
        obj.fit_record = copy.deepcopy(contract["pretraining"])
        obj.projection_consumed_steps = contract["projection_consumed_steps"]
        if type(obj.projection_consumed_steps) is not int or obj.projection_consumed_steps < 0:
            raise ValueError("invalid projection coverage")
        # Weights are loaded strictly by JointBCModel; preserve expected hash until then.
        obj._expected_net_sha = contract["net_parameters_sha256"]
        expected = obj.contract()
        expected["net_parameters_sha256"] = obj._expected_net_sha
        if expected != contract:
            raise ValueError("unsupported fusion contract")
        return obj

    def eligibility(self, block, registry, *, measured_mask=None):
        """Only original measurement MASK may be supplied for A qualification."""
        if block.modality != "rna":
            return None, "non_rna"
        if block.pos is None:
            return None, "no_coordinates"
        if block.group_ids is None:
            return None, "no_physical_group_ids"
        n = block.x.shape[0]
        if n == 0 or block.pos.ndim != 2 or block.pos.shape[0] != n or block.pos.shape[1] < 2 or not bool(torch.isfinite(block.pos).all()):
            return None, "invalid_coordinates"
        if tuple(block.group_ids.shape) != (n,) or block.group_ids.dtype != torch.long:
            return None, "invalid_physical_group_ids"
        meta = block.metadata
        units = meta.get("unit_ids")
        if not isinstance(units, (list, tuple)) or len(units) != n or any(not isinstance(u, str) or not u for u in units) or len(set(units)) != n:
            return None, "missing_or_duplicate_unit_ids"
        if meta.get("staig_preprocessing_sha256") != self.preprocessing_sha256:
            return None, "preprocessing_mismatch"
        ids = block.feature_ids.detach().cpu().tolist()
        if len(set(ids)) != len(ids) or any(i < 0 or i >= registry.n_features for i in ids):
            return None, "invalid_feature_ids"
        keys = [registry.keys[i] for i in ids]
        if list(meta.get("selected_canonical_keys", [])) != keys:
            return None, "feature_alignment_mismatch"
        sources = meta.get("staig_source_feature_keys")
        if not isinstance(sources, (list, tuple)) or len(sources) != len(keys) or any(not isinstance(s, str) or not s for s in sources) or len(set(sources)) != len(sources):
            return None, "nonunique_or_missing_source_feature_keys"
        if not set(self.feature_names) <= set(keys):
            return None, "incomplete_panel"
        columns = torch.tensor([keys.index(k) for k in self.feature_names], dtype=torch.long, device=block.x.device)
        measured = block.expanded_feature_mask if measured_mask is None else measured_mask
        if measured.shape != block.x.shape or measured.dtype != torch.bool or not bool(measured[:, columns].all()):
            return None, "panel_not_completely_measured"
        return columns, None

    def context(self, block, registry, *, measured_mask=None):
        columns, reason = self.eligibility(block, registry, measured_mask=measured_mask)
        if reason is not None:
            return None, {"status": "not_fused", "reason": reason}
        if self.fit_record.get("status") != "fitted" or self.fit_record.get("successful_steps", 0) < 1:
            return None, {"status": "not_fused", "reason": "native_net_untrained"}
        # No original x, cached embedding, target or prior can enter this function.
        visible = block.expanded_feature_mask[:, columns]
        x = torch.where(visible, block.x[:, columns], torch.zeros_like(block.x[:, columns]))
        if not bool(torch.isfinite(x).all()):
            raise ValueError("nonfinite visible STAIG inputs")
        _, edge_index = native_graph(x, block.pos, block.group_ids, self.n_neighbors)
        self._freeze()
        with torch.no_grad():
            z, _ = self.net(x, edge_index)
        context = self.projection(z.detach())
        if not bool(torch.isfinite(context).all()):
            raise FloatingPointError("nonfinite projected STAIG context")
        return context, {"status": "fused", "projection_status": "trained" if self.projection_consumed_steps else "untrained",
                         "unit_ids_sha256": _sha(list(block.metadata["unit_ids"])),
                         "feature_names": list(self.feature_names)}

    def record_optimizer_step(self):
        # Called only after a successful real downstream optimizer step.
        if any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0)
               for p in self.projection.parameters()):
            self.projection_consumed_steps += 1



def _source_balanced(eligible, steps, seed):
    """Equal source exposure independent of record count/input order."""
    groups = {}
    for entry in eligible:
        groups.setdefault(entry[0]["source_id"], []).append(entry)
    sources = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(sources)
    for source in sorted(groups):
        groups[source].sort(key=lambda entry: entry[0]["record_id"])
        random.Random(_sha([seed, source])).shuffle(groups[source])
    for index in range(steps):
        source = sources[index % len(sources)]
        entries = groups[source]
        yield entries[(index // len(sources)) % len(entries)]


def fit_joint_staig(model, train_data, *, steps=8, seed=20261208, lr=1e-3,
                    tau=0.5, drop_feature_rates=(0.2, 0.3), fixed_drop_prob=0.2):
    """Explicit train-only native graph-contrastive budget; no validation argument.

    Inputs already carry frozen train-fit scaling: NO second scaling/HVG/PCA fit.
    One approved observation per step; graphs and negatives stay within groups.
    """
    from .joint_training import _check_bundle, _hospital
    adapter = model.staig_adapter
    if adapter is None:
        raise ValueError("fusion must be explicitly enabled")
    if type(steps) is not int or steps < 1 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("positive steps and valid seed required")
    if not math.isfinite(lr) or not math.isfinite(tau) or not 0 < lr <= 1 or not 0 < tau or len(drop_feature_rates) != 2 or any(not 0 <= r < 1 for r in drop_feature_rates) or not 0 <= fixed_drop_prob < 1:
        raise ValueError("invalid native fit hyperparameters")
    by_id = _check_bundle(model, train_data, "train")
    if adapter.fit_record["successful_steps"] or adapter.projection_consumed_steps:
        raise RuntimeError("refusing to refit an initialized fusion; create a new adapter")
    eligible, unavailable = [], []
    for obs in by_id.values():
        if any(_hospital(obs.get(k)) for k in ("patient_key", "isolation_key", "source_id", "sample_id", "record_id")):
            raise PermissionError("hospital pretraining is sealed")
        columns, reason = adapter.eligibility(obs["block"], model.registry)
        if reason is None:
            eligible.append((obs, columns))
        else:
            unavailable.append({"record_id": obs["record_id"], "status": "not_fused", "reason": reason})
    if not eligible:
        raise ValueError("no eligible train-only complete spatial RNA panel")
    from staig.augment import EdgeSampler, drop_features
    from staig.loss import GraphStructure, neighbor_contrastive_loss
    parameter = next(adapter.net.parameters())
    if parameter.device.type != "cpu":
        raise ValueError("initial native fit budget supports CPU only")
    histories, used, graph_scopes = [], [], {}
    before = parameter_sha(adapter.net)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            # Seed controls native initialization as well as augmentation; projection stays downstream-owned.
            fresh = _native_model()(**adapter.net_config).to(device=parameter.device, dtype=parameter.dtype)
            adapter.net.load_state_dict(fresh.state_dict(), strict=True)
            before = parameter_sha(adapter.net)
            adapter.net.requires_grad_(True)
            optimizer = torch.optim.Adam(adapter.net.parameters(), lr=lr, weight_decay=0.)
            for step, (obs, columns) in enumerate(_source_balanced(eligible, steps, seed)):
                block = obs["block"].to(parameter.device)
                x = block.x[:, columns.to(parameter.device)].detach()
                if not bool(torch.isfinite(x).all()):
                    raise ValueError("nonfinite native pretraining inputs")
                adj, _ = native_graph(x, block.pos, block.group_ids, adapter.n_neighbors)
                if adj.nnz == 0:
                    raise ValueError("native pretraining requires measured within-group spatial edges")
                graph_scopes[obs["record_id"]] = {"source_sha256": obs["source_sha256"],
                    "n_units": len(x), "n_directed_edges": int(adj.nnz),
                    "unit_ids_sha256": _sha(block.metadata["unit_ids"]),
                    "group_ids_sha256": _sha(block.group_ids.cpu().tolist()),
                    "position_sha256": _sha(block.pos.cpu().tolist()),
                    "input_sha256": _sha(x.cpu().tolist()),
                    "feature_names": list(adapter.feature_names)}
                graph = GraphStructure(adj.indptr, adj.indices, len(x), parameter.device)
                sampler = EdgeSampler.from_csr(adj, None, len(x), parameter.device,
                    seed=seed + step, n_samples=2, fixed_prob=fixed_drop_prob)
                generator = torch.Generator(device="cpu").manual_seed(seed + step + 1)
                adapter.net.train()
                optimizer.zero_grad(set_to_none=True)
                _, h1 = adapter.net(drop_features(x, drop_feature_rates[0], generator), sampler.sample())
                _, h2 = adapter.net(drop_features(x, drop_feature_rates[1], generator), sampler.sample())
                loss = neighbor_contrastive_loss(h1, h2, graph, tau, "batch", block.group_ids,
                                                 chunk_size=256, n_negatives=None, variant="full")
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite native contrastive loss")
                loss.backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in adapter.net.parameters()):
                    raise FloatingPointError("nonfinite native gradients")
                optimizer.step()
                if any(not bool(torch.isfinite(p).all()) for p in adapter.net.parameters()):
                    raise FloatingPointError("nonfinite native parameters")
                histories.append(float(loss.detach()))
                used.append(obs)
    except Exception:
        adapter.fit_record = {"status": "failed", "successful_steps": len(histories), "record_ids": [o["record_id"] for o in used],
                              "source_ids": sorted({o["source_id"] for o in used}),
                              "patient_ids": [], "isolation_keys": [], "unit_ids_sha256": None}
        raise
    finally:
        adapter._freeze()
    adapter.fit_record = {"status": "fitted", "successful_steps": len(histories), "seed": seed,
        "record_ids": sorted({o["record_id"] for o in used}),
        "source_ids": sorted({o["source_id"] for o in used}),
        "eligible_source_ids": sorted({o["source_id"] for o, _ in eligible}),
        "source_exposures": dict(sorted(Counter(o["source_id"] for o in used).items())),
        "scheduler": "seeded-source-balanced-record-round-robin-v1",
        "sampling_events": [{"step": i + 1, "source_id": o["source_id"], "record_id": o["record_id"]} for i, o in enumerate(used)],
        "patient_ids": sorted({o["patient_key"] for o in used if o["patient_key"] is not None}),
        "isolation_keys": sorted({o["isolation_key"] for o in used}),
        "unit_ids_sha256": _sha(sorted((o["record_id"], list(o["block"].metadata["unit_ids"])) for o in {o["record_id"]: o for o in used}.values())),
        "training_scope": "train-only; observation-local real-group graph and within-group negatives",
        "statistics_fit": "none; input is existing train-fit transformed ObservationBlock.x",
        "lr": lr, "tau": tau, "drop_feature_rates": list(drop_feature_rates), "fixed_drop_prob": fixed_drop_prob,
        "loss": "staig.loss.neighbor_contrastive_loss/full", "history": histories,
        "initial_net_parameters_sha256": before, "graph_scopes": graph_scopes, "unavailable": unavailable}
    return adapter.contract()
