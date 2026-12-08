"""One shared virtual model plus genuine masked-expression reconstruction.

Research only. No new physical section, cell migration, or clinical validity is
claimed. The original modules are deliberately unchanged.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .basic_input import masked_view
from .feature_registry import FeatureRegistry
from .schemas import ModelConfig, ObservationBlock
from .virtual_pipeline import VirtualBCModel

JOINT_FORMAT = "bc-joint-model-v1"


class JointBCModel(nn.Module):
    """A/B/C use the very same ``virtual.core`` parameter objects."""

    def __init__(self, config: ModelConfig, registry: FeatureRegistry, *,
                 condition_names, response_endpoint_names, staig_adapter=None):
        super().__init__()
        if not isinstance(registry, FeatureRegistry):
            raise TypeError("a frozen feature registry is required")
        self.registry = registry
        self.config = config
        virtual_type = VirtualBCModel
        if staig_adapter is not None:
            from .joint_staig import JointSTAIGAdapter
            from .staig_virtual_bridge import STAIGVirtualBCModel
            if not isinstance(staig_adapter, JointSTAIGAdapter) or staig_adapter.d_model != config.d_model:
                raise ValueError("invalid STAIG adapter for joint model")
            if not set(staig_adapter.feature_names) <= set(registry.keys):
                raise ValueError("STAIG panel is not in the frozen joint registry")
            virtual_type = STAIGVirtualBCModel
        self.staig_adapter = staig_adapter
        self.virtual = virtual_type(
            config, registry=registry, condition_names=condition_names,
            response_endpoint_names=response_endpoint_names,
            allow_cell_geometry=False)
        self.reconstruction_head = nn.Linear(config.d_model, config.n_features)
        self._contract = {
            "format": JOINT_FORMAT,
            "registry": {"keys": list(registry.keys),
                         "reference_version": registry.reference_version,
                         "source_scope": registry.source_scope,
                         "sha256": registry.sha256},
            "virtual_contract": self.virtual.get_extra_state(),
            "reconstruction": "linear-panel-decoder-v1",
            "geometry": "disabled",
        }
        self.register_load_state_dict_pre_hook(self._check_load)

    @property
    def core(self):
        return self.virtual.core

    def get_extra_state(self):
        contract = copy.deepcopy(self._contract)
        if self.staig_adapter is not None:
            contract["staig_fusion"] = self.staig_adapter.contract()
        return contract

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError("joint checkpoint semantic contract mismatch")

    def _check_load(self, module, state_dict, prefix, *args):
        if state_dict.get(prefix + "_extra_state") != self.get_extra_state():
            raise RuntimeError("joint checkpoint semantic contract mismatch")
        if state_dict.get(prefix + "virtual._extra_state") != self.virtual.get_extra_state():
            raise RuntimeError("virtual checkpoint semantic contract mismatch")

    def clean_block(self, block: ObservationBlock, *, condition_id=-1,
                    transition_mode="disabled", endpoint_id=0):
        """Do not rewrite the actual observation phase or consume target priors."""
        if not isinstance(block, ObservationBlock):
            raise TypeError("block must be ObservationBlock")
        self.virtual._config_unchanged()
        self.virtual._input_dtype_required(block)
        self.virtual._type_vocabulary_required(block)
        return replace(block, targets={}, target_masks={}, pi_prior=None,
                       pi_valid=None, pi_confidence=None, lr_prior=None,
                       lr_valid=None, u=None, regimen=None, condition_id=condition_id,
                       transition_mode=transition_mode, endpoint_id=endpoint_id,
                       horizon_known=False, horizon=0., density_enabled=False,
                       target_area=None)

    def reconstruct(self, block, x, visible):
        clean = self.clean_block(block)
        clean = replace(clean, x=torch.where(visible, x, torch.zeros_like(x)),
                        feature_mask=visible)
        fusion = None
        if self.staig_adapter is None:
            output = self.core(clean)
        else:
            context, fusion = self.staig_adapter.context(
                clean, self.registry, measured_mask=block.expanded_feature_mask)
            output = self.core(clean, unit_context=context)
        ids = clean.feature_ids
        prediction = F.linear(
            output["baseline"].z,
            self.reconstruction_head.weight.index_select(0, ids),
            self.reconstruction_head.bias.index_select(0, ids))
        result = {"prediction": prediction, "representation": output["baseline"].z,
                  "region_probs": output["region_probs"], "baseline": output["baseline"]}
        if fusion is not None:
            result["staig_fusion"] = fusion
        return result

    def forward_reconstruction(self, block, *, mask_probability=0.3, generator=None):
        x, visible, target = masked_view(block.x, block.expanded_feature_mask,
                                        probability=mask_probability, generator=generator)
        output = self.reconstruct(block, x, visible)
        output.update(target_mask=target, visible_mask=visible)
        return output

    def forward_context(self, blocks, *, condition_id=-1, transition_mode="disabled",
                        endpoint_id=0):
        clean = [self.clean_block(b, condition_id=condition_id,
                                 transition_mode=transition_mode, endpoint_id=endpoint_id)
                 for b in blocks]
        # VirtualBCModel independently rejects every non-baseline input.
        if self.staig_adapter is None:
            return self.virtual.forward_patient(clean)
        if any(b.metadata.get("input_phase") != "baseline" for b in clean):
            raise ValueError("STAIG B/C inputs must be baseline")
        parts = [self.staig_adapter.context(b, self.registry) for b in clean]
        output = self.virtual.forward_patient(clean, unit_contexts=[c for c, _ in parts])
        output["staig_fusion"] = [status for _, status in parts]
        return output
