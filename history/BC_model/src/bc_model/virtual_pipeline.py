"""Optional virtual-tissue wrapper around the unchanged BC research prototype.

All new outputs are model predictions, not measured tissue or clinical advice.
ECM alignment, phase, patient identity and treatment provenance are caller
assertions that must be verified independently. The wrapper is opt-in and its
checkpoints are distinct from existing ``BCModel`` checkpoints.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional

import torch
from torch import Tensor, nn

from .model import BCModel
from .schemas import ModelConfig, ObservationBlock, normalize_checkpoint_config
from .virtual_tissue import VirtualTissueHead
from .ecm_communication import ECMHead
from .survival import PatientSurvivalHead


def _fixed_vocabulary(values, size, name):
    if values is None:
        return None
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(name + ' must be an ordered vocabulary')
    result = tuple(values)
    if (len(result) != size or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in result)
            or len(set(result)) != len(result)):
        raise ValueError(name + ' must contain unique, trimmed nonempty names')
    return result


class VirtualBCModel(nn.Module):
    """Add per-unit conditional states, optional measured ECM and survival.

    ``n_ecm_features`` denotes named measured ECM channels, not RNA genes.
    ECM observations must be explicitly declared as spatially registered and
    accompanied by physical positions, group IDs, anchor indices and baseline
    patient/sample provenance declarations. Their embedding is fused into the
    baseline unit representation without altering expression measurements. No
    observed post-treatment features or clinical outcomes enter prediction.
    ``survival_time_edges=None`` disables survival, rather than inventing bins.
    Baseline x, positions, and ECM values must use the model floating dtype;
    no implicit spatial-coordinate downcast is performed.

    ``allow_cell_geometry`` only permits cell-geometry proposals when a block
    additionally declares ``metadata['spatial_unit'] == 'cell'`` and supplies
    measured coordinates. It never enables proposals for a spot or unknown
    unit. Geometry and biological/clinical validity require separate training
    and independent verification.
    """

    def __init__(self, config: ModelConfig, registry=None, *,
                 n_ecm_features: int = 0,
                 ecm_channel_names: Optional[Iterable[str]] = None,
                 cell_type_names: Optional[Iterable[str]] = None,
                 condition_names: Optional[Iterable[str]] = None,
                 response_endpoint_names: Optional[Iterable[str]] = None,
                 survival_time_edges: Optional[Iterable[float]] = None,
                 n_survival_endpoints: int = 2,
                 survival_endpoint_names: Optional[Iterable[Mapping]] = None,
                 allow_cell_geometry: bool = False):
        super().__init__()
        if isinstance(n_ecm_features, bool) or not isinstance(n_ecm_features, int) or n_ecm_features < 0:
            raise ValueError('n_ecm_features must be a nonnegative integer')
        if not isinstance(allow_cell_geometry, bool):
            raise ValueError('allow_cell_geometry must be bool')
        self.config = config.validate()
        self._config_snapshot = dict(self.config.to_dict())
        self.core = BCModel(config, registry=registry)
        self.virtual_head = VirtualTissueHead(config.d_model, config.n_features, config.n_cell_types)
        self.allow_cell_geometry = allow_cell_geometry
        self.n_ecm_features = n_ecm_features
        self.condition_names = _fixed_vocabulary(condition_names, config.n_conditions, 'condition_names')
        self.response_endpoint_names = _fixed_vocabulary(response_endpoint_names, config.n_response_endpoints,
                                                         'response_endpoint_names')
        if cell_type_names is None:
            self.cell_type_names = None
        else:
            if isinstance(cell_type_names, (str, bytes)):
                raise ValueError('cell_type_names must be an explicit vocabulary')
            type_names = tuple(cell_type_names)
            if len(type_names) != config.n_cell_types or any(not isinstance(v, str) or not v.strip() for v in type_names) or len(set(type_names)) != len(type_names):
                raise ValueError('cell_type_names must be unique nonempty names [K]')
            self.cell_type_names = type_names
        if n_ecm_features:
            if isinstance(ecm_channel_names, (str, bytes)) or ecm_channel_names is None:
                raise ValueError('explicit fixed ecm_channel_names are required')
            names = tuple(ecm_channel_names)
            if len(names) != n_ecm_features or any(not isinstance(v, str) or not v.strip() for v in names) or len(set(names)) != len(names):
                raise ValueError('ecm_channel_names must be unique nonempty names [C]')
            self.ecm_channel_names = names
            self.ecm_encoder = nn.Sequential(
                nn.Linear(2 * n_ecm_features, config.d_model), nn.SiLU(),
                nn.Linear(config.d_model, config.d_model, bias=False))
            self.ecm_head = ECMHead(config.d_model, n_ecm_features)
        else:
            if ecm_channel_names is not None:
                raise ValueError('ecm_channel_names require n_ecm_features > 0')
            self.ecm_channel_names = None
            self.ecm_encoder = None
            self.ecm_head = None
        self.survival_head = (None if survival_time_edges is None else
                              PatientSurvivalHead(config.d_model, survival_time_edges,
                                                  n_endpoints=n_survival_endpoints))
        if survival_endpoint_names is None:
            self.survival_endpoint_names = None
        else:
            if isinstance(survival_endpoint_names, (str, bytes, Mapping)):
                raise ValueError('survival_endpoint_names must be an ordered list of typed descriptors')
            descriptors = tuple(survival_endpoint_names)
            if self.survival_head is None or len(descriptors) != self.survival_head.n_endpoints:
                raise ValueError('survival_endpoint_names must match the configured survival endpoints')
            names = []
            for item in descriptors:
                if not isinstance(item, Mapping) or set(item) != {'type', 'value'}:
                    raise ValueError('each survival endpoint must have type and value')
                kind, value = item['type'], item['value']
                if kind == 'string' and isinstance(value, str) and value and value.strip() == value:
                    names.append((kind, value))
                elif kind == 'integer' and type(value) is int and value >= 0:
                    names.append((kind, value))
                else:
                    raise ValueError('survival endpoint must have a valid typed name')
            if len(set(names)) != len(names):
                raise ValueError('survival endpoint names must be unique')
            self.survival_endpoint_names = tuple(names)
        self._configured_survival_edges = (None if self.survival_head is None else
                                           tuple(float(x) for x in self.survival_head.time_edges.tolist()))
        self._configured_survival_endpoints = (None if self.survival_head is None else
                                               self.survival_head.n_endpoints)
        self.register_load_state_dict_pre_hook(self._validate_checkpoint_contract)

    def _validate_checkpoint_contract(self, module, state_dict, prefix, local_metadata,
                                      strict, missing_keys, unexpected_keys, error_msgs):
        """Fail before weight mutation if a checkpoint changes semantic meaning."""
        state = state_dict.get(prefix + '_extra_state')
        if not self._extra_state_matches(state):
            raise RuntimeError('checkpoint virtual model contract differs from configured registry, ECM channels, survival bins or geometry')
        if self.survival_head is not None:
            saved = state_dict.get(prefix + 'survival_head._time_edges_bits')
            expected = self.survival_head._time_edges_bits
            if (not isinstance(saved, Tensor) or saved.dtype != expected.dtype or saved.shape != expected.shape
                    or not torch.equal(saved.detach().cpu(), expected.detach().cpu())):
                raise RuntimeError('checkpoint survival time edges differ from the configured contract')

    def get_extra_state(self):
        """Persist semantic vocabularies, not only the sizes of weight tensors."""
        return {'format': 'bc-virtual-contract-v1',
                'model_config': dict(self._config_snapshot),
                'registry_sha256': self.config.feature_registry_sha256,
                'cell_type_names': None if self.cell_type_names is None else list(self.cell_type_names),
                'condition_names': None if self.condition_names is None else list(self.condition_names),
                'response_endpoint_names': None if self.response_endpoint_names is None else list(self.response_endpoint_names),
                'ecm_channel_names': None if self.ecm_channel_names is None else list(self.ecm_channel_names),
                'survival_time_edges': None if self._configured_survival_edges is None else list(self._configured_survival_edges),
                'survival_endpoint_names': None if self.survival_endpoint_names is None else
                    [{'type': name[0], 'value': name[1]} for name in self.survival_endpoint_names],
                'n_survival_endpoints': self._configured_survival_endpoints,
                'allow_cell_geometry': self.allow_cell_geometry}

    def _extra_state_matches(self, state):
        if not isinstance(state, dict) or not isinstance(state.get('model_config'), dict):
            return False
        try:
            normalized = {**state, 'model_config': normalize_checkpoint_config(state['model_config'])}
        except ValueError:
            return False
        return normalized == self.get_extra_state()

    def set_extra_state(self, state):
        if not self._extra_state_matches(state):
            raise RuntimeError('checkpoint virtual model contract differs from configured registry, ECM channels, survival bins or geometry')

    def _config_unchanged(self) -> None:
        if self.config.to_dict() != self._config_snapshot:
            raise RuntimeError('model configuration changed after construction; build a new model')

    @staticmethod
    def _baseline_required(block: ObservationBlock) -> None:
        if not isinstance(block, ObservationBlock):
            raise ValueError('baseline input must be an ObservationBlock')
        if not isinstance(block.metadata, dict) or block.metadata.get('input_phase') != 'baseline':
            raise ValueError('Virtual-tissue prediction requires caller-declared baseline input_phase')
        for name in ('horizon_known', 'density_enabled'):
            if type(getattr(block, name)) is not bool:
                raise ValueError(name + ' must be a boolean')
        for name in ('condition_id', 'endpoint_id', 'assay_id', 'unit_id'):
            if type(getattr(block, name)) is not int:
                raise ValueError(name + ' must be a non-boolean integer')

    def _type_vocabulary_required(self, block: ObservationBlock) -> None:
        for name in ('cell_type_names', 'condition_names', 'response_endpoint_names'):
            expected = getattr(self, name)
            if expected is not None:
                declared = block.metadata.get(name)
                if not isinstance(declared, (list, tuple)) or tuple(declared) != expected:
                    raise ValueError('baseline ' + name + ' must exactly match the fixed model vocabulary')

    def _input_dtype_required(self, block: ObservationBlock) -> None:
        """Reject implicit downcasts of baseline measurements and priors."""
        reference = self.virtual_head.feature_embedding.weight
        for name in ('x', 'pos', 'pi_prior', 'pi_confidence', 'lr_prior', 'u'):
            value = getattr(block, name)
            if value is not None and (value.dtype != reference.dtype or value.device != reference.device):
                raise ValueError('baseline ' + name + ' must use the model floating dtype and device')

    @classmethod
    def _require_finite_outputs(cls, value, path='prediction') -> None:
        """Fail closed if a finite extreme input overflows inside the model."""
        if isinstance(value, Tensor):
            if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
                raise FloatingPointError(path + ' contains nonfinite model outputs')
        elif isinstance(value, Mapping):
            mask = value.get('mask')
            for key, child in value.items():
                if (key in ('values', 'change', 'uncertainty') and isinstance(child, Tensor)
                        and isinstance(mask, Tensor) and mask.dtype == torch.bool and mask.shape == child.shape):
                    cls._require_finite_outputs(child[mask], path + '.' + str(key))
                else:
                    cls._require_finite_outputs(child, path + '.' + str(key))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                cls._require_finite_outputs(child, path + '[' + str(index) + ']')
        elif hasattr(value, '__dataclass_fields__'):
            for key in value.__dataclass_fields__:
                cls._require_finite_outputs(getattr(value, key), path + '.' + key)

    @staticmethod
    def _patient_ids_required(blocks: list[ObservationBlock]) -> None:
        """Reject the dataclass defaults and placeholders as clinical identity."""
        patients, samples = [], []
        placeholders = {'', 'unknown', 'unk', 'none', 'nan', 'na', 'n/a', 'n.a.', 'null', '<na>',
                        'unavailable', 'missing', 'unassigned', 'not available', 'not applicable',
                        'placeholder', 'tbd', '-', '?', '未知', '未填写'}
        invalid_patient = placeholders | {'patient'}
        invalid_sample = placeholders | {'sample'}
        for block in blocks:
            if not isinstance(block.patient_id, str) or block.patient_id.strip().lower() in invalid_patient:
                raise ValueError('patient aggregation requires explicitly declared non-placeholder patient_id')
            if not isinstance(block.sample_id, str) or block.sample_id.strip().lower() in invalid_sample:
                raise ValueError('patient aggregation requires explicitly declared non-placeholder sample_id')
            patients.append(block.patient_id.strip())
            samples.append(block.sample_id.strip())
        if len(set(patients)) != 1:
            raise ValueError('patient blocks must share the same patient_id')
        if len(set(samples)) != len(samples):
            raise ValueError('patient block sample_id must be unique after trimming')
        if any(block.patient_id != block.patient_id.strip() or block.sample_id != block.sample_id.strip() for block in blocks):
            raise ValueError('patient_id and sample_id must not contain surrounding whitespace')

    def _augment_ecm(self, block: ObservationBlock, ecm: Optional[Mapping]):
        """Return a block, validated ECM and its baseline unit context.

        An absent or explicitly unregistered ECM object is not incorporated.
        Registration is a caller declaration, not independently proven here.
        Anchors may repeat, but must belong to the same physical group as each
        ECM observation. No cross-group or inferred registration is performed.
        """
        if ecm is None:
            return block, None, None
        if not isinstance(ecm, Mapping):
            raise ValueError('ecm must be a mapping or None')
        declared = ecm.get('registration_declared', False)
        if not isinstance(declared, bool):
            raise ValueError('registration_declared must be bool')
        if not declared:
            return block, None, None
        if self.ecm_head is None:
            raise ValueError('registered ECM supplied but n_ecm_features is zero')
        if ecm.get('input_phase') != 'baseline':
            raise ValueError('registered ECM requires its own caller-declared baseline input_phase')
        patient = ecm.get('patient_id')
        anchor_sample = ecm.get('anchor_sample_id')
        source_sample = ecm.get('source_sample_id')
        if not isinstance(patient, str) or not patient.strip() or patient != block.patient_id:
            raise ValueError('ECM patient_id must match the baseline block')
        if not isinstance(anchor_sample, str) or not anchor_sample.strip() or anchor_sample != block.sample_id:
            raise ValueError('ECM anchor_sample_id must match the baseline block')
        if (not isinstance(source_sample, str) or source_sample.strip().lower() in
                ('', 'unknown', 'unk', 'none', 'nan', 'na', 'n/a', 'null', '<na>', 'unavailable',
                 'missing', 'unassigned', 'placeholder', 'tbd', '-', '?', '未知', '未填写')):
            raise ValueError('ECM source_sample_id must be explicitly declared')
        values, mask = ecm.get('values'), ecm.get('mask')
        positions, groups, anchors = ecm.get('positions'), ecm.get('group_ids'), ecm.get('anchor_indices')
        names = ecm.get('channel_names')
        if not isinstance(values, Tensor) or not values.is_floating_point() or values.ndim != 2:
            raise ValueError('ecm values must be a floating [M,C] tensor')
        m, channels = values.shape
        if m < 1 or channels != self.n_ecm_features:
            raise ValueError('ecm values must have nonempty shape [M,n_ecm_features]')
        if not isinstance(mask, Tensor) or mask.dtype != torch.bool or tuple(mask.shape) not in ((channels,), (m, channels)):
            raise ValueError('ecm mask must be bool [C] or [M,C]')
        full_mask = mask.unsqueeze(0).expand(m, -1) if mask.ndim == 1 else mask
        if not isinstance(positions, Tensor) or not positions.is_floating_point() or tuple(positions.shape) != (m, 2):
            raise ValueError('registered ECM requires floating positions [M,2]')
        if block.pos is None:
            raise ValueError('registered ECM requires physical baseline positions')
        if not isinstance(groups, Tensor) or groups.dtype != torch.long or tuple(groups.shape) != (m,):
            raise ValueError('ecm group_ids must be long [M]')
        if not isinstance(anchors, Tensor) or anchors.dtype != torch.long or tuple(anchors.shape) != (m,):
            raise ValueError('ecm anchor_indices must be long [M]')
        if not isinstance(names, (list, tuple)) or tuple(names) != self.ecm_channel_names:
            raise ValueError('ECM channel_names must exactly match the fixed model vocabulary and order')
        if values.dtype not in (torch.float32, torch.float64):
            raise ValueError('registered ECM currently requires float32 or float64 values and model')
        if values.dtype != next(self.ecm_head.parameters()).dtype:
            raise ValueError('ECM values must use the model floating dtype; convert explicitly or change the model dtype')
        device = block.x.device
        for name, value in (('ecm values', values), ('ecm mask', mask),
                            ('ecm positions', positions), ('ecm group_ids', groups),
                            ('ecm anchor_indices', anchors)):
            if value.device != device:
                raise ValueError(name + ' must share the baseline device')
        if not bool(torch.isfinite(positions).all()) or not bool(torch.isfinite(values[full_mask]).all()):
            raise ValueError('ECM positions and observed channel values must be finite')
        n = block.x.shape[0]
        if bool(((anchors < 0) | (anchors >= n)).any()):
            raise ValueError('ecm anchor_indices outside baseline units')
        unit_groups = (block.group_ids if block.group_ids is not None else
                       torch.zeros(n, dtype=torch.long, device=device))
        if bool((unit_groups[anchors] != groups).any()):
            raise ValueError('ECM anchors must belong to the same physical group')
        safe = torch.where(full_mask, values, torch.zeros_like(values))
        dtype = next(self.ecm_encoder.parameters()).dtype
        observed = full_mask.any(dim=-1)
        features = torch.cat((safe.to(dtype=dtype), full_mask.to(dtype=dtype)), dim=-1)
        encoded = self.ecm_encoder(features).to(dtype=dtype) * observed.to(dtype=dtype).unsqueeze(-1)
        total = encoded.new_zeros((n, self.config.d_model)).index_add(0, anchors, encoded)
        counts = encoded.new_zeros(n).index_add(0, anchors, observed.to(dtype=dtype))
        unit_context = total / counts.clamp_min(1).unsqueeze(-1)
        clean = dict(ecm)
        clean['mask'] = full_mask
        return block, clean, unit_context

    def _attach(self, output: dict, block: ObservationBlock, ecm: Optional[Mapping]) -> dict:
        base, conditional = output['baseline'], output['conditional']
        output['virtual_tissue'] = None
        output['ecm'] = None
        if conditional is not None:
            output['virtual_tissue'] = self.virtual_head(
                base.z, conditional.z, block.x, block.feature_ids, block.feature_mask,
                block.pos, spatial_unit=block.metadata.get('spatial_unit', 'unknown'),
                allow_geometry=self.allow_cell_geometry)
            output['virtual_tissue']['cell_type_names'] = self.cell_type_names
            if ecm is not None:
                anchors = ecm['anchor_indices']
                predicted = self.ecm_head(base.z[anchors], conditional.z[anchors],
                                          ecm['values'], ecm['mask'], registered=True)
                if predicted is not None:
                    predicted = dict(predicted)
                    predicted.update({'positions': ecm['positions'], 'group_ids': ecm['group_ids'],
                                      'channel_names': tuple(ecm['channel_names']),
                                      'registration_source': 'caller_declared_not_independently_verified'})
                output['ecm'] = predicted
        return output

    def _survival(self, base_pooled: Tensor, cond_pooled: Optional[Tensor]):
        if self.survival_head is None:
            return None
        stage = 'baseline' if cond_pooled is None else 'conditional'
        return self.survival_head(base_pooled, cond_pooled, stage=stage)

    def forward(self, block: ObservationBlock, *, ecm: Optional[Mapping] = None) -> dict:
        self._config_unchanged()
        self._baseline_required(block)
        block.validate(self.config)
        self._input_dtype_required(block)
        self._type_vocabulary_required(block)
        enriched, clean_ecm, unit_context = self._augment_ecm(block, ecm)
        out = self.core(enriched, unit_context=unit_context)
        self._require_finite_outputs(out)
        self._attach(out, enriched, clean_ecm)
        cond = out['conditional']
        out['survival'] = self._survival(out['baseline'].pooled, None if cond is None else cond.pooled)
        self._require_finite_outputs(out)
        return out

    def forward_patient(self, blocks: Iterable[ObservationBlock], *,
                        ecms: Optional[Iterable[Optional[Mapping]]] = None) -> dict:
        """Aggregate once per patient; never replicate outcomes per cell/block."""
        self._config_unchanged()
        blocks = list(blocks)
        if not blocks:
            raise ValueError('at least one baseline block is required')
        self._patient_ids_required(blocks)
        if len(blocks) > 1 and self.core.registry is None:
            raise ValueError('multiple baseline blocks require one bound frozen feature registry')
        ecms = [None] * len(blocks) if ecms is None else list(ecms)
        if len(ecms) != len(blocks):
            raise ValueError('ecms must correspond one-to-one with baseline blocks')
        pairs = []
        for block, ecm in zip(blocks, ecms):
            self._baseline_required(block)
            block.validate(self.config)
            self._input_dtype_required(block)
            self._type_vocabulary_required(block)
            pairs.append(self._augment_ecm(block, ecm))
        enriched = [pair[0] for pair in pairs]
        patient = self.core.forward_patient(enriched, unit_contexts=[pair[2] for pair in pairs])
        self._require_finite_outputs(patient)
        for result, (block, clean_ecm, _) in zip(patient['blocks'], pairs):
            self._attach(result, block, clean_ecm)
        base = torch.stack([item['baseline'].pooled for item in patient['blocks']]).mean(0)
        stages = [item['conditional'] for item in patient['blocks']]
        conditional = None if stages[0] is None else torch.stack([item.pooled for item in stages]).mean(0)
        patient['survival'] = self._survival(base, conditional)
        self._require_finite_outputs(patient)
        return patient
