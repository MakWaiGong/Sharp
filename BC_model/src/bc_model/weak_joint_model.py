"""Explicit patient-bag C architecture; research only, no clinical claims."""
from __future__ import annotations

from .joint_model import JointBCModel
from .weak_supervision import PatientWeakSupervisor


class WeakJointBCModel(JointBCModel):
    FORMAT = 'bc-joint-weak-v1'

    def __init__(self, config, registry, *, condition_names, response_endpoint_names,
                 endpoint_keys, max_blocks, seed=0, probe_encoder=False, staig_adapter=None):
        if staig_adapter is not None:
            raise ValueError('weak C does not support STAIG fusion')
        if type(probe_encoder) is not bool:
            raise TypeError('probe_encoder must be bool')
        if type(max_blocks) is not int or max_blocks < 1 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('max_blocks must be positive and seed in [0,2**32)')
        endpoint_keys = tuple(endpoint_keys)
        if any(isinstance(key, (tuple, list)) and len(key) == 2 and
               key[0] == 'TNBC_GSE246613' and key[1] == 'GSE246613_pCR' for key in endpoint_keys):
            raise ValueError('GSE246613_pCR is not established as strict pCR; review and explicitly name the source R/NR endpoint')
        super().__init__(config, registry, condition_names=condition_names,
                         response_endpoint_names=response_endpoint_names, staig_adapter=None)
        if probe_encoder:
            from .probe_model import ProbeBCModel
            self.virtual.core = ProbeBCModel.from_legacy(self.virtual.core)
        self.probe_encoder = probe_encoder
        self.max_blocks = max_blocks
        self.weak_seed = seed
        supervisor = PatientWeakSupervisor(self.core, endpoint_keys, freeze_encoder=False)
        # The joint virtual module owns core registration, device movement and mode.
        # Keep a non-registered reference: no duplicate core checkpoint paths or optimizer parameters.
        del supervisor._modules['encoder']
        object.__setattr__(supervisor, 'encoder', self.core)
        self.weak_supervisor = supervisor
        self.register_load_state_dict_pre_hook(self._check_weak_load)
        names = set(response_endpoint_names)
        if any(endpoint not in names for _, endpoint in supervisor.endpoint_keys):
            raise ValueError('weak endpoint must be in response vocabulary')

    def get_extra_state(self):
        result = super().get_extra_state()
        result['weak_joint'] = {'format': self.FORMAT,
            'endpoint_keys': [list(k) for k in self.weak_supervisor.endpoint_keys],
            'max_blocks': self.max_blocks, 'seed': self.weak_seed,
            'probe_encoder': self.probe_encoder, 'freeze_encoder': False,
            'aggregation': 'equal_block_mean', 'selection': 'sha256-patient-sample-v1'}
        return result

    def _check_weak_load(self, module, state_dict, prefix, *args):
        if state_dict.get(prefix + 'weak_supervisor._extra_state') != self.weak_supervisor.get_extra_state():
            raise RuntimeError('weak supervision checkpoint contract mismatch')

    def weak_forward(self, blocks, *, source, endpoint):
        if self.weak_supervisor.encoder is not self.core:
            raise RuntimeError('weak supervisor no longer references the shared core')
        return self.weak_supervisor(blocks, source=source, endpoint=endpoint,
                                    max_blocks=self.max_blocks, seed=self.weak_seed)
