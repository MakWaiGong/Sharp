"""BC spatial multi-task research prototype (not a clinical device)."""
from importlib import import_module

# Keep the offline evaluator usable without importing torch or any model code.
_EXPORTS = {
    'ModelConfig': 'schemas', 'ObservationBlock': 'schemas', 'StageOutput': 'schemas',
    'BCModel': 'model', 'compute_patient_response_loss': 'model',
    'FeatureRegistry': 'feature_registry', 'VirtualBCModel': 'virtual_pipeline',
    'PatientSurvivalHead': 'survival', 'discrete_time_survival_nll': 'survival',
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module('.' + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value

__all__ = ['ModelConfig', 'ObservationBlock', 'StageOutput', 'BCModel', 'FeatureRegistry',
           'compute_patient_response_loss', 'VirtualBCModel', 'PatientSurvivalHead',
           'discrete_time_survival_nll']
__version__ = '0.1.0'
