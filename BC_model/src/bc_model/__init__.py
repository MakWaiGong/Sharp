"""BC spatial multi-task research prototype (not a clinical device)."""
from .schemas import ModelConfig, ObservationBlock, StageOutput
from .model import BCModel, compute_patient_response_loss
from .feature_registry import FeatureRegistry
from .virtual_pipeline import VirtualBCModel
from .survival import PatientSurvivalHead, discrete_time_survival_nll

__all__ = ['ModelConfig', 'ObservationBlock', 'StageOutput', 'BCModel', 'FeatureRegistry',
           'compute_patient_response_loss', 'VirtualBCModel', 'PatientSurvivalHead',
           'discrete_time_survival_nll']
__version__ = '0.1.0'
