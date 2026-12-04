"""BC spatial multi-task research prototype (not a clinical device)."""
from .schemas import ModelConfig, ObservationBlock, StageOutput
from .model import BCModel, compute_patient_response_loss
from .feature_registry import FeatureRegistry

__all__ = ['ModelConfig', 'ObservationBlock', 'StageOutput', 'BCModel', 'FeatureRegistry', 'compute_patient_response_loss']
__version__ = '0.1.0'
