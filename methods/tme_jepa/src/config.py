"""A method recipe; never a replacement for a data or training grant."""
from dataclasses import dataclass, fields
import math
from pathlib import Path

import yaml

from .inputs import require


METHOD = Path(__file__).resolve().parents[1]
MODALITIES = ('single_cell', 'spatial_rna', 'spatial_protein', 'bulk_rna', 'image')
VARIANTS = ('static_baseline', 'predicted_state', 'predicted_phenotypes', 'combined')


@dataclass(frozen=True)
class Recipe:
    seed: int
    steps: int
    batch_size: int
    width: int
    learning_rate: float
    clip_norm: float
    mask_fraction: float
    ema_decay: float
    reconstruction_weight: float
    radius_um: float
    mixtures: int
    max_cells: int
    draws: int

    def __post_init__(self):
        for key, low, high in [('seed', 0, 2**31-1), ('steps', 1, 10000), ('batch_size', 1, 128),
                               ('width', 4, 512), ('mixtures', 1, 32), ('max_cells', 1, 4096), ('draws', 1, 256)]:
            value = getattr(self, key)
            require(type(value) is int and low <= value <= high, 'invalid ' + key)
        for key in ('learning_rate', 'clip_norm', 'mask_fraction', 'ema_decay', 'reconstruction_weight', 'radius_um'):
            value = getattr(self, key)
            require(type(value) in (float, int) and math.isfinite(value) and value > 0, 'invalid ' + key)
        require(self.mask_fraction < 1 and self.ema_decay < 1, 'invalid fraction or decay')


def recipe(**overrides):
    doc = yaml.safe_load((METHOD / 'configs/train.yaml').read_text(encoding='utf-8'))
    require(set(doc) == {f.name for f in fields(Recipe)} and overrides.keys() <= doc.keys(), 'invalid recipe')
    return Recipe(**{**doc, **overrides})


def check_design(stage):
    require(type(stage) is int and stage in (1, 2, 3), 'stage must be 1, 2 or 3')
    for index in range(1, stage + 1):
        doc = yaml.safe_load((METHOD / f'configs/stage{index}.yaml').read_text(encoding='utf-8'))
        require(doc['training_authorized'] is False and doc['status'] == 'planned',
                'synthetic recipe only; review changed training policy separately')
        if index == 1:
            require(tuple(doc['modalities']) == MODALITIES and doc['physical_distance_unit'] == 'um'
                    and doc['cross_modal_supervision'] == 'verified_correspondence_only'
                    and doc['share_encoder_within_modality'] is True and doc['require_all_modalities'] is False
                    and doc['pretraining_split'] is None, 'stage I contract changed')
        elif index == 2:
            require(doc['input_phase'] == 'baseline' and doc['cell_tracking'] is False
                    and doc['conditioning'] == ['baseline_state', 'known_treatment_plan', 'prespecified_sampling_design']
                    and set(doc['forbidden_inputs']) == {'observed_followup_area', 'followup_cell_count',
                                                         'followup_coordinates', 'residual_disease'}
                    and doc['target'] == 'conditional_joint_tissue_samples'
                    and doc['split_version'] is None and doc['weight_ref'] is None, 'stage II contract changed')
        else:
            require(tuple(doc['comparisons']) == VARIANTS and doc['training_features'] == 'inner_out_of_fold_only'
                    and doc['input_phase'] == 'baseline' and doc['observed_followup'] == 'separate_information_control_only'
                    and doc['endpoint'] is doc['weight_ref'] is doc['split_version'] is None, 'stage III contract changed')
