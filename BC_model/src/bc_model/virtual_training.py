"""Patient-level virtual-tissue training: research prototype, never clinical use.

``demo`` uses exclusively artificial observations and labels. ``fit`` reads
only the selected training split; provenance, patient identity, registration,
preprocessing and holdout separation are declarations requiring external audit.
Post-treatment observations are targets only and never model inputs. No
checkpoint loading is implemented here (PyTorch 2.5 pickle caveats apply).
"""
from __future__ import annotations

import bisect
import copy
import sys
import hashlib
import json
import math
import random
from functools import wraps
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from .data.synthetic import make_synthetic
from .feature_registry import FeatureRegistry
from .schemas import ModelConfig, ObservationBlock, _move
from .drug_encoding import DrugVocabulary, condition_key, condition_fields
from .virtual_pipeline import VirtualBCModel
from .virtual_losses import compute_virtual_block_losses, compute_virtual_patient_losses

_SYNTHETIC_NOTICE = "SYNTHETIC — NOT CLINICAL; predictions are not measurements"
_REAL_NOTICE = "RESEARCH ONLY — NOT CLINICAL; predictions are not measurements"
_MAX_JSON_BYTES = 32 * 1024 * 1024


@dataclass
class _Record:
    patient_id: str
    sample_id: str
    baseline: ObservationBlock
    followup: dict | None = None
    ecm: dict | None = None
    response: float | None = None
    survival: dict | None = None
    ecm_followup: dict | None = None


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def _input_path(path, label):
    result = Path(path).expanduser().resolve(strict=True)
    if not result.is_file():
        raise ValueError(f"{label} must be a regular file")
    if result.stat().st_size > _MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds the {_MAX_JSON_BYTES}-byte JSON size limit")
    return result


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_config(path, registry, drug_vocabulary=None):
    path = _input_path(path, 'config')
    raw_hash = _file_sha256(path)
    with path.open('r', encoding='utf-8') as handle:
        doc = json.load(handle, object_pairs_hook=_unique_pairs, parse_constant=_bad_constant)
    if not isinstance(doc, dict):
        raise ValueError('config JSON must be an object')
    names = {f.name for f in fields(ModelConfig)}
    if set(doc) - names:
        raise ValueError('unknown config fields: ' + ', '.join(sorted(set(doc) - names)))
    if 'n_features' not in doc:
        raise ValueError('config must explicitly state n_features')
    integer_names = {f.name for f in fields(ModelConfig) if f.name.startswith('n_')}
    integer_names.update({'d_model', 'u_dim', 'k_neighbors', 'feature_chunk_size'})
    for name in integer_names & set(doc):
        value = doc[name]
        if type(value) is not int or value < (0 if name in {'u_dim', 'k_neighbors'} else 1):
            raise ValueError(f'{name} must be an integer in range')
        limit = 1024 if name == 'd_model' else 32 if name in {'n_layers_base', 'n_layers_transition'} else 100000
        if value > limit:
            raise ValueError(f'{name} exceeds safe configuration limit {limit}')
    for name in {'tau', 'dropout', 'max_distance'} & set(doc):
        value = doc[name]
        if value is None and name == 'max_distance':
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
    if 'use_pi_branch' in doc and type(doc['use_pi_branch']) is not bool:
        raise ValueError('use_pi_branch must be boolean')
    supplied_hash = doc.get('feature_registry_sha256')
    if supplied_hash is not None and (not isinstance(supplied_hash, str) or supplied_hash != registry.sha256):
        raise ValueError('config registry hash must match the supplied registry')
    if doc['n_features'] != registry.n_features:
        raise ValueError('config n_features must match the supplied registry size')
    doc['feature_registry_sha256'] = registry.sha256
    drug_fields = {'drug_vocabulary_version', 'drug_vocabulary_sha256', 'drug_vocabulary_names'}
    if drug_vocabulary is None:
        if any(doc.get(k) is not None for k in drug_fields):
            raise ValueError('drug-bound config requires an explicitly supplied drug vocabulary file')
    else:
        expected_drug = {'drug_vocabulary_version': drug_vocabulary.version,
                         'drug_vocabulary_sha256': drug_vocabulary.sha256,
                         'drug_vocabulary_names': list(drug_vocabulary.names)}
        for key, value in expected_drug.items():
            if doc.get(key) is not None and doc[key] != value:
                raise ValueError('config drug vocabulary binding differs from supplied file')
        doc.update(expected_drug)
    cfg = ModelConfig(**doc).validate()
    if cfg.n_features * cfg.d_model > 8_000_000:
        raise ValueError('n_features times d_model exceeds safe model size limit')
    if cfg.d_model * cfg.d_model * (cfg.n_layers_base + cfg.n_layers_transition) > 8_000_000:
        raise ValueError('model depth and width exceed safe model size limit')
    if _file_sha256(path) != raw_hash:
        raise ValueError('config changed while it was being read')
    return cfg, raw_hash


def _preserve_execution_state(function):
    """Restore caller-global CPU RNG, thread and determinism settings."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        old_random = random.getstate()
        old_rng = torch.random.get_rng_state()
        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            return function(*args, **kwargs)
        finally:
            random.setstate(old_random)
            torch.random.set_rng_state(old_rng)
            torch.set_num_threads(old_threads)
            torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
    return wrapped


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    random.seed(seed)
    # Models/train data here are CPU-only; avoid touching a caller's CUDA RNG.
    torch.random.default_generator.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def _resolve_device(value):
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f'invalid device: {value!r}') from exc
    if device.type == 'cpu' and device.index is None:
        return device
    if device.type != 'cuda' or device.index is None:
        raise ValueError('device must be cpu or an explicit cuda:N')
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise ValueError(f'requested CUDA device {device} is unavailable')
    try:
        torch.empty(1, device=device)
        torch.cuda.synchronize(device)
    except (RuntimeError, AssertionError) as exc:
        raise RuntimeError(f'requested CUDA device {device} is unusable') from exc
    return device


def _move_groups(groups, device):
    if groups is None:
        return None
    return [[replace(record, baseline=record.baseline.to(device),
                     followup=_move(record.followup, device), ecm=_move(record.ecm, device),
                     ecm_followup=_move(record.ecm_followup, device))
             for record in group] for group in groups]


def _positive_int(value, name, maximum=100000):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'{name} must be an integer in [1,{maximum}]')
    return value


def _edges(values):
    if values is None:
        return None
    if not isinstance(values, (list, tuple)) or not 2 <= len(values) <= 1001:
        raise ValueError('survival edges require 2 to 1001 numbers')
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
        raise ValueError('survival edges must be finite numbers')
    values = [float(v) for v in values]
    if values[0] != 0 or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError('survival edges must start at 0 and strictly increase')
    return values


def _output_path(output):
    path = Path(output).expanduser().absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'refusing existing output path: {path}')
    if not path.parent.is_dir():
        raise FileNotFoundError(f'output parent directory must already exist: {path.parent}')
    return path


def _create_output(path):
    # mkdir without exist_ok is atomic and refuses files, directories and symlinks.
    path.mkdir()


def _write_json(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def _save_checkpoint(path, model, optimizer, metadata):
    # Exclusive creation prevents overwrite, including pre-existing symlinks.
    with path.open('xb') as handle:
        torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                    'metadata': metadata}, handle)


def _input_block(block):
    # Keep immutable input provenance and registry attributes; remove every
    # target/mask even though the existing forward does not consume them.
    if not isinstance(block, ObservationBlock):
        raise ValueError('baseline must be an ObservationBlock')
    if block.metadata.get('input_phase') != 'baseline':
        raise ValueError('only caller-declared baseline blocks may enter the model')
    return replace(block, targets={}, target_masks={})


def _check_manifest_patient_datasets(path):
    with path.open('r', encoding='utf-8') as handle:
        document = json.load(handle, object_pairs_hook=_unique_pairs, parse_constant=_bad_constant)
    patients = {}
    for record in document['records']:
        patient = record['patient_id']
        dataset = record.get('dataset_id', '__legacy__')
        if patient in patients and patients[patient] != dataset:
            raise ValueError('patient_id belongs to multiple dataset_id values; verify upstream patient IDs')
        patients[patient] = dataset


def _patient_groups(records):
    groups = defaultdict(list)
    for record in records:
        if not isinstance(record.patient_id, str) or not record.patient_id.strip():
            raise ValueError('patient identity is required')
        if not isinstance(record.sample_id, str) or not record.sample_id.strip():
            raise ValueError('sample identity is required')
        if record.patient_id != record.baseline.patient_id or record.sample_id != record.baseline.sample_id:
            raise ValueError('record identity must exactly match its baseline block')
        groups[record.patient_id].append(record)
    if not groups:
        raise ValueError('training split contains no records')
    for group in groups.values():
        if len({getattr(r, 'dataset_id', '__legacy__') for r in group}) != 1:
            raise ValueError('patient_id belongs to multiple dataset_id values; verify upstream patient IDs')
        if len({r.sample_id for r in group}) != len(group):
            raise ValueError('patient sample IDs must be unique')
        first = group[0]
        for other in group[1:]:
            if other.response != first.response or _survival_signature(other.survival) != _survival_signature(first.survival):
                raise ValueError('patient-level response/survival labels conflict between blocks')
    return [groups[k] for k in sorted(groups)]


def _endpoint_key(value):
    if type(value) is int and value >= 0:
        return ('integer', value)
    if isinstance(value, str) and value.strip():
        return ('string', value)
    raise ValueError('survival endpoint must be a nonempty string or nonnegative integer')


def _survival_entries(value):
    if value is None:
        return []
    labels = [value] if isinstance(value, dict) else value
    if not isinstance(labels, list) or not labels or len(labels) > 256:
        raise ValueError('survival must be one endpoint object or a nonempty bounded list')
    seen = set()
    for label in labels:
        if not isinstance(label, dict) or set(label) != {'endpoint', 'time', 'event'}:
            raise ValueError('survival requires exactly endpoint, time and event')
        key = _endpoint_key(label['endpoint'])
        if key in seen:
            raise ValueError('survival endpoint labels must be unique per patient')
        seen.add(key)
        t, e = label['time'], label['event']
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError('survival time must be a real nonnegative finite observation')
        if type(e) not in (bool, int, float) or e not in (0, 1):
            raise ValueError('survival event must be an observed binary value')
    return labels


def _survival_signature(value):
    return tuple(sorted(((_endpoint_key(x['endpoint']), float(x['time']), int(x['event']))
                         for x in _survival_entries(value)), key=lambda x: (x[0][0], str(x[0][1]))))


def _informative_survival(label, time_edges):
    if time_edges is None:
        raise ValueError('survival labels require explicit --survival-edges')
    if label['time'] > time_edges[-1]:
        raise ValueError('survival time is outside the supplied time edges')
    return label['event'] == 1 or label['time'] >= time_edges[1]


def _supervised_survival_bins(label, time_edges):
    """Bins receiving an event or fully observed survival term for one label."""
    if not _informative_survival(label, time_edges):
        return ()
    if label['event'] == 1:
        event_bin = bisect.bisect_right(time_edges[1:-1], label['time'])
        return tuple(range(event_bin + 1))
    return tuple(i for i, upper in enumerate(time_edges[1:]) if upper <= label['time'])


def _endpoints(groups, time_edges):
    keys = set()
    for group in groups:
        for label in _survival_entries(group[0].survival):
            if _informative_survival(label, time_edges):
                keys.add(_endpoint_key(label['endpoint']))
    if len(keys) > 256:
        raise ValueError('too many survival endpoints')
    return sorted(keys, key=lambda item: (item[0], str(item[1])))


def _labels(record, endpoint_keys, time_edges, device=None):
    response = record.response
    if response is not None and (type(response) not in (int, float) or response not in (0, 1)):
        raise ValueError('response must be an observed binary scalar or missing')
    labels = [label for label in _survival_entries(record.survival) if _informative_survival(label, time_edges)]
    if not labels:
        return response, None, None, None
    times = torch.zeros(len(endpoint_keys), dtype=torch.float64, device=device)
    events = torch.zeros(len(endpoint_keys), dtype=torch.float64, device=device)
    mask = torch.zeros(len(endpoint_keys), dtype=torch.bool, device=device)
    for label in labels:
        index = endpoint_keys.index(_endpoint_key(label['endpoint']))
        times[index], events[index], mask[index] = label['time'], label['event'], True
    return response, times, events, mask


def _predict_patient(model, group):
    # This path intentionally never reads followup, response or survival.
    inputs = [_input_block(r.baseline) for r in group]
    output = model.forward_patient(inputs, ecms=[r.ecm for r in group])
    if output.get('patient_id') != group[0].patient_id:
        raise ValueError('model patient identity differs from input records')
    if len(output['blocks']) != len(group):
        raise ValueError('model returned an inconsistent block count')
    return output, inputs


def _patient_objective(model, group, endpoint_keys, time_edges):
    # Follow-up and outcomes are accessed only after the baseline-only forward.
    output, inputs = _predict_patient(model, group)
    block_terms = []
    active = []
    for block_output, block, record in zip(output['blocks'], inputs, group):
        losses = compute_virtual_block_losses(block_output, block, followup=record.followup,
            ecm_followup=getattr(record, 'ecm_followup', None))
        if losses['active_tasks']:
            block_terms.append(losses['total'])
            active.extend('block:' + str(name) for name in losses['active_tasks'])
    response, times, events, mask = _labels(group[0], endpoint_keys, time_edges, device=inputs[0].x.device)
    clinical = compute_virtual_patient_losses(output, response=response,
        survival_times=times, survival_events=events, survival_mask=mask, time_edges=time_edges)
    if clinical['active_tasks']:
        active.extend('patient:' + str(name) for name in clinical['active_tasks'])
    terms = ([torch.stack(block_terms).mean()] if block_terms else [])
    if clinical['active_tasks']:
        terms.append(clinical['total'])
    total = torch.stack(terms).mean() if terms else clinical['total']
    return output, total, tuple(sorted(set(active)))


def _finite_gradients(model):
    total = 0.0
    found = False
    for parameter in model.parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError('nonfinite model parameter')
        if parameter.grad is not None:
            found = True
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError('nonfinite gradient')
            total += float(parameter.grad.detach().double().square().sum())
    if not found:
        raise RuntimeError('training loss did not connect to model parameters')
    return math.sqrt(total)


def _audit_svg(path, block, prediction, notice, *, trained_tasks, trained_feature_ids):
    # Do not display randomly initialized heads as if they were trained.
    # With no supervised geometry, explicitly retain the baseline locations.
    tasks = set(trained_tasks)
    expression_trained = bool(tasks & {'block:expression_mean', 'block:expression_variance',
                                      'block:paired_expression_nll'})
    geometry_trained = bool(tasks & {'block:geometry_mean', 'block:geometry_variance'})
    virtual = prediction.get('virtual_tissue') if expression_trained else None
    unit = block.metadata.get('spatial_unit', 'unknown')
    position = None if virtual is None or not geometry_trained else virtual.get('predicted_position')
    position_source = 'predicted positions (not measurements)'
    if position is None:
        position = block.pos
        position_source = 'baseline input positions; no trained post geometry'
    elements = []
    if virtual is not None and position is not None:
        value, mask = virtual['expression'].detach(), virtual['expression_mask'].detach()
        covered = torch.tensor([int(fid) in trained_feature_ids for fid in block.feature_ids],
                               dtype=torch.bool, device=mask.device)
        mask = mask & covered.unsqueeze(0)
        valid_rows = mask.any(-1)
        if bool(valid_rows.any()):
            means = (torch.where(mask, value, torch.zeros_like(value)).sum(-1) /
                     mask.sum(-1).clamp_min(1))[valid_rows].cpu()
            coords = position.detach()[valid_rows].cpu()
            low, high = coords.min(0).values, coords.max(0).values
            span = (high - low).clamp_min(1e-12)
            lo, hi = float(means.min()), float(means.max())
            for xy, val in zip(coords, means):
                x = 50 + 500 * float((xy[0] - low[0]) / span[0])
                y = 100 + 240 * (1 - float((xy[1] - low[1]) / span[1]))
                intensity = int(40 + 180 * (float(val) - lo) / max(hi - lo, 1e-12))
                elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="rgb({intensity},80,130)"/>')
    import html
    label = html.escape(notice)
    annotation = html.escape(f'unit: {unit}; {position_source}; color: mean of supervised-feature predictions')
    body = '\n'.join(elements) or '<text x="40" y="180">No supervised expression prediction or coordinates available.</text>'
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="600" height="390" viewBox="0 0 600 390">\n'
           f'<title>{label}</title>\n<text x="20" y="28" font-size="16">{label}</text>\n'
           f'<text x="20" y="54" font-size="11">{annotation}</text>\n{body}\n</svg>\n')
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(svg)


def _synthetic_plots(output, block, prediction, metadata):
    """Create labelled scatter plots solely for the synthetic demonstration."""
    tissue = prediction.get('virtual_tissue')
    if tissue is None or block.pos is None or not metadata['trained_expression_feature_ids']:
        return None
    from .spatial_analysis import plot_virtual_tissue
    ids = block.feature_ids.detach().cpu().tolist()
    covered = [value for value in ids if value in set(metadata['trained_expression_feature_ids'])]
    if not covered:
        return None
    selected = covered[0]
    col = ids.index(selected)
    geometry_trained = bool(set(metadata['trained_tasks']) & {'block:geometry_mean', 'block:geometry_variance'})
    after_pos = tissue.get('predicted_position') if geometry_trained else None
    position_note = 'model geometry proposal' if after_pos is not None else 'fixed baseline coordinates'
    if after_pos is None:
        after_pos = block.pos
    groups = (block.group_ids if block.group_ids is not None else
              torch.zeros(block.n_obs, dtype=torch.long, device=block.x.device))
    labels_before = labels_after = None
    names = metadata.get('cell_type_names')
    if names and block.pi_prior is not None:
        chosen = block.pi_prior.argmax(-1).detach().cpu().tolist()
        valid = block.effective_pi_mask.detach().cpu().tolist()
        labels_before = [names[int(idx)] if valid[i] else None for i, idx in enumerate(chosen)]
    if names and set(metadata['trained_tasks']) & {'block:type_composition', 'block:paired_type_ce'}:
        chosen = tissue['type_logits'].argmax(-1).detach().cpu().tolist()
        labels_after = [names[int(idx)] for idx in chosen]
    std = None
    if selected in metadata['trained_uncertainty_feature_ids']:
        std = tissue['expression_std'][:, col].detach().cpu().numpy()
    return plot_virtual_tissue(output_dir=output / 'spatial_plots', unit_kind='cell',
        group_ids=groups.detach().cpu().numpy(),
        coordinates_before=block.pos.detach().cpu().numpy(),
        coordinates_after=after_pos.detach().cpu().numpy(),
        before=block.x.detach().cpu().numpy(), after=tissue['expression'].detach().cpu().numpy(),
        feature_ids=ids, mask_before=block.feature_mask.detach().cpu().numpy(),
        mask_after=tissue['expression_mask'].detach().cpu().numpy(),
        cell_types_before=labels_before, cell_types_after=labels_after,
        gene_sets={'synthetic_program': covered[:min(3, len(covered))]},
        selected_features=[selected], selected_pathways=['synthetic_program'],
        uncertainty_after=std,
        source_label='SYNTHETIC - NOT CLINICAL; ' + position_note + '; labels are simulated')


def _training_ecm_channels(groups, n_ecm_features):
    names = None
    for group in groups:
        for record in group:
            ecm = record.ecm
            if ecm is None or not ecm.get('registration_declared', False):
                continue
            if not n_ecm_features:
                raise ValueError('registered training ECM requires --n-ecm-features')
            current = ecm.get('channel_names')
            if not isinstance(current, (list, tuple)) or len(current) != n_ecm_features:
                raise ValueError('training ECM must declare exactly n_ecm_features channel names')
            if any(not isinstance(x, str) or not x.strip() for x in current) or len(set(current)) != len(current):
                raise ValueError('training ECM channel names must be unique nonempty strings')
            current = list(current)
            if names is not None and current != names:
                raise ValueError('training ECM channel order differs between records')
            names = current
    if n_ecm_features and names is None:
        raise ValueError('n_ecm_features requires registered ECM channel names in the training split')
    return names


def _training_cell_type_names(groups, config):
    names = None
    blocks = [record.baseline for group in groups for record in group]
    for block in blocks:
        value = block.metadata.get('cell_type_names')
        if value is None:
            continue
        if (not isinstance(value, (list, tuple)) or len(value) != config.n_cell_types
                or any(not isinstance(x, str) or not x.strip() for x in value) or len(set(value)) != len(value)):
            raise ValueError('training cell_type_names must be a unique explicit vocabulary')
        if names is not None and list(value) != names:
            raise ValueError('training cell_type_names differ between records')
        names = list(value)
    if names is not None and any(block.metadata.get('cell_type_names') is None for block in blocks):
        raise ValueError('each training block must declare the fixed cell_type_names')
    return names


def _training_named_vocabulary(groups, field, size):
    blocks = [record.baseline for group in groups for record in group]
    names = None
    for block in blocks:
        value = block.metadata.get(field)
        if value is None:
            continue
        if (not isinstance(value, (list, tuple)) or len(value) != size
                or any(not isinstance(x, str) or not x.strip() or x != x.strip() for x in value)
                or len(set(value)) != len(value)):
            raise ValueError('training ' + field + ' must be a unique fixed vocabulary')
        if names is not None and list(value) != names:
            raise ValueError('training ' + field + ' differs between records')
        names = list(value)
    if names is not None and any(block.metadata.get(field) is None for block in blocks):
        raise ValueError('each training block must declare fixed ' + field)
    return names


def _coverage(groups):
    """Conservative observed feature/channel coverage from training labels.

    Presence in this set means eligible supervision, not sufficient training or
    validation. An unmeasured panel entry is never added merely because it has
    an allocated column. Group matches are used only when explicitly declared.
    """
    expression, uncertainty, ecm_channels = set(), set(), set()
    for group in groups:
        for record in group:
            block, followup = record.baseline, record.followup
            if block.transition_mode == 'disabled' or followup is None:
                continue
            pm = block.expanded_feature_mask
            tm = followup['feature_mask']
            tm = tm.unsqueeze(0).expand_as(followup['x']) if tm.ndim == 1 else tm
            pids = block.feature_ids.detach().cpu().tolist()
            tids = followup['feature_ids'].detach().cpu().tolist()
            by_id = {v: j for j, v in enumerate(tids)}
            if followup.get('physical_group_correspondence_declared', False):
                pg, tg = block.group_ids, followup.get('group_ids')
                if pg is None or tg is None:
                    raise ValueError('declared group correspondence needs both group IDs')
                masks = [(pg == g, tg == g) for g in torch.unique(pg)]
            else:
                masks = [(torch.ones(pm.shape[0], dtype=torch.bool, device=pm.device),
                          torch.ones(tm.shape[0], dtype=torch.bool, device=tm.device))]
            for i, feature_id in enumerate(pids):
                j = by_id.get(feature_id)
                if j is None:
                    continue
                if any(bool(pm[a, i].any()) and bool(tm[b, j].any()) for a, b in masks):
                    expression.add(int(feature_id))
                if (followup.get('paired_unit_correspondence_declared', False)
                        and pm.shape[0] == tm.shape[0] and pids == tids
                        and bool((pm[:, i] & tm[:, j]).any())):
                    uncertainty.add(int(feature_id))
    for group in groups:
        for record in group:
            block = record.baseline
            base_ecm, post_ecm = record.ecm, getattr(record, 'ecm_followup', None)
            if (block.transition_mode == 'disabled' or base_ecm is None or post_ecm is None
                    or not base_ecm.get('registration_declared') or not post_ecm.get('registration_declared')):
                continue
            pnames, tnames = base_ecm['channel_names'], post_ecm['channel_names']
            bm, am = base_ecm['mask'], post_ecm['mask']
            bm = bm.unsqueeze(0).expand_as(base_ecm['values']) if bm.ndim == 1 else bm
            am = am.unsqueeze(0).expand_as(post_ecm['values']) if am.ndim == 1 else am
            if post_ecm.get('physical_group_correspondence_declared', False):
                bg, ag = base_ecm.get('group_ids'), post_ecm.get('group_ids')
                if bg is None or ag is None:
                    raise ValueError('declared ECM group correspondence needs both group IDs')
                masks = [(bg == g, ag == g) for g in torch.unique(bg)]
            else:
                masks = [(torch.ones(bm.shape[0], dtype=torch.bool, device=bm.device),
                          torch.ones(am.shape[0], dtype=torch.bool, device=am.device))]
            lookup = {v: j for j, v in enumerate(tnames)}
            for i, name in enumerate(pnames):
                j = lookup.get(name)
                if j is not None and any(bool(bm[a, i].any()) and bool(am[b, j].any()) for a, b in masks):
                    ecm_channels.add(name)
    return {'trained_expression_feature_ids': sorted(expression),
            'trained_uncertainty_feature_ids': sorted(uncertainty),
            'trained_ecm_channel_names': sorted(ecm_channels)}


def _train(groups, config, registry, output, *, rounds, seed, edges, n_ecm_features,
           allow_cell_geometry, mode, source_provenance, validation_groups=None, validation_config=None, device=torch.device("cpu")):
    _seed(seed)
    if config.drug_vocabulary_names is not None and validation_config is not None:
        raise ValueError('drug-regimen training with validation selection is not supported: validation coverage is not regimen-gated')
    if (config.n_features * config.d_model > 8_000_000 or
            config.d_model ** 2 * (config.n_layers_base + config.n_layers_transition) > 8_000_000):
        raise ValueError('model configuration exceeds safe size limits')
    endpoint_keys = _endpoints(groups, edges)
    if edges is not None and max(1, len(endpoint_keys)) * (len(edges) - 1) * config.d_model > 8_000_000:
        raise ValueError('survival endpoints, time bins and model width exceed safe size limit')
    ecm_channel_names = _training_ecm_channels(groups, n_ecm_features)
    cell_type_names = _training_cell_type_names(groups, config)
    condition_names = _training_named_vocabulary(groups, 'condition_names', config.n_conditions)
    response_endpoint_names = _training_named_vocabulary(groups, 'response_endpoint_names', config.n_response_endpoints)
    survival_endpoints = [{'type': x[0], 'value': x[1]} for x in endpoint_keys]
    model_edges = edges if endpoint_keys else None
    model = VirtualBCModel(config, registry=registry, n_ecm_features=n_ecm_features,
        ecm_channel_names=ecm_channel_names, cell_type_names=cell_type_names,
        condition_names=condition_names, response_endpoint_names=response_endpoint_names, survival_time_edges=model_edges,
        n_survival_endpoints=max(1, len(endpoint_keys)),
        survival_endpoint_names=survival_endpoints if endpoint_keys else None,
        allow_cell_geometry=allow_cell_geometry).to(device)
    # Preflight all patients before creating artifacts: zero/regularizer-only
    # objectives do not qualify as outcome supervision.
    model.eval()
    supervised = []
    with torch.no_grad():
        for group in groups:
            _, loss, active = _patient_objective(model, group, endpoint_keys, edges)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite preflight loss')
            if active:
                supervised.append(group)
    if not supervised:
        raise ValueError('no valid follow-up, response, or survival supervision; refusing training')
    validation_eligibility = training_eligibility = None
    if validation_config is not None:
        from .virtual_validation import prepare_validation
        validation_eligibility = prepare_validation(validation_groups, validation_config)
        training_eligibility = prepare_validation(groups, validation_config, enforce_min=False)
    response_baselines = None
    if validation_config is not None and any(item['task'] == 'response_log_loss' for item in validation_config['groups']):
        from .virtual_validation import fit_response_baselines
        response_baselines = fit_response_baselines(groups, validation_config)
    _create_output(output)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    notice = _SYNTHETIC_NOTICE if mode == 'synthetic' else _REAL_NOTICE
    meta = {'mode': mode, 'notice': notice, 'scientific_or_clinical_validation': False,
            'seed': seed, 'device': str(next(model.parameters()).device), 'training_split': 'train',
            'holdout': 'validation/test observation files not opened or used; manifest metadata may be inspected; split and patient separation require independent audit',
            'input_policy': 'only baseline and baseline ECM enter forward; follow-up and clinical outcomes are loss targets only',
            'source_authenticity': 'not verified; provenance, registration, treatment, patient identity and timing require upstream verification',
            'time_edges': model_edges, 'requested_time_edges': edges, 'survival_endpoints': survival_endpoints,
            'registry_sha256': registry.sha256 if registry else None,
            'registry_n_features': registry.n_features if registry else None,
            'n_ecm_features': n_ecm_features, 'ecm_channel_names': ecm_channel_names,
            'cell_type_names': cell_type_names, 'condition_names': condition_names,
            'drug_vocabulary': (None if config.drug_vocabulary_names is None else
                {'version': config.drug_vocabulary_version, 'sha256': config.drug_vocabulary_sha256,
                 'names': list(config.drug_vocabulary_names)}),
            'response_endpoint_names': response_endpoint_names,
            'allow_cell_geometry': allow_cell_geometry,
            'patients': len(groups), 'supervised_patients': len(supervised), 'source': source_provenance}
    history = []
    task_conditions = {}
    best_score, best_step, stale, best_state = math.inf, None, 0, None
    patience_reference = math.inf
    if validation_config is not None:
        from .virtual_validation import evaluate
        if response_baselines is not None:
            meta['response_baselines'] = [dict(dataset_id=k[0], endpoint_id=k[1], **v) for k, v in sorted(response_baselines.items())]
        meta['holdout'] = 'validation used for selection; test observation files not opened'
        meta['validation_config'] = validation_config
        meta['validation_eligibility'] = [dict(dataset=key[0], task=key[1], endpoint_id=key[2], **entry) for key, entry in validation_eligibility.items()]
        meta['training_eligibility'] = [dict(dataset=key[0], task=key[1], endpoint_id=key[2], **entry) for key, entry in training_eligibility.items()]
    for step in range(1, rounds + 1):
        if training_eligibility is not None and prepare_validation(groups, validation_config, enforce_min=False) != training_eligibility:
            raise ValueError('training eligibility changed after it was frozen')
        model.train()
        values, norms, tasks = [], [], set()
        for group in tqdm(supervised, desc=f'Train {step}/{rounds}', file=sys.stderr, disable=not sys.stderr.isatty(), leave=False):
            optimizer.zero_grad(set_to_none=True)
            _, loss, active = _patient_objective(model, group, endpoint_keys, edges)
            if not active or not torch.isfinite(loss):
                raise FloatingPointError('supervision disappeared or loss is nonfinite')
            loss.backward()
            norms.append(_finite_gradients(model))
            optimizer.step()
            for parameter in model.parameters():
                if not torch.isfinite(parameter).all():
                    raise FloatingPointError('nonfinite parameter after optimizer step')
            values.append(float(loss.detach()))
            tasks.update(active)
            condition = condition_key(group[0].baseline)
            for task in active:
                task_conditions.setdefault(task, set()).add(condition)
        history.append({'round': step, 'mean_patient_loss': sum(values) / len(values),
                        'max_gradient_norm': max(norms), 'active_tasks': sorted(tasks),
                        'optimizer_steps': len(supervised)})
        if validation_config is not None:
            report = evaluate(model, validation_groups, validation_config, _predict_patient,
                progress=lambda groups: tqdm(groups, desc=f'Validate {step}/{rounds}', file=sys.stderr, disable=not sys.stderr.isatty(), leave=False),
                eligibility=validation_eligibility,
                **({'response_baselines': response_baselines} if response_baselines is not None else {}))
            history[-1]['validation'] = report
            if report['score'] < best_score:
                best_score, best_step = report['score'], step
                best_state = (copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()))
            if report['score'] < patience_reference - validation_config['min_delta']:
                patience_reference, stale = report['score'], 0
            else:
                stale += 1
            if stale >= validation_config['patience']:
                break
    if validation_config is not None:
        model.load_state_dict(best_state[0])
        optimizer.load_state_dict(best_state[1])
        meta['best_round'] = best_step
        meta['best_validation_score'] = best_score
        meta['completed_rounds'] = len(history)
    model.eval()
    with torch.no_grad():
        first_output, _ = _predict_patient(model, supervised[0])
    meta['trained_tasks'] = sorted({item for row in history for item in row['active_tasks']})
    meta['trained_conditions_by_task'] = {
        task: [condition_fields(key) for key in sorted(conditions)]
        for task, conditions in sorted(task_conditions.items())}
    condition_groups = {}
    for group in supervised:
        block = group[0].baseline
        if block.transition_mode != 'disabled':
            condition_groups.setdefault(condition_key(block), []).append(group)
    meta['trained_feature_coverage_by_condition'] = [
        {**condition_fields(key), **_coverage(groups_for_condition)}
        for key, groups_for_condition in sorted(condition_groups.items())]
    meta.update(_coverage(supervised))
    if not (set(meta['trained_tasks']) & {'block:expression_mean', 'block:expression_variance', 'block:paired_expression_nll'}):
        meta['trained_expression_feature_ids'] = []
    if 'block:paired_expression_nll' not in meta['trained_tasks']:
        meta['trained_uncertainty_feature_ids'] = []
    if not (set(meta['trained_tasks']) & {'block:ecm_mean', 'block:ecm_variance'}):
        meta['trained_ecm_channel_names'] = []
    response_by_stage = {'baseline': set(), 'conditional': set()}
    survival_by_stage = {'baseline': set(), 'conditional': set()}
    response_contexts, survival_contexts = set(), set()
    survival_bins_by_context = {}
    for group in supervised:
        record = group[0]
        stage = 'baseline' if record.baseline.transition_mode == 'disabled' else 'conditional'
        context_mode, condition = ('disabled', -1) if stage == 'baseline' else condition_key(record.baseline)
        if record.response is not None:
            endpoint = int(record.baseline.endpoint_id)
            response_by_stage[stage].add(endpoint)
            response_contexts.add((stage, context_mode, condition, endpoint))
        for label in _survival_entries(record.survival):
            if not _informative_survival(label, edges):
                continue
            endpoint = _endpoint_key(label['endpoint'])
            survival_by_stage[stage].add(endpoint)
            context = (stage, context_mode, condition, endpoint)
            survival_contexts.add(context)
            survival_bins_by_context.setdefault(context, set()).update(_supervised_survival_bins(label, edges))
    meta['trained_survival_bins_by_context'] = [
        {'stage': stage, **condition_fields((mode, condition)),
         'endpoint': {'type': endpoint[0], 'value': endpoint[1]}, 'bin_indices': sorted(bins)}
        for (stage, mode, condition, endpoint), bins in sorted(
            survival_bins_by_context.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3][0], str(x[0][3][1])))]
    meta['trained_response_contexts'] = [
        {'stage': stage, **condition_fields((mode, condition)), 'endpoint_id': endpoint}
        for stage, mode, condition, endpoint in sorted(response_contexts)]
    meta['trained_survival_contexts'] = [
        {'stage': stage, **condition_fields((mode, condition)),
         'endpoint': {'type': endpoint[0], 'value': endpoint[1]}}
        for stage, mode, condition, endpoint in sorted(survival_contexts, key=lambda x: (x[0], x[1], x[2], x[3][0], str(x[3][1])))]
    meta['trained_response_endpoint_ids'] = sorted(response_by_stage['baseline'] | response_by_stage['conditional'])
    meta['trained_response_endpoints_by_stage'] = {stage: sorted(ids) for stage, ids in response_by_stage.items()}
    meta['trained_survival_endpoints_by_stage'] = {
        stage: [{'type': key[0], 'value': key[1]} for key in sorted(keys, key=lambda x: (x[0], str(x[1])))]
        for stage, keys in survival_by_stage.items()}
    _write_json(output / 'config_resolved.json', {'mode': mode, 'notice': notice, 'config': config.to_dict()})
    _write_json(output / 'provenance.json', meta)
    _write_json(output / 'history.json', {'mode': mode, 'notice': notice, 'rounds': history})
    _write_json(output / 'audit.json', {'mode': mode, 'notice': notice, 'audit': meta,
        'supervision': sorted({item for row in history for item in row['active_tasks']}),
        'prediction_figure': 'virtual_prediction.svg',
        'checkpoint_trust': 'Never load untrusted checkpoints; PyTorch 2.5 weights_only is not a complete pickle security boundary.'})
    audit_block = supervised[0][0].baseline
    audit_condition = condition_key(audit_block)
    audit_tasks = {task for task, conditions in task_conditions.items() if audit_condition in conditions}
    audit_coverage = next((item for item in meta['trained_feature_coverage_by_condition']
                           if all(item.get(k) == v for k, v in condition_fields(audit_condition).items())), None)
    audit_features = set() if audit_coverage is None else set(audit_coverage['trained_expression_feature_ids'])
    _audit_svg(output / 'virtual_prediction.svg', audit_block,
               first_output['blocks'][0], notice, trained_tasks=audit_tasks,
               trained_feature_ids=audit_features)
    if mode == 'synthetic':
        _synthetic_plots(output, supervised[0][0].baseline, first_output['blocks'][0], meta)
    _save_checkpoint(output / 'checkpoint.pt', model, optimizer, {'config': config.to_dict(), **meta})
    return {'mode': mode, 'notice': notice, 'output': str(output), 'patients': len(groups),
            'supervised_patients': len(supervised), 'rounds': rounds,
            'last_loss': history[-1]['mean_patient_loss'], 'active_tasks': history[-1]['active_tasks'],
            **({'best_round': best_step, 'best_validation_score': best_score, 'completed_rounds': len(history)} if validation_config is not None else {})}


@_preserve_execution_state
def run_demo(output, *, steps=3, seed=7):
    """Train on reproducible explicitly synthetic, nonclinical observations."""
    _positive_int(steps, 'steps')
    out = _output_path(output)
    _seed(seed)
    config = ModelConfig(n_features=12, n_cell_types=3, n_phenotypes=3, d_model=12,
        n_regions=2, n_layers_base=1, n_layers_transition=1, n_conditions=2,
        n_programs=3, n_spatial_stats=2, n_distribution_points=4, u_dim=4,
        k_neighbors=2, dropout=0.0).validate()
    block = make_synthetic(config, seed=seed, n_units=8, n_post=8, patient_id='synthetic_patient')
    synthetic_types = block.targets['phenotype'].clone()
    type_names = [f'synthetic_type_{i}' for i in range(config.n_cell_types)]
    ids = [f'synthetic-unit-{i}' for i in range(block.n_obs)]
    block = replace(block, targets={}, target_masks={}, metadata={**block.metadata,
        'spatial_unit': 'cell', 'input_phase': 'baseline', 'unit_ids': ids,
        'cell_type_names': type_names,
        'condition_names': [f'synthetic_condition_{i}' for i in range(config.n_conditions)],
        'response_endpoint_names': [f'synthetic_response_{i}' for i in range(config.n_response_endpoints)]})
    gen = torch.Generator().manual_seed(seed + 1)
    mask = block.expanded_feature_mask
    delta = 0.08 * torch.randn(block.x.shape, generator=gen)
    followup = {'x': torch.where(mask, block.x + delta, torch.zeros_like(block.x)),
        'feature_ids': block.feature_ids.clone(), 'feature_mask': block.feature_mask.clone(),
        'pos': block.pos + torch.tensor([0.15, -0.10]), 'group_ids': block.group_ids.clone(),
        'unit': 'cell', 'unit_ids': ids.copy(), 'input_phase': 'followup',
        'cell_type_ids': synthetic_types, 'cell_type_valid': torch.ones(block.n_obs, dtype=torch.bool),
        'cell_type_names': type_names,
        'same_physical_roi_declared': True, 'coordinates_registered_declared': True,
        'physical_group_correspondence_declared': True, 'paired_unit_correspondence_declared': True}
    ecm_values = torch.rand((block.n_obs, 2), generator=gen)
    ecm = {'values': ecm_values, 'mask': torch.ones_like(ecm_values, dtype=torch.bool),
        'positions': block.pos.clone(), 'group_ids': block.group_ids.clone(),
        'anchor_indices': torch.arange(block.n_obs), 'channel_names': ['synthetic_ecm_1', 'synthetic_ecm_2'],
        'registration_declared': True, 'input_phase': 'baseline', 'patient_id': block.patient_id,
        'anchor_sample_id': block.sample_id, 'source_sample_id': 'synthetic_ecm_source'}
    ecm_followup = {'values': ecm_values + 0.05, 'mask': ecm['mask'].clone(),
        'channel_names': ecm['channel_names'][:], 'registration_declared': True}
    record = _Record(block.patient_id, block.sample_id, block, followup, ecm,
                     response=1.0, survival={'endpoint': 'synthetic_endpoint', 'time': 3.0, 'event': 1},
                     ecm_followup=ecm_followup)
    return _train([[record]], config, None, out, rounds=steps, seed=seed, edges=[0.0, 2.0, 5.0],
        n_ecm_features=2, allow_cell_geometry=True, mode='synthetic',
        source_provenance={'notice': _SYNTHETIC_NOTICE, 'generator': 'make_synthetic plus artificial follow-up, ECM and outcomes',
                           'all_observations_and_labels_synthetic': True})


@_preserve_execution_state
def run_fit(manifest, registry_path, config_path, output, *, epochs=1, seed=7,
            survival_edges=None, n_ecm_features=0, allow_cell_geometry=False, validation_config_path=None,
            drug_vocabulary_path=None, device="cuda:0"):
    """Fit train; optional validation selection never opens test payloads."""
    device = _resolve_device(device)
    _positive_int(epochs, 'epochs')
    if type(n_ecm_features) is not int or not 0 <= n_ecm_features <= 4096:
        raise ValueError('n_ecm_features must be an integer in [0,4096]')
    if type(allow_cell_geometry) is not bool:
        raise ValueError('allow_cell_geometry must be bool')
    edges = _edges(survival_edges)
    out = _output_path(output)
    manifest_file = _input_path(manifest, 'manifest')
    registry_file = _input_path(registry_path, 'registry')
    registry_raw_hash = _file_sha256(registry_file)
    registry = FeatureRegistry.load(registry_file)
    if _file_sha256(registry_file) != registry_raw_hash:
        raise ValueError('registry changed while it was being read')
    drug_vocabulary = None if drug_vocabulary_path is None else DrugVocabulary.load(drug_vocabulary_path)
    config, config_hash = _read_config(config_path, registry, drug_vocabulary)
    if config.drug_vocabulary_names is not None and validation_config_path is not None:
        raise ValueError('drug-regimen training with validation selection is not supported: validation coverage is not regimen-gated')
    manifest_hash = _file_sha256(manifest_file)
    from .virtual_data import load_virtual_manifest
    # This is the only split requested, regardless of epochs.
    records = load_virtual_manifest(manifest_file, registry, config, split='train', for_training=True)
    _check_manifest_patient_datasets(manifest_file)
    if _file_sha256(manifest_file) != manifest_hash:
        raise ValueError('manifest changed while it was being read')
    groups = _patient_groups(records)
    validation_groups = validation_config = None
    if validation_config_path is not None:
        from .virtual_validation import read_validation_config
        validation_config = read_validation_config(_input_path(validation_config_path, 'validation config'))
        validation_groups = _patient_groups(load_virtual_manifest(manifest_file, registry, config, split='validation'))
        if _file_sha256(manifest_file) != manifest_hash:
            raise ValueError('manifest changed while loading validation')
    groups = _move_groups(groups, device)
    validation_groups = _move_groups(validation_groups, device)
    with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device.index]):
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        return _train(groups, config, registry, out, rounds=epochs, seed=seed, edges=edges,
        n_ecm_features=n_ecm_features, allow_cell_geometry=allow_cell_geometry, mode='declared_real_training',
        validation_groups=validation_groups, validation_config=validation_config, device=device,
        source_provenance={'manifest_path': str(manifest_file), 'manifest_file_sha256': manifest_hash,
            'registry_path': str(registry_file), 'registry_file_sha256': registry_raw_hash,
            'config_path': str(Path(config_path).expanduser().resolve()), 'config_file_sha256': config_hash,
            'registry_sha256': registry.sha256, 'registry_n_features': registry.n_features,
            'drug_vocabulary_path': None if drug_vocabulary_path is None else str(Path(drug_vocabulary_path).expanduser().resolve()),
            'drug_vocabulary_file_sha256': None if drug_vocabulary is None else drug_vocabulary.sha256,
            'source_authenticity': 'caller declaration only; not independently verified'})
