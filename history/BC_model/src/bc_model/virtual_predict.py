"""Independent baseline-only virtual tissue prediction, for research only.

Explicit checkpoint trust is mandatory: even ``weights_only=True`` is not a
security boundary in PyTorch 2.5, and opting in does NOT make a file safe.
Only load a checkpoint whose origin and integrity you independently trust.
All data provenance and treatment/registration claims are caller declarations;
none is verified here. No outputs are validated, clinical, or causal claims.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import fields, replace
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch

from .feature_registry import FeatureRegistry
from .schemas import ModelConfig, ObservationBlock, normalize_checkpoint_config
from .drug_encoding import DrugVocabulary, condition_key as block_condition_key, condition_fields, decode_condition
from .virtual_pipeline import VirtualBCModel
from . import virtual_data
from .data.graphs import build_spatial_graph
from .ecm_communication import spatial_lr_communication, spatial_ecm_communication
from .spatial_analysis import compare_pathways, plot_virtual_tissue, summarize_spatial
from .remodeling_report import build_remodeling_report, validate_remodeling_config

NOTICE = ('RESEARCH PREDICTION ONLY; NOT CLINICAL; NOT H&E; '
          'accuracy, biology and causal effects are not established. '
          'Input phase, identity, treatment, registration and provenance are caller declarations, not verified.')
CHECKPOINT_NOTICE = ('Explicit trust is required and does not make a checkpoint safe; '
                     'PyTorch 2.5 weights_only is not a complete security boundary.')


def _hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def _file(path, label):
    p = Path(path).expanduser().resolve(strict=True)
    if not p.is_file():
        raise ValueError(f'{label} must be a regular file')
    return p


def _pairs_unique(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError('duplicate JSON key: ' + key)
        out[key] = val
    return out


def _bad_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def _json_file(path, label):
    p = _file(path, label)
    if p.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(label + ' exceeds JSON size limit')
    fingerprint = _hash(p)
    with p.open(encoding='utf-8') as f:
        data = json.load(f, object_pairs_hook=_pairs_unique, parse_constant=_bad_constant)
    if _hash(p) != fingerprint:
        raise ValueError(label + ' changed during reading')
    return data, fingerprint


def _output_path(output):
    p = Path(output).expanduser().absolute()
    if p.exists() or p.is_symlink():
        raise FileExistsError('refusing existing output path: ' + str(p))
    if not p.parent.is_dir():
        raise FileNotFoundError('output parent directory must already exist: ' + str(p.parent))
    return p


def _names(value, length, label, *, nullable=False):
    if value is None and nullable:
        return None
    if (not isinstance(value, list) or len(value) != length or
        any(not isinstance(v, str) or not v.strip() for v in value) or len(set(value)) != length):
        raise ValueError(label + ' must be a unique, ordered vocabulary of the configured size')
    return value


def _endpoint(entry):
    if not isinstance(entry, dict) or set(entry) != {'type', 'value'}:
        raise ValueError('invalid typed survival endpoint')
    kind, value = entry['type'], entry['value']
    if kind == 'string' and isinstance(value, str) and value.strip():
        return (kind, value)
    if kind == 'integer' and type(value) is int and value >= 0:
        return (kind, value)
    raise ValueError('invalid typed survival endpoint')


def _stage_map(meta, key, universe, converter):
    value = meta.get(key)
    # Both independent readouts require an explicit, possibly empty supervision list.
    if not isinstance(value, dict) or set(value) != {'baseline', 'conditional'}:
        raise ValueError('invalid ' + key)
    result = {}
    for stage, entries in value.items():
        if not isinstance(entries, list):
            raise ValueError('invalid ' + key)
        converted = [converter(entry) for entry in entries]
        if len(set(converted)) != len(converted) or not set(converted) <= universe:
            raise ValueError('invalid endpoint in ' + key)
        result[stage] = set(converted)
    return result


def _response_id(value):
    if type(value) is not int or value < 0:
        raise ValueError('invalid response endpoint ID')
    return value


def _condition(entry, config):
    return decode_condition(entry, config)


def _contract(meta, registry):
    required = {'config', 'registry_sha256', 'registry_n_features', 'n_ecm_features',
                'ecm_channel_names', 'cell_type_names', 'condition_names', 'response_endpoint_names',
                'time_edges', 'survival_endpoints',
                'allow_cell_geometry', 'trained_tasks', 'trained_response_endpoint_ids',
                'trained_response_endpoints_by_stage', 'trained_survival_endpoints_by_stage',
                'trained_expression_feature_ids', 'trained_uncertainty_feature_ids', 'trained_ecm_channel_names',
                'trained_conditions_by_task', 'trained_feature_coverage_by_condition',
                'trained_response_contexts', 'trained_survival_contexts', 'trained_survival_bins_by_context'}
    if not isinstance(meta, dict) or not required <= set(meta):
        raise ValueError('checkpoint metadata missing required virtual training fields')
    c = normalize_checkpoint_config(meta['config'])
    expected = {f.name for f in fields(ModelConfig)}
    if set(c) != expected:
        raise ValueError('checkpoint config must be the complete current ModelConfig.to_dict()')
    ints = {name for name in expected if name.startswith('n_')} | {'d_model', 'u_dim', 'k_neighbors', 'feature_chunk_size'}
    for name in ints:
        v = c[name]
        limit = 1024 if name == 'd_model' else 32 if name in {'n_layers_base', 'n_layers_transition'} else 100000
        if type(v) is not int or not (0 if name in {'u_dim', 'k_neighbors'} else 1) <= v <= limit:
            raise ValueError('invalid or excessive config ' + name)
    for name in ('tau', 'dropout', 'max_distance'):
        v = c[name]
        if name == 'max_distance' and v is None:
            continue
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError('invalid config ' + name)
    if type(c['use_pi_branch']) is not bool:
        raise ValueError('invalid config use_pi_branch')
    if (meta['registry_sha256'] != registry.sha256 or
        type(meta['registry_n_features']) is not int or meta['registry_n_features'] != registry.n_features or
        c['feature_registry_sha256'] != registry.sha256 or c['n_features'] != registry.n_features):
        raise ValueError('checkpoint registry hash or n_features differs from supplied registry')
    config = ModelConfig(**c).validate()
    if config.to_dict() != c:
        raise ValueError('checkpoint config is not canonical')
    expected_drug = (None if config.drug_vocabulary_names is None else
        {'version': config.drug_vocabulary_version, 'sha256': config.drug_vocabulary_sha256,
         'names': config.drug_vocabulary_names})
    if meta.get('drug_vocabulary') != expected_drug:
        raise ValueError('checkpoint drug vocabulary metadata differs from config')
    if config.n_features * config.d_model > 8_000_000 or config.d_model**2 * (config.n_layers_base + config.n_layers_transition) > 8_000_000:
        raise ValueError('checkpoint model exceeds safe size limits')
    n_ecm = meta['n_ecm_features']
    if type(n_ecm) is not int or not 0 <= n_ecm <= 4096:
        raise ValueError('invalid n_ecm_features')
    ecm_names = _names(meta['ecm_channel_names'], n_ecm, 'ecm_channel_names') if n_ecm else meta['ecm_channel_names']
    if not n_ecm and ecm_names is not None:
        raise ValueError('zero ECM channels require null ecm_channel_names')
    type_names = _names(meta['cell_type_names'], config.n_cell_types, 'cell_type_names', nullable=True)
    condition_names = _names(meta['condition_names'], config.n_conditions, 'condition_names', nullable=True)
    response_endpoint_names = _names(meta['response_endpoint_names'], config.n_response_endpoints, 'response_endpoint_names', nullable=True)
    if type(meta['allow_cell_geometry']) is not bool:
        raise ValueError('allow_cell_geometry must be boolean')
    edges = meta['time_edges']
    if edges is not None:
        if (not isinstance(edges, list) or not 2 <= len(edges) <= 1001 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in edges) or
            edges[0] != 0 or any(a >= b for a, b in zip(edges, edges[1:]))):
            raise ValueError('invalid survival time edges')
        edges = [float(v) for v in edges]
    entries = meta['survival_endpoints']
    if not isinstance(entries, list) or len(entries) > 256:
        raise ValueError('invalid survival_endpoints')
    endpoints = [_endpoint(v) for v in entries]
    if len(set(endpoints)) != len(endpoints) or bool(endpoints) != (edges is not None):
        raise ValueError('invalid survival endpoint/time-edge contract')
    if edges is not None and max(1, len(endpoints)) * (len(edges) - 1) * config.d_model > 8_000_000:
        raise ValueError('survival model exceeds safe size limits')
    tasks = meta['trained_tasks']
    if not isinstance(tasks, list) or any(not isinstance(t, str) or not t for t in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError('invalid trained_tasks')
    response = meta['trained_response_endpoint_ids']
    if not isinstance(response, list):
        raise ValueError('invalid trained_response_endpoint_ids')
    ids = [_response_id(v) for v in response]
    if len(set(ids)) != len(ids) or any(x >= config.n_response_endpoints for x in ids):
        raise ValueError('invalid trained_response_endpoint_ids')
    response_stages = _stage_map(meta, 'trained_response_endpoints_by_stage', set(ids), _response_id)
    survival_stages = _stage_map(meta, 'trained_survival_endpoints_by_stage', set(endpoints), _endpoint)
    coverage = []
    for key in ('trained_expression_feature_ids', 'trained_uncertainty_feature_ids'):
        value = meta[key]
        if (not isinstance(value, list) or any(type(i) is not int or not 0 <= i < registry.n_features for i in value)
                or len(value) != len(set(value))):
            raise ValueError('invalid ' + key)
        coverage.append(set(value))
    if not coverage[1] <= coverage[0]:
        raise ValueError('uncertainty coverage must be a subset of expression coverage')
    channels = meta['trained_ecm_channel_names']
    if (not isinstance(channels, list) or any(not isinstance(x, str) for x in channels)
            or len(channels) != len(set(channels)) or not set(channels) <= set(ecm_names or [])):
        raise ValueError('invalid trained_ecm_channel_names')
    condition_rows = meta['trained_conditions_by_task']
    if not isinstance(condition_rows, dict) or not set(tasks) <= set(condition_rows):
        raise ValueError('checkpoint is missing task-specific treatment coverage')
    task_conditions = {}
    for task, entries in condition_rows.items():
        if not isinstance(task, str) or not isinstance(entries, list):
            raise ValueError('invalid task-specific treatment coverage')
        decoded = [_condition(x, config) for x in entries]
        if len(set(decoded)) != len(decoded):
            raise ValueError('duplicate task-specific treatment condition')
        task_conditions[task] = set(decoded)
    condition_coverage = {}
    entries = meta['trained_feature_coverage_by_condition']
    coverage_keys = {'trained_expression_feature_ids', 'trained_uncertainty_feature_ids', 'trained_ecm_channel_names'}
    if not isinstance(entries, list):
        raise ValueError('invalid per-condition feature coverage')
    for entry in entries:
        if not isinstance(entry, dict) or not coverage_keys <= set(entry):
            raise ValueError('invalid per-condition feature coverage')
        key = _condition({k: v for k, v in entry.items() if k not in coverage_keys}, config)
        if key[0] == 'disabled' or key in condition_coverage:
            raise ValueError('invalid or duplicated per-condition feature coverage')
        p, u, ec = entry['trained_expression_feature_ids'], entry['trained_uncertainty_feature_ids'], entry['trained_ecm_channel_names']
        for values in (p, u):
            if (not isinstance(values, list) or any(type(x) is not int or not 0 <= x < registry.n_features for x in values)
                    or len(values) != len(set(values))):
                raise ValueError('invalid per-condition expression coverage')
        if (not set(u) <= set(p) or not isinstance(ec, list) or any(not isinstance(x, str) for x in ec)
                or len(ec) != len(set(ec)) or not set(ec) <= set(ecm_names or [])):
            raise ValueError('invalid per-condition uncertainty or ECM coverage')
        condition_coverage[key] = (set(p) & coverage[0], set(u) & coverage[1], set(ec) & set(channels))
    response_contexts, survival_contexts = set(), set()
    for field, destination in (('trained_response_contexts', response_contexts),
                               ('trained_survival_contexts', survival_contexts)):
        contexts = meta[field]
        if not isinstance(contexts, list):
            raise ValueError('invalid clinical treatment contexts')
        for item in contexts:
            endpoint_field = 'endpoint_id' if field == 'trained_response_contexts' else 'endpoint'
            if not isinstance(item, dict) or 'stage' not in item or endpoint_field not in item:
                raise ValueError('invalid clinical treatment context')
            stage = item['stage']
            condition = _condition({k: v for k, v in item.items() if k not in {'stage', endpoint_field}}, config)
            if stage not in ('baseline', 'conditional') or (stage == 'baseline' and condition != ('disabled', -1)) or (stage == 'conditional' and condition[0] == 'disabled'):
                raise ValueError('invalid clinical stage and treatment context')
            endpoint = _response_id(item[endpoint_field]) if field == 'trained_response_contexts' else _endpoint(item[endpoint_field])
            universe = set(ids) if field == 'trained_response_contexts' else set(endpoints)
            stage_coverage = response_stages if field == 'trained_response_contexts' else survival_stages
            if endpoint not in universe or endpoint not in stage_coverage[stage]:
                raise ValueError('clinical treatment context references an untrained endpoint')
            key = (stage, condition[0], condition[1], endpoint)
            if key in destination:
                raise ValueError('duplicate clinical treatment context')
            destination.add(key)
    bins_by_context = {}
    bin_rows = meta['trained_survival_bins_by_context']
    if not isinstance(bin_rows, list):
        raise ValueError('invalid survival bin coverage')
    for row in bin_rows:
        if not isinstance(row, dict) or not {'stage', 'endpoint', 'bin_indices'} <= set(row):
            raise ValueError('invalid survival bin coverage')
        condition = _condition({k: v for k, v in row.items() if k not in {'stage', 'endpoint', 'bin_indices'}}, config)
        context = (row['stage'], condition[0], condition[1], _endpoint(row['endpoint']))
        bins = row['bin_indices']
        if (context not in survival_contexts or context in bins_by_context or not isinstance(bins, list)
                or not bins or any(type(i) is not int or edges is None or not 0 <= i < len(edges) - 1 for i in bins)
                or len(set(bins)) != len(bins)):
            raise ValueError('invalid survival bin coverage')
        bins_by_context[context] = set(bins)
    if set(bins_by_context) != survival_contexts:
        raise ValueError('survival context must have explicit bin coverage')
    return (config, n_ecm, ecm_names, type_names, condition_names, response_endpoint_names, edges, endpoints, set(tasks), set(ids),
            response_stages, survival_stages, coverage[0], coverage[1], set(channels),
            task_conditions, condition_coverage, response_contexts, survival_contexts, bins_by_context)


def _analysis(path):
    if path is None:
        return {'gene_sets': {}, 'ligand_receptor_pairs': [], 'ecm_receptor_pairs': [], 'selected_features': [], 'interaction_scale': None}, None
    raw, digest = _json_file(path, 'analysis_spec')
    allowed = {'gene_sets', 'ligand_receptor_pairs', 'ecm_receptor_pairs', 'interaction_scale', 'selected_features', 'remodeling'}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError('analysis_spec must contain only the documented fields')
    sets = raw.get('gene_sets', {})
    selected = raw.get('selected_features', [])
    pairs = raw.get('ligand_receptor_pairs', [])
    ecm_pairs = raw.get('ecm_receptor_pairs', [])
    def keys(v):
        return isinstance(v, list) and all(isinstance(x, str) and bool(x.strip()) for x in v) and len(set(v)) == len(v)
    if not isinstance(sets, dict) or any(not isinstance(k, str) or not k.strip() or not keys(v) or not v for k, v in sets.items()):
        raise ValueError('gene_sets must map names to nonempty unique canonical feature key lists')
    if not keys(selected):
        raise ValueError('selected_features must be a unique feature key list')
    for label, values in (('ligand_receptor_pairs', pairs), ('ecm_receptor_pairs', ecm_pairs)):
        if not isinstance(values, list) or any(not isinstance(p, list) or len(p) != 2 or any(not isinstance(x, str) or not x.strip() for x in p) for p in values):
            raise ValueError(label + ' must be lists of two explicit identifiers')
        if len({tuple(p) for p in values}) != len(values):
            raise ValueError('duplicate ' + label)
    canonical = list(selected)
    for values in sets.values():
        canonical.extend(values)
    for ligand, receptor in pairs:
        canonical.extend((ligand, receptor))
    canonical.extend(receptor for _, receptor in ecm_pairs)
    if canonical:
        # Syntax validation only; membership/biological authority is not inferred.
        FeatureRegistry.from_training_keys(canonical, 'analysis-syntax-validation')
    scale = raw.get('interaction_scale')
    if scale is not None and (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0):
        raise ValueError('interaction_scale must be a finite positive number')
    result = {'gene_sets': sets, 'selected_features': selected, 'ligand_receptor_pairs': pairs, 'ecm_receptor_pairs': ecm_pairs, 'interaction_scale': scale}
    if 'remodeling' in raw:
        result['remodeling'] = validate_remodeling_config(raw['remodeling'])
    return result, digest


def _safe(value):
    if isinstance(value, torch.Tensor):
        return _safe(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _write_json(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(_safe(data), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def _array(tensor):
    return tensor.detach().cpu().numpy()


def _lr_stage(x, mask, coords, groups, feature_keys, spec, config):
    if coords is None:
        return {'status': 'unavailable: no supervised coordinates for this stage', 'pairs': None}
    if spec['interaction_scale'] is None:
        return {'status': 'unavailable: explicit interaction_scale required', 'pairs': None}
    if bool((x[mask] < 0).any()):
        return {'status': 'unavailable: observed expression contains negative values; no truncation', 'pairs': None}
    edge = build_spatial_graph(coords, groups, k=config.k_neighbors, max_distance=config.max_distance)
    scored = spatial_lr_communication(x, feature_keys, mask, coords, edge, groups,
                                      spec['ligand_receptor_pairs'], interaction_scale=spec['interaction_scale'])
    result = []
    for i, pair in enumerate(spec['ligand_receptor_pairs']):
        count = int(scored['available_count'][i])
        result.append({'pair': pair, 'status': 'available' if count else 'unavailable: no measured same-group edge',
                       'available_edges': count, 'mean_candidate_score': float(scored['mean_strength'][i]) if count else None,
                       'total_candidate_score': float(scored['total_strength'][i]) if count else None})
    return {'status': 'candidate scores only; not verified communication', 'edges': int(edge.shape[1]), 'pairs': result}


def _ecm_stage(ecm_values, ecm_mask, ecm, expression, expression_mask, coords, groups, feature_keys, spec):
    if spec['interaction_scale'] is None:
        return {'status': 'unavailable: explicit interaction_scale required', 'pairs': None}
    if coords is None:
        return {'status': 'unavailable: no coordinates for this stage', 'pairs': None}
    if ecm_mask.ndim == 1:
        ecm_mask = ecm_mask.unsqueeze(0).expand_as(ecm_values)
    if bool((ecm_values[ecm_mask] < 0).any()) or bool((expression[expression_mask] < 0).any()):
        return {'status': 'unavailable: measured or predicted values are negative; no truncation', 'pairs': None}
    edge = torch.stack((torch.arange(ecm_values.shape[0], dtype=torch.long), ecm['anchor_indices']))
    scores = spatial_ecm_communication(ecm_values, ecm['channel_names'], ecm_mask, ecm['positions'], ecm['group_ids'],
                                       expression, feature_keys, expression_mask, coords, groups, edge,
                                       spec['ecm_receptor_pairs'], registered=True, interaction_scale=spec['interaction_scale'])
    results = []
    for i, pair in enumerate(spec['ecm_receptor_pairs']):
        count = int(scores['available_count'][i])
        results.append({'pair': pair, 'status': 'available' if count else 'unavailable: no measured anchor edge',
                        'available_edges': count, 'mean_candidate_score': float(scores['mean_strength'][i]) if count else None,
                        'total_candidate_score': float(scores['total_strength'][i]) if count else None})
    return {'status': 'candidate scores only; not verified communication; declared anchors only',
            'pairs': results, 'edges': int(edge.shape[1]),
            'position_policy': 'ECM sites retain baseline measurement coordinates; no new ECM registration inferred'}


def _heterogeneity(block, pred, tissue, *, type_ok, geom_ok, region_after, config):
    """Descriptive within-group summaries, never matching region slots."""
    unit = block.metadata.get('spatial_unit', 'unknown')
    if block.pos is None or unit not in ('cell', 'spot'):
        return {'status': 'unavailable: physical coordinates or unit kind missing', 'before': None, 'after': None}
    groups = block.group_ids if block.group_ids is not None else torch.zeros(block.n_obs, dtype=torch.long, device=block.x.device)
    kwargs = {'unit_kind': unit, 'coordinates': _array(block.pos),
              'adjacency': _array(pred['baseline'].edge_index),
              'region_membership': None if pred['baseline'].s is None else _array(pred['baseline'].s)}
    if block.pi_prior is not None:
        valid = block.effective_pi_mask
        if block.pi_confidence is not None:
            valid = valid & (block.pi_confidence > 0)
        kwargs.update({'type_probabilities': _array(block.pi_prior), 'type_valid': _array(valid),
                       'type_names': block.metadata.get('cell_type_names')})
    before = summarize_spatial(_array(groups), **kwargs)
    after = None
    basis = 'unavailable'
    if tissue is not None and (type_ok or region_after):
        coords = tissue['predicted_position'] if geom_ok else block.pos
        basis = 'model position proposal, not measured' if geom_ok else 'fixed baseline coordinates, not predicted geometry'
        edges = build_spatial_graph(coords, groups, k=config.k_neighbors, max_distance=config.max_distance)
        kwargs = {'unit_kind': unit, 'coordinates': _array(coords), 'adjacency': _array(edges),
                  'region_membership': _array(pred['conditional'].s) if region_after else None}
        if type_ok:
            kwargs.update({'type_probabilities': _array(tissue['type_logits'].softmax(-1)),
                           'type_names': list(tissue['cell_type_names'])})
        after = summarize_spatial(_array(groups), **kwargs)
    diversity_changes = []
    if after is not None:
        by_group = {str(row['group_id']): row for row in after['groups']}
        for row in before['groups']:
            target = by_group.get(str(row['group_id']))
            left = row.get('type_summary')
            right = None if target is None else target.get('type_summary')
            if (left is not None and right is not None and left['type_names'] == right['type_names']
                    and left['shannon_natural_log'] is not None and right['shannon_natural_log'] is not None):
                diversity_changes.append({'group_id': row['group_id'],
                    'shannon_delta': right['shannon_natural_log'] - left['shannon_natural_log'],
                    'simpson_delta': right['simpson_diversity_1_minus_sum_p2'] - left['simpson_diversity_1_minus_sum_p2']})
    return {'status': 'exploratory summaries; not measured treatment effects', 'before': before, 'after': after,
            'coordinate_basis_after': basis, 'diversity_changes': diversity_changes,
            'notice': ('Baseline type priors and predicted post types may use different estimators; '
                       'neighborhoods are model-derived, and region slot IDs are not aligned across stages. '
                       'All summaries describe input units only, not reconstructed cell births or deaths.')}


def _sample(outdir, index, record, block, pred, registry, tasks, config, spec, expression_ids, uncertainty_ids, ecm_channels, allow_cell_geometry):
    name = f'sample_{index:04d}'
    tissue = pred.get('virtual_tissue')
    unit = block.metadata.get('spatial_unit', 'unknown')
    ids = _array(block.feature_ids)
    feature_keys = [registry.keys[int(i)] for i in ids]
    mask = block.expanded_feature_mask
    baseline = torch.where(mask, block.x, torch.zeros_like(block.x))
    groups = block.group_ids if block.group_ids is not None else torch.zeros(block.n_obs, dtype=torch.long)
    feature_coverage = torch.tensor([int(i) in expression_ids for i in ids], dtype=torch.bool, device=mask.device)
    uncertainty_coverage = torch.tensor([int(i) in uncertainty_ids for i in ids], dtype=torch.bool, device=mask.device)
    prediction_mask = mask & feature_coverage.unsqueeze(0)
    std_mask = mask & uncertainty_coverage.unsqueeze(0)
    moment_mean_ok = tissue is not None and 'block:expression_mean' in tasks and bool(prediction_mask.any())
    moment_variance_ok = tissue is not None and 'block:expression_variance' in tasks and bool(prediction_mask.any())
    expr_ok = tissue is not None and 'block:paired_expression_nll' in tasks and bool(prediction_mask.any())
    std_ok = expr_ok and 'block:paired_expression_nll' in tasks and bool(std_mask.any())
    type_ok = tissue is not None and unit == 'cell' and bool(tasks & {'block:type_composition', 'block:paired_type_ce'}) and pred['virtual_tissue'].get('cell_type_names') is not None
    geom_ok = tissue is not None and unit == 'cell' and bool(tasks & {'block:geometry_mean', 'block:geometry_variance'}) and tissue.get('predicted_position') is not None
    count_ok = (tissue is not None and unit == 'cell' and block.pos is not None and block.group_ids is not None
                and allow_cell_geometry and 'block:expected_count' in tasks
                and tissue.get('presence_logit') is not None and tissue.get('birth_logit') is not None)
    count_groups = []
    if count_ok:
        for group_id in torch.unique(block.group_ids, sorted=True):
            selected = block.group_ids == group_id
            n_units = int(selected.sum())
            total = (tissue['presence_logit'][selected].sigmoid() + tissue['birth_logit'][selected].sigmoid()).sum()
            count_groups.append({'group_id': int(group_id), 'input_unit_count': n_units,
                                 'soft_expected_count': float(total), 'model_upper_bound': 2 * n_units})
    ecm = pred.get('ecm')
    ecm_mask = None
    if ecm is not None:
        ecm_coverage = torch.tensor([n in ecm_channels for n in ecm['channel_names']], dtype=torch.bool, device=mask.device)
        ecm_mask = ecm['mask'] & ecm_coverage.unsqueeze(0)
    ecm_ok = ecm_mask is not None and bool(tasks & {'block:ecm_mean', 'block:ecm_variance'}) and bool(ecm_mask.any())
    arrays = {'feature_ids': ids, 'feature_keys': np.asarray(feature_keys, dtype=str),
              'feature_mask': _array(mask), 'baseline_expression': _array(baseline),
              'group_ids': _array(groups), 'unit_mask': np.ones(block.n_obs, dtype=bool),
              'notice': np.asarray(NOTICE), 'spatial_unit': np.asarray(unit),
              'input_phase': np.asarray('baseline')}
    region_before = block.pos is not None and pred['baseline'].s is not None
    region_after = (bool(tasks) and block.pos is not None and pred['conditional'] is not None
                    and pred['conditional'].s is not None)
    if region_before:
        arrays['baseline_region_soft_assignments'] = _array(pred['baseline'].s)
    if region_after:
        arrays['conditional_region_soft_assignments'] = _array(pred['conditional'].s)
    if block.pos is not None:
        arrays['baseline_coordinates'] = _array(block.pos)
    if moment_mean_ok or moment_variance_ok:
        from .virtual_losses import _moments
        mean, variance, valid = _moments(tissue['expression'], prediction_mask)
        arrays['predicted_moment_mask'] = _array(valid)
        if moment_mean_ok:
            arrays['predicted_moment_mean'] = _array(mean)
        if moment_variance_ok:
            arrays['predicted_moment_variance'] = _array(variance)
    if expr_ok:
        arrays['predicted_expression_mask'] = _array(prediction_mask)
        arrays['predicted_expression'] = _array(torch.where(prediction_mask, tissue['expression'], torch.zeros_like(tissue['expression'])))
        arrays['predicted_expression_delta'] = _array(torch.where(prediction_mask, tissue['expression_delta'], torch.zeros_like(tissue['expression_delta'])))
        if std_ok:
            arrays['predicted_expression_std_mask'] = _array(std_mask)
            arrays['predicted_expression_std'] = _array(torch.where(std_mask, tissue['expression_std'], torch.zeros_like(tissue['expression_std'])))
    if type_ok:
        arrays['predicted_type_probabilities'] = _array(tissue['type_logits'].softmax(-1))
        arrays['cell_type_names'] = np.asarray(tissue['cell_type_names'], dtype=str)
    if geom_ok:
        arrays['predicted_coordinates'] = _array(tissue['predicted_position'])
    if ecm_ok:
        arrays['predicted_ecm'] = _array(torch.where(ecm_mask, ecm['values'], torch.zeros_like(ecm['values'])))
        arrays['ecm_mask'] = _array(ecm_mask)
        arrays['ecm_channel_names'] = np.asarray(ecm['channel_names'], dtype=str)
    with (outdir / (name + '.npz')).open('xb') as f:
        np.savez_compressed(f, **arrays)
    after_coords = tissue['predicted_position'] if geom_ok else block.pos
    after_coordinate_basis = ('supervised position proposal; not measured or tracked' if geom_ok else
                              'fixed baseline coordinates; not predicted geometry' if block.pos is not None else 'unavailable')
    analysis = {'pathways': {}, 'ligand_receptor': {'status': 'not requested', 'before': None, 'after': None},
                'ecm_receptor': {'status': 'not requested', 'before': None, 'after': None},
                'spatial_heterogeneity': _heterogeneity(block, pred, tissue, type_ok=type_ok,
                    geom_ok=geom_ok, region_after=region_after, config=config)}
    if spec.get('remodeling') is not None:
        remodeling_mean_ok = expr_ok and bool(tasks & {'block:expression_mean', 'block:paired_expression_nll'})
        analysis['remodeling'] = build_remodeling_report(
            spec['remodeling'], patient_id=record.patient_id, sample_id=record.sample_id,
            unit_kind=unit, feature_keys=feature_keys, gene_sets=spec['gene_sets'],
            before=_array(baseline), before_mask=_array(mask),
            after=_array(tissue['expression']) if remodeling_mean_ok else None,
            after_mask=_array(prediction_mask) if remodeling_mean_ok else None,
            after_activity_mask=_array(std_mask & prediction_mask) if remodeling_mean_ok and std_ok else None,
            coordinates=_array(block.pos) if block.pos is not None else None,
            group_ids=_array(block.group_ids) if block.group_ids is not None else None,
            unit_ids=block.metadata.get('unit_ids'))
    if spec['gene_sets']:
        if expr_ok:
            comparison = compare_pathways(_array(baseline), _array(tissue['expression']), feature_keys,
                                          spec['gene_sets'], _array(mask), _array(prediction_mask))
            for key, val in comparison.items():
                val['status'] = 'available; simple common-feature mean, not enrichment' if val['common_gene_count'] else 'unavailable: no common measured features'
            analysis['pathways'] = comparison
        else:
            analysis['pathways'] = {key: {'status': 'unavailable: expression head not supervised', 'delta': None} for key in spec['gene_sets']}
    if spec['ligand_receptor_pairs']:
        before = _lr_stage(baseline, mask, block.pos, groups, feature_keys, spec, config)
        after = (_lr_stage(tissue['expression'], prediction_mask, after_coords,
                           groups, feature_keys, spec, config) if expr_ok else
                 {'status': 'unavailable: expression head not supervised', 'pairs': None})
        after['coordinate_basis'] = after_coordinate_basis
        analysis['ligand_receptor'] = {'status': 'candidate scores only; not verified communication', 'before': before, 'after': after}
    if spec['ecm_receptor_pairs']:
        measured_ecm = record.ecm
        if (unit not in ('cell', 'spot') or block.pos is None or not isinstance(measured_ecm, dict)
                or measured_ecm.get('registration_declared') is not True or not expr_ok or not ecm_ok):
            analysis['ecm_receptor'] = {'status': 'unavailable: requires spatial units, coordinates, declared registered baseline ECM, and supervised expression and ECM',
                                        'before': None, 'after': None}
        else:
            before = _ecm_stage(measured_ecm['values'], measured_ecm['mask'], measured_ecm, baseline, mask,
                                block.pos, groups, feature_keys, spec)
            after = _ecm_stage(ecm['values'], ecm_mask, measured_ecm, tissue['expression'], prediction_mask,
                               after_coords, groups, feature_keys, spec)
            after['coordinate_basis'] = after_coordinate_basis + '; ECM coordinates remain fixed baseline coordinates, not predicted'
            analysis['ecm_receptor'] = {'status': 'candidate scores only; not verified communication; declared anchor edges only',
                                        'receiver_unit': unit, 'before': before, 'after': after}
    plot = {'status': 'unavailable: no baseline coordinates or unsupported spatial unit', 'manifest': None}
    if block.pos is not None and unit in ('cell', 'spot'):
        selected = [k for k in spec['selected_features'] if k in feature_keys]
        plot_dir = outdir / (name + '_plots')
        kwargs = dict(output_dir=plot_dir, unit_kind=unit, group_ids=_array(groups),
                      coordinates_before=_array(block.pos), before=_array(baseline), feature_ids=feature_keys,
                      mask_before=_array(mask), gene_sets=spec['gene_sets'], selected_features=selected,
                      selected_pathways=list(spec['gene_sets']),
                      source_label=('CALLER-DECLARED BASELINE; POSITION PROPOSAL NOT VERIFIED' if geom_ok else
                                    'CALLER-DECLARED BASELINE; FIXED BASELINE COORDINATES, NOT PREDICTED GEOMETRY'))
        if geom_ok or expr_ok:
            kwargs['coordinates_after'] = _array(after_coords)
            if expr_ok:
                kwargs['after'] = _array(tissue['expression'])
                kwargs['mask_after'] = _array(prediction_mask)
        plot_virtual_tissue(**kwargs)
        plot = {'status': 'baseline plotted' + ('; after plotted using ' + after_coordinate_basis if geom_ok or expr_ok else '; after unavailable'),
                'coordinate_basis_after': after_coordinate_basis if geom_ok or expr_ok else 'unavailable',
                'manifest': name + '_plots/manifest.json',
                'unavailable_selected_features': [k for k in spec['selected_features'] if k not in feature_keys]}
    details = {'notice': NOTICE, 'sample_number': index, 'patient_id': record.patient_id, 'sample_id': record.sample_id,
               'dataset_id': record.dataset_id,
               'source_provenance': record.provenance, 'baseline_provenance': block.metadata.get('input_provenance', {}),
               'ecm_provenance': None if record.ecm is None else record.ecm.get('provenance', {}),
               'source_authenticity': 'caller declared; not independently verified',
               'input_phase': 'baseline (caller declared)', 'spatial_unit': unit,
               'selected_features': list(spec['selected_features']),
               'npz': name + '.npz', 'masked_array_policy': 'feature_mask identifies observed entries; masked entries are placeholders, not zero measurements',
               'supervision_scope': ('Coverage records shared-model training evidence for the condition and feature, '
                   'not that this patient, unit, physical group, assay or follow-up time was supervised or validated.'),
               'availability': {'predicted_moment_mean': moment_mean_ok, 'predicted_moment_variance': moment_variance_ok,
                                'predicted_expression': expr_ok, 'predicted_expression_std': std_ok,
                                'predicted_cell_type': type_ok, 'predicted_geometry': geom_ok, 'expected_count': count_ok,
                                'predicted_ecm': ecm_ok, 'baseline_region_latent': region_before, 'conditional_region_latent': region_after},
               'expected_count': {'status': 'available as group-level model proposal' if count_ok else 'unavailable: no supervised count or required cell geometry/group input',
                                  'groups': count_groups if count_ok else None,
                                  'notice': 'RESEARCH ONLY: soft expected total, upper bound 2 x input units; non-identifiable synthetic model proposal, not measured birth/death, not tracked identities and accuracy not validated'},
               'region_latent_notice': 'Exploratory model soft assignments only; not validated biological regions. Slots have no guaranteed alignment across samples or stages.',
               'type_prediction_limit': ('paired type supervision; per-unit identity and accuracy not independently validated'
                                         if 'block:paired_type_ce' in tasks else
                                         'composition-only weak supervision; per-unit cell identity is not validated'),
               'geometry_limit': 'non-identifiable synthetic research proposals, not measurements; moment supervision does not establish cell identity, migration, birth or death; individual presence/birth scores and birth displacements are not exported',
               'coordinate_status': 'supervised synthetic position proposal; not a measured or tracked cell' if geom_ok else ('baseline coordinates only' if block.pos is not None else 'unavailable'),
               'analysis': analysis, 'plot': plot}
    _write_json(outdir / (name + '.json'), details)
    return name + '.json'


def run_predict(checkpoint, manifest, registry_path, output, *, split, trust_checkpoint=False, analysis_spec=None,
                drug_vocabulary_path=None):
    """Run baseline-only research inference; return an overview of new files.

    ``trust_checkpoint=True`` is an explicit acknowledgement of pickle risk,
    NOT a safety guarantee. Never load an unknown or downloaded checkpoint.
    The split, registry, model semantics, supervised tasks, and source claims
    are checked as declarations; they are not independent proof of truth.
    Existing output is never overwritten or deleted. If a later computation
    fails, a partially written newly-created output directory may remain.
    """
    if trust_checkpoint is not True:
        raise PermissionError(CHECKPOINT_NOTICE)
    if split not in ('train', 'validation', 'test') or not isinstance(split, str):
        raise ValueError('split must be exactly train, validation, or test')
    outdir = _output_path(output)
    cp = _file(checkpoint, 'checkpoint')
    mp = _file(manifest, 'manifest')
    rp = _file(registry_path, 'registry')
    if not zipfile.is_zipfile(cp):
        raise ValueError('checkpoint must be a zip-container PyTorch checkpoint')
    checkpoint_hash, manifest_hash, registry_file_hash = _hash(cp), _hash(mp), _hash(rp)
    registry = FeatureRegistry.load(rp)
    if _hash(rp) != registry_file_hash:
        raise ValueError('registry changed during reading')
    with cp.open('rb') as f:
        checkpoint_data = torch.load(f, map_location='cpu', weights_only=True)
    if _hash(cp) != checkpoint_hash:
        raise ValueError('checkpoint changed during reading')
    if not isinstance(checkpoint_data, dict) or set(checkpoint_data) != {'model_state', 'optimizer_state', 'metadata'} or not isinstance(checkpoint_data['model_state'], dict) or not isinstance(checkpoint_data['optimizer_state'], dict):
        raise ValueError('checkpoint is not the current virtual trainer structure')
    meta = checkpoint_data['metadata']
    (config, n_ecm, ecm_names, type_names, condition_names, response_endpoint_names, edges, endpoints, tasks, response_ids,
     response_stages, survival_stages, expression_ids, uncertainty_ids, ecm_channels,
     task_conditions, condition_coverage, response_contexts, survival_contexts, survival_bins) = _contract(meta, registry)
    drug_vocabulary = None if drug_vocabulary_path is None else DrugVocabulary.load(drug_vocabulary_path)
    if config.drug_vocabulary_names is not None:
        if drug_vocabulary is None or not drug_vocabulary.matches(config):
            raise ValueError('drug checkpoint requires its exact frozen drug vocabulary file')
    elif drug_vocabulary is not None:
        raise ValueError('legacy checkpoint cannot be combined with a drug vocabulary')
    model = VirtualBCModel(config, registry=registry, n_ecm_features=n_ecm, ecm_channel_names=ecm_names,
                           cell_type_names=type_names, condition_names=condition_names,
                           response_endpoint_names=response_endpoint_names, survival_time_edges=edges,
                           n_survival_endpoints=max(1, len(endpoints)),
                           survival_endpoint_names=meta['survival_endpoints'] if endpoints else None,
                           allow_cell_geometry=meta['allow_cell_geometry']).cpu()
    model.load_state_dict(checkpoint_data['model_state'], strict=True)
    model.eval()
    spec, spec_hash = _analysis(analysis_spec)
    records = virtual_data.load_virtual_manifest(mp, registry, config, split=split, include_followup=False)
    if _hash(mp) != manifest_hash or _hash(rp) != registry_file_hash:
        raise ValueError('manifest or registry changed during reading')
    if not records:
        raise ValueError('selected split contains no baseline records')
    groups = defaultdict(list)
    for record in records:
        if record.split != split or not isinstance(record.baseline, ObservationBlock):
            raise ValueError('unexpected split or baseline record')
        if record.patient_id != record.baseline.patient_id or record.sample_id != record.baseline.sample_id:
            raise ValueError('record identity differs from baseline declaration')
        if record.baseline.metadata.get('input_phase') != 'baseline':
            raise ValueError('only caller-declared baseline is allowed')
        groups[record.patient_id].append(record)
    for patient_id, group in groups.items():
        if len({r.dataset_id for r in group}) != 1:
            raise ValueError('patient_id belongs to multiple dataset_id values; audit global patient identity: ' + patient_id)
    outdir.mkdir()
    hashes = {'checkpoint_sha256': checkpoint_hash, 'registry_sha256': registry.sha256,
              'registry_file_sha256': registry_file_hash, 'manifest_sha256': manifest_hash,
              'analysis_spec_sha256': spec_hash,
              'drug_vocabulary_sha256': None if drug_vocabulary is None else drug_vocabulary.sha256}
    patients, sample_index = [], 0
    with torch.inference_mode():
        for patient_number, patient_id in enumerate(sorted(groups)):
            group = groups[patient_id]
            blocks = [replace(r.baseline, targets={}, target_masks={}) for r in group]
            output_patient = model.forward_patient(blocks, ecms=[r.ecm for r in group])
            if output_patient.get('patient_id') != patient_id or len(output_patient['blocks']) != len(group):
                raise ValueError('patient model output does not match input group')
            stage = 'conditional' if output_patient['blocks'][0]['conditional'] is not None else 'baseline'
            condition = block_condition_key(blocks[0])
            named_condition = (condition[0] == 'regimen' and drug_vocabulary is not None) or (condition[0] != 'regimen' and condition_names is not None)
            eligible = ({task for task in tasks if condition in task_conditions.get(task, set())}
                        if stage == 'conditional' and named_condition else
                        set() if stage == 'conditional' else tasks)
            condition_key = condition if stage == 'conditional' else ('disabled', -1)
            scoped_expression, scoped_uncertainty, scoped_ecm = condition_coverage.get(
                condition, (set(), set(), set())) if stage == 'conditional' else (set(), set(), set())
            endpoint_id = output_patient['endpoint_id']
            response_ok = (response_endpoint_names is not None and 'patient:response' in eligible
                           and endpoint_id in response_ids and endpoint_id in response_stages[stage]
                           and (stage, condition_key[0], condition_key[1], endpoint_id) in response_contexts)
            response = {'status': 'available' if response_ok else 'unavailable: no matching named, supervised endpoint/stage/treatment',
                        'endpoint_id': endpoint_id, 'endpoint_name': None if response_endpoint_names is None else response_endpoint_names[endpoint_id], 'stage': stage,
                        'probability': float(output_patient['response_logit'].sigmoid()) if response_ok else None}
            survival = []
            raw_survival = output_patient.get('survival')
            for i, key in enumerate(endpoints):
                context = (stage, condition_key[0], condition_key[1], key)
                allowed = ('patient:survival' in eligible and key in survival_stages[stage] and raw_survival is not None
                           and context in survival_contexts)
                bins = survival_bins.get(context, set()) if allowed else set()
                if allowed:
                    hazard = _array(raw_survival['hazards'][i]).tolist()
                    curve = _array(raw_survival['survival'][i]).tolist()
                    hazard = [value if j in bins else None for j, value in enumerate(hazard)]
                    cumulative, prefix_available = [], True
                    for j, value in enumerate(curve):
                        prefix_available = prefix_available and j in bins
                        cumulative.append(value if prefix_available else None)
                    risks = [None if value is None else 1. - value for value in cumulative]
                    status = 'available' if all(value is not None for value in cumulative) else 'partially available: later time bins lacked supervision'
                else:
                    hazard = cumulative = risks = None
                    status = 'unavailable: no matching supervised endpoint/stage/treatment'
                survival.append({'endpoint': {'type': key[0], 'value': key[1]}, 'stage': stage,
                                 'status': status, 'supervised_bin_indices': sorted(bins),
                                 'hazards': hazard, 'survival_probability': cumulative, 'risk': risks})
            sample_files = []
            for record, block, block_result in zip(group, blocks, output_patient['blocks']):
                sample_files.append(_sample(outdir, sample_index, record, block, block_result, registry, eligible, config, spec,
                                            scoped_expression, scoped_uncertainty, scoped_ecm, meta['allow_cell_geometry']))
                sample_index += 1
            pname = f'patient_{patient_number:04d}.json'
            _write_json(outdir / pname, {'notice': NOTICE, 'checkpoint_trust': CHECKPOINT_NOTICE,
                'patient_id': patient_id, 'dataset_id': group[0].dataset_id, 'split': split, 'aggregation': output_patient['aggregation'],
                'treatment_condition': ({**condition_fields(condition),
                    'drug_vocabulary_version': config.drug_vocabulary_version,
                    'drug_vocabulary_sha256': config.drug_vocabulary_sha256}
                    if condition[0] == 'regimen' else
                    {**condition_fields(condition),
                     'condition_name': None if condition_names is None or condition[1] < 0 else condition_names[condition[1]]}),
                'regimen_declaration': blocks[0].regimen,
                'regimen_semantics': ('caller-declared post-baseline target; review and evidence are recorded separately; not proof of exposure at baseline or follow-up' if blocks[0].regimen is not None else None),
                'regimen_drug_names_by_stage': (None if condition[0] != 'regimen' else
                    [[config.drug_vocabulary_names[i] for i in stage] for stage in condition[1][1]]),
                'eligible_tasks_for_condition': sorted(eligible),
                'condition_gate': ('task, treatment and feature coverage are aggregate training declarations only; '
                    'they do not establish supervision for this patient, assay, unit, region or time, nor accuracy'),
                'input_provenance': 'caller-declared baseline; outcomes not sent to model',
                'source_provenance': [{'sample_id': r.sample_id, 'record': r.provenance,
                                       'baseline': b.metadata.get('input_provenance', {}),
                                       'ecm': None if r.ecm is None else r.ecm.get('provenance', {})}
                                      for r, b in zip(group, blocks)],
                'hashes': hashes, 'time_edges': edges, 'survival_endpoints': meta['survival_endpoints'], 'response': response,
                'survival_status': 'per-endpoint availability below' if endpoints else 'unavailable: no trained endpoint vocabulary',
                'survival': survival, 'sample_reports': sample_files,
                'checkpoint_training_source': {'mode': meta.get('mode'), 'source': meta.get('source'),
                                               'authenticity': 'checkpoint declaration; not independently verified'}})
            patients.append(pname)
    overview = {'notice': NOTICE, 'checkpoint_trust': CHECKPOINT_NOTICE, 'split': split,
                'model_config': config.to_dict(),
                'drug_vocabulary': meta.get('drug_vocabulary'),
                'source_provenance': 'input provenance is caller declared and not independently verified',
                'hashes': hashes, 'patient_count': len(patients), 'sample_count': sample_index,
                'trained_tasks': sorted(tasks), 'patient_reports': patients,
                'analysis_spec': 'caller supplied' if analysis_spec is not None else 'not supplied',
                'output': str(outdir)}
    _write_json(outdir / 'overview.json', overview)
    return overview
