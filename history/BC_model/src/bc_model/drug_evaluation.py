"""Recheck drug-regimen prediction coverage against an explicitly trusted checkpoint.

Only already-exported values are evaluated. A checkpoint hash is a byte
consistency check, not a signature, authenticity claim, or clinical validation.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import math
import zipfile

import numpy as np
import torch

from .drug_encoding import DrugVocabulary, condition_key, condition_fields, regimen_declaration_key
from .virtual_pipeline import VirtualBCModel


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def load_coverage(overview, registry, config, checkpoint_path, drug_vocabulary_path, trust_checkpoint):
    from .virtual_predict import _contract
    if trust_checkpoint is not True:
        raise ValueError('drug evaluation requires explicit trust in the original checkpoint; torch.load is not a security boundary')
    if checkpoint_path is None or drug_vocabulary_path is None:
        raise ValueError('drug evaluation requires original checkpoint and exact drug vocabulary')
    vocab = DrugVocabulary.load(drug_vocabulary_path)
    if not vocab.matches(config):
        raise ValueError('evaluation drug vocabulary does not match prediction config')
    expected_vocab = {'version': vocab.version, 'sha256': vocab.sha256, 'names': list(vocab.names)}
    if overview.get('drug_vocabulary') != expected_vocab or overview.get('hashes', {}).get('drug_vocabulary_sha256') != vocab.sha256:
        raise ValueError('prediction drug vocabulary binding is missing or inconsistent')
    checkpoint_path = Path(checkpoint_path).expanduser().resolve(strict=True)
    if not checkpoint_path.is_file() or not zipfile.is_zipfile(checkpoint_path):
        raise ValueError('checkpoint must be a regular PyTorch zip checkpoint')
    digest = _hash(checkpoint_path)
    if digest != overview.get('hashes', {}).get('checkpoint_sha256'):
        raise ValueError('evaluation checkpoint differs from prediction checkpoint')
    with checkpoint_path.open('rb') as handle:
        checkpoint = torch.load(handle, map_location='cpu', weights_only=True)
    if _hash(checkpoint_path) != digest:
        raise ValueError('checkpoint changed during reading')
    if (not isinstance(checkpoint, dict) or set(checkpoint) != {'model_state', 'optimizer_state', 'metadata'}
            or not isinstance(checkpoint['model_state'], dict) or not isinstance(checkpoint['optimizer_state'], dict)):
        raise ValueError('checkpoint is not a current virtual trainer checkpoint')
    meta = checkpoint['metadata']
    (cfg, n_ecm, ecm_names, type_names, condition_names, response_names, edges, endpoints, tasks, response_ids,
     response_stages, survival_stages, expression_ids, uncertainty_ids, ecm_channels,
     task_conditions, condition_coverage, response_contexts, survival_contexts, survival_bins) = _contract(meta, registry)
    if cfg.to_dict() != config.to_dict() or meta.get('drug_vocabulary') != expected_vocab:
        raise ValueError('checkpoint and prediction drug configuration differ')
    # Strict load also validates the state_dict's independent extra_state binding.
    model = VirtualBCModel(cfg, registry=registry, n_ecm_features=n_ecm, ecm_channel_names=ecm_names,
        cell_type_names=type_names, condition_names=condition_names, response_endpoint_names=response_names,
        survival_time_edges=edges, n_survival_endpoints=max(1, len(endpoints)),
        survival_endpoint_names=meta['survival_endpoints'] if endpoints else None,
        allow_cell_geometry=meta['allow_cell_geometry']).cpu()
    model.load_state_dict(checkpoint['model_state'], strict=True)
    return {'config': cfg, 'tasks': tasks, 'task_conditions': task_conditions, 'coverage': condition_coverage,
            'response_ids': response_ids, 'response_stages': response_stages, 'response_contexts': response_contexts,
            'survival_stages': survival_stages, 'survival_contexts': survival_contexts,
            'survival_bins': survival_bins, 'endpoints': endpoints, 'edges': edges,
            'response_names': response_names, 'allow_cell_geometry': meta['allow_cell_geometry'],
            'cell_type_names': type_names, 'ecm_channel_names': ecm_names}


def validate_patient(patient, group, contract):
    first = group[0].baseline
    # The baseline/legacy arms of a drug-bound checkpoint are not yet re-audited
    # by this independent evaluator. Fail closed rather than reuse legacy gates.
    if first.transition_mode != 'regimen':
        raise ValueError('drug checkpoint evaluation supports reviewed regimen-mode records only')
    key = condition_key(first)
    if any(condition_key(r.baseline) != key or regimen_declaration_key(r.baseline.regimen) != regimen_declaration_key(first.regimen) for r in group):
        raise ValueError('patient blocks disagree on regimen')
    config = contract['config']
    expected_condition = {**condition_fields(key), 'drug_vocabulary_version': config.drug_vocabulary_version,
                          'drug_vocabulary_sha256': config.drug_vocabulary_sha256}
    if patient.get('treatment_condition') != expected_condition or patient.get('regimen_declaration') != first.regimen:
        raise ValueError('prediction treatment declaration differs from the complete canonical manifest regimen')
    expected_names = [[config.drug_vocabulary_names[i] for i in stage] for stage in key[1][1]]
    if patient.get('regimen_drug_names_by_stage') != expected_names:
        raise ValueError('prediction drug names do not match the frozen vocabulary')
    eligible = {task for task in contract['tasks'] if key in contract['task_conditions'].get(task, set())}
    saved_tasks = patient.get('eligible_tasks_for_condition')
    if not isinstance(saved_tasks, list) or len(saved_tasks) != len(set(saved_tasks)) or set(saved_tasks) != eligible:
        raise ValueError('prediction task coverage differs from checkpoint regimen coverage')
    response = patient.get('response')
    if not isinstance(response, dict) or response.get('stage') != 'conditional':
        raise ValueError('prediction response stage differs from regimen mode')
    endpoint = first.endpoint_id
    response_allowed = (contract['response_names'] is not None and 'patient:response' in eligible
        and endpoint in contract['response_ids'] and endpoint in contract['response_stages']['conditional']
        and ('conditional', key[0], key[1], endpoint) in contract['response_contexts'])
    if response.get('status') == 'available' and not response_allowed:
        raise ValueError('response is not supervised for this exact regimen and endpoint')
    if patient.get('time_edges') != contract['edges']:
        raise ValueError('survival time bins differ from checkpoint')
    entries = patient.get('survival')
    if not isinstance(entries, list) or len(entries) != len(contract['endpoints']):
        raise ValueError('survival endpoint coverage differs from checkpoint')
    for entry, endpoint in zip(entries, contract['endpoints']):
        if not isinstance(entry, dict) or entry.get('endpoint') != {'type': endpoint[0], 'value': endpoint[1]} or entry.get('stage') != 'conditional':
            raise ValueError('survival endpoint or stage differs from checkpoint')
        context = ('conditional', key[0], key[1], endpoint)
        allowed = ('patient:survival' in eligible and endpoint in contract['survival_stages']['conditional']
                   and context in contract['survival_contexts'])
        bins = contract['survival_bins'].get(context, set()) if allowed else set()
        if entry.get('supervised_bin_indices') != sorted(bins):
            raise ValueError('survival bin coverage differs from checkpoint exact regimen')
        values = [entry.get(name) for name in ('hazards', 'survival_probability', 'risk')]
        if not allowed:
            if any(value is not None for value in values):
                raise ValueError('survival prediction is not supervised for this exact regimen and endpoint')
            continue
        if any(not isinstance(value, list) or len(value) != len(contract['edges']) - 1 for value in values):
            raise ValueError('survival predictions require exactly the fixed checkpoint bins')
        hazards, survival, risks = values
        prefix, product = True, 1.0
        for index in range(len(hazards)):
            covered = index in bins
            prefix = prefix and covered
            for label, value, observed in (('hazard', hazards[index], covered),
                                           ('survival', survival[index], prefix),
                                           ('risk', risks[index], prefix)):
                if not observed:
                    if value is not None:
                        raise ValueError('unsupervised survival bin or prefix must be null: ' + label)
                elif type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('supervised survival values must be finite probabilities')
            if prefix:
                product *= 1.0 - hazards[index]
                if not math.isclose(survival[index], product, rel_tol=1e-5, abs_tol=1e-6) or not math.isclose(risks[index], 1.0 - survival[index], rel_tol=1e-5, abs_tol=1e-6):
                    raise ValueError('survival hazards, survival probability and risk disagree')
    return eligible, contract['coverage'].get(key, (set(), set(), set()))


def validate_sample(detail, arrays, record, eligible, coverage, contract):
    availability = detail.get('availability')
    if not isinstance(availability, dict):
        raise ValueError('sample prediction availability missing')
    rules = {'predicted_expression': {'block:paired_expression_nll'},
             'predicted_expression_std': {'block:paired_expression_nll'},
             'predicted_cell_type': {'block:type_composition', 'block:paired_type_ce'},
             'predicted_geometry': {'block:geometry_mean', 'block:geometry_variance'},
             'expected_count': {'block:expected_count'},
             'predicted_ecm': {'block:ecm_mean', 'block:ecm_variance'}}
    for name, required in rules.items():
        if type(availability.get(name)) is not bool:
            raise ValueError('invalid sample availability: ' + name)
        if availability[name] and not (required & eligible):
            raise ValueError(name + ' lacks task supervision for the exact regimen')
    if availability['predicted_cell_type']:
        if (record.baseline.metadata.get('spatial_unit') != 'cell' or contract['cell_type_names'] is None
                or record.baseline.metadata.get('cell_type_names') != contract['cell_type_names']):
            raise ValueError('predicted cell type requires cell input and the checkpoint cell-type vocabulary')
    expression, uncertainty, channels = coverage
    std_keys = ('predicted_expression_std', 'predicted_expression_std_mask')
    std_present = [name in arrays for name in std_keys]
    if availability['predicted_expression_std'] != all(std_present) or (any(std_present) and not all(std_present)):
        raise ValueError('expression std availability and arrays disagree')
    if availability['predicted_expression_std']:
        mask = arrays['predicted_expression_std_mask']
        values = arrays['predicted_expression_std']
        ids = arrays.get('feature_ids')
        pred_mask = arrays.get('predicted_expression_mask')
        expected_shape = tuple(record.baseline.x.shape)
        if (not availability['predicted_expression'] or not isinstance(ids, np.ndarray) or ids.shape != (expected_shape[1],)
                or mask.dtype.kind != 'b' or mask.shape != expected_shape or not mask.any()
                or values.dtype.kind not in 'fiu' or values.shape != expected_shape
                or pred_mask is None or pred_mask.dtype.kind != 'b' or pred_mask.shape != expected_shape
                or np.any(mask & ~pred_mask) or np.any(mask & ~record.baseline.expanded_feature_mask.cpu().numpy())
                or not np.isfinite(values[mask]).all() or np.any(values[mask] <= 0)
                or not np.all(values[~mask] == 0)):
            raise ValueError('invalid expression std values or mask')
        if any(int(fid) not in uncertainty for fid in ids[mask.any(axis=0)]):
            raise ValueError('expression uncertainty feature lacks exact-regimen coverage')
    for stage in ('baseline', 'conditional'):
        region = arrays.get(stage + '_region_soft_assignments')
        flag = stage + '_region_latent'
        if type(availability.get(flag)) is not bool or availability[flag] != (region is not None):
            raise ValueError(stage + ' region availability and arrays disagree')
        if region is not None:
            if ((stage == 'conditional' and not eligible) or record.baseline.pos is None
                    or region.shape != (record.baseline.n_obs, contract['config'].n_regions)
                    or region.dtype.kind not in 'fiu' or not np.isfinite(region).all()
                    or np.any(region < 0) or not np.allclose(region.sum(axis=1), 1., rtol=1e-4, atol=1e-4)):
                raise ValueError(stage + ' region assignments are invalid or unsupervised')
    coordinates = arrays.get('predicted_coordinates')
    if availability['predicted_geometry'] != (coordinates is not None):
        raise ValueError('geometry availability and predicted coordinates disagree')
    if coordinates is not None:
        if (not contract['allow_cell_geometry'] or record.baseline.pos is None or record.baseline.metadata.get('spatial_unit') != 'cell'
                or coordinates.shape != (record.baseline.n_obs, 2)
                or coordinates.dtype.kind not in 'fiu' or not np.isfinite(coordinates).all()):
            raise ValueError('invalid predicted geometry coordinates')
    count = detail.get('expected_count')
    if not isinstance(count, dict):
        raise ValueError('missing expected count metadata')
    count_groups = count.get('groups')
    if not availability['expected_count']:
        if count_groups is not None:
            raise ValueError('unavailable expected counts must not expose group predictions')
    else:
        if (not contract['allow_cell_geometry'] or not isinstance(count_groups, list) or not count_groups or record.baseline.group_ids is None
                or record.baseline.pos is None or record.baseline.metadata.get('spatial_unit') != 'cell'):
            raise ValueError('available expected counts require grouped cell coordinates')
        group_ids = record.baseline.group_ids.cpu().numpy()
        expected_groups = {int(g): int((group_ids == g).sum()) for g in np.unique(group_ids)}
        seen_groups = set()
        for group in count_groups:
            if not isinstance(group, dict):
                raise ValueError('invalid expected count group')
            gid = group.get('group_id')
            n, bound, value = group.get('input_unit_count'), group.get('model_upper_bound'), group.get('soft_expected_count')
            if (type(gid) is not int or gid in seen_groups or gid not in expected_groups
                    or type(n) is not int or n != expected_groups[gid] or bound != 2 * n
                    or type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= bound):
                raise ValueError('invalid expected count prediction')
            seen_groups.add(gid)
        if seen_groups != set(expected_groups):
            raise ValueError('expected count groups differ from baseline')
    expression_keys = ('predicted_expression', 'predicted_expression_delta', 'predicted_expression_mask')
    present = [name in arrays for name in expression_keys]
    if availability['predicted_expression'] != all(present) or (any(present) and not all(present)):
        raise ValueError('expression availability and arrays disagree')
    if availability['predicted_expression']:
        mask = arrays['predicted_expression_mask']
        predicted, delta = arrays['predicted_expression'], arrays['predicted_expression_delta']
        ids = arrays.get('feature_ids')
        shape = tuple(record.baseline.x.shape)
        baseline_mask = record.baseline.expanded_feature_mask.cpu().numpy()
        baseline = record.baseline.x.cpu().numpy()
        if (not isinstance(ids, np.ndarray) or ids.shape != (shape[1],)
                or mask.dtype.kind != 'b' or mask.shape != shape or not mask.any()
                or predicted.shape != shape or delta.shape != shape
                or predicted.dtype.kind not in 'fiu' or delta.dtype.kind not in 'fiu'
                or np.any(mask & ~baseline_mask) or not np.isfinite(predicted[mask]).all()
                or not np.isfinite(delta[mask]).all() or not np.all(predicted[~mask] == 0)
                or not np.all(delta[~mask] == 0)
                or not np.allclose(predicted[mask], baseline[mask] + delta[mask], rtol=1e-5, atol=1e-6)):
            raise ValueError('invalid expression values, delta or mask')
        if any(int(fid) not in expression for fid in ids[mask.any(axis=0)]):
            raise ValueError('expression feature lacks exact-regimen coverage')
    if availability['predicted_ecm']:
        if (record.ecm is None or record.ecm.get('registration_declared') is not True
                or contract['ecm_channel_names'] is None
                or record.ecm.get('channel_names') != contract['ecm_channel_names']):
            raise ValueError('predicted ECM requires registered baseline ECM in the checkpoint channel vocabulary')
        mask, names, values = arrays.get('ecm_mask'), arrays.get('ecm_channel_names'), arrays.get('predicted_ecm')
        observed = record.ecm['mask'].cpu().numpy()
        shape = tuple(record.ecm['values'].shape)
        if observed.ndim == 1:
            observed = np.broadcast_to(observed, shape)
        if (not isinstance(mask, np.ndarray) or mask.dtype.kind != 'b' or mask.shape != shape or not mask.any()
                or not isinstance(names, np.ndarray) or names.dtype.kind != 'U' or names.shape != (shape[1],)
                or names.tolist() != contract['ecm_channel_names'] or not isinstance(values, np.ndarray)
                or values.dtype.kind not in 'fiu' or values.shape != shape or np.any(mask & ~observed)
                or not np.isfinite(values[mask]).all() or not np.all(values[~mask] == 0)):
            raise ValueError('invalid ECM values or mask')
        if any(str(name) not in channels for name in names[mask.any(axis=0)]):
            raise ValueError('ECM channel lacks exact-regimen coverage')
