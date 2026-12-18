"""Independent post-prediction evaluation of virtual tissue research outputs.

This module never loads a checkpoint or runs a model.  Hashes establish only
byte consistency, not authenticity or a signature. All sample identities,
phase, panel scales, clinical labels and registration are upstream declarations.
Comparisons are unpaired and cannot establish causality or clinical utility.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import fields
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import zipfile

import numpy as np

from .feature_registry import FeatureRegistry
from .schemas import ModelConfig, normalize_checkpoint_config
from .drug_encoding import DrugVocabulary, condition_key, condition_fields, regimen_key
from . import virtual_data, virtual_metrics, metrics, experiment_curves


NOTICE = ('RESEARCH EVALUATION ONLY; NOT CLINICAL AND NOT CAUSAL. '
          'Sample/patient identity, phase, panel scales, clinical labels, treatment, '
          'and registration are caller declarations, not independently verified. '
          'Hashes check consistency, not authenticity or signatures. '
          'Unpaired expression and composition compare distributions, not matched cells.')
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_NPZ_BYTES = 256 * 1024 * 1024
MAX_NPZ_MEMBERS = 64
MAX_FILES = 100_000
_INDEX = re.compile(r'^(patient|sample)_([0-9]{4,})\.(json|npz)$')


def _hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _hash_file(path, limit=None):
    path = Path(path)
    h = hashlib.sha256()
    size = 0
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            size += len(data)
            if limit is not None and size > limit:
                raise ValueError('input file exceeds size limit: ' + str(path))
            h.update(data)
    return h.hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('nonfinite JSON number')
    return result


def _bad_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def _decode_json(raw, label):
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(label + ' exceeds JSON size limit')
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_pairs,
                           parse_constant=_bad_constant, parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(label + ' must be strict UTF-8 JSON') from exc
    if not isinstance(value, dict):
        raise ValueError(label + ' must be a JSON object')
    return value


def _read_json_path(path, label):
    with Path(path).open('rb') as f:
        raw = f.read(MAX_JSON_BYTES + 1)
    return _decode_json(raw, label), _hash_bytes(raw)


def _indexed_name(name, kind, extension):
    if not isinstance(name, str):
        raise ValueError('report filename must be a string')
    match = _INDEX.fullmatch(name)
    if not match or match.group(1) != kind or match.group(3) != extension:
        raise ValueError('invalid indexed report filename: ' + name)
    # Cap the number of digits before converting, and reject ambiguous padding.
    digits = match.group(2)
    if len(digits) > 8 or name != f'{kind}_{int(digits):04d}.{extension}':
        raise ValueError('noncanonical indexed report filename: ' + name)
    return int(digits)


def _reject_symlinks(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError('prediction directory must be a real directory, not a symlink')
    def fail_walk(error):
        raise ValueError('cannot inspect prediction directory') from error
    count = 0
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail_walk):
        for name in dirs + files:
            count += 1
            if count > MAX_FILES:
                raise ValueError('prediction directory has too many entries')
            if (Path(directory) / name).is_symlink():
                raise ValueError('symlink inside prediction directory is forbidden')


def _read_at(directory_fd, name, limit):
    # A single basename is opened relative to a pinned directory without following
    # symlinks; fstat prevents devices, FIFOs, and directory reads.
    if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
        raise ValueError('invalid prediction filename')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(name, flags, dir_fd=directory_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('prediction input must be a bounded regular file: ' + name)
        with os.fdopen(fd, 'rb', closefd=False) as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            raise ValueError('prediction input exceeds size limit: ' + name)
        return data
    finally:
        os.close(fd)


def _preflight_npz(raw):
    if len(raw) > MAX_NPZ_BYTES:
        raise ValueError('prediction NPZ exceeds size limit')
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            names = [x.filename for x in infos]
            if (not infos or len(infos) > MAX_NPZ_MEMBERS or len(names) != len(set(names))
                    or sum(x.file_size for x in infos) > MAX_NPZ_BYTES):
                raise ValueError('prediction NPZ has duplicate, too many, or oversized members')
            if any(re.fullmatch(r'[A-Za-z0-9_]+\.npy', n) is None for n in names):
                raise ValueError('invalid prediction NPZ member name')
            for info in infos:
                with archive.open(info) as member:
                    version = np.lib.format.read_magic(member)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(member, max_header_size=10000)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(member, max_header_size=10000)
                    else:
                        raise ValueError('unsupported prediction NPY version')
                    dtype = np.dtype(dtype)
                    if (dtype.hasobject or dtype.kind not in 'bfiuU' or len(shape) > 2
                            or any(type(n) is not int or n <= 0 or n > virtual_data.MAX_OBS for n in shape)
                            or math.prod(shape) > virtual_data.MAX_VALUES
                            or (dtype.kind == 'U' and dtype.itemsize > 4 * virtual_data.MAX_TEXT_LENGTH)
                            or info.file_size - member.tell() != math.prod(shape) * dtype.itemsize):
                        raise ValueError('unsafe or malformed prediction NPY member')
        with np.load(io.BytesIO(raw), allow_pickle=False) as source:
            # Access only evaluation inputs; every other member was preflighted.
            selected = {'feature_ids', 'feature_keys', 'feature_mask', 'baseline_expression',
                        'unit_mask', 'input_phase', 'spatial_unit', 'predicted_moment_mask', 'predicted_moment_mean', 'predicted_moment_variance', 'predicted_expression',
                        'predicted_expression_mask', 'predicted_expression_delta', 'predicted_expression_std', 'predicted_expression_std_mask',
                        'predicted_type_probabilities', 'cell_type_names', 'predicted_coordinates',
                        'baseline_region_soft_assignments', 'conditional_region_soft_assignments',
                        'predicted_ecm', 'ecm_mask', 'ecm_channel_names'}
            return {key: source[key] for key in selected.intersection(source.files)}
    except (zipfile.BadZipFile, EOFError, OSError, UnicodeError) as exc:
        raise ValueError('invalid prediction NPZ') from exc


def _config(overview, registry):
    raw = normalize_checkpoint_config(overview.get('model_config'))
    if set(raw) != {item.name for item in fields(ModelConfig)}:
        raise ValueError('overview must contain a complete model_config')
    for key, value in raw.items():
        if key.startswith('n_') or key in {'d_model', 'u_dim', 'k_neighbors', 'feature_chunk_size'}:
            if type(value) is not int or not (0 if key in ('u_dim', 'k_neighbors') else 1) <= value <= 100000:
                raise ValueError('invalid or excessive model_config ' + key)
    if type(raw['use_pi_branch']) is not bool:
        raise ValueError('invalid model_config use_pi_branch')
    for key in ('tau', 'dropout', 'max_distance'):
        value = raw[key]
        if key == 'max_distance' and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('invalid model_config ' + key)
    config = ModelConfig(**raw).validate()
    if (config.to_dict() != raw or config.feature_registry_sha256 != registry.sha256
            or config.n_features != registry.n_features):
        raise ValueError('overview model_config and supplied registry differ')
    return config


def _file_list(value, kind, limit):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError('invalid ' + kind + ' report list')
    indices = [_indexed_name(name, kind, 'json') for name in value]
    if len(set(indices)) != len(indices):
        raise ValueError('duplicate ' + kind + ' report')
    return value


def _source_paths(document, manifest_path, split):
    """Digest precisely the selected payloads the manifest loader may open."""
    rows = document.get('records')
    if not isinstance(rows, list) or len(rows) > virtual_data.MAX_RECORDS:
        raise ValueError('invalid manifest records')
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get('split') != split:
            continue
        for kind in ('baseline', 'post', 'ecm', 'post_ecm'):
            declaration = row.get(kind)
            if declaration is None:
                continue
            if not isinstance(declaration, dict) or not isinstance(declaration.get('path'), str):
                raise ValueError('invalid source declaration')
            path = Path(declaration['path'])
            if not path.is_absolute():
                path = manifest_path.parent / path
            path = path.resolve(strict=True)
            if not path.is_file():
                raise ValueError('source payload must be a regular file')
            result.append((row.get('sample_id'), kind, path, _hash_file(path, MAX_NPZ_BYTES)))
    return result


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def _bool_array(array, shape, label):
    if array is None or array.dtype.kind != 'b' or array.shape != shape:
        raise ValueError(label + ' must be a boolean array of shape ' + str(shape))
    return array


def _baseline_arrays(arr, record, registry, detail):
    baseline = record.baseline
    ids = _numpy(baseline.feature_ids)
    expected_mask = _numpy(baseline.expanded_feature_mask)
    x = _numpy(baseline.x)
    if not np.array_equal(arr.get('feature_ids'), ids):
        raise ValueError('prediction feature_ids differ from baseline')
    keys = arr.get('feature_keys')
    if keys is None or keys.dtype.kind != 'U' or keys.tolist() != [registry.keys[int(i)] for i in ids]:
        raise ValueError('prediction feature_keys differ from baseline')
    mask = _bool_array(arr.get('feature_mask'), x.shape, 'feature_mask')
    if not np.array_equal(mask, expected_mask):
        raise ValueError('prediction feature_mask differs from baseline')
    val = arr.get('baseline_expression')
    if val is None or val.dtype.kind not in 'fiu' or val.shape != x.shape or not np.array_equal(val[mask], x[mask]):
        raise ValueError('prediction baseline_expression differs from baseline')
    if not _bool_array(arr.get('unit_mask'), (x.shape[0],), 'unit_mask').all():
        raise ValueError('prediction unit_mask differs from baseline')
    for key, expected in (('input_phase', 'baseline'), ('spatial_unit', baseline.metadata.get('spatial_unit'))):
        value = arr.get(key)
        if value is None or value.shape != () or value.dtype.kind != 'U' or value.item() != expected:
            raise ValueError('prediction ' + key + ' differs from baseline')
    if detail.get('spatial_unit') != baseline.metadata.get('spatial_unit') or detail.get('input_phase') != 'baseline (caller declared)':
        raise ValueError('sample report phase or unit differs from baseline')
    return ids, mask, val


def _availability(detail, arr, key, array_keys):
    availability = detail.get('availability')
    if not isinstance(availability, dict) or type(availability.get(key)) is not bool:
        raise ValueError('missing boolean prediction availability for ' + key)
    present = [item in arr for item in array_keys]
    if availability[key] != all(present) or (any(present) and not all(present)):
        raise ValueError('prediction availability and arrays disagree for ' + key)
    return availability[key]


def _expression_result(a, ids, mask, followup):
    result = virtual_metrics.unpaired_expression_metrics(a, ids, mask, followup['x'],
                                                         followup['feature_ids'], followup['feature_mask'])
    result['status'] = 'available' if result['n_features'] else 'unavailable: no common measured features'
    return result


def _moment_results(arr, detail, baseline, baseline_mask, ids, followup, baseline_unit):
    available = detail.get('availability', {})
    result = {}
    flags = {}
    for moment in ('mean', 'variance'):
        key = 'predicted_moment_' + moment
        flag = available.get(key, False)
        if type(flag) is not bool or flag != (key in arr):
            raise ValueError('moment availability and arrays disagree: ' + key)
        flags[moment] = flag
    if ('predicted_moment_mask' in arr) != any(flags.values()):
        raise ValueError('moment mask and availability disagree')
    if any(flags.values()):
        mask = _bool_array(arr['predicted_moment_mask'], (len(ids),), 'predicted_moment_mask')
        if not mask.any() or np.any(mask & ~baseline_mask.any(axis=0)):
            raise ValueError('moment mask exceeds baseline coverage')
    for moment, flag in flags.items():
        if not flag:
            result[moment] = {'status':'unavailable: moment prediction not supervised or not exported'}
        elif followup is None:
            result[moment] = {'status':'unavailable: no followup'}
        elif followup['unit'] != baseline_unit:
            result[moment] = {'status':'unavailable: baseline and followup unit kinds differ'}
        elif followup.get('physical_group_correspondence_declared', False):
            result[moment] = {'status':'unavailable: group-level moments not exported'}
        else:
            result[moment] = virtual_metrics.moment_comparison(
                arr['predicted_moment_'+moment], ids, mask, baseline, baseline_mask,
                followup['x'], followup['feature_ids'], followup['feature_mask'], moment=moment)
    return result


MOMENT_AGGREGATION = 'features equally weighted per sample; samples equally weighted within patient; patients equally weighted'


def _aggregate_moments(samples):
    output = {}
    for dataset in sorted({x['dataset_id'] for x in samples}):
        subset = [x for x in samples if x['dataset_id'] == dataset]
        output[dataset] = {}
        for moment in ('mean', 'variance'):
            grouped = defaultdict(list)
            for row in subset:
                value = row['moment_comparisons'][moment]
                if value['status'] == 'available': grouped[row['patient_id']].append(value)
            results = {'samples_total':len(subset), 'patients_total':len({x['patient_id'] for x in subset}),
                       'samples_evaluable':sum(len(v) for v in grouped.values()), 'patients_evaluable':len(grouped),
                       'aggregation':MOMENT_AGGREGATION,
                       'metrics':{}}
            for kind in ('mae','mse'):
                def patient_avg(values, key):
                    return sum(item[key] for item in values) / len(values)
                model = sum(patient_avg(v, 'model_'+kind) for v in grouped.values()) / len(grouped) if grouped else None
                base = sum(patient_avg(v, 'no_change_'+kind) for v in grouped.values()) / len(grouped) if grouped else None
                results['metrics'][kind] = {'model':model, 'no_change':base,
                    'ratio': None if base is None or base == 0 else model/base,
                    'ratio_unavailable_reason': 'no evaluable patients' if base is None else 'zero no-change baseline' if base == 0 else None}
            results['status'] = 'available' if grouped else 'unavailable: no evaluable patients'
            output[dataset][moment] = results
    return output


def _sample_metrics(arr, record, registry, detail):
    ids, baseline_mask, baseline = _baseline_arrays(arr, record, registry, detail)
    expr = _availability(detail, arr, 'predicted_expression', ('predicted_expression', 'predicted_expression_mask'))
    typed = _availability(detail, arr, 'predicted_cell_type', ('predicted_type_probabilities', 'cell_type_names'))
    ecm_predicted = _availability(detail, arr, 'predicted_ecm', ('predicted_ecm', 'ecm_mask', 'ecm_channel_names'))
    predicted = None
    pred_mask = None
    if expr:
        predicted = arr['predicted_expression']
        if predicted.shape != baseline.shape or predicted.dtype.kind not in 'fiu':
            raise ValueError('invalid predicted_expression shape or dtype')
        pred_mask = _bool_array(arr['predicted_expression_mask'], baseline.shape, 'predicted_expression_mask')
        if not pred_mask.any() or np.any(pred_mask & ~baseline_mask) or not np.isfinite(predicted[pred_mask]).all():
            raise ValueError('invalid prediction expression mask or unmasked values')
    probs = None
    if typed:
        probs = arr['predicted_type_probabilities']
        vocab = record.baseline.metadata.get('cell_type_names')
        names = arr['cell_type_names']
        if (vocab is None or names.dtype.kind != 'U' or names.tolist() != vocab or
                probs.dtype.kind not in 'fiu' or probs.shape != (baseline.shape[0], len(vocab)) or
                not np.isfinite(probs).all() or np.any(probs < 0) or
                not np.allclose(probs.sum(axis=1), 1., rtol=1e-4, atol=1e-4)):
            raise ValueError('invalid type probabilities or fixed cell type vocabulary')
    unavailable = lambda why: {'status': 'unavailable: ' + why, 'metrics': None}
    followup = record.followup
    moments = _moment_results(arr, detail, baseline, baseline_mask, ids, followup, record.baseline.metadata['spatial_unit'])
    result = {'patient_id': record.patient_id, 'sample_id': record.sample_id, 'dataset_id': record.dataset_id, 'split': record.split,
              'baseline_unit': record.baseline.metadata['spatial_unit'],
              'n_baseline_units': int(baseline.shape[0]),
              'followup_sample_id': None if followup is None else followup['sample_id'],
              'followup_unit': None if followup is None else followup['unit'],
              'n_followup_units': 0 if followup is None else int(followup['x'].shape[0]),
              'prediction_vs_followup': unavailable('no followup' if followup is None else 'prediction not supervised or unavailable'),
              'no_change_vs_followup': unavailable('no followup'),
              'type_composition': unavailable('no followup' if followup is None else 'prediction or valid followup types unavailable'),
              'ecm_vs_followup': unavailable('no registered ECM followup or supervised ECM prediction'),
              'ecm_no_change_vs_followup': unavailable('no registered ECM followup or supervised ECM prediction')}
    result['moment_comparisons'] = moments
    if followup is not None and followup['unit'] != result['baseline_unit']:
        result['prediction_vs_followup'] = unavailable('baseline and followup unit kinds differ; no cross-unit conversion')
        result['no_change_vs_followup'] = unavailable('baseline and followup unit kinds differ; no cross-unit conversion')
        result['type_composition'] = unavailable('baseline and followup unit kinds differ')
    elif followup is not None:
        # The no-change comparator uses precisely the prediction's eligible mask
        # when predictions exist, so both scores use identical feature entries.
        # Without predictions it remains a descriptive baseline-only comparison.
        comparison_mask = pred_mask if expr else baseline_mask
        result['no_change_vs_followup'] = _expression_result(baseline, ids, comparison_mask, followup)
        result['no_change_vs_followup']['mask_basis'] = ('same as prediction' if expr else 'baseline; prediction unavailable')
        if expr:
            result['prediction_vs_followup'] = _expression_result(predicted, ids, pred_mask, followup)
        if typed and 'cell_type_ids' in followup:
            if followup.get('cell_type_names') != record.baseline.metadata.get('cell_type_names'):
                raise ValueError('followup type vocabulary differs from prediction')
            valid = _numpy(followup['cell_type_valid'])
            if valid.any():
                labels = _numpy(followup['cell_type_ids'])[valid]
                truth = np.bincount(labels, minlength=probs.shape[1]).astype(float)
                composition = probs.mean(axis=0)
                result['type_composition'] = {'status': 'available', 'jsd_base2': metrics.composition_jsd(truth, composition),
                    'n_prediction_units': int(probs.shape[0]), 'n_followup_valid_type_units': int(valid.sum()),
                    'cell_type_names': list(followup['cell_type_names']),
                    'notice': 'Distribution comparison only; not per-cell classification or a claim of cell correspondence.'}
    if ecm_predicted:
        base_ecm, post_ecm = record.ecm, getattr(record, 'ecm_followup', None)
        if not isinstance(base_ecm, dict) or base_ecm.get('registration_declared') is not True:
            raise ValueError('predicted ECM requires declared registered baseline ECM')
        base_values = _numpy(base_ecm['values'])
        base_mask = _numpy(base_ecm['mask'])
        if base_mask.ndim == 1:
            base_mask = np.broadcast_to(base_mask, base_values.shape)
        ecm_values, ecm_mask, names = arr['predicted_ecm'], arr['ecm_mask'], arr['ecm_channel_names']
        if (ecm_values.shape != base_values.shape or ecm_values.dtype.kind not in 'fiu'
                or names.dtype.kind != 'U' or names.tolist() != base_ecm['channel_names']):
            raise ValueError('predicted ECM shape or fixed channel vocabulary differs from baseline')
        ecm_mask = _bool_array(ecm_mask, base_values.shape, 'ecm_mask')
        if not ecm_mask.any() or np.any(ecm_mask & ~base_mask) or not np.isfinite(ecm_values[ecm_mask]).all():
            raise ValueError('invalid predicted ECM mask or unmasked values')
        if isinstance(post_ecm, dict) and post_ecm.get('registration_declared') is True:
            predicted_ecm = virtual_metrics.unpaired_expression_metrics(
                ecm_values, names, ecm_mask, post_ecm['values'], post_ecm['channel_names'], post_ecm['mask'])
            baseline_ecm = virtual_metrics.unpaired_expression_metrics(
                base_values, names, ecm_mask, post_ecm['values'], post_ecm['channel_names'], post_ecm['mask'])
            for entry in (predicted_ecm, baseline_ecm):
                entry['status'] = 'available' if entry['n_features'] else 'unavailable: no common measured ECM channels'
                entry['notice'] = 'Unpaired block-level ECM-channel distribution; not direct validation of protein identity, registration, fiber structure or mechanics.'
            baseline_ecm['mask_basis'] = 'same as ECM prediction'
            result['ecm_vs_followup'] = predicted_ecm
            result['ecm_no_change_vs_followup'] = baseline_ecm
    return result


def _clinical(patient, group, response_rows, survival_groups):
    record = group[0]
    block = record.baseline
    response = patient.get('response')
    if not isinstance(response, dict) or response.get('endpoint_id') != block.endpoint_id or type(response.get('endpoint_id')) is not int:
        raise ValueError('patient response endpoint differs from manifest')
    names = block.metadata.get('response_endpoint_names')
    if response.get('endpoint_name') != (None if names is None else names[block.endpoint_id]):
        raise ValueError('patient response endpoint vocabulary differs from manifest')
    status = response.get('status')
    probability = response.get('probability')
    if not isinstance(status, str):
        raise ValueError('invalid response status')
    if status == 'available':
        if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('invalid response probability')
        if record.response is not None:
            response_rows.append((record.patient_id, block.endpoint_id, record.response, probability))
    elif not status.startswith('unavailable') or probability is not None:
        raise ValueError('inconsistent unavailable response')
    entries = patient.get('survival')
    edges = patient.get('time_edges')
    if not isinstance(entries, list):
        raise ValueError('invalid patient survival predictions')
    if entries:
        if (not isinstance(edges, list) or len(edges) < 2 or
                any(type(v) not in (float, int) or not math.isfinite(v) for v in edges) or
                edges[0] != 0 or any(a >= b for a, b in zip(edges, edges[1:]))):
            raise ValueError('invalid survival time edges')
    truths = record.survival if isinstance(record.survival, list) else ([] if record.survival is None else [record.survival])
    labels = {(('string' if isinstance(v['endpoint'], str) else 'integer'), v['endpoint']): v for v in truths}
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('endpoint'), dict):
            raise ValueError('invalid survival endpoint')
        endpoint = entry['endpoint']
        kind, value = endpoint.get('type'), endpoint.get('value')
        if set(endpoint) != {'type', 'value'} or not ((kind == 'string' and isinstance(value, str) and value.strip()) or
                (kind == 'integer' and type(value) is int and value >= 0)):
            raise ValueError('invalid typed survival endpoint')
        endpoint_key = (kind, value)
        if endpoint_key in seen:
            raise ValueError('duplicate patient survival endpoint')
        seen.add(endpoint_key)
        risks = entry.get('risk')
        status = entry.get('status')
        bins = entry.get('supervised_bin_indices')
        if (not isinstance(status, str) or not isinstance(bins, list) or
                any(type(i) is not int or not 0 <= i < len(edges) - 1 for i in bins) or
                len(set(bins)) != len(bins)):
            raise ValueError('invalid survival availability or bin coverage')
        if risks is None:
            if not status.startswith('unavailable') or bins:
                raise ValueError('inconsistent unavailable survival risk')
            continue
        if (not isinstance(risks, list) or len(risks) != len(edges) - 1 or
                not (status == 'available' or status.startswith('partially available'))):
            raise ValueError('invalid survival risk bins or status')
        covered = True
        for i, risk in enumerate(risks):
            covered = covered and i in bins
            if risk is None:
                if covered:
                    raise ValueError('supervised survival prefix is missing its risk')
                continue
            if not covered:
                raise ValueError('survival risk is present for an unsupervised prefix')
            if type(risk) not in (int, float) or not math.isfinite(risk) or not 0 <= risk <= 1:
                raise ValueError('invalid survival risk')
            if endpoint_key in labels:
                truth = labels[endpoint_key]
                key = (kind, value, i, tuple(float(v) for v in edges))
                survival_groups[key].append((record.patient_id, truth['time'], truth['event'], risk))


def run_evaluate(prediction_dir, manifest, registry_path, output, *, split, response_thresholds=None,
                 checkpoint_path=None, drug_vocabulary_path=None, trust_checkpoint=False, curve_config_path=None):
    """Evaluate already-exported baseline-only predictions against separate labels.

    Optional ``response_thresholds`` maps model endpoint IDs to prespecified
    probabilities; no threshold is learned or chosen here from evaluation
    labels. Omit it to preserve the original response report. Selection timing
    and independence of the threshold must be established by the caller.
    Existing output paths are never overwritten. The manifest and prediction
    artifacts are caller-provided declarations, and hashes are not signatures.
    A newly-created partial output directory can remain on a later write failure.
    """
    if not isinstance(split, str) or split not in ('train', 'validation', 'test'):
        raise ValueError('split must be train, validation, or test')
    response_thresholds = virtual_metrics.validate_response_thresholds(response_thresholds)
    curve_config, curve_digest = {}, None
    if curve_config_path is not None:
        curve_config, curve_digest = _read_json_path(Path(curve_config_path).expanduser().resolve(strict=True), 'curve config')
        experiment_curves.validate_config(curve_config)
    pred_dir = Path(prediction_dir).expanduser().absolute()
    _reject_symlinks(pred_dir)
    out = Path(output).expanduser().absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError('refusing existing output path: ' + str(out))
    if not out.parent.is_dir():
        raise FileNotFoundError('output parent directory must already exist')
    if out.resolve().is_relative_to(pred_dir.resolve()):
        raise ValueError('evaluation output must be outside the prediction directory')
    manifest_path = Path(manifest).expanduser().resolve(strict=True)
    registry_file = Path(registry_path).expanduser().resolve(strict=True)
    document, manifest_digest = _read_json_path(manifest_path, 'manifest')
    registry_file_digest = _hash_file(registry_file, MAX_JSON_BYTES)
    registry = FeatureRegistry.load(registry_file)
    if _hash_file(registry_file, MAX_JSON_BYTES) != registry_file_digest:
        raise ValueError('registry changed during reading')
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    dirfd = os.open(pred_dir, flags)
    try:
        overview_raw = _read_at(dirfd, 'overview.json', MAX_JSON_BYTES)
        overview = _decode_json(overview_raw, 'overview')
        if overview.get('split') != split:
            raise ValueError('split differs from prediction overview')
        hashes = overview.get('hashes')
        if (not isinstance(hashes, dict) or hashes.get('manifest_sha256') != manifest_digest or
                hashes.get('registry_sha256') != registry.sha256 or
                hashes.get('registry_file_sha256') != registry_file_digest):
            raise ValueError('prediction manifest or registry hash mismatch')
        config = _config(overview, registry)
        drug_coverage = None
        if config.drug_vocabulary_names is not None:
            from .drug_evaluation import load_coverage
            drug_coverage = load_coverage(overview, registry, config, checkpoint_path,
                                          drug_vocabulary_path, trust_checkpoint)
        else:
            # Legacy artifacts predate these optional fields; absent and null are
            # equivalent only if *all* visible drug binding evidence is absent.
            # This detects inconsistent reports, not coordinated removal of all
            # evidence: files and hashes alone are not authentication.
            if overview.get('drug_vocabulary') is not None or hashes.get('drug_vocabulary_sha256') is not None:
                raise ValueError('legacy model_config conflicts with drug vocabulary binding')
            if drug_vocabulary_path is not None:
                raise ValueError('legacy predictions cannot be evaluated with a drug vocabulary')
            if checkpoint_path is not None or trust_checkpoint is not False:
                raise ValueError('legacy evaluation does not use a checkpoint or trust flag; refusing to imply checkpoint verification')
        if response_thresholds is not None and any(
                endpoint >= config.n_response_endpoints for endpoint in response_thresholds):
            raise ValueError('response threshold endpoint ID outside configured vocabulary')
        sources = _source_paths(document, manifest_path, split)
        records = virtual_data.load_virtual_manifest(manifest_path, registry, config, split=split, include_followup=True)
        if _hash_file(manifest_path, MAX_JSON_BYTES) != manifest_digest or _hash_file(registry_file, MAX_JSON_BYTES) != registry_file_digest:
            raise ValueError('manifest or registry changed during reading')
        if any(_hash_file(path, MAX_NPZ_BYTES) != digest for _, _, path, digest in sources):
            raise ValueError('source payload changed during reading')
        if not records:
            raise ValueError('selected split contains no records')
        groups = defaultdict(list)
        by_sample = {}
        for record in records:
            key = (record.patient_id, record.sample_id)
            if record.split != split or key in by_sample or record.baseline.patient_id != record.patient_id or record.baseline.sample_id != record.sample_id:
                raise ValueError('duplicate or inconsistent manifest record identity/split')
            by_sample[key] = record
            groups[record.patient_id].append(record)
        for patient_id, group in groups.items():
            if len({r.dataset_id for r in group}) != 1:
                raise ValueError('patient_id belongs to multiple dataset_id values; audit global patient identity: ' + patient_id)
        patient_names = _file_list(overview.get('patient_reports'), 'patient', virtual_data.MAX_RECORDS)
        if type(overview.get('patient_count')) is not int or overview['patient_count'] != len(groups) or len(patient_names) != len(groups):
            raise ValueError('overview patient count differs from manifest')
        if type(overview.get('sample_count')) is not int or overview['sample_count'] != len(records):
            raise ValueError('overview sample count differs from manifest')
        seen_patients, seen_samples, seen_sample_names = set(), set(), set()
        sample_results, response_rows, survival_groups = [], [], defaultdict(list)
        clinical_patients = {}
        artifacts = {'overview.json': _hash_bytes(overview_raw)}
        for name in patient_names:
            raw = _read_at(dirfd, name, MAX_JSON_BYTES)
            artifacts[name] = _hash_bytes(raw)
            patient = _decode_json(raw, name)
            patient_id = patient.get('patient_id')
            if not isinstance(patient_id, str) or patient_id not in groups or patient_id in seen_patients or patient.get('split') != split:
                raise ValueError('unexpected or duplicate patient identity/split')
            if patient.get('hashes') != hashes:
                raise ValueError('patient hashes differ from overview')
            seen_patients.add(patient_id)
            group = groups[patient_id]
            if 'dataset_id' in patient and patient['dataset_id'] != group[0].dataset_id:
                raise ValueError('patient dataset_id differs from manifest')
            condition = patient.get('treatment_condition')
            expected = group[0].baseline
            if drug_coverage is not None:
                from .drug_evaluation import validate_patient
                eligible, scoped_coverage = validate_patient(patient, group, drug_coverage)
            else:
                if not isinstance(condition, dict) or condition.get('condition_id') != expected.condition_id or condition.get('transition_mode') != expected.transition_mode:
                    raise ValueError('patient treatment condition differs from manifest')
                # New-format drug/regimen traces cannot be silently treated as
                # legacy coverage. Null/absent fields remain compatible with old
                # reports; unbound unknown declarations are rejected, not untreated.
                markers = ('drug_vocabulary', 'drug_vocabulary_version', 'drug_vocabulary_sha256',
                           'regimen', 'regimen_key', 'regimen_declaration',
                           'regimen_drug_names_by_stage', 'regimen_semantics')
                if expected.regimen is not None or any(
                        container.get(key) is not None for container in (patient, condition) for key in markers):
                    raise ValueError('legacy model_config conflicts with drug or regimen declaration')
                # The standard prediction report also retains its checkpoint's
                # training source. Inspect only these defined binding fields,
                # not arbitrary caller clinical/source provenance.
                checkpoint_source = patient.get('checkpoint_training_source')
                source = checkpoint_source.get('source') if isinstance(checkpoint_source, dict) else None
                if isinstance(source, dict) and any(source.get(key) is not None for key in
                        ('drug_vocabulary_path', 'drug_vocabulary_file_sha256')):
                    raise ValueError('legacy model_config conflicts with drug vocabulary in checkpoint training source')
            _clinical(patient, group, response_rows, survival_groups)
            clinical_patients[patient_id] = {'patient_id': patient_id, 'response_prediction': patient['response'],
                'response_label': group[0].response, 'survival_prediction': patient['survival'],
                'survival_label': group[0].survival}
            sample_names = _file_list(patient.get('sample_reports'), 'sample', virtual_data.MAX_RECORDS)
            if len(sample_names) != len(group):
                raise ValueError('patient sample count differs from manifest')
            for sample_name in sample_names:
                index = _indexed_name(sample_name, 'sample', 'json')
                if sample_name in seen_sample_names:
                    raise ValueError('duplicate sample report')
                seen_sample_names.add(sample_name)
                raw = _read_at(dirfd, sample_name, MAX_JSON_BYTES)
                artifacts[sample_name] = _hash_bytes(raw)
                detail = _decode_json(raw, sample_name)
                key = (detail.get('patient_id'), detail.get('sample_id'))
                if (any(not isinstance(v, str) for v in key) or key not in by_sample or key in seen_samples
                        or key[0] != patient_id or type(detail.get('sample_number')) is not int or detail['sample_number'] != index):
                    raise ValueError('unexpected or duplicate sample identity/index')
                if 'dataset_id' in detail and detail['dataset_id'] != by_sample[key].dataset_id:
                    raise ValueError('sample dataset_id differs from manifest')
                seen_samples.add(key)
                npz_name = detail.get('npz')
                if _indexed_name(npz_name, 'sample', 'npz') != index:
                    raise ValueError('sample NPZ index differs from sample JSON')
                raw_npz = _read_at(dirfd, npz_name, MAX_NPZ_BYTES)
                artifacts[npz_name] = _hash_bytes(raw_npz)
                arrays = _preflight_npz(raw_npz)
                if drug_coverage is not None:
                    from .drug_evaluation import validate_sample
                    validate_sample(detail, arrays, by_sample[key], eligible, scoped_coverage, drug_coverage)
                sample_results.append(_sample_metrics(arrays, by_sample[key], registry, detail))
        if seen_patients != set(groups) or seen_samples != set(by_sample):
            raise ValueError('prediction and selected manifest records do not match one-to-one')
    finally:
        os.close(dirfd)
    if response_rows:
        ids, endpoint_ids, labels, probs = zip(*response_rows)
        response_report = virtual_metrics.patient_response_metrics(
            labels, probs, patient_ids=ids, endpoint_ids=endpoint_ids, thresholds=response_thresholds)
        response_report['status'] = 'available'
    else:
        response_report = {'status': 'unavailable: no matching patient response prediction and label',
                           'n': 0, 'n_patients': 0, 'by_endpoint': {}}
        if response_thresholds is not None:
            empty = virtual_metrics.patient_response_metrics(
                None, None, patient_ids=None, endpoint_ids=None, thresholds=response_thresholds)
            response_report['threshold_notice'] = empty['threshold_notice']
            response_report['threshold_metrics'] = empty['threshold_metrics']
    survival_results = []
    for key, rows in sorted(survival_groups.items(), key=lambda item: (item[0][0], str(item[0][1]), *item[0][2:])):
        kind, value, index, time_edges = key
        patients, times, events, risks = zip(*rows)
        if len(set(patients)) != len(patients):
            raise ValueError('duplicate patient in survival endpoint/bin')
        score = virtual_metrics.harrell_c_index(times, events, risks)
        survival_results.append({'endpoint': {'type': kind, 'value': value}, 'bin_index': index,
                                 'time_edges': list(time_edges), 'bin_start': time_edges[index], 'bin_end': time_edges[index + 1],
                                 'status': 'available' if score['c_index'] is not None else 'unavailable: no comparable pairs',
                                 **score})
    survival = {'status': 'per endpoint and fixed output bin' if survival_results else 'unavailable: no matching labelled patient with a valid fixed-bin risk',
                'method': 'Harrell C-index using a single fixed-bin risk per patient; not time-dependent concordance. Original event times and censoring are retained.',
                'by_endpoint_bin': survival_results}
    by_dataset = {}
    task_names = ('prediction_vs_followup', 'no_change_vs_followup', 'type_composition',
                  'ecm_vs_followup', 'ecm_no_change_vs_followup')
    for dataset_id in sorted({r.dataset_id for r in records}):
        subset = [item for item in sample_results if item['dataset_id'] == dataset_id]
        patient_ids = {item['patient_id'] for item in subset}
        tasks_report = {}
        for task in task_names:
            available = [item for item in subset if item[task]['status'] == 'available']
            reasons = defaultdict(int)
            for item in subset:
                if item[task]['status'] != 'available':
                    reasons[item[task]['status']] += 1
            tasks_report[task] = {
                'patients_total': len(patient_ids),
                'patients_evaluable': len({item['patient_id'] for item in available}),
                'samples_total': len(subset), 'samples_evaluable': len(available),
                'unavailable_sample_reasons': dict(reasons),
                'patients': [{'patient_id': item['patient_id'], 'sample_id': item['sample_id'],
                              'result': item[task]} for item in subset]}
        rows = [row for row in response_rows if row[0] in patient_ids]
        if rows:
            ids, endpoint_ids, labels, probs = zip(*rows)
            response = virtual_metrics.patient_response_metrics(labels, probs, patient_ids=ids,
                              endpoint_ids=endpoint_ids, thresholds=response_thresholds)
            response['status'] = 'available'
        else:
            response = {'status': 'unavailable: no matching patient response prediction and label',
                        'n': 0, 'n_patients': 0, 'by_endpoint': {}}
        response['patients_total'] = len(patient_ids)
        response['patients_missing_matching_prediction_or_label'] = len(patient_ids) - len(rows)
        response['patients'] = [clinical_patients[pid] for pid in sorted(patient_ids)]
        bins = []
        for key, all_rows in sorted(survival_groups.items(), key=lambda item: (item[0][0], str(item[0][1]), *item[0][2:])):
            selected = [row for row in all_rows if row[0] in patient_ids]
            if not selected:
                continue
            kind, value, index, edges = key
            ids, times, events, risks = zip(*selected)
            score = virtual_metrics.harrell_c_index(times, events, risks)
            bins.append({'endpoint': {'type': kind, 'value': value}, 'bin_index': index,
                         'time_edges': list(edges), 'bin_start': edges[index], 'bin_end': edges[index + 1],
                         'status': 'available' if score['c_index'] is not None else 'unavailable: no comparable pairs', **score})
        by_dataset[dataset_id] = {
            'counts': {'patients': len(patient_ids), 'samples': len(subset)},
            'case_scope': ('single-patient case; not a cohort estimate' if len(patient_ids) == 1 else
                           'cohort size reported; no statistical reliability implied'),
            'tasks': tasks_report, 'response': response,
            'survival': {'status': 'per endpoint and fixed output bin' if bins else
                         'unavailable: no matching labelled patient with a valid fixed-bin risk',
                         'patients_total': len(patient_ids), 'by_endpoint_bin': bins,
                         'patients': [clinical_patients[pid] for pid in sorted(patient_ids)]}}
    aggregate = experiment_curves.aggregate(records, sample_results, response_rows, survival_groups, curve_config)
    aggregate['moment_comparisons_by_dataset'] = _aggregate_moments(sample_results)
    for sample in sample_results:
        sample.pop('moment_comparisons')
    aggregate['binding'] = {'manifest_sha256': manifest_digest, 'registry_sha256': registry.sha256,
                            'prediction_checkpoint_sha256': hashes.get('checkpoint_sha256'),
                            'prediction_artifacts_sha256': artifacts, 'split': split,
                            'selected_payload_sha256': sorted([{'kind': kind, 'sha256': digest} for _, kind, _, digest in sources], key=lambda x: (x['kind'], x['sha256'])),
                            'config_sha256': curve_digest}
    aggregate['config'] = curve_config
    result = {'notice': NOTICE, 'split': split, 'experiment_aggregates': aggregate,
              'validation_status': ('NOT INDEPENDENT VALIDATION: train split' if split == 'train' else
                                    'held-out split as declared upstream; independence is not verified'),
              'source_hashes': {'manifest_sha256': manifest_digest, 'registry_sha256': registry.sha256,
                                'registry_file_sha256': registry_file_digest,
                                'prediction_checkpoint_sha256': hashes.get('checkpoint_sha256'),
                                'prediction_artifacts_sha256': artifacts,
                                'selected_payloads': [{'sample_id': sample, 'kind': kind, 'sha256': digest}
                                                      for sample, kind, _, digest in sources]},
              'counts': {'patients': len(groups), 'samples': len(records),
                         'baseline_units': sum(item['n_baseline_units'] for item in sample_results),
                         'followup_samples': sum(item['followup_sample_id'] is not None for item in sample_results),
                         'followup_units': sum(item['n_followup_units'] for item in sample_results)},
              'expression_notice': 'Unpaired per-feature comparisons; mean_error = prediction minus followup, W1 is one-dimensional Wasserstein distance. Features weighted equally; masks are not zero-imputation. Panel scale comparability is caller-declared.',
              'samples': sample_results, 'response': response_report, 'survival': survival,
              'by_dataset': by_dataset}
    out.mkdir()
    with (out / 'evaluation.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return result
