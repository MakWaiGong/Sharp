"""Explicit patient-level validation for virtual tissue training."""
import json
import math
from collections import defaultdict
from pathlib import Path
import torch
from .virtual_losses import _aligned_indices, _feature_ids, _groups, _matrix, _moment_losses


def read_validation_config(path):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError('duplicate validation key: ' + k)
            d[k] = v
        return d
    data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite config')))
    if not isinstance(data, dict) or set(data) != {'groups', 'min_patients', 'baseline_min', 'patience', 'min_delta'}:
        raise ValueError('validation requires groups, min_patients, baseline_min, patience, min_delta')
    for name in ('min_patients', 'patience'):
        if type(data[name]) is not int or data[name] < 1:
            raise ValueError(name + ' must be positive integer')
    for name in ('baseline_min', 'min_delta'):
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value <= 0 if name == 'baseline_min' else value < 0):
            raise ValueError(name + ' invalid')
    if not isinstance(data['groups'], list) or not data['groups']:
        raise ValueError('groups must be nonempty')
    seen = set()
    for group in data['groups']:
        if not isinstance(group, dict):
            raise ValueError('validation group must be an object')
        task = group.get('task')
        required = {'dataset', 'task', 'weight'} | ({'endpoint_id'} if task == 'response_log_loss' else set())
        if set(group) != required:
            raise ValueError('group requires dataset, task, weight and response endpoint_id')
        dataset, weight = group['dataset'], group['weight']
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError('dataset must be nonempty')
        if task not in ('expression_mean', 'response_log_loss'):
            raise ValueError('unsupported validation task: ' + str(task))
        endpoint = group.get('endpoint_id')
        if task == 'response_log_loss' and (type(endpoint) is not int or endpoint < 0):
            raise ValueError('endpoint_id must be a nonnegative integer')
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError('weight must be positive and finite')
        key = (dataset, task, endpoint)
        if key in seen:
            raise ValueError('duplicate dataset/task/endpoint')
        seen.add(key)
    return data


def _response_key(spec):
    return (spec['dataset'], spec['endpoint_id'])


def _response_patient(group, requested):
    datasets = {getattr(r, 'dataset_id', '__legacy__') for r in group}
    if len(datasets) > 1 and datasets.intersection({d for d, _ in requested}):
        raise ValueError('response patient spans multiple datasets')
    endpoints = {int(r.baseline.endpoint_id) for r in group}
    if len(endpoints) != 1:
        raise ValueError('response patient has conflicting endpoints')
    key = (next(iter(datasets)), next(iter(endpoints)))
    if key not in requested:
        return None
    labels = [r.response for r in group]
    if all(v is None for v in labels):
        return key, None
    if any(type(v) not in (float, int) or v not in (0, 1) for v in labels) or len(set(labels)) != 1:
        raise ValueError('response patient requires a consistent observed binary label')
    return key, int(labels[0])


def fit_response_baselines(training_groups, config):
    specs = {_response_key(g): g for g in config['groups'] if g['task'] == 'response_log_loss'}
    labels = defaultdict(list)
    totals = defaultdict(int)
    for group in training_groups:
        patient = _response_patient(group, specs)
        if patient is not None:
            key, value = patient
            totals[key] += 1
            if value is not None:
                labels[key].append(value)
    baselines = {}
    for key in specs:
        values = labels[key]
        if len(values) < config['min_patients']:
            raise ValueError('insufficient training response patients for ' + repr(key))
        positives = sum(values)
        if positives == 0 or positives == len(values):
            raise ValueError('training response requires both classes for ' + repr(key))
        probability = positives / len(values)
        if not 0 < probability < 1 or not math.isfinite(probability):
            raise ValueError('response baseline probability must be finite and strictly inside (0,1)')
        baselines[key] = {'probability': probability, 'training_patients': len(values), 'training_positives': positives,
                          'training_total_patients': totals[key], 'training_excluded_patients': totals[key] - len(values)}
    return baselines


def prepare_validation(groups, config, *, enforce_min=True):
    """Freeze patient/block eligibility and report missing outcomes per group."""
    requested = {(g['dataset'], g['task'], g.get('endpoint_id')): g for g in config['groups']}
    responses = {_response_key(g): g for g in config['groups'] if g['task'] == 'response_log_loss'}
    plan = {key: {'total_patients': 0, 'members': []} for key in requested}
    for group_index, group in enumerate(groups):
        datasets = {getattr(r, 'dataset_id', '__legacy__') for r in group}
        if len(datasets) != 1:
            raise ValueError('validation patient spans multiple datasets')
        dataset = next(iter(datasets))
        expression_key = (dataset, 'expression_mean', None)
        identity = (getattr(group[0], 'patient_id', group_index), tuple(getattr(r, 'sample_id', i) for i, r in enumerate(group)))
        if expression_key in plan:
            entry = plan[expression_key]
            entry['total_patients'] += 1
            blocks = tuple(i for i, record in enumerate(group) if record.followup is not None)
            if blocks:
                entry['members'].append((group_index, identity, blocks, None))
        patient = _response_patient(group, responses) if responses else None
        if patient is not None:
            (dataset, endpoint), label = patient
            entry = plan[(dataset, 'response_log_loss', endpoint)]
            entry['total_patients'] += 1
            if label is not None:
                entry['members'].append((group_index, identity, (), label))
    for key, entry in plan.items():
        entry['evaluable_patients'] = len(entry['members'])
        entry['excluded_patients'] = entry['total_patients'] - entry['evaluable_patients']
        if enforce_min and entry['evaluable_patients'] < config['min_patients']:
            raise ValueError('insufficient validation patients for ' + repr(key))
    return plan


def _expression_error(record, output):
    followup = record.followup
    if followup is None:
        raise ValueError('missing followup expression')
    block = record.baseline
    tissue = output['virtual_tissue']
    if not isinstance(tissue, dict):
        raise ValueError('expression validation unavailable for this transition mode')
    pred, pmask = _matrix(tissue['expression'], tissue['expression_mask'], 'prediction')
    base, bmask = _matrix(block.x, block.feature_mask, 'baseline')
    post, tmask = _matrix(followup['x'], followup['feature_mask'], 'followup', device=pred.device, dtype=pred.dtype, target=True)
    left, right = _aligned_indices(_feature_ids(block.feature_ids, base.shape[1], 'baseline feature_ids'),
                                  _feature_ids(followup['feature_ids'], post.shape[1], 'followup feature_ids'))
    declared = followup.get('physical_group_correspondence_declared', False)
    if type(declared) is not bool:
        raise ValueError('invalid physical group declaration')
    if declared:
        if block.group_ids is None or followup.get('group_ids') is None:
            raise ValueError('declared expression groups require IDs')
        groups = _groups(block.group_ids, followup['group_ids'], base.shape[0], post.shape[0], pred.device, True, 'expression')
    else:
        groups = [(slice(None), slice(None))]
    errors = []
    for a, b in groups:
        m = _moment_losses(pred[a], pmask[a], post[b], tmask[b], left, right)
        r = _moment_losses(base[a], bmask[a], post[b], tmask[b], left, right)
        if m is None or r is None:
            raise ValueError('missing observed expression coverage')
        errors.append((m[0], r[0]))
    return tuple(float(torch.stack([v[i] for v in errors]).mean()) for i in (0, 1))


def evaluate(model, groups, config, predict_patient, progress=lambda x: x, response_baselines=None, eligibility=None):
    requested = {(g['dataset'], g['task'], g.get('endpoint_id')): g for g in config['groups']}
    responses = {_response_key(g): g for g in config['groups'] if g['task'] == 'response_log_loss'}
    if responses and (response_baselines is None or set(response_baselines) != set(responses)):
        raise ValueError('training response baselines are required')
    current = prepare_validation(groups, config)
    if eligibility is not None and current != eligibility:
        raise ValueError('validation eligibility changed after it was frozen')
    plan = current if eligibility is None else eligibility
    selected = defaultdict(list)
    for key, entry in plan.items():
        for group_index, identity, blocks, label in entry['members']:
            selected[group_index].append((key, blocks, label))
    collected = defaultdict(list)
    model.eval()
    with torch.no_grad():
        for group_index, group in progress(list(enumerate(groups))):
            if group_index not in selected:
                continue
            output, _ = predict_patient(model, group)
            for key, indices, label in selected[group_index]:
                if key[1] == 'expression_mean':
                    values = [_expression_error(group[i], output['blocks'][i]) for i in indices]
                    collected[key].append(tuple(sum(v[j] for v in values) / len(values) for j in (0, 1)))
                else:
                    logit = output.get('response_logit')
                    if not isinstance(logit, torch.Tensor) or not logit.is_floating_point() or logit.numel() != 1 or not bool(torch.isfinite(logit).all()):
                        raise ValueError('response_logit must be one finite floating scalar per patient')
                    if output.get('endpoint_id') != key[2]:
                        raise ValueError('response output endpoint mismatch')
                    value = logit.detach().to(dtype=torch.float64).reshape(())
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(value, torch.tensor(float(label), dtype=torch.float64, device=value.device))
                    probability = response_baselines[(key[0], key[2])]['probability']
                    baseline = -math.log(probability if label else 1.0 - probability)
                    collected[key].append((float(loss), baseline))
    results = []
    for key, spec in requested.items():
        values = collected[key]
        if len(values) != plan[key]['evaluable_patients']:
            raise ValueError('validation patient count changed for ' + repr(key))
        model_error, baseline = (sum(v[j] for v in values) / len(values) for j in (0, 1))
        if not math.isfinite(model_error) or not math.isfinite(baseline):
            raise ValueError('nonfinite validation error for ' + repr(key))
        if baseline <= config['baseline_min']:
            raise ValueError('validation baseline below minimum for ' + repr(key))
        result = {'dataset': key[0], 'task': key[1], 'weight': spec['weight'], 'patients': len(values),
                  'total_patients': plan[key]['total_patients'], 'evaluable_patients': plan[key]['evaluable_patients'],
                  'excluded_patients': plan[key]['excluded_patients'],
                  'model_error': model_error, 'baseline_error': baseline, 'ratio': model_error / baseline}
        if key[1] == 'response_log_loss':
            result['endpoint_id'] = key[2]
            result['training_baseline'] = response_baselines[(key[0], key[2])]
        results.append(result)
    score = sum(x['weight'] * x['ratio'] for x in results) / sum(x['weight'] for x in results)
    if not math.isfinite(score):
        raise ValueError('nonfinite validation score')
    return {'score': score, 'groups': results}
