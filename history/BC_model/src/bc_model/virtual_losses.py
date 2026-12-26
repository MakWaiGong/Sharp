"""Losses for virtual tissue proposals and pooled patient outcomes.

Follow-up data are supervision only and must never be supplied as prediction
inputs. These are statistical matching objectives, not proof of reconstruction,
clinical validity, registration, patient identity, phase or label provenance.
The caller must independently verify time, units, transforms and all labels.

``followup`` is independent of the baseline block. It requires ``x`` [M,G],
unique canonical ``feature_ids`` [G], and a boolean ``feature_mask`` [G] or
[M,G]. Per-feature population mean/variance are matched on the observed ID
intersection, without row pairing. By default these expression moments pool the
whole block: they are not evidence of local spatial fidelity and can hide
within-block group swaps. When followup explicitly declares
``physical_group_correspondence_declared`` and supplies matching group IDs on
both sides, expression moments are instead computed separately per group and
group losses are averaged equally. Prediction variance refers to variation in
predicted expression means, not to calibrated predictive uncertainty.

Optional real follow-up cell-type supervision requires both baseline
``metadata['spatial_unit']`` and followup ``unit`` to be exactly ``'cell'``.
``cell_type_ids`` must be long [M]; optional bool ``cell_type_valid`` [M]
marks observed labels. Without a mask all labels are treated as observed, so
unknown labels must be marked invalid rather than encoded as the real type 0.
The explicit, unique followup ``cell_type_names`` must exactly match the fixed
prediction vocabulary in ``virtual_tissue['cell_type_names']``, including
order. The MSE between mean per-cell softmax probabilities and observed type
proportions does not pair rows or infer labels from baseline priors. By default
it pools the block and can hide group swaps; declared matching physical groups
are compared separately and groups with observations are weighted equally.
This is a distributional objective, not evidence of cell identity or validity.

Paired Gaussian NLL and paired type cross-entropy are opt-in via followup's
boolean ``paired_unit_correspondence_declared``. Both block.metadata['unit_ids']
and followup['unit_ids'] must be unique, exactly equal and in the same order,
and the row counts must match. Physical group IDs must agree row-by-row when
provided on both sides; multiple groups require explicit
``physical_group_correspondence_declared`` and IDs on both sides. Paired type
CE further requires both units to be cells and observed followup type labels in
the fixed vocabulary above; only valid labelled rows contribute. It does not
require the same expression feature panel. Paired expression NLL independently
requires identical expression shapes and feature ID order; set its weight to
zero to use paired type CE alone with different panels. These flags are caller
assertions, not authentication of biological correspondence or label truth.

Geometry is supervised only when both units are explicitly 'cell', baseline
positions and followup['pos'] are supplied, and followup explicitly declares
``same_physical_roi_declared`` and ``coordinates_registered_declared``. All
four geometry proposal fields must be available. Predicted location moments
use sigmoid-weighted retained locations and candidate birth locations, and the
count is the sum of those probabilities. Observed counts reflect the supplied
segmentation; completeness, detection comparability and the ROI/registration
assertions require upstream verification. Multiple physical groups require
explicit ``physical_group_correspondence_declared`` and identical group IDs;
each group is matched separately and group losses are averaged equally.

Registered ECM followup requires ``registration_declared=True``, ``values``,
``mask``, and unique explicit ``channel_names``. Only common channel names and
observed entries are matched. Multiple groups follow the same explicit group
correspondence rule as geometry. None of these gates can certify registration.

Each enabled task has default weight 1. A task with weight zero or without
observed target data is omitted. ``total`` is the weighted sum divided by the
number of active tasks, while ``active_tasks`` is a tuple of their names. An
empty task set gives a zero connected to available prediction tensors.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import torch
from torch import Tensor
from torch.nn import functional as F


_BLOCK_TASKS = (
    'expression_mean', 'expression_variance', 'paired_expression_nll',
    'ecm_mean', 'ecm_variance', 'geometry_mean', 'geometry_variance',
    'expected_count', 'type_composition', 'paired_type_ce',
)


def _get(block, name, default=None):
    return block.get(name, default) if isinstance(block, Mapping) else getattr(block, name, default)


def _flag(mapping, name):
    value = mapping.get(name, False)
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a bool')
    return value


def _weight(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a nonnegative finite real number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a nonnegative finite real number')
    return value


def _weights(weights):
    if weights is None:
        weights = {}
    if not isinstance(weights, Mapping):
        raise ValueError('weights must be a mapping')
    unknown = set(weights) - set(_BLOCK_TASKS)
    if unknown:
        raise ValueError(f'unknown loss weights: {sorted(unknown)}')
    return {name: _weight(weights.get(name, 1.0), name) for name in _BLOCK_TASKS}


def _connected_zero(tensors):
    # An empty view is connected even when masked prediction entries are NaN.
    result = None
    seen = set()
    for value in tensors:
        if not isinstance(value, Tensor) or not value.is_floating_point() or id(value) in seen:
            continue
        seen.add(id(value))
        if result is not None and value.device != result.device:
            raise ValueError('prediction tensors must be on the same device')
        term = value.reshape(-1)[:0].sum()
        result = term if result is None else result + term
    if result is None:
        raise ValueError('at least one floating prediction tensor is required')
    return result


def _prediction_tensors(output):
    tensors = []
    tissue = output.get('virtual_tissue')
    if isinstance(tissue, Mapping):
        tensors.extend(tissue.get(k) for k in (
            'expression', 'expression_std', 'type_logits', 'predicted_position',
            'position_delta', 'presence_logit', 'birth_logit', 'birth_displacement'))
    ecm = output.get('ecm')
    if isinstance(ecm, Mapping):
        tensors.append(ecm.get('values'))
    tensors.append(output.get('response_logit'))
    survival = output.get('survival')
    if isinstance(survival, Mapping):
        tensors.append(survival.get('hazard_logits'))
    return tensors


def _matrix(value, mask, name, *, device=None, dtype=None, target=False):
    if not isinstance(value, Tensor) or not value.is_floating_point() or value.ndim != 2:
        raise ValueError(f'{name} must be a floating [rows,channels] tensor')
    rows, channels = value.shape
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool or tuple(mask.shape) not in (
            (channels,), (rows, channels)):
        raise ValueError(f'{name} mask must be bool [channels] or [rows,channels]')
    if target:
        value = value.detach()
        mask = mask.detach()
    if device is not None:
        value = value.to(device=device, dtype=dtype)
        mask = mask.to(device=device)
    elif mask.device != value.device:
        raise ValueError(f'{name} and mask must be on the same device')
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(rows, -1)
    if not bool(torch.isfinite(value[mask]).all()):
        raise ValueError(f'observed {name} must be finite')
    return value, mask


def _feature_ids(ids, width, name):
    if not isinstance(ids, Tensor) or ids.dtype != torch.long or tuple(ids.shape) != (width,):
        raise ValueError(f'{name} must be long [{width}]')
    result = ids.detach().cpu().tolist()
    if any(x < 0 for x in result) or len(set(result)) != len(result):
        raise ValueError(f'{name} must contain unique nonnegative feature IDs')
    return result


def _names(names, width, name):
    if not isinstance(names, (list, tuple)) or len(names) != width:
        raise ValueError(f'{name} must contain one explicit name per channel')
    if any(not isinstance(x, str) or not x.strip() for x in names) or len(set(names)) != len(names):
        raise ValueError(f'{name} must contain unique nonempty channel names')
    return list(names)


def _aligned_indices(left, right):
    by_id = {value: index for index, value in enumerate(right)}
    pairs = [(i, by_id[value]) for i, value in enumerate(left) if value in by_id]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _moments(value, mask):
    counts = mask.sum(dim=0)
    clean = torch.where(mask, value, torch.zeros_like(value))
    mean = clean.sum(dim=0) / counts.clamp_min(1).to(value.dtype)
    diff = torch.where(mask, clean - mean.unsqueeze(0), torch.zeros_like(clean))
    var = diff.square().sum(dim=0) / counts.clamp_min(1).to(value.dtype)
    return mean, var, counts > 0


def _moment_losses(pred, pred_mask, target, target_mask, left, right):
    if not left:
        return None
    a, av, aa = _moments(pred[:, left], pred_mask[:, left])
    b, bv, ba = _moments(target[:, right], target_mask[:, right])
    valid = aa & ba
    if not bool(valid.any()):
        return None
    return (a[valid] - b[valid]).square().mean(), (av[valid] - bv[valid]).square().mean()


def _unit_ids(value, rows, name):
    if isinstance(value, Tensor):
        if value.ndim != 1:
            raise ValueError(f'{name} must be one-dimensional')
        value = value.detach().cpu().tolist()
    elif hasattr(value, 'tolist') and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError(f'{name} must contain one unique ID per unit')
    if any(isinstance(v, bool) or not isinstance(v, (str, int)) or
           (isinstance(v, str) and not v.strip()) for v in value):
        raise ValueError(f'{name} must contain nonempty string or integer IDs')
    if len(set(value)) != len(value):
        raise ValueError(f'{name} must be unique')
    return list(value)


def _paired_correspondence(block, followup, n, m, base_groups, post_groups, group_declared):
    """Validate declared row alignment; declarations cannot authenticate identities."""
    if n != m:
        raise ValueError('paired supervision requires identical unit counts')
    metadata = _get(block, 'metadata', {})
    if not isinstance(metadata, Mapping):
        raise ValueError('block metadata must be a mapping')
    base_units = _unit_ids(metadata.get('unit_ids'), n, 'baseline unit_ids')
    post_units = _unit_ids(followup.get('unit_ids'), m, 'followup unit_ids')
    if base_units != post_units:
        raise ValueError('paired supervision requires identical ordered unit_ids')
    for label, groups in (('baseline', base_groups), ('followup', post_groups)):
        if groups is not None and (not isinstance(groups, Tensor) or groups.dtype != torch.long
                                   or tuple(groups.shape) != (n,)):
            raise ValueError(f'paired {label} group_ids must be long [N]')
    base_set = set(base_groups.detach().cpu().tolist()) if base_groups is not None else set()
    post_set = set(post_groups.detach().cpu().tolist()) if post_groups is not None else set()
    if group_declared and (base_groups is None or post_groups is None):
        raise ValueError('declared paired group correspondence requires both group_ids')
    if len(base_set) > 1 or len(post_set) > 1:
        if not group_declared or base_groups is None or post_groups is None:
            raise ValueError('paired multiple groups require declared group correspondence on both sides')
    if base_groups is not None and post_groups is not None:
        if not torch.equal(base_groups.detach().cpu(), post_groups.detach().cpu()):
            raise ValueError('paired unit group_ids must agree in order')


def _groups(left_groups, right_groups, n, m, device, declared, name):
    """Build same-physical-group indices; never pool noncorresponding groups."""
    def checked(value, count, side):
        if value is None:
            return None
        if not isinstance(value, Tensor) or value.dtype != torch.long or tuple(value.shape) != (count,):
            raise ValueError(f'{name} {side} group_ids must be long [{count}]')
        return value.detach().to(device=device)
    left = checked(left_groups, n, 'baseline')
    right = checked(right_groups, m, 'followup')
    lset = set(left.cpu().tolist()) if left is not None else set()
    rset = set(right.cpu().tolist()) if right is not None else set()
    multi = len(lset) > 1 or len(rset) > 1
    if declared and left is not None and right is not None and lset != rset:
        raise ValueError(f'{name} declared physical group ID sets disagree')
    if multi:
        if not declared or left is None or right is None or lset != rset:
            raise ValueError(f'{name} multiple physical groups require declared corresponding group IDs')
        return [(left == g, right == g) for g in sorted(lset)]
    if left is not None and right is not None and lset and rset and lset != rset:
        raise ValueError(f'{name} physical group IDs disagree')
    return [(torch.ones(n, dtype=torch.bool, device=device),
             torch.ones(m, dtype=torch.bool, device=device))]


def _type_targets(tissue, followup, n, m, device):
    """Validate the fixed vocabulary and explicit followup label mask."""
    logits = tissue.get('type_logits')
    if (not isinstance(logits, Tensor) or not logits.is_floating_point() or logits.ndim != 2
            or logits.shape[0] != n or logits.shape[1] < 1):
        raise ValueError('type_logits must be floating [N,K] with K positive')
    if logits.device != device:
        raise ValueError('type_logits must share the expression device')
    k = logits.shape[1]
    pred_names = _names(tissue.get('cell_type_names'), k, 'prediction cell_type_names')
    label_names = _names(followup.get('cell_type_names'), k, 'followup cell_type_names')
    if pred_names != label_names:
        raise ValueError('followup cell_type_names must exactly match the prediction vocabulary')
    labels = followup['cell_type_ids']
    if not isinstance(labels, Tensor) or labels.dtype != torch.long or tuple(labels.shape) != (m,):
        raise ValueError(f'cell_type_ids must be long [{m}]')
    mask = followup.get('cell_type_valid')
    if mask is not None and (not isinstance(mask, Tensor) or mask.dtype != torch.bool
                             or tuple(mask.shape) != (m,)):
        raise ValueError(f'cell_type_valid must be bool [{m}]')
    labels = labels.detach().to(device=device)
    mask = (torch.ones(m, dtype=torch.bool, device=device) if mask is None
            else mask.detach().to(device=device))
    observed = labels[mask]
    if bool(((observed < 0) | (observed >= k)).any()):
        raise ValueError('valid cell_type_ids must be in the fixed vocabulary range [0,K)')
    return logits, labels, mask


def _type_composition(logits, labels, mask, n, m, device, base_groups, post_groups,
                      group_declared, enabled):
    """Match type proportions without inferring row-level correspondence."""
    if not enabled or n == 0 or not bool(mask.any()):
        return None
    k = logits.shape[1]
    if group_declared:
        if base_groups is None or post_groups is None:
            raise ValueError('declared type group correspondence requires both group_ids')
        groups = _groups(base_groups, post_groups, n, m, device, True, 'type')
    else:
        groups = [(torch.ones(n, dtype=torch.bool, device=device),
                   torch.ones(m, dtype=torch.bool, device=device))]
    terms = []
    for baseline_group, followup_group in groups:
        group_labels = labels[followup_group & mask]
        if not bool(baseline_group.any()) or group_labels.numel() == 0:
            continue
        group_logits = logits[baseline_group]
        if not bool(torch.isfinite(group_logits).all()):
            raise ValueError('observed type_logits must be finite')
        # Accumulate small floating types in float32 to avoid count overflow.
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        predicted = torch.softmax(group_logits, dim=-1, dtype=dtype).mean(dim=0)
        counts = torch.bincount(group_labels, minlength=k).to(dtype=dtype)
        target = counts / counts.sum()
        terms.append((predicted - target).square().mean())
    return torch.stack(terms).mean() if terms else None


def _paired_type_ce(logits, labels, mask):
    """Cross-entropy over observed paired rows, never over fabricated labels."""
    if not bool(mask.any()):
        return None
    selected = logits[mask]
    if not bool(torch.isfinite(selected).all()):
        raise ValueError('observed paired type_logits must be finite')
    # Accumulate half and bfloat16 logits in float32 for numerical stability.
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    loss = F.cross_entropy(selected.to(dtype=dtype), labels[mask])
    if not bool(torch.isfinite(loss)):
        raise ValueError('paired_type_ce must be finite')
    return loss


def _finish(zero, values, weights):
    active = tuple(name for name in weights if name in values and weights[name] > 0)
    total = zero
    for name in active:
        total = total + weights[name] * values[name]
    if active:
        total = total / len(active)
    return {'total': total, 'active_tasks': active, **{name: values[name] for name in active}}


def compute_virtual_block_losses(output, block, followup=None, ecm_followup=None, weights=None) -> dict:
    """Compute available block-level losses without inferring row correspondence.

    See the module docstring for exact flags, masks, geometry and group rules.
    ``weights`` accepts the task names returned in ``active_tasks``. Neither
    this function nor the declarations authenticate paired units or label truth.
    """
    if not isinstance(output, Mapping):
        raise ValueError('output must be a mapping')
    w = _weights(weights)
    zero = _connected_zero(_prediction_tensors(output))
    values = {}
    tissue = output.get('virtual_tissue')
    if tissue is not None and not isinstance(tissue, Mapping):
        raise ValueError('virtual_tissue must be a mapping or None')
    if followup is not None and not isinstance(followup, Mapping):
        raise ValueError('followup must be a mapping or None')
    if ecm_followup is not None and not isinstance(ecm_followup, Mapping):
        raise ValueError('ecm_followup must be a mapping or None')
    if (tissue is None and followup is not None and followup.get('unit') == 'cell'
            and followup.get('cell_type_ids') is not None):
        metadata = _get(block, 'metadata', {})
        if not isinstance(metadata, Mapping):
            raise ValueError('block metadata must be a mapping')
        if metadata.get('spatial_unit') == 'cell':
            raise ValueError('cell_type_ids require virtual_tissue with a fixed cell_type_names vocabulary')

    if tissue is not None and followup is not None:
        pred, pmask = _matrix(tissue.get('expression'), tissue.get('expression_mask'), 'expression')
        n, width = pred.shape
        base_ids = _feature_ids(_get(block, 'feature_ids'), width, 'baseline feature_ids')
        target, tmask = _matrix(followup.get('x'), followup.get('feature_mask'), 'followup x',
                                device=pred.device, dtype=pred.dtype, target=True)
        post_ids = _feature_ids(followup.get('feature_ids'), target.shape[1], 'followup feature_ids')
        left, right = _aligned_indices(base_ids, post_ids)
        group_declared = _flag(followup, 'physical_group_correspondence_declared')
        base_groups = _get(block, 'group_ids')
        post_groups = followup.get('group_ids')
        if w['expression_mean'] > 0 or w['expression_variance'] > 0:
            if group_declared:
                if base_groups is None or post_groups is None:
                    raise ValueError('declared expression group correspondence requires both group_ids')
                groups = _groups(base_groups, post_groups, n, target.shape[0], pred.device, True, 'expression')
                moments = [_moment_losses(pred[a], pmask[a], target[b], tmask[b], left, right)
                           for a, b in groups]
                moments = [pair for pair in moments if pair is not None]
                if moments:
                    values['expression_mean'] = torch.stack([pair[0] for pair in moments]).mean()
                    values['expression_variance'] = torch.stack([pair[1] for pair in moments]).mean()
            else:
                moments = _moment_losses(pred, pmask, target, tmask, left, right)
                if moments is not None:
                    values['expression_mean'], values['expression_variance'] = moments

        paired = _flag(followup, 'paired_unit_correspondence_declared')
        paired_validated = False
        if paired and w['paired_expression_nll'] > 0:
            if target.shape != pred.shape or post_ids != base_ids:
                raise ValueError('paired supervision requires identical expression shapes and feature ID order')
            _paired_correspondence(block, followup, n, target.shape[0], base_groups, post_groups,
                                   group_declared)
            paired_validated = True
            std = tissue.get('expression_std')
            if not isinstance(std, Tensor) or std.shape != pred.shape or std.device != pred.device or not std.is_floating_point():
                raise ValueError('expression_std must be floating and match expression shape/device')
            valid = pmask & tmask
            if bool(valid.any()):
                selected_std = std[valid]
                if not bool(torch.isfinite(selected_std).all()) or bool((selected_std <= 0).any()):
                    raise ValueError('observed paired expression_std must be finite and positive')
                delta = (target[valid] - pred[valid]) / selected_std
                values['paired_expression_nll'] = (0.5 * math.log(2 * math.pi) +
                                                   selected_std.log() + 0.5 * delta.square()).mean()

        metadata = _get(block, 'metadata', {})
        if not isinstance(metadata, Mapping):
            raise ValueError('block metadata must be a mapping')
        if (metadata.get('spatial_unit') == 'cell' and followup.get('unit') == 'cell'
                and followup.get('cell_type_ids') is not None):
            logits, labels, label_mask = _type_targets(tissue, followup, n, target.shape[0], pred.device)
            type_loss = _type_composition(logits, labels, label_mask, n, target.shape[0], pred.device,
                                          base_groups, post_groups, group_declared, w['type_composition'] > 0)
            if type_loss is not None:
                values['type_composition'] = type_loss
            if paired and w['paired_type_ce'] > 0:
                if not paired_validated:
                    _paired_correspondence(block, followup, n, target.shape[0], base_groups, post_groups,
                                           group_declared)
                type_ce = _paired_type_ce(logits, labels, label_mask)
                if type_ce is not None:
                    values['paired_type_ce'] = type_ce
        same_roi = _flag(followup, 'same_physical_roi_declared')
        registered = _flag(followup, 'coordinates_registered_declared')
        geometry = tuple(tissue.get(k) for k in (
            'predicted_position', 'birth_displacement', 'presence_logit', 'birth_logit'))
        use_geometry = (any(w[k] > 0 for k in ('geometry_mean', 'geometry_variance', 'expected_count'))
                        and metadata.get('spatial_unit') == 'cell' and followup.get('unit') == 'cell'
                        and same_roi and registered and _get(block, 'pos') is not None
                        and followup.get('pos') is not None and all(v is not None for v in geometry))
        if use_geometry:
            pos, disp, presence, birth = geometry
            baseline_pos = _get(block, 'pos')
            observed_pos = followup['pos']
            for name, val, shape in (
                ('predicted_position', pos, (n, 2)), ('birth_displacement', disp, (n, 2)),
                ('presence_logit', presence, (n,)), ('birth_logit', birth, (n,)),
                ('baseline pos', baseline_pos, (n, 2)), ('followup pos', observed_pos, (target.shape[0], 2))):
                if not isinstance(val, Tensor) or not val.is_floating_point() or tuple(val.shape) != shape:
                    raise ValueError(f'{name} must be floating with shape {shape}')
                if not bool(torch.isfinite(val).all()):
                    raise ValueError(f'{name} must be finite')
            if any(v.device != pred.device for v in geometry):
                raise ValueError('geometry predictions must share the expression device')
            observed_pos = observed_pos.detach().to(device=pred.device, dtype=pos.dtype)
            groups = _groups(_get(block, 'group_ids'), followup.get('group_ids'), n, target.shape[0],
                             pred.device, _flag(followup, 'physical_group_correspondence_declared'), 'geometry')
            mean_terms, var_terms, count_terms = [], [], []
            for gm, gt in groups:
                p = pos[gm]
                d = disp[gm]
                probabilities = torch.cat((presence[gm].sigmoid(), birth[gm].sigmoid()))
                locations = torch.cat((p, p + d), dim=0)
                count_terms.append((probabilities.sum() - gt.sum().to(probabilities.dtype)).square())
                mass = probabilities.sum()
                if bool(gt.any()) and bool(mass > 0):
                    mean = (locations * probabilities[:, None]).sum(0) / mass
                    var = ((locations - mean).square() * probabilities[:, None]).sum(0) / mass
                    actual = observed_pos[gt]
                    actual_mean = actual.mean(0)
                    actual_var = (actual - actual_mean).square().mean(0)
                    mean_terms.append((mean - actual_mean).square().mean())
                    var_terms.append((var - actual_var).square().mean())
            if mean_terms:
                values['geometry_mean'] = torch.stack(mean_terms).mean()
                values['geometry_variance'] = torch.stack(var_terms).mean()
            if count_terms:
                values['expected_count'] = torch.stack(count_terms).mean()

    ecm = output.get('ecm')
    if ecm is not None and not isinstance(ecm, Mapping):
        raise ValueError('ecm output must be a mapping or None')
    if ecm is not None and ecm_followup is not None and _flag(ecm_followup, 'registration_declared'):
        if w['ecm_mean'] > 0 or w['ecm_variance'] > 0:
            pred, pmask = _matrix(ecm.get('values'), ecm.get('mask'), 'ECM prediction')
            target, tmask = _matrix(ecm_followup.get('values'), ecm_followup.get('mask'), 'ECM followup',
                                    device=pred.device, dtype=pred.dtype, target=True)
            pn = _names(ecm.get('channel_names'), pred.shape[1], 'ECM prediction channel_names')
            tn = _names(ecm_followup.get('channel_names'), target.shape[1], 'ECM followup channel_names')
            left, right = _aligned_indices(pn, tn)
            groups = _groups(ecm.get('group_ids'), ecm_followup.get('group_ids'), pred.shape[0], target.shape[0],
                             pred.device, _flag(ecm_followup, 'physical_group_correspondence_declared'), 'ECM')
            moments = [_moment_losses(pred[a], pmask[a], target[b], tmask[b], left, right) for a, b in groups]
            moments = [pair for pair in moments if pair is not None]
            if moments:
                values['ecm_mean'] = torch.stack([x[0] for x in moments]).mean()
                values['ecm_variance'] = torch.stack([x[1] for x in moments]).mean()
    return _finish(zero, values, w)


def compute_virtual_patient_losses(patient_output, *, response=None, survival_times=None,
                                   survival_events=None, survival_mask=None, time_edges=None,
                                   response_weight=1., survival_weight=1.) -> dict:
    """One loss per pooled patient/endpoint, never per block or cell.

    Response is a binary scalar for a scalar patient logit (or an exactly
    shape-matched batch). Survival logits are [E,K] or [B,E,K] and labels/mask
    must match [E] or [B,E]. Explicit edges are required for observed labels.
    A configured head is mandatory whenever survival times/events are supplied,
    even if their loss weight is zero. Upstream must verify label identity,
    time, phase, endpoint and provenance; this function cannot certify them.
    """
    if not isinstance(patient_output, Mapping):
        raise ValueError('patient_output must be a mapping')
    w = {'response': _weight(response_weight, 'response_weight'),
         'survival': _weight(survival_weight, 'survival_weight')}
    logit = patient_output.get('response_logit')
    survival = patient_output.get('survival')
    if survival is not None and not isinstance(survival, Mapping):
        raise ValueError('survival must be a mapping or None')
    hazard = survival.get('hazard_logits') if survival is not None else None
    zero = _connected_zero((logit, hazard))
    values = {}
    if response is not None and w['response'] > 0:
        if not isinstance(logit, Tensor) or not logit.is_floating_point():
            raise ValueError('response labels require floating response_logit')
        try:
            target = torch.as_tensor(response, device=logit.device, dtype=logit.dtype).detach()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError('response must be a binary scalar or shape-matched batch') from exc
        if target.numel() == logit.numel() == 1:
            target = target.reshape(logit.shape)
        if target.shape != logit.shape or not bool(torch.isfinite(target).all()) or not bool(((target == 0) | (target == 1)).all()):
            raise ValueError('response must be finite binary and match response_logit')
        if not bool(torch.isfinite(logit).all()):
            raise ValueError('response_logit must be finite')
        values['response'] = F.binary_cross_entropy_with_logits(logit, target)

    supplied = survival_times is not None or survival_events is not None
    if supplied and (survival is None or hazard is None):
        raise ValueError('survival labels supplied without a configured survival head')
    if (survival_times is None) != (survival_events is None):
        raise ValueError('survival_times and survival_events must be supplied together')
    if not supplied and survival_mask is not None:
        raise ValueError('survival_mask requires survival labels')
    if supplied and w['survival'] > 0:
        if (not isinstance(hazard, Tensor) or not hazard.is_floating_point() or hazard.ndim not in (2, 3)
                or hazard.shape[-2] < 1 or hazard.shape[-1] < 1):
            raise ValueError('hazard_logits must have shape [E,K] or [B,E,K] with E,K positive')
        try:
            observed_times = torch.as_tensor(survival_times, device=hazard.device)
            observed_events = torch.as_tensor(survival_events, device=hazard.device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError('survival labels must be real tensors matching endpoint dimensions') from exc
        if (observed_times.shape != hazard.shape[:-1] or observed_events.shape != hazard.shape[:-1]
                or observed_times.is_complex() or observed_times.dtype == torch.bool
                or observed_events.is_complex()):
            raise ValueError('survival labels must be real and exactly match endpoint dimensions')
        if survival_mask is None:
            mask = torch.ones(hazard.shape[:-1], dtype=torch.bool, device=hazard.device)
        else:
            mask = torch.as_tensor(survival_mask, device=hazard.device)
            if mask.dtype != torch.bool or mask.shape != hazard.shape[:-1]:
                raise ValueError('survival_mask must be bool and exactly match label dimensions')
        if bool(mask.any()) and time_edges is None:
            raise ValueError('time_edges are required for survival supervision')
        if time_edges is not None:
            from .survival import discrete_time_survival_nll, _parse_time_edges, _real_float64
            # The NLL validates all unmasked labels before the information gate.
            # A censor before the first completed bin contributes exactly zero
            # likelihood terms and must not be counted as trained supervision.
            losses = discrete_time_survival_nll(
                hazard, survival_times, survival_events, time_edges, mask=mask, reduction='none')
            edges = _parse_time_edges(time_edges, device=hazard.device)
            times64 = _real_float64(survival_times, 'times', device=hazard.device)
            events64 = _real_float64(survival_events, 'events', device=hazard.device, allow_bool=True)
            informative = mask & ((events64 == 1) | (times64 >= edges[1]))
            if bool(informative.any()):
                values['survival'] = losses[informative].mean()
    return _finish(zero, values, w)
