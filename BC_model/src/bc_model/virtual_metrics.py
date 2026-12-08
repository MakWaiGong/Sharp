"""Evaluation utilities for virtual-tissue research predictions.

Unpaired tissue samples are compared as feature distributions; no cell identity
or clinical benefit is inferred. All reported metrics require held-out measured
observations and cannot establish a causal effect or clinical utility.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy.stats import wasserstein_distance

from . import metrics


def _array(value, dtype=None):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _matrix(value, name):
    arr = _array(value)
    if arr.ndim != 2 or min(arr.shape) <= 0 or arr.dtype.kind not in 'iuf':
        raise ValueError(name + ' must be a nonempty real numeric matrix')
    return arr.astype(np.float64, copy=False)


def _mask(value, shape, name):
    if value is None:
        return np.ones(shape, dtype=bool)
    arr = _array(value)
    if arr.dtype.kind != 'b' or arr.shape not in ((shape[1],), shape):
        raise ValueError(name + ' must be bool [F] or [N,F]')
    return np.broadcast_to(arr, shape)


def _ids(value, width, name):
    arr = _array(value)
    if arr.ndim != 1 or arr.size != width or arr.dtype.kind not in 'iuUS':
        raise ValueError(name + ' must contain unique integer or string feature IDs [F]')
    result = [x.item() if isinstance(x, np.generic) else x for x in arr]
    if any(isinstance(x, str) and not x.strip() for x in result) or len(set(result)) != width:
        raise ValueError(name + ' must contain nonempty unique feature IDs')
    return result


def unpaired_expression_metrics(prediction, pred_feature_ids, pred_mask,
                                observed, obs_feature_ids, obs_mask):
    """Compare observed features without asserting cell-to-cell pairing.

    Means/variances and per-feature 1D Wasserstein distances use only measured
    values for each side. Features with no observations on either side are
    omitted. Aggregate metrics weight eligible features equally, not cells.
    IDs retain the caller's exact namespace and are never inferred.
    """
    p, y = _matrix(prediction, 'prediction'), _matrix(observed, 'observed')
    pm, ym = _mask(pred_mask, p.shape, 'pred_mask'), _mask(obs_mask, y.shape, 'obs_mask')
    pi, yi = _ids(pred_feature_ids, p.shape[1], 'pred_feature_ids'), _ids(obs_feature_ids, y.shape[1], 'obs_feature_ids')
    if not np.isfinite(p[pm]).all() or not np.isfinite(y[ym]).all():
        raise ValueError('unmasked expression values must be finite')
    lookup = {key: index for index, key in enumerate(yi)}
    features = []
    for index, feature in enumerate(pi):
        if feature not in lookup:
            continue
        j = lookup[feature]
        a, b = p[pm[:, index], index], y[ym[:, j], j]
        if not a.size or not b.size:
            continue
        mean_delta = float(a.mean() - b.mean())
        variance_delta = float(a.var() - b.var())
        w1 = float(wasserstein_distance(a, b))
        if not all(math.isfinite(v) for v in (mean_delta, variance_delta, w1)):
            raise ValueError('expression metric overflow')
        features.append({'feature_id': feature, 'n_prediction': int(a.size),
                         'n_observed': int(b.size), 'mean_error': mean_delta,
                         'variance_error': variance_delta, 'wasserstein_1': w1})
    if not features:
        return {'n_features': 0, 'mean_absolute_mean_error': None,
                'mean_absolute_variance_error': None, 'mean_wasserstein_1': None,
                'features': []}
    return {'n_features': len(features),
            'mean_absolute_mean_error': float(np.mean([abs(x['mean_error']) for x in features])),
            'mean_absolute_variance_error': float(np.mean([abs(x['variance_error']) for x in features])),
            'mean_wasserstein_1': float(np.mean([x['wasserstein_1'] for x in features])),
            'features': features}


def moment_comparison(predicted, feature_ids, pred_mask, baseline, baseline_mask,
                      observed, observed_ids, observed_mask, *, moment):
    """Compare supervised moments with no-change on the same measured features."""
    if moment not in ('mean', 'variance'):
        raise ValueError('unsupported moment')
    base, obs = _matrix(baseline, 'baseline'), _matrix(observed, 'observed')
    bm, om = _mask(baseline_mask, base.shape, 'baseline_mask'), _mask(observed_mask, obs.shape, 'observed_mask')
    ids, oids = _ids(feature_ids, base.shape[1], 'feature_ids'), _ids(observed_ids, obs.shape[1], 'observed_ids')
    value = _array(predicted)
    mask = _array(pred_mask)
    if value.shape != (len(ids),) or value.dtype.kind not in 'iuf' or mask.shape != (len(ids),) or mask.dtype.kind != 'b':
        raise ValueError('invalid predicted moment shape or mask')
    if not np.isfinite(value[mask]).all() or not np.isfinite(base[bm]).all() or not np.isfinite(obs[om]).all():
        raise ValueError('nonfinite unmasked moment inputs')
    if moment == 'variance' and (value[mask] < 0).any():
        raise ValueError('negative predicted variance')
    lookup = {k:i for i,k in enumerate(oids)}
    model, nochange = [], []
    for i,key in enumerate(ids):
        if not mask[i] or key not in lookup: continue
        j = lookup[key]; a=base[bm[:,i],i]; b=obs[om[:,j],j]
        if not a.size or not b.size: continue
        truth = b.mean() if moment == 'mean' else b.var(ddof=0)
        reference = a.mean() if moment == 'mean' else a.var(ddof=0)
        model.append(float(value[i])-truth); nochange.append(reference-truth)
    if not model:
        return {'status':'unavailable: no common measured features', 'n_features':0}
    result = {'status':'available', 'n_features':len(model),
              'model_mae':float(np.mean(np.abs(model))), 'model_mse':float(np.mean(np.square(model))),
              'no_change_mae':float(np.mean(np.abs(nochange))), 'no_change_mse':float(np.mean(np.square(nochange)))}
    if not all(math.isfinite(result[k]) for k in ('model_mae','model_mse','no_change_mae','no_change_mse')):
        raise ValueError('moment metric overflow')
    return result


def paired_interval_coverage(prediction, std, observed, mask=None, *,
                             correspondence_declared=False, z=1.959963984540054):
    """Empirical Gaussian-interval coverage only for declared paired units.

    The caller must independently verify the one-to-one unit correspondence;
    a declaration cannot prove it. Standard deviation is a model scale, and
    coverage from a finite sample does not itself guarantee calibration.
    """
    if correspondence_declared is not True:
        raise ValueError('one-to-one unit correspondence must be explicitly declared')
    p, s, y = (_matrix(prediction, 'prediction'), _matrix(std, 'std'), _matrix(observed, 'observed'))
    if p.shape != s.shape or p.shape != y.shape:
        raise ValueError('paired prediction, standard deviation, and target shapes must match')
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        raise ValueError('z must be finite and positive')
    valid = _mask(mask, p.shape, 'mask')
    if not valid.any():
        return {'n_observations': 0, 'coverage': None, 'mean_interval_width': None}
    pv, sv, yv = p[valid], s[valid], y[valid]
    if not np.isfinite(pv).all() or not np.isfinite(sv).all() or not np.isfinite(yv).all():
        raise ValueError('unmasked interval inputs must be finite')
    if np.any(sv <= 0):
        raise ValueError('unmasked standard deviations must be positive')
    width = 2.0 * float(z) * sv
    coverage = np.abs(yv - pv) <= float(z) * sv
    if not np.isfinite(width).all():
        raise ValueError('interval width overflow')
    return {'n_observations': int(valid.sum()), 'coverage': float(coverage.mean()),
            'mean_interval_width': float(width.mean())}


def harrell_c_index(times, events, risks, mask=None, *, max_pairs=2_000_000):
    """Harrell concordance with right censoring for one endpoint.

    Higher risk means earlier event. Only pairs whose earlier time is an
    observed event and whose later time is strictly greater are comparable;
    equal observed times are excluded, tied risks receive half credit. This
    descriptive measure alone does not establish calibration, clinical utility,
    independent censoring, or treatment benefit.
    """
    t, e, r = _array(times), _array(events), _array(risks)
    if t.ndim != 1 or e.shape != t.shape or r.shape != t.shape:
        raise ValueError('times, events, and risks must have matching patient shape [N]')
    if t.dtype.kind not in 'iuf' or e.dtype.kind not in 'biuf' or r.dtype.kind not in 'iuf':
        raise ValueError('times, events, and risks must be numeric')
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 1:
        raise ValueError('max_pairs must be a positive integer')
    valid = np.ones(t.shape, dtype=bool) if mask is None else _array(mask)
    if valid.dtype.kind != 'b' or valid.shape != t.shape:
        raise ValueError('mask must be bool [N]')
    t, e, r = (x[valid].astype(np.float64, copy=False) for x in (t, e, r))
    if not all(np.isfinite(x).all() for x in (t, e, r)):
        raise ValueError('unmasked patient data must be finite')
    if np.any(t < 0):
        raise ValueError('time must be nonnegative')
    if np.any((e != 0) & (e != 1)):
        raise ValueError('event must be binary (0 or 1)')
    if len(t) * (len(t) - 1) // 2 > max_pairs:
        raise ValueError('patient pair count exceeds max_pairs')
    concordance = 0.0
    comparable = 0
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t[i] < t[j] and e[i] == 1:
                earlier, later = i, j
            elif t[j] < t[i] and e[j] == 1:
                earlier, later = j, i
            else:
                continue
            comparable += 1
            concordance += 1.0 if r[earlier] > r[later] else (0.5 if r[earlier] == r[later] else 0.0)
    return {'n_patients': int(len(t)), 'comparable_pairs': comparable,
            'c_index': float(concordance / comparable) if comparable else None}


def validate_response_thresholds(thresholds):
    """Validate and copy optional caller-chosen thresholds by endpoint ID.

    ``None`` disables threshold metrics. Otherwise a nonempty mapping of
    nonnegative integer endpoint IDs to finite real probabilities in [0, 1]
    is required; booleans, numeric strings and implicit defaults are rejected.
    This validates values, not when or how the caller selected them.
    """
    if thresholds is None:
        return None
    if not isinstance(thresholds, Mapping) or not thresholds:
        raise ValueError('response thresholds must be a nonempty endpoint-to-threshold mapping')
    result = {}
    for endpoint, threshold in thresholds.items():
        if (isinstance(endpoint, (bool, np.bool_)) or
                not isinstance(endpoint, (int, np.integer)) or endpoint < 0):
            raise ValueError('response threshold endpoint IDs must be nonnegative integers')
        if (isinstance(threshold, (bool, np.bool_)) or
                not isinstance(threshold, (int, float, np.integer, np.floating))):
            raise ValueError('response threshold must be a finite probability in [0,1]')
        try:
            threshold = float(threshold)
        except (OverflowError, ValueError) as exc:
            raise ValueError('response threshold must be a finite probability in [0,1]') from exc
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('response threshold must be a finite probability in [0,1]')
        result[int(endpoint)] = threshold
    return result


def _threshold_summary(labels, probabilities, threshold):
    predicted_positive = probabilities >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(predicted_positive & positive))
    fp = int(np.count_nonzero(predicted_positive & ~positive))
    tn = int(np.count_nonzero(~predicted_positive & ~positive))
    fn = int(np.count_nonzero(~predicted_positive & positive))

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    n = tp + fp + tn + fn
    return {
        'status': 'available' if n else 'unavailable: no matching labelled predictions',
        'threshold': threshold, 'decision_rule': 'probability >= threshold', 'n': n,
        'true_positive': tp, 'false_positive': fp, 'true_negative': tn, 'false_negative': fn,
        'sensitivity': sensitivity, 'specificity': specificity,
        'positive_predictive_value': ratio(tp, tp + fp),
        'negative_predictive_value': ratio(tn, tn + fn),
        'accuracy': ratio(tp + tn, n), 'f1': ratio(2 * tp, 2 * tp + fp + fn),
        'balanced_accuracy': ((sensitivity + specificity) / 2
                              if sensitivity is not None and specificity is not None else None),
    }


def _validate_threshold_patient_values(y_true, y_prob, mask):
    # Leave shape and mask errors to the existing patient metric. Checking types
    # first avoids its float conversion silently discarding complex components.
    if y_true is None or y_prob is None:
        return
    truth, probabilities = _array(y_true, dtype=object), _array(y_prob, dtype=object)
    if truth.ndim != 1 or truth.shape != probabilities.shape:
        return
    if mask is None:
        valid = np.ones(truth.shape, dtype=bool)
    else:
        valid = _array(mask)
        if valid.dtype.kind != 'b':
            return
        try:
            valid = np.broadcast_to(valid, truth.shape)
        except ValueError:
            return
    numeric = (int, float, np.integer, np.floating)
    if any(not isinstance(value, numeric + (bool, np.bool_)) for value in truth[valid]):
        raise ValueError('unmasked response labels must be real numeric binary values')
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, numeric)
           for value in probabilities[valid]):
        raise ValueError('unmasked response probabilities must be real numeric values, not booleans')


def patient_response_metrics(y_true, y_prob, *, patient_ids, endpoint_ids, mask=None,
                             thresholds=None):
    """Patient/endpoint response metrics with optional fixed decision thresholds.

    With ``thresholds=None``, return the existing response report unchanged,
    including its single-class AUROC/AP and Brier behavior. When thresholds are
    supplied, unmasked labels and probabilities must be real numeric values
    (boolean probabilities are rejected); the existing shape, mask, binary
    label, probability range and patient/endpoint uniqueness checks still apply.
    An explicit mapping adds separate confusion counts,
    sensitivity, specificity, predictive values, accuracy, F1 and balanced
    accuracy for each supplied endpoint. Predictions equal to the supplied
    threshold are positive. Undefined ratios are None, including no matching
    labelled predictions; an unconfigured endpoint has no threshold score.

    Threshold choice and pre-specification must be audited independently; this
    function never estimates a threshold from evaluation labels. Duplicate
    patient/endpoint predictions are rejected, not averaged. These descriptive
    metrics are neither clinical validation nor evidence of causal benefit.
    """
    thresholds = validate_response_thresholds(thresholds)
    if thresholds is not None:
        _validate_threshold_patient_values(y_true, y_prob, mask)
    report = metrics.patient_response_metrics(y_true, y_prob, patient_ids=patient_ids,
                                              endpoint_ids=endpoint_ids, mask=mask)
    if thresholds is None:
        return report
    labels = np.array([], dtype=float)
    probabilities = np.array([], dtype=float)
    endpoints = np.array([], dtype=object)
    if report['n']:
        truth, probabilities_all = _array(y_true, dtype=object), _array(y_prob, dtype=object)
        valid = (np.ones(truth.shape, dtype=bool) if mask is None
                 else np.broadcast_to(_array(mask), truth.shape))
        labels = truth[valid].astype(np.float64, copy=False)
        probabilities = probabilities_all[valid].astype(np.float64, copy=False)
        endpoints = _array(endpoint_ids, dtype=object)[valid]
    report['threshold_notice'] = ('Caller-supplied thresholds; pre-specification and independence '
                                  'are not verified. No threshold is estimated from evaluation labels.')
    report['threshold_metrics'] = {}
    for endpoint, threshold in sorted(thresholds.items()):
        selected = endpoints == endpoint
        report['threshold_metrics'][endpoint] = _threshold_summary(
            labels[selected], probabilities[selected], threshold)
    return report
