"""Deterministic, dependency-light evaluation tools for the v0.1 prototype.

NumPy formulas are the always-available fallback; sklearn is not required.
These utilities are descriptive metrics, not evidence of clinical utility.
Arrays and detached torch tensors are accepted. Unmasked NaN/inf is an error;
empty/all-masked evidence returns None (or an empty patient report). A missing
prediction/target passed as None is unavailable, never a biological zero.

Clinical scores must enter patient_response_metrics once per patient/endpoint,
after upstream patient pooling. No cross-endpoint clinical score is returned.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

import numpy as np

__all__ = [
    "region_metrics", "masked_mae", "composition_jsd", "distribution_mmd",
    "patient_response_metrics", "post_equals_pre_baseline",
]


def _array(value, dtype=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _mask(raw, shape, *, row_priority=True):
    if raw is None:
        return np.ones(shape, dtype=bool)
    value = _array(raw)
    if value.dtype.kind != "b":
        raise ValueError("masks must contain booleans, not numeric confidence weights")
    if len(shape) == 0 and value.size == 1:
        value = value.reshape(())
    if row_priority and len(shape) > 1 and value.ndim == 1 and value.shape[0] == shape[0]:
        value = value.reshape((shape[0],) + (1,) * (len(shape) - 1))
    try:
        return np.broadcast_to(value, shape)
    except ValueError as exc:
        raise ValueError(f"mask shape {value.shape} cannot broadcast to {shape}") from exc


def _finite(values, name):
    try:
        result = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"unmasked {name} must be numeric") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"unmasked {name} contains NaN or infinity")
    return result


def _scalar(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} overflowed or produced a nonfinite result")
    return result


def _paired(y_true, y_pred):
    truth, prediction = _array(y_true), _array(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError(f"target shape {truth.shape} differs from prediction {prediction.shape}")
    return truth, prediction


def masked_mae(y_true, y_pred, mask=None):
    """Mean absolute error over selected entries; no implicit broadcasting.

    Scalar, row and dimension masks are supported. For [N,K] arrays, [N] is
    a row mask; use [1,K] for a column mask when N == K. None means unavailable.
    """
    if y_true is None or y_pred is None:
        return None
    truth, prediction = _paired(y_true, y_pred)
    valid = _mask(mask, truth.shape)
    if not valid.any():
        return None
    truth = _finite(truth[valid], "target")
    prediction = _finite(prediction[valid], "prediction")
    return _scalar(np.abs(truth - prediction).mean(), "MAE")


def _cluster_id(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    # Integer-valued floats are common when missing IDs were stored as NaN.
    # They denote hard labels; fractional probabilities never do.
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError("unmasked cluster IDs must be integer-valued labels or nonempty strings, not soft labels")


def region_metrics(y_true, y_pred, mask=None, missing_label=-1):
    """Adjusted Rand and arithmetic-normalized mutual information.

    Both inputs are hard partition labels [N], not semantic class indices.
    Arbitrary integer-valued IDs or nonempty strings are legal, not soft labels. A missing sentinel in
    either partition excludes the row; missing_label=None disables the sentinel.
    Explicitly masked NaNs are ignored, but unmasked NaNs raise. Evaluate
    independent FOV/group partitions separately; do not concatenate local IDs.
    Empty input returns n=0 and None scores. As in sklearn, a singleton or two identical
    degenerate partitions score 1; sample size is returned to expose that case.
    """
    unavailable = {"n": 0, "ari": None, "nmi": None}
    if y_true is None or y_pred is None:
        return unavailable
    truth, prediction = _array(y_true, dtype=object), _array(y_pred, dtype=object)
    if truth.ndim != 1 or prediction.shape != truth.shape:
        raise ValueError("region labels must be matching one-dimensional arrays")
    valid = _mask(mask, truth.shape)
    pairs = []
    for a, b in zip(truth[valid], prediction[valid]):
        if missing_label is not None and (a == missing_label or b == missing_label):
            continue
        pairs.append((_cluster_id(a), _cluster_id(b)))
    n = len(pairs)
    if n == 0:
        return unavailable
    rows = Counter(a for a, _ in pairs)
    columns = Counter(b for _, b in pairs)
    contingency = Counter(pairs)
    choose_two = lambda count: count * (count - 1) // 2
    if n == 1:
        ari = 1.0
    else:
        total_pairs = choose_two(n)
        observed = sum(choose_two(v) for v in contingency.values())
        row_pairs = sum(choose_two(v) for v in rows.values())
        col_pairs = sum(choose_two(v) for v in columns.values())
        expected = row_pairs * col_pairs / total_pairs
        denominator = (row_pairs + col_pairs) / 2.0 - expected
        ari = 1.0 if denominator == 0 else (observed - expected) / denominator
    h_true = -sum((count / n) * math.log(count / n) for count in rows.values())
    h_pred = -sum((count / n) * math.log(count / n) for count in columns.values())
    mutual_information = sum(
        (count / n) * math.log(count * n / (rows[a] * columns[b]))
        for (a, b), count in contingency.items()
    )
    entropy_sum = h_true + h_pred
    nmi = 1.0 if entropy_sum == 0 else 2.0 * mutual_information / entropy_sum
    return {"n": n, "ari": float(np.clip(ari, -1.0, 1.0)),
            "nmi": float(np.clip(nmi, 0.0, 1.0))}


def _composition(values, name):
    values = _finite(values, name)
    if np.any(values < 0):
        raise ValueError(f"{name} must be nonnegative")
    maximum = values.max()
    if maximum <= 0:
        raise ValueError(f"{name} has no positive mass in observed dimensions")
    scaled = values / maximum
    return scaled / scaled.sum()


def composition_jsd(y_true, y_pred, mask=None):
    """Mean base-2 Jensen-Shannon divergence, NOT its square-root distance.

    Accepts one composition [K] or rows [N,K]. Selected dimensions are separately
    normalized to subcompositions before comparison; this does not claim the
    unmeasured composition is known. Rows with no observed dimensions are
    skipped, and eligible rows receive equal weight. Positive observed mass is
    required on both sides. The resulting divergence is in [0,1].
    """
    if y_true is None or y_pred is None:
        return None
    truth, prediction = _paired(y_true, y_pred)
    if truth.ndim not in (1, 2):
        raise ValueError("compositions must have shape [K] or [N,K]")
    valid = _mask(mask, truth.shape)
    if not valid.any():
        return None
    width = truth.shape[-1]
    truth, prediction, valid = (value.reshape(-1, width) for value in (truth, prediction, valid))
    scores = []
    for a, b, keep in zip(truth, prediction, valid):
        if not keep.any():
            continue
        p, q = _composition(a[keep], "target composition"), _composition(b[keep], "predicted composition")
        middle = (p + q) / 2.0
        p_pos, q_pos = p > 0, q > 0
        divergence = 0.5 * np.sum(p[p_pos] * np.log2(p[p_pos] / middle[p_pos]))
        divergence += 0.5 * np.sum(q[q_pos] * np.log2(q[q_pos] / middle[q_pos]))
        scores.append(divergence)
    return float(np.clip(np.mean(scores), 0.0, 1.0)) if scores else None


def _rbf_mean(x, y, bandwidth, chunk_size):
    total = 0.0
    for i in range(0, len(x), chunk_size):
        for j in range(0, len(y), chunk_size):
            with np.errstate(over="ignore"):
                delta = (x[i:i + chunk_size, None, :] - y[None, j:j + chunk_size, :]) / bandwidth
                square_distance = np.einsum("ijk,ijk->ij", delta, delta)
            total += np.exp(-0.5 * square_distance).sum()
    return total / (len(x) * len(y))


def distribution_mmd(x, y, x_mask=None, y_mask=None, feature_mask=None, bandwidth=1.0, chunk_size=256):
    """Biased RBF MMD squared between [N,D] and [M,D] empirical programs.

    Kernel: exp(-||x-y||^2/(2*bandwidth^2)); diagonal terms are included, so
    singleton distributions are supported. This is a simple evaluation kernel,
    distinct from the multiscale training loss, and NOT a coordinate-map score.
    x_mask/y_mask are boolean row masks; feature_mask selects common dimensions.
    Per-entry masks with different measured subspaces are deliberately rejected
    rather than silently imputing missing features. Empty evidence returns None.
    Chunking bounds working memory but computation is still quadratic.
    """
    if not math.isfinite(float(bandwidth)) or float(bandwidth) <= 0:
        raise ValueError("bandwidth must be finite and positive")
    if isinstance(chunk_size, (bool, np.bool_)) or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if x is None or y is None:
        return None
    a, b = _array(x), _array(y)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("MMD requires [N,D] and [M,D] arrays in the same descriptor space")
    rows_a = _mask(x_mask, (a.shape[0],))
    rows_b = _mask(y_mask, (b.shape[0],))
    dimensions = _mask(feature_mask, (a.shape[1],))
    if not rows_a.any() or not rows_b.any() or not dimensions.any():
        return None
    a = _finite(a[np.ix_(rows_a, dimensions)], "x distribution")
    b = _finite(b[np.ix_(rows_b, dimensions)], "y distribution")
    value = (_rbf_mean(a, a, float(bandwidth), int(chunk_size))
             + _rbf_mean(b, b, float(bandwidth), int(chunk_size))
             - 2 * _rbf_mean(a, b, float(bandwidth), int(chunk_size)))
    return max(0.0, _scalar(value, "MMD squared"))


def _binary_summary(labels, probabilities):
    n = len(labels)
    n_positive = int(np.count_nonzero(labels == 1))
    n_negative = n - n_positive
    result = {"n": n, "n_positive": n_positive, "n_negative": n_negative,
              "auroc": None, "auprc": None,
              "brier": float(np.square(probabilities - labels).mean()) if n else None}
    if n_positive == 0 or n_negative == 0:
        return result
    order = np.argsort(probabilities, kind="mergesort")
    ordered_labels = labels[order]
    scores = probabilities[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores) != 0) + 1, n]
    negative_before, favorable_pairs = 0, 0.0
    positive_groups, group_sizes = [], []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        positives = int(ordered_labels[start:stop].sum())
        negatives = int(stop - start) - positives
        favorable_pairs += positives * (negative_before + 0.5 * negatives)
        negative_before += negatives
        positive_groups.append(positives)
        group_sizes.append(int(stop - start))
    result["auroc"] = float(favorable_pairs / (n_positive * n_negative))
    # Group ties by one threshold; non-interpolated AP, not trapezoid PR area.
    true_positive, seen, average_precision = 0, 0, 0.0
    for positives, size in zip(reversed(positive_groups), reversed(group_sizes)):
        true_positive += positives
        seen += size
        average_precision += (positives / n_positive) * (true_positive / seen)
    result["auprc"] = float(average_precision)
    return result


def _patient_id(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (str, int)) or (isinstance(value, str) and not value.strip()):
        raise ValueError("patient_ids must contain nonempty strings or integer identifiers")
    return value


def _endpoint_id(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("endpoint_ids must contain nonnegative integers from the model endpoint vocabulary")
    return value


def patient_response_metrics(y_true, y_prob, *, patient_ids, endpoint_ids, mask=None):
    """Binary clinical metrics separately for each endpoint, without pooling.

    Each valid row MUST already be one patient/endpoint prediction. Duplicate
    (patient_id, endpoint_id) keys raise, even if their labels/scores agree; do
    patient representation pooling upstream instead of copying a response label
    onto spots or arbitrarily averaging probabilities here. The same patient
    may have distinct endpoints, which are evaluated independently.

    Probabilities must be finite in [0,1]; logits are not guessed or clipped.
    AUROC treats ties as half a correct pair. AUPRC is non-interpolated average
    precision. Both are None for either single-class cohort; Brier remains
    defined. Fully unavailable input yields n=0, n_patients=0, by_endpoint={}.
    """
    empty = {"n": 0, "n_patients": 0, "by_endpoint": {}}
    if y_true is None or y_prob is None:
        return empty
    truth, prediction = _paired(y_true, y_prob)
    patients, endpoints = _array(patient_ids, dtype=object), _array(endpoint_ids, dtype=object)
    if truth.ndim != 1 or patients.shape != truth.shape or endpoints.shape != truth.shape:
        raise ValueError("response labels, probabilities, patient_ids and endpoint_ids must be matching [patients] arrays")
    valid = _mask(mask, truth.shape)
    if not valid.any():
        return empty
    labels, probabilities = _finite(truth[valid], "response label"), _finite(prediction[valid], "response probability")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("unmasked response labels must be binary 0 or 1")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("response probabilities must lie in [0,1], not raw logits")
    seen, unique_patients, by_endpoint = set(), set(), {}
    for index, (patient, endpoint) in enumerate(zip(patients[valid], endpoints[valid])):
        patient, endpoint = _patient_id(patient), _endpoint_id(endpoint)
        key = (patient, endpoint)
        if key in seen:
            raise ValueError(f"duplicate patient/endpoint {key!r}; pool each patient upstream before evaluation")
        seen.add(key)
        unique_patients.add(patient)
        by_endpoint.setdefault(endpoint, []).append(index)
    report = {endpoint: _binary_summary(labels[indices], probabilities[indices])
              for endpoint, indices in sorted(by_endpoint.items())}
    return {"n": len(labels), "n_patients": len(unique_patients), "by_endpoint": report}


def post_equals_pre_baseline(pre, masks=None):
    """Copy explicitly supplied pre summaries as a naive post=pre baseline.

    Input keys: composition, density, counts, programs, distribution, spatial.
    Vectors must already summarize the intended patient/ROI; only distribution
    accepts [M,P] program descriptors. The caller must establish that pre/post
    summaries, sampled area, calibration, vocabulary and horizon are comparable.
    No area, density, cell counts, response, clinical effect or spatial map is
    inferred. In particular this API does not accept pi_prior as observed truth.

    Returns predictions and masks keyed by post_<name>. Missing/all-masked
    evidence yields None/False. Partial masks preserve unobserved entries as
    NaNs with an explicit copied mask, not as false zeros. Input is never mutated
    or aliased. This baseline is a null-change comparator, not a forecast claim.
    """
    names = ("composition", "density", "counts", "programs", "distribution", "spatial")
    if not isinstance(pre, Mapping) or (masks is not None and not isinstance(masks, Mapping)):
        raise ValueError("pre summaries and masks must be mappings")
    masks = {} if masks is None else masks
    unknown = (set(pre) | set(masks)) - set(names)
    if unknown:
        raise ValueError(f"unsupported pre-summary keys: {sorted(unknown)}")
    predictions, output_masks = {}, {}
    for name in names:
        key = "post_" + name
        value = pre.get(name)
        predictions[key], output_masks[key] = None, False
        if value is None:
            continue
        value = _array(value)
        expected_ndim = 2 if name == "distribution" else 1
        if value.ndim != expected_ndim:
            raise ValueError(f"pre {name} must be an already-aggregated {'[M,P]' if expected_ndim == 2 else '[D]'} summary")
        keep = _mask(masks.get(name), value.shape)
        if not keep.any():
            continue
        observed = _finite(value[keep], "pre " + name)
        if name in ("composition", "density", "counts") and np.any(observed < 0):
            raise ValueError(f"pre {name} must be nonnegative")
        copied = np.full(value.shape, np.nan, dtype=np.float64)
        copied[keep] = observed
        predictions[key], output_masks[key] = copied, keep.copy()
    return {"predictions": predictions, "masks": output_masks}
