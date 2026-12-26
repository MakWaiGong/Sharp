"""Auditable, group-isolated numerical spatial summaries; not clinical metrics.

Inputs are caller-supplied hard labels, not inferred classifications. Set
``group_ids`` to globally unique spatial scopes, for example tuples of
``(patient, slice, fov)``. Reusing an ID for distinct FOVs would merge them.
Coordinates and radii are micrometres; the caller must declare the coordinate
unit. A radius of 50 or 60 um is a caller choice, not a built-in threshold. The
function never claims actual cell contact.

``tumor_polygons`` maps each group id to one polygon (vertices x 2) or a
sequence of polygons. Vertices describe filled, simple polygons without holes;
closed and unclosed vertex sequences are accepted. Multiple polygons mean
union, and all polygons and coordinates use the same declared um units.
``region_areas_um2`` maps a group id to {"core": area, "stroma": area}.
Distance values are medians over valid queried cells; nest distance is to the
polygon union and is zero inside. Union-boundary distance is unavailable when
multiple polygons overlap, intersect, contain one another, or touch, because
internal segments cannot be distinguished without computing the geometric union.
Predictions and their provenance must be labeled upstream.

``active_mask`` is an externally supplied active AND non-exhausted CD8 state,
not an activation threshold. ``state_valid`` marks known CD8 states/weights;
when omitted, supplied state values for valid CD8 cells are assumed observed.
An active value of None is accepted only where state_valid is false. Unknown CD8
states are excluded, reported, and never silently converted to 0. A tumor center
with unknown-type neighbors is unresolved unless a known active CD8 is nearby.
Without an active_mask, positive, resolved and unresolved center counts are
None because their activity-dependent classification was not evaluated.
Status is available/unavailable for each metric. Global status is partial if
at least one metric is available and at least one is unavailable; SIBI is
always unavailable without an externally specified formula and pathway data.
"""

from collections.abc import Mapping
import numbers

import numpy as np
from scipy.spatial import cKDTree


_METRICS = (
    "neighborhood_enrichment", "tumor_nest_proximity_um",
    "immune_exclusion_distance_um", "core_stroma_density_ratio",
    "state_weighted_enrichment", "effective_neighbor_frequency", "sibi",
    "local_background_cd8_enrichment_ratio", "spatial_permutation_z",
    "active_cd8_near_tumor_fraction", "known_state_cd8_active_and_near_tumor_fraction", "coverage_window_iqr",
    "core_stroma_cd8_density_ratio", "cd8_outside_tumor_boundary_distance_um",
)
_MAX_COORD = 1e150
_BLOCK = 256


def _unavailable(reason, **evidence):
    return {"status": "unavailable", "value": None, "reason": reason, **evidence}


def _available(value, **evidence):
    value = float(value)
    if not np.isfinite(value):
        return _unavailable("The numerical result is not finite.", **evidence)
    return {"status": "available", "value": value, **evidence}


def _key(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (tuple, list)):
        if not value:
            raise ValueError("group_ids must not contain an empty composite id")
        return tuple(_key(v) for v in value)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("group_ids must use strings, integers, or their tuples")
    if isinstance(value, (str, np.str_)):
        if not value:
            raise ValueError("group_ids must not contain an empty id")
        return str(value)
    if isinstance(value, (numbers.Integral, np.integer)):
        return int(value)
    raise ValueError("group_ids must use strings, integers, or their tuples")


def _json_key(value):
    return [_json_key(v) for v in value] if isinstance(value, tuple) else value


def _group_mapping(name, value):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping keyed by group id")
    result = {}
    for raw_key, item in value.items():
        key = _key(raw_key)
        if key in result:
            raise ValueError(f"{name} contains duplicate normalized group ids")
        result[key] = item
    return result


def _mask(name, value, n, default=None):
    if value is None:
        return default
    a = np.asarray(value)
    if a.ndim != 1 or len(a) != n:
        raise ValueError(f"{name} must have exactly one entry per coordinate")
    if a.dtype.kind == "b":
        return a.astype(bool, copy=False)
    if a.dtype.kind in "iu" and np.all((a == 0) | (a == 1)):
        return a.astype(bool)
    raise ValueError(f"{name} must contain only boolean or integer 0/1 values")


def _active_mask(value, n, known_state):
    """Accept missing activity only where the supplied state mask is false."""
    if value is None:
        return None
    a = np.asarray(value, dtype=object)
    if a.ndim != 1 or len(a) != n:
        raise ValueError("active_mask must have exactly one entry per coordinate")
    result = np.zeros(n, dtype=bool)
    for i, item in enumerate(a):
        if item is None:
            if known_state[i]:
                raise ValueError("active_mask may contain None only where state_valid is false")
        elif isinstance(item, (bool, np.bool_)):
            result[i] = bool(item)
        elif isinstance(item, (numbers.Integral, np.integer)) and item in (0, 1):
            result[i] = bool(item)
        else:
            raise ValueError("active_mask must contain boolean or integer 0/1 values, or masked None")
    return result


def _weights(value, n):
    if value is None:
        return None
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("cd8_weights must be a numeric vector") from exc
    if a.ndim != 1 or len(a) != n:
        raise ValueError("cd8_weights must have exactly one entry per coordinate")
    return a


def _labels(value, n):
    if value is None:
        return None
    a = np.asarray(value, dtype=object)
    if a.ndim != 1 or len(a) != n:
        raise ValueError("region_labels must have exactly one entry per coordinate")
    if any(v is not None and not isinstance(v, str) for v in a):
        raise ValueError("region_labels must contain strings or None")
    return a


def _cross(x1, y1, x2, y2):
    return x1 * y2 - y1 * x2


def _validate_simple_polygon(poly):
    """Reject self-intersecting rings, using bounded segment blocks."""
    n = len(poly)
    a, b = poly, np.roll(poly, -1, axis=0)
    for first in range(0, n, _BLOCK):
        i = np.arange(first, min(first + _BLOCK, n))
        ax, ay = a[i, 0, None], a[i, 1, None]
        bx, by = b[i, 0, None], b[i, 1, None]
        for second in range(first, n, _BLOCK):
            j = np.arange(second, min(second + _BLOCK, n))
            cx, cy = a[None, j, 0], a[None, j, 1]
            dx, dy = b[None, j, 0], b[None, j, 1]
            nonadjacent = ((j[None, :] > i[:, None] + 1) &
                           ~((i[:, None] == 0) & (j[None, :] == n - 1)))
            o1 = _cross(bx - ax, by - ay, cx - ax, cy - ay)
            o2 = _cross(bx - ax, by - ay, dx - ax, dy - ay)
            o3 = _cross(dx - cx, dy - cy, ax - cx, ay - cy)
            o4 = _cross(dx - cx, dy - cy, bx - cx, by - cy)
            opp1 = ((o1 <= 0) & (o2 >= 0)) | ((o1 >= 0) & (o2 <= 0))
            opp2 = ((o3 <= 0) & (o4 >= 0)) | ((o3 >= 0) & (o4 <= 0))
            overlap = ((np.maximum(np.minimum(ax, bx), np.minimum(cx, dx)) <=
                        np.minimum(np.maximum(ax, bx), np.maximum(cx, dx))) &
                       (np.maximum(np.minimum(ay, by), np.minimum(cy, dy)) <=
                        np.minimum(np.maximum(ay, by), np.maximum(cy, dy))))
            if np.any(nonadjacent & opp1 & opp2 & overlap):
                raise ValueError("tumor polygon must be simple and non-self-intersecting")


def _polygons(value):
    if value is None:
        return []
    try:
        dense = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        dense = None
    if dense is not None and dense.ndim == 2 and dense.shape[1] == 2:
        raw = [dense]
    else:
        if not isinstance(value, (list, tuple, np.ndarray)):
            raise ValueError("tumor polygons must be a polygon or list of polygons")
        raw = list(value)
    out = []
    for item in raw:
        try:
            p = np.asarray(item, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("tumor polygon coordinates must be numeric") from exc
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
            raise ValueError("tumor polygon must have at least three 2D vertices")
        if not np.all(np.isfinite(p)) or np.any(np.abs(p) > _MAX_COORD):
            raise ValueError("tumor polygon coordinates must be finite and bounded")
        if len(p) > 1 and np.array_equal(p[0], p[-1]):
            p = p[:-1]
        if len(p) < 3 or len(np.unique(p, axis=0)) != len(p):
            raise ValueError("tumor polygon must have at least three distinct vertices")
        shifted = p - p[0]
        q = np.roll(shifted, -1, axis=0)
        area2 = float(np.sum(_cross(shifted[:, 0], shifted[:, 1], q[:, 0], q[:, 1])))
        if not np.isfinite(area2) or area2 == 0:
            raise ValueError("tumor polygon must have nonzero finite area")
        _validate_simple_polygon(p)
        out.append(p)
    return out


def _polygon_distances(points, polygons):
    """Return boundary distances and inside-union flags, with bounded blocks."""
    distances = np.full(len(points), np.inf)
    inside_union = np.zeros(len(points), dtype=bool)
    for polygon in polygons:
        starts, ends = polygon, np.roll(polygon, -1, axis=0)
        for p0 in range(0, len(points), _BLOCK):
            p = points[p0:p0 + _BLOCK]
            best = np.full(len(p), np.inf)
            inside = np.zeros(len(p), dtype=bool)
            for s0 in range(0, len(starts), _BLOCK):
                a, b = starts[s0:s0 + _BLOCK], ends[s0:s0 + _BLOCK]
                vector = b - a
                diff = p[:, None, :] - a[None, :, :]
                length2 = np.sum(vector * vector, axis=1)
                t = np.clip(np.sum(diff * vector[None, :, :], axis=2) / length2[None, :], 0, 1)
                residual = diff - t[:, :, None] * vector[None, :, :]
                best = np.minimum(best, np.min(np.hypot(residual[:, :, 0], residual[:, :, 1]), axis=1))
                py = p[:, 1, None]
                crossing = (a[None, :, 1] > py) != (b[None, :, 1] > py)
                fraction = np.zeros_like(crossing, dtype=float)
                np.divide(py - a[None, :, 1], vector[None, :, 1], out=fraction, where=crossing)
                x_intersect = a[None, :, 0] + fraction * vector[None, :, 0]
                inside ^= np.count_nonzero(crossing & (p[:, 0, None] < x_intersect), axis=1) % 2 == 1
            sl = slice(p0, p0 + len(p))
            distances[sl] = np.minimum(distances[sl], best)
            inside_union[sl] |= inside | (best == 0)
    return distances, inside_union


def _multiple_polygons_overlap_or_touch(polygons):
    """Detect intersecting, touching or nested polygons with bounded blocks.

    Individual rings have already been validated as simple. Without a polygon
    union operation, their supplied segments are the boundary of the union
    only when the filled polygons are pairwise disjoint and do not touch.
    """
    for i, p in enumerate(polygons):
        pmin, pmax = np.min(p, axis=0), np.max(p, axis=0)
        for q in polygons[i + 1:]:
            qmin, qmax = np.min(q, axis=0), np.max(q, axis=0)
            if np.any(pmax < qmin) or np.any(qmax < pmin):
                continue
            # Containment (including identical rings) can have no crossings.
            if (_polygon_distances(p[:1], [q])[1][0] or
                    _polygon_distances(q[:1], [p])[1][0]):
                return True
            p_end, q_end = np.roll(p, -1, axis=0), np.roll(q, -1, axis=0)
            for first in range(0, len(p), _BLOCK):
                a, b = p[first:first + _BLOCK], p_end[first:first + _BLOCK]
                ax, ay = a[:, 0, None], a[:, 1, None]
                bx, by = b[:, 0, None], b[:, 1, None]
                for second in range(0, len(q), _BLOCK):
                    c, d = q[second:second + _BLOCK], q_end[second:second + _BLOCK]
                    cx, cy = c[None, :, 0], c[None, :, 1]
                    dx, dy = d[None, :, 0], d[None, :, 1]
                    o1 = _cross(bx - ax, by - ay, cx - ax, cy - ay)
                    o2 = _cross(bx - ax, by - ay, dx - ax, dy - ay)
                    o3 = _cross(dx - cx, dy - cy, ax - cx, ay - cy)
                    o4 = _cross(dx - cx, dy - cy, bx - cx, by - cy)
                    opp1 = ((o1 <= 0) & (o2 >= 0)) | ((o1 >= 0) & (o2 <= 0))
                    opp2 = ((o3 <= 0) & (o4 >= 0)) | ((o3 >= 0) & (o4 <= 0))
                    overlap = ((np.maximum(np.minimum(ax, bx), np.minimum(cx, dx)) <=
                                np.minimum(np.maximum(ax, bx), np.maximum(cx, dx))) &
                               (np.maximum(np.minimum(ay, by), np.minimum(cy, dy)) <=
                                np.minimum(np.maximum(ay, by), np.maximum(cy, dy))))
                    if np.any(opp1 & opp2 & overlap):
                        return True
    return False


def _mean_nonnegative(values):
    """Stable mean for finite, nonnegative quantities, including huge weights."""
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    maximum = float(np.max(a))
    return 0.0 if maximum == 0 else float(np.mean(a / maximum) * maximum)


def _distance_metric(points, polygons, kind):
    count = int(len(points))
    evidence = {"n_query_cells": count, "n_polygons": int(len(polygons)),
                "aggregation": "median"}
    if not polygons:
        return _unavailable("No tumor polygon boundary was supplied for this group.", **evidence)
    if not count:
        return _unavailable("No valid query cells for this group.", **evidence)
    if kind == "boundary" and _multiple_polygons_overlap_or_touch(polygons):
        return _unavailable(
            "Tumor polygons overlap, intersect, contain one another, or touch; "
            "their supplied segments do not establish the union boundary.", **evidence)
    boundary, inside = _polygon_distances(points, polygons)
    values = np.where(inside, 0.0, boundary) if kind == "nest" else boundary
    evidence["n_inside_tumor_union"] = int(np.count_nonzero(inside))
    if kind == "boundary":
        on = boundary == 0
        inner, outer = inside & ~on, ~inside & ~on
        evidence.update(n_inside_excluding_boundary=int(inner.sum()), n_outside=int(outer.sum()),
                        n_on_boundary=int(on.sum()),
                        inside_median_um=float(np.median(boundary[inner])) if inner.any() else None,
                        outside_median_um=float(np.median(boundary[outer])) if outer.any() else None,
                        boundary_policy="boundary points reported separately")
    evidence["distance_definition"] = ("distance to polygon union; zero inside" if kind == "nest"
                                       else "distance to boundary of polygon union")
    return _available(np.median(values), **evidence)


def _density_metric(labels, areas, immune, valid):
    evidence = {"n_valid_cells": int(np.count_nonzero(valid)),
                "n_invalid_cells": int(np.count_nonzero(~valid))}
    if labels is None or immune is None:
        return _unavailable("Explicit region_labels and immune_mask are required.", **evidence)
    core, stroma, other = labels == "core", labels == "stroma", labels == "other"
    unknown_region = ~(core | stroma | other)
    nc = int(np.count_nonzero(valid & core & immune))
    ns = int(np.count_nonzero(valid & stroma & immune))
    unknown_immune = int(np.count_nonzero(valid & immune & unknown_region))
    evidence.update({"n_core_immune": nc, "n_stroma_immune": ns,
                     "n_core_cells": int(np.count_nonzero(valid & core)),
                     "n_stroma_cells": int(np.count_nonzero(valid & stroma)),
                     "n_other_or_unknown_region": int(np.count_nonzero(valid & ~(core | stroma))),
                     "n_unknown_region_immune": unknown_immune})
    if evidence["n_invalid_cells"]:
        return _unavailable("Unknown cell labels prevent a complete immune density for the supplied areas.", **evidence)
    if unknown_immune:
        return _unavailable("Immune cells have unknown region labels; core and stroma counts are incomplete.", **evidence)
    if not isinstance(areas, Mapping):
        return _unavailable("Positive core and stroma areas must be supplied for this group.", **evidence)
    try:
        ca, sa = float(areas["core"]), float(areas["stroma"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return _unavailable("Positive core and stroma areas must be supplied for this group.", **evidence)
    if not np.isfinite(ca) or not np.isfinite(sa) or ca <= 0 or sa <= 0:
        return _unavailable("Core and stroma areas must both be finite and positive.", **evidence)
    evidence.update({"core_area_um2": ca, "stroma_area_um2": sa})
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        core_density, stroma_density = nc / ca, ns / sa
        if not np.isfinite(core_density) or not np.isfinite(stroma_density):
            return _unavailable("Density is not representable as a finite nonzero denominator.", **evidence)
        evidence.update({"core_immune_density_per_um2": float(core_density),
                         "stroma_immune_density_per_um2": float(stroma_density)})
        if stroma_density == 0:
            return _unavailable("Stroma immune density is zero; the ratio has no finite denominator.", **evidence)
        ratio = core_density / stroma_density
    return _available(ratio, **evidence)


def _neighborhood_metrics(points, valid, tumor, cd8, weights, known_state, active, radius):
    n_valid = int(np.count_nonzero(valid))
    nt = int(np.count_nonzero(valid & tumor)) if tumor is not None else 0
    nc = int(np.count_nonzero(valid & cd8)) if cd8 is not None else 0
    base = {"n_valid_cells": n_valid, "n_invalid_cells": int(np.count_nonzero(~valid)),
            "n_tumor_centers": nt, "n_cd8_cells": nc, "radius_um": float(radius)}
    if tumor is None or cd8 is None:
        why = "Explicit tumor_mask and cd8_mask are required."
        return (_unavailable(why, **base), _unavailable(why, **base),
                _unavailable(why, **base))
    if not nt:
        why = "No valid tumor centers in this group."
        return (_unavailable(why, **base), _unavailable(why, **base),
                _unavailable(why, **base))

    state_cd8 = valid & cd8 & known_state
    state_missing = valid & cd8 & ~known_state
    state_evidence = {"n_cd8_state_observed": int(np.count_nonzero(state_cd8)),
                      "n_cd8_state_excluded": int(np.count_nonzero(state_missing)),
                      "cd8_state_coverage": float(np.count_nonzero(state_cd8) / nc) if nc else None}
    invalid_weights = (state_cd8 & (~np.isfinite(weights) | (weights < 0))) if weights is not None else None
    n_invalid_weights = int(np.count_nonzero(invalid_weights)) if invalid_weights is not None else 0
    weighted_ok = weights is not None and nc > 0 and bool(np.any(state_cd8)) and n_invalid_weights == 0
    eligible = valid & (~cd8 | known_state)
    weighted_contrib = np.zeros(len(points), dtype=float)
    if weighted_ok:
        weighted_contrib[state_cd8] = weights[state_cd8]
    weighted_baseline = _mean_nonnegative(weighted_contrib[eligible]) if weighted_ok else None
    tumor_indices = np.flatnonzero(valid & tumor)
    tree = cKDTree(points)
    local, weighted_local = [], []
    edge_count = weighted_edge_count = positive_centers = unresolved_centers = 0
    unknown_type_centers = 0
    for center in tumor_indices:
        neighbors = np.asarray(tree.query_ball_point(points[center], radius), dtype=int)
        neighbors = neighbors[neighbors != center]
        has_unknown_type = bool(np.any(~valid[neighbors]))
        unknown_type_centers += int(has_unknown_type)
        neighbors = neighbors[valid[neighbors]]
        edge_count += len(neighbors)
        if len(neighbors):
            local.append(float(np.count_nonzero(cd8[neighbors]) / len(neighbors)))
        if weighted_ok:
            weighted_neighbors = neighbors[eligible[neighbors]]
            weighted_edge_count += len(weighted_neighbors)
            if len(weighted_neighbors):
                weighted_local.append(_mean_nonnegative(weighted_contrib[weighted_neighbors]))
        if active is not None:
            known_positive = np.any(cd8[neighbors] & known_state[neighbors] & active[neighbors])
            unknown = has_unknown_type or np.any(cd8[neighbors] & ~known_state[neighbors])
            if known_positive:
                positive_centers += 1
            elif unknown:
                unresolved_centers += 1

    ne = {**base, "n_centers_with_valid_neighbors": int(len(local)),
          "n_valid_neighbor_relations": int(edge_count),
          "aggregation": "mean of per-tumor neighbor CD8 fractions / group CD8 fraction; valid labeled cells only"}
    if not nc:
        enrichment = _unavailable("Group-wide valid CD8 proportion is zero.", **ne)
    elif not local:
        enrichment = _unavailable("No tumor center has a valid non-self neighbor.", **ne)
    else:
        global_fraction = nc / n_valid
        local_fraction = float(np.mean(local))
        enrichment = _available(local_fraction / global_fraction, **ne,
                                mean_local_cd8_fraction=local_fraction,
                                group_cd8_fraction=float(global_fraction))

    we = {**base, **state_evidence, "n_invalid_observed_cd8_weights": n_invalid_weights,
          "n_eligible_cells": int(np.count_nonzero(eligible)),
          "n_centers_with_eligible_neighbors": int(len(weighted_local)),
          "n_eligible_neighbor_relations": int(weighted_edge_count),
          "aggregation": "mean local CD8-weight contribution / group contribution; unknown CD8 excluded"}
    if weights is None:
        weighted = _unavailable("Explicit cd8_weights are required.", **we)
    elif not nc:
        weighted = _unavailable("No valid CD8 cells in this group.", **we)
    elif n_invalid_weights:
        weighted = _unavailable("Observed CD8 weights must be finite and nonnegative.", **we)
    elif not np.any(state_cd8):
        weighted = _unavailable("No valid CD8 cells have an observed state weight.", **we)
    elif weighted_baseline == 0:
        weighted = _unavailable("Group-wide weighted CD8 reference is zero.", **we)
    elif not weighted_local:
        weighted = _unavailable("No tumor center has an eligible non-self neighbor.", **we)
    else:
        weighted_mean = _mean_nonnegative(weighted_local)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ratio = np.divide(weighted_mean, weighted_baseline)
        weighted = _available(ratio, **we, mean_local_weighted_cd8=weighted_mean,
                              group_weighted_cd8_reference=weighted_baseline)

    ef = {**base, **state_evidence,
          "n_positive_tumor_centers": int(positive_centers) if active is not None else None,
          "n_unresolved_tumor_centers": int(unresolved_centers) if active is not None else None,
          "n_resolved_tumor_centers": int(nt - unresolved_centers) if active is not None else None,
          "n_centers_with_unknown_type_neighbors": int(unknown_type_centers),
          "interpretation": ("radius proximity proxy only; positive / resolved tumor centers; "
                             "unresolved centers excluded; not observed membrane contact")}
    if active is None:
        effective = _unavailable("Explicit active_mask for active and non-exhausted CD8 is required.", **ef)
    elif nt == unresolved_centers:
        effective = _unavailable("All tumor centers have unresolved CD8 type or state in their neighborhood.", **ef)
    else:
        effective = _available(positive_centers / (nt - unresolved_centers), **ef)
    return enrichment, weighted, effective


def _active_cd8_near_tumor(points, valid, tumor, cd8, known, active, radius):
    evidence = {"radius_um": radius, "denominator_definition": "observed active non-exhausted CD8 with resolvable tumor proximity", "interpretation": "proximity proxy, not membrane contact"}
    if tumor is None or cd8 is None or active is None:
        return _unavailable("Explicit tumor, CD8 and externally annotated active masks are required.", **evidence)
    eligible = valid & cd8 & known & active
    evidence.update(n_state_unknown_cd8=int(np.count_nonzero(valid & cd8 & ~known)), n_active_cd8=int(eligible.sum()))
    if not eligible.any():
        return _unavailable("No state-observed active non-exhausted CD8 cells.", **evidence)
    tree = cKDTree(points)
    positive = unresolved = 0
    for i in np.flatnonzero(eligible):
        near = np.asarray(tree.query_ball_point(points[i], radius), dtype=int)
        near = near[near != i]
        if np.any(valid[near] & tumor[near]):
            positive += 1
        elif np.any(~valid[near]):
            unresolved += 1
    denominator = int(eligible.sum()) - unresolved
    evidence.update(n_near_tumor=positive, n_unresolved=unresolved, n_denominator=denominator)
    if not denominator:
        return _unavailable("All eligible CD8 proximity classifications are unresolved.", **evidence)
    return _available(positive / denominator, **evidence)


def _known_cd8_active_and_near(points, valid, tumor, cd8, known, active, radius):
    evidence = {'radius_um': radius,
                'denominator_definition': 'state-known CD8 with resolvable active AND tumor-proximity outcome',
                'interpretation': 'externally annotated state and proximity proxy, not membrane contact'}
    if tumor is None or cd8 is None or active is None:
        return _unavailable('Explicit tumor, CD8 and externally annotated active masks are required.', **evidence)
    eligible = valid & cd8 & known
    evidence.update(n_state_unknown_cd8=int(np.count_nonzero(valid & cd8 & ~known)),
                    n_state_known_cd8=int(eligible.sum()))
    if not eligible.any():
        return _unavailable('No state-known CD8 cells.', **evidence)
    tree = cKDTree(points)
    positive = unresolved = 0
    for i in np.flatnonzero(eligible):
        # The conjunction is false for a known inactive cell, regardless of
        # unknown proximity; only an active cell needs a resolved neighborhood.
        if not active[i]:
            continue
        near = np.asarray(tree.query_ball_point(points[i], radius), dtype=int)
        near = near[near != i]
        if np.any(valid[near] & tumor[near]):
            positive += 1
        elif np.any(~valid[near]):
            unresolved += 1
    denominator = int(eligible.sum()) - unresolved
    evidence.update(n_active_and_near_tumor=positive, n_unresolved=unresolved, n_denominator=denominator,
                    n_known_inactive_cd8=int(np.count_nonzero(eligible & ~active)))
    if not denominator:
        return _unavailable('All state-known CD8 outcomes are unresolved.', **evidence)
    return _available(positive / denominator, **evidence)


def _permutation_z(points, valid, tumor, cd8, radius, count, seed):
    evidence = {"n_permutations": count, "seed": int(seed) if seed is not None else None, "radius_um": radius,
                "permutation_scope": "CD8 labels among valid non-tumor units within this group; tumor labels fixed",
                "statistic": "mean local CD8 fraction among tumor centers with valid neighbors", "edge_policy": "no edge correction"}
    if tumor is None or cd8 is None or not count:
        return _unavailable("Explicit labels and a positive number of seeded permutations are required.", **evidence)
    tree = cKDTree(points)
    neighborhoods = []
    for center in np.flatnonzero(valid & tumor):
        near = np.asarray(tree.query_ball_point(points[center], radius), dtype=int)
        near = near[(near != center) & valid[near]]
        if len(near):
            neighborhoods.append(near)
    if not neighborhoods:
        return _unavailable("No tumor center has a valid non-self neighbor.", **evidence)
    def statistic(labels):
        return float(np.mean([np.mean(labels[n]) for n in neighborhoods]))
    observed = statistic(cd8)
    rng = np.random.default_rng(seed)
    # Keep the tumor-center label fixed and permute CD8 membership only among
    # valid non-tumor units; overlapping tumor/CD8 labels violate this null.
    if np.any(valid & tumor & cd8):
        return _unavailable("Tumor and CD8 labels overlap; the specified label-preserving null is undefined.", **evidence)
    indices = np.flatnonzero(valid & ~tumor)
    permutations = []
    for _ in range(count):
        shuffled = cd8.copy()
        shuffled[indices] = rng.permutation(cd8[indices])
        permutations.append(statistic(shuffled))
    mean, sd = float(np.mean(permutations)), float(np.std(permutations))
    evidence.update(observed=observed, permutation_mean=mean, permutation_sd=sd, n_centers_with_valid_neighbors=len(neighborhoods))
    if max(permutations) == min(permutations) or sd == 0:
        evidence['permutation_sd'] = 0.0
        return _unavailable("Permutation standard deviation is zero.", **evidence)
    return _available((observed - mean) / sd, **evidence)


def _window_coverage(points, valid, tumor, cd8, known, active, radius, windows,
                     threshold, minimum, boundary_note):
    evidence = {'radius_um': radius, 'low_coverage_threshold': threshold,
                'min_tumor_centers': minimum, 'boundary_hole_note': boundary_note,
                'edge_policy': 'no automatic edge or hole correction; window geometry and exclusions are caller supplied',
                'low_coverage_definition': 'window coverage strictly below caller-supplied threshold',
                'windows': []}
    if windows is None or threshold is None or minimum is None or not boundary_note:
        return _unavailable('Explicit window IDs, threshold, minimum centers and boundary/hole note are required.', **evidence)
    if tumor is None or cd8 is None or active is None:
        return _unavailable('Explicit tumor, CD8 and external active state labels are required.', **evidence)
    window_centers = {}
    unassigned = 0
    for i, window in enumerate(windows):
        is_center = bool(valid[i] and tumor[i])
        if window is None:
            unassigned += int(is_center)
        else:
            centers = window_centers.setdefault(window, [])
            if is_center:
                centers.append(i)
    tree = cKDTree(points)
    included = []
    evidence['n_unassigned_tumor_centers'] = unassigned
    for window, centers in window_centers.items():
        positive = unresolved = 0
        for i in centers:
            neighbors = np.asarray(tree.query_ball_point(points[i], radius), dtype=int)
            neighbors = neighbors[neighbors != i]
            good = neighbors[valid[neighbors]]
            if np.any(cd8[good] & known[good] & active[good]):
                positive += 1
            elif np.any(~valid[neighbors]) or np.any(cd8[good] & ~known[good]):
                unresolved += 1
        resolved = len(centers) - unresolved
        item = {'window_id': _json_key(window), 'n_tumor_centers': len(centers),
                'n_resolved_centers': resolved, 'n_unresolved_centers': unresolved,
                'n_positive_centers': positive, 'coverage': None}
        if resolved >= minimum:
            item['coverage'] = positive / resolved
            item['status'] = 'included'
            included.append(item['coverage'])
        else:
            item['status'] = 'excluded: insufficient resolved tumor centers'
        evidence['windows'].append(item)
    evidence['n_windows_total'] = len(evidence['windows'])
    evidence['n_windows_included'] = len(included)
    evidence['n_windows_excluded'] = len(evidence['windows']) - len(included)
    if not included:
        return _unavailable('No window has the required number of resolved tumor centers.', **evidence)
    values = np.asarray(included, dtype=float)
    evidence['low_coverage_window_fraction'] = float(np.mean(values < threshold))
    evidence['mean_window_coverage'] = float(np.mean(values))
    included_items = [item for item in evidence['windows'] if item['status'] == 'included']
    evidence['center_weighted_coverage'] = (sum(item['n_positive_centers'] for item in included_items) /
                                            sum(item['n_resolved_centers'] for item in included_items))
    evidence['coverage_q25'] = float(np.quantile(values, .25))
    evidence['coverage_q75'] = float(np.quantile(values, .75))
    evidence['quantile_method'] = 'numpy linear interpolation'
    return _available(evidence['coverage_q75'] - evidence['coverage_q25'], **evidence)


def analyze_remodeling_spatial(*, coordinates, group_ids, unit_kind, coordinate_unit,
                               radius_um, tumor_mask=None, cd8_mask=None,
                               effector_mask=None, immune_mask=None, valid_mask=None,
                               region_labels=None, region_areas_um2=None,
                               tumor_polygons=None, cd8_weights=None,
                               state_valid=None, active_mask=None,
                               permutation_count=0, permutation_seed=None,
                               window_ids=None, low_coverage_threshold=None,
                               min_tumor_centers=None, window_boundary_note=None):
    """Compute per-group spatial metrics with explicit inputs and missingness.

    The return is JSON-safe with exactly ``groups``, ``status``, ``unit_kind``
    and ``radius_um`` at the top level. Unavailable values are ``None``.
    Optional ``window_ids`` align to units; None denotes an unassigned unit.
    Window coverage requires explicit caller-supplied low-coverage threshold,
    minimum resolved tumor centers and a boundary/hole note. Windows are scoped
    to each group, and the caller must supply comparable windows and exclusions;
    no boundary, hole or edge correction is performed. Masks are boolean/0-or-1 vectors; the
    activity vector may also contain None where state_valid is false.
    ``valid_mask`` excludes units with unknown labels. The core/stroma density
    ratio requires complete cell labels in the group and region labels for all
    valid immune cells: ``other`` explicitly means outside both regions; any
    other non-core/stroma value is treated as an unknown region. Region areas
    must describe the same observed scope as the cells. State-weight coverage
    excludes only CD8 units explicitly marked state-invalid. If an observed
    CD8 weight is missing, nonfinite, or negative, weighted enrichment is
    unavailable rather than using a zero weight.
    """
    if isinstance(permutation_count, bool) or not isinstance(permutation_count, numbers.Integral) or permutation_count < 0:
        raise ValueError("permutation_count must be a nonnegative integer")
    if (permutation_seed is not None and (isinstance(permutation_seed, (bool, np.bool_)) or
            not isinstance(permutation_seed, numbers.Integral) or permutation_seed < 0)) or (permutation_count and permutation_seed is None):
        raise ValueError("permutation_seed must be a nonnegative integer if supplied and is required for permutations")
    if low_coverage_threshold is not None:
        if isinstance(low_coverage_threshold, (bool, np.bool_)) or not isinstance(low_coverage_threshold, numbers.Real) or not np.isfinite(low_coverage_threshold) or not 0 <= low_coverage_threshold <= 1:
            raise ValueError('low_coverage_threshold must be finite and between 0 and 1')
        low_coverage_threshold = float(low_coverage_threshold)
    if min_tumor_centers is not None and (isinstance(min_tumor_centers, bool) or not isinstance(min_tumor_centers, numbers.Integral) or min_tumor_centers < 1):
        raise ValueError('min_tumor_centers must be a positive integer')
    if window_boundary_note is not None and (not isinstance(window_boundary_note, str) or not window_boundary_note.strip()):
        raise ValueError('window_boundary_note must be nonempty text')
    if coordinate_unit not in ("um", "µm", "μm"):
        raise ValueError("coordinate_unit must explicitly declare micrometres: 'um', 'µm', or 'μm'")
    if unit_kind not in ("cell", "spot"):
        raise ValueError("unit_kind must be 'cell' or 'spot'")
    if isinstance(radius_um, (bool, np.bool_)) or not isinstance(radius_um, numbers.Real):
        raise ValueError("radius_um must be a finite positive number in micrometres")
    try:
        radius = float(radius_um)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("radius_um must be a finite positive bounded number") from exc
    if not np.isfinite(radius) or radius <= 0 or radius > _MAX_COORD:
        raise ValueError("radius_um must be a finite positive bounded number")
    try:
        coords = np.asarray(coordinates, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("coordinates must be a numeric array of 2D points") from exc
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coordinates must have shape (n, 2)")
    if not np.all(np.isfinite(coords)) or np.any(np.abs(coords) > _MAX_COORD):
        raise ValueError("coordinates must be finite and bounded")
    n = len(coords)
    windows = None
    if window_ids is not None:
        if isinstance(window_ids, (str, bytes)):
            raise ValueError('window_ids must be aligned with coordinates')
        try:
            raw_windows = list(window_ids)
        except TypeError as exc:
            raise ValueError('window_ids must be aligned with coordinates') from exc
        if len(raw_windows) != n:
            raise ValueError('window_ids must have exactly one entry per coordinate')
        windows = [None if v is None else _key(v) for v in raw_windows]
    if group_ids is None or isinstance(group_ids, (str, bytes)):
        raise ValueError("group_ids must explicitly identify every patient/slice/FOV group")
    try:
        ids = list(group_ids)
    except TypeError as exc:
        raise ValueError("group_ids must explicitly identify every patient/slice/FOV group") from exc
    if len(ids) != n:
        raise ValueError("group_ids must have exactly one id per coordinate")
    groups = {}
    for index, item in enumerate(ids):
        groups.setdefault(_key(item), []).append(index)
    tumor = _mask("tumor_mask", tumor_mask, n)
    cd8 = _mask("cd8_mask", cd8_mask, n)
    effector = _mask("effector_mask", effector_mask, n)
    immune = _mask("immune_mask", immune_mask, n)
    valid = _mask("valid_mask", valid_mask, n, np.ones(n, dtype=bool))
    known = _mask("state_valid", state_valid, n, np.ones(n, dtype=bool))
    active = _active_mask(active_mask, n, known)
    weights = _weights(cd8_weights, n)
    labels = _labels(region_labels, n)
    areas = _group_mapping("region_areas_um2", region_areas_um2)
    poly_map = _group_mapping("tumor_polygons", tumor_polygons)
    results = []
    for key, indices in groups.items():
        ix = np.asarray(indices, dtype=int)
        group = {"group_id": _json_key(key), "n_units": int(len(ix))}
        if unit_kind == "spot":
            for metric in _METRICS:
                group[metric] = _unavailable("Cell-level metric unavailable for spot units.", n_units=int(len(ix)))
            for name in ("local_background_cd8_enrichment_ratio", "spatial_permutation_z", "active_cd8_near_tumor_fraction", "coverage_window_iqr", "core_stroma_cd8_density_ratio"):
                group[name] = _unavailable("Cell-level metric unavailable for spot units.")
            group["sibi"]["reason"] += " SIBI also requires an explicit formula and ECM/CAF pathway observations."
            results.append(group)
            continue
        gv = valid[ix]
        gt, gc = (tumor[ix] if tumor is not None else None), (cd8[ix] if cd8 is not None else None)
        enrichment, weighted, effective = _neighborhood_metrics(
            coords[ix], gv, gt, gc, weights[ix] if weights is not None else None,
            known[ix], active[ix] if active is not None else None, radius)
        group["neighborhood_enrichment"] = enrichment
        group["state_weighted_enrichment"] = weighted
        group["effective_neighbor_frequency"] = effective
        group["local_background_cd8_enrichment_ratio"] = dict(enrichment)
        group["coverage_window_iqr"] = _window_coverage(
            coords[ix], gv, gt, gc, known[ix], active[ix] if active is not None else None, radius,
            [windows[i] for i in ix] if windows is not None else None,
            low_coverage_threshold, min_tumor_centers, window_boundary_note)
        group["spatial_permutation_z"] = _permutation_z(coords[ix], gv, gt, gc, radius, int(permutation_count), permutation_seed)
        group["active_cd8_near_tumor_fraction"] = _active_cd8_near_tumor(coords[ix], gv, gt, gc, known[ix], active[ix] if active is not None else None, radius)
        group["known_state_cd8_active_and_near_tumor_fraction"] = _known_cd8_active_and_near(
            coords[ix], gv, gt, gc, known[ix], active[ix] if active is not None else None, radius)
        group["spatial_scope"] = {"group_id": _json_key(key), "coordinate_unit": "um", "radius_um": radius,
                                  "edge_policy": "no edge correction; FOV clipping may bias neighborhoods"}
        poly = _polygons(poly_map.get(key))
        if effector is None:
            group["tumor_nest_proximity_um"] = _unavailable("Explicit effector_mask is required.", n_query_cells=0, n_polygons=len(poly))
        else:
            group["tumor_nest_proximity_um"] = _distance_metric(coords[ix][gv & effector[ix]], poly, "nest")
        if gc is None:
            group["immune_exclusion_distance_um"] = _unavailable("Explicit cd8_mask is required.", n_query_cells=0, n_polygons=len(poly))
        else:
            group["immune_exclusion_distance_um"] = _distance_metric(coords[ix][gv & gc], poly, "boundary")
        boundary_metric = group["immune_exclusion_distance_um"]
        if boundary_metric['status'] != 'available':
            group['cd8_outside_tumor_boundary_distance_um'] = _unavailable(
                boundary_metric['reason'], n_outside=None, coordinate_unit='um')
        elif boundary_metric['n_outside'] == 0:
            group['cd8_outside_tumor_boundary_distance_um'] = _unavailable(
                'No valid CD8 cells strictly outside the tumor boundary.', n_outside=0,
                n_inside=boundary_metric['n_inside_excluding_boundary'],
                n_on_boundary=boundary_metric['n_on_boundary'], coordinate_unit='um')
        else:
            group['cd8_outside_tumor_boundary_distance_um'] = _available(
                boundary_metric['outside_median_um'], n_outside=boundary_metric['n_outside'],
                n_inside=boundary_metric['n_inside_excluding_boundary'],
                n_on_boundary=boundary_metric['n_on_boundary'], coordinate_unit='um',
                aggregation='median over CD8 strictly outside tumor union')
        group["core_stroma_density_ratio"] = _density_metric(
            labels[ix] if labels is not None else None, areas.get(key),
            immune[ix] if immune is not None else None, gv)
        group["core_stroma_cd8_density_ratio"] = _density_metric(
            labels[ix] if labels is not None else None, areas.get(key), gc, gv)
        group["core_stroma_cd8_density_ratio"]["cell_population"] = "CD8"
        group["sibi"] = _unavailable("SIBI needs an explicit external formula and observed ECM/CAF pathway evidence; neither is supplied.")
        results.append(group)
    states = [g[m]["status"] for g in results for m in _METRICS]
    status = ("unavailable" if not any(s == "available" for s in states)
              else ("available" if all(s == "available" for s in states) else "partial"))
    return {"groups": results, "status": status, "unit_kind": unit_kind, "radius_um": radius}
