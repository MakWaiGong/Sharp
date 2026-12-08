"""Explicit, research-only pathway and spatial summaries.

No gene database, adjacency, coordinate alignment, cell lineage, or spatial
region meaning is inferred. Inputs may be NumPy arrays or CPU tensors; tensors
requiring gradients must be detached by the caller. Group IDs are scopes, not
cell identities. Unless an explicit mask says otherwise, values are measured
and must be finite. Missing measurements are never numerical zero.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path

import numpy as np


def _array(value, name, dtype=None):
    try:
        return np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a NumPy array or detached CPU tensor") from exc


def _scalar(value, name):
    if hasattr(value, "detach") and hasattr(value, "device"):
        converted = _array(value, name)
        if converted.ndim != 0:
            raise ValueError(f"{name} must contain scalar identifiers")
        value = converted.item()
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, (str, int, float, bool)) or isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must contain finite, non-missing scalar identifiers")
    if isinstance(value, str) and not value:
        raise ValueError(f"{name} cannot contain empty identifiers")
    return value


def _identifiers(values, name):
    # dtype=object prevents [1, '1'] from silently becoming ['1', '1'].
    arr = _array(values, name, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return [_scalar(v, name) for v in arr]


def _binary_mask(value, shape, name):
    arr = _array(value, name)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if arr.dtype.kind == "b":
        return arr.astype(bool, copy=False)
    if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all() or not np.isin(arr, [0, 1]).all():
        raise ValueError(f"{name} must contain only boolean or numeric 0/1 values")
    return arr.astype(bool)


def _matrix_and_mask(matrix, mask, feature_count, name):
    data = _array(matrix, name, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 1 or data.shape[1] != feature_count:
        raise ValueError(f"{name} must have nonempty shape [N,{feature_count}]")
    if mask is None:
        measured = np.ones(data.shape, dtype=bool)
    else:
        raw_mask = _array(mask, f"{name} mask")
        if raw_mask.shape == (feature_count,):
            measured = np.broadcast_to(_binary_mask(raw_mask, (feature_count,), f"{name} mask"), data.shape)
        else:
            measured = _binary_mask(raw_mask, data.shape, f"{name} mask")
    if not np.isfinite(data[measured]).all():
        raise ValueError(f"{name} contains nonfinite measured values; provide an explicit mask for missing values")
    return data, measured


def _feature_sets(feature_ids, gene_sets):
    features = _identifiers(feature_ids, "feature_ids")
    if not features or len(set(features)) != len(features):
        raise ValueError("feature_ids must be nonempty and unique")
    if not isinstance(gene_sets, Mapping):
        raise ValueError("gene_sets must be a caller-supplied mapping of pathway names to feature IDs")
    lookup = {key: i for i, key in enumerate(features)}
    sets = {}
    for name, members in gene_sets.items():
        if not isinstance(name, str) or not name:
            raise ValueError("pathway names must be nonempty strings")
        if isinstance(members, (str, bytes)):
            raise ValueError(f"gene set {name!r} must be an iterable of feature IDs, not a string")
        try:
            # Preserve caller order, and do not count a repeated gene twice.
            unique = list(dict.fromkeys(_scalar(x, f"gene set {name}") for x in members))
        except TypeError as exc:
            raise ValueError(f"gene set {name!r} must be an iterable of feature IDs") from exc
        matched = [(key, lookup[key]) for key in unique if key in lookup]
        sets[name] = (unique, matched)
    return features, sets


def score_pathways(matrix, feature_ids, gene_sets, mask=None):
    """Return per-unit mean scores and coverage for caller-supplied gene sets.

    ``matrix`` is [N,F], and ``mask`` is [F] or [N,F], True for a measured
    value (including zero). No mask means every value is measured. For every
    pathway, return ``scores`` and ``available_gene_count`` arrays of length N,
    ``matched_gene_count``, ``gene_set_size``, ``coverage`` (per-unit fraction
    of the *entire* supplied set), and ``matched_feature_ids``. A unit without
    any measured matching genes has a NaN score and zero coverage. Nonfinite
    values in masked positions are ignored; measured nonfinite values are errors.
    This is a simple arithmetic mean, not enrichment or a database annotation.
    """
    features, sets = _feature_sets(feature_ids, gene_sets)
    data, measured = _matrix_and_mask(matrix, mask, len(features), "matrix")
    result = {}
    for name, (members, matched) in sets.items():
        ix = [index for _, index in matched]
        local_mask = measured[:, ix]
        counts = local_mask.sum(axis=1, dtype=np.int64)
        totals = np.where(local_mask, data[:, ix], 0.0).sum(axis=1)
        scores = np.full(data.shape[0], np.nan, dtype=float)
        np.divide(totals, counts, out=scores, where=counts > 0)
        coverage = counts.astype(float) / len(members) if members else np.zeros(data.shape[0])
        result[name] = {"scores": scores, "available_gene_count": counts,
                        "matched_gene_count": len(ix), "gene_set_size": len(members),
                        "coverage": coverage, "matched_feature_ids": [key for key, _ in matched]}
    return result


def compare_pathways(before, after, feature_ids, gene_sets, mask_before=None, mask_after=None):
    """Compare independent unit collections in the same feature space.

    For each pathway, retain only genes measured in at least one unit on *each*
    side. Average each retained gene among the units where it was measured,
    then average these gene means equally on each side; delta is after minus
    before. Sample counts may differ and no units or cells are paired/tracked.
    ``common_gene_count`` and ``common_feature_ids`` make the comparison scope
    explicit. With no common genes, both means and delta are NaN, not zero.
    """
    features, sets = _feature_sets(feature_ids, gene_sets)
    x0, m0 = _matrix_and_mask(before, mask_before, len(features), "before")
    x1, m1 = _matrix_and_mask(after, mask_after, len(features), "after")
    result = {}
    for name, (members, matched) in sets.items():
        ix = [index for _, index in matched]
        c0 = m0[:, ix].sum(axis=0)
        c1 = m1[:, ix].sum(axis=0)
        common = (c0 > 0) & (c1 > 0)
        common_ix = np.asarray(ix, dtype=np.int64)[common]
        common_ids = [matched[i][0] for i in np.flatnonzero(common)]
        if common_ix.size:
            n0 = m0[:, common_ix].sum(axis=0)
            n1 = m1[:, common_ix].sum(axis=0)
            gene0 = np.where(m0[:, common_ix], x0[:, common_ix], 0.0).sum(axis=0) / n0
            gene1 = np.where(m1[:, common_ix], x1[:, common_ix], 0.0).sum(axis=0) / n1
            mean0, mean1 = float(gene0.mean()), float(gene1.mean())
            delta = mean1 - mean0
        else:
            mean0 = mean1 = delta = float("nan")
        result[name] = {"mean_before": mean0, "mean_after": mean1, "delta": delta,
                        "common_gene_count": len(common_ids), "common_feature_ids": common_ids,
                        "measured_before_gene_count": int((c0 > 0).sum()),
                        "measured_after_gene_count": int((c1 > 0).sum()),
                        "matched_gene_count": len(matched), "gene_set_size": len(members),
                        "common_coverage": len(common_ids) / len(members) if members else 0.0,
                        "paired_units": False}
    return result


def _groups(group_ids):
    ids = _identifiers(group_ids, "group_ids")
    if not ids:
        raise ValueError("group_ids must be nonempty")
    if len({type(key) for key in ids}) != 1:
        raise ValueError("group_ids must use one consistent scalar type to prevent group merging")
    by_group = {}
    for i, key in enumerate(ids):
        by_group.setdefault(key, []).append(i)
    return ids, {key: np.asarray(ix, dtype=np.int64) for key, ix in by_group.items()}


def _missing_label(value):
    if value is None:
        return True
    if isinstance(value, np.generic):
        value = value.item()
    return isinstance(value, float) and math.isnan(value)


def _type_inputs(n, cell_types, probabilities, type_valid, type_names):
    if type_valid is not None and cell_types is None and probabilities is None:
        raise ValueError("type_valid requires cell_types or type_probabilities")
    valid = np.ones(n, dtype=bool) if type_valid is None else _binary_mask(type_valid, (n,), "type_valid")
    names = None if type_names is None else _identifiers(type_names, "type_names")
    if names is not None and (not names or len(set(names)) != len(names)):
        raise ValueError("type_names must be nonempty and unique")
    soft = None
    if probabilities is not None:
        raw = _array(probabilities, "type_probabilities", dtype=float)
        if raw.ndim != 2 or raw.shape[0] != n or raw.shape[1] < 1:
            raise ValueError("type_probabilities must have shape [N,K] with K>0")
        if names is not None and len(names) != raw.shape[1]:
            raise ValueError("type_names length must equal type probability columns")
        snames = names if names is not None else list(range(raw.shape[1]))
        rows = raw[valid]
        if not np.isfinite(rows).all() or (rows < 0).any() or not np.allclose(rows.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5):
            raise ValueError("valid type probability rows must be finite, nonnegative and sum to one")
        q = np.zeros_like(raw, dtype=float)
        if rows.size:
            q[valid] = rows / rows.sum(axis=1, keepdims=True)
        soft = (q, valid.copy(), snames, "probability_estimate")
    hard = None
    if cell_types is not None:
        labels = _array(cell_types, "cell_types", dtype=object)
        if labels.shape != (n,):
            raise ValueError("cell_types must have shape [N]")
        hard_valid = valid.copy()
        for i in np.flatnonzero(hard_valid):
            if _missing_label(labels[i]):
                if type_valid is not None:
                    raise ValueError("type_valid marks a missing cell type as valid")
                hard_valid[i] = False
        clean = [_scalar(labels[i], "cell_types") for i in np.flatnonzero(hard_valid)]
        if names is not None:
            hnames = names
        else:
            hnames = list(dict.fromkeys(clean))
        index = {key: i for i, key in enumerate(hnames)}
        codes = np.full(n, -1, dtype=np.int64)
        for i, label in zip(np.flatnonzero(hard_valid), clean):
            if label in index:
                k = index[label]
            elif names is not None and isinstance(label, int) and not isinstance(label, bool) and 0 <= label < len(hnames):
                k = label
            else:
                raise ValueError(f"cell type {label!r} is not represented by type_names")
            codes[i] = k
        hard = (codes, hard_valid, hnames, "provided_hard_labels")
    return soft, hard


def _distribution(types, indices):
    q, valid, names, source = types
    rows = indices[valid[indices]]
    count = len(rows)
    if source == "provided_hard_labels":
        # Only group-observed hard types are emitted, avoiding N-by-K one-hot
        # storage and repeated all-type copies for many small groups.
        counts = {}
        for code in q[rows]:
            code = int(code)
            counts[code] = counts.get(code, 0) + 1
        ordered = sorted(counts)
        names = [names[code] for code in ordered]
        mass_array = np.asarray([counts[code] for code in ordered], dtype=float)
    else:
        mass_array = q[rows].sum(axis=0) if count else np.zeros(len(names))
    if count:
        p = mass_array / count
        positive = p[p > 0]
        shannon = float(-(positive * np.log(positive)).sum())
        simpson = float(1.0 - np.square(p).sum())
        proportions, mass = p.tolist(), mass_array.tolist()
    else:
        mass = [0.0] * len(names)
        proportions, shannon, simpson = [None] * len(names), None, None
    return {"source": source, "type_names": names, "valid_unit_count": count,
            "membership_mass": mass, "proportions": proportions,
            "shannon_natural_log": shannon, "simpson_diversity_1_minus_sum_p2": simpson,
            "type_names_scope": "group-observed labels" if source == "provided_hard_labels" else "probability columns",
            "mass_interpretation": ("sum of probabilities, not measured cell counts" if source == "probability_estimate"
                                    else "counts of supplied hard labels in units, not cell birth/death")}


def _edges(adjacency, n, ids):
    if adjacency is None:
        return None
    try:
        from scipy import sparse
        is_sparse = sparse.issparse(adjacency)
    except ImportError:
        is_sparse = False
    if is_sparse:
        if adjacency.shape != (n, n):
            raise ValueError("sparse adjacency must have shape [N,N]")
        coo = adjacency.tocoo(copy=True)
        weights = _array(coo.data, "adjacency weights", dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("adjacency weights must be finite and nonnegative")
        keep = weights > 0
        src, dst, weights = coo.row[keep].astype(np.int64), coo.col[keep].astype(np.int64), weights[keep]
    else:
        index = _array(adjacency, "adjacency")
        if index.ndim != 2 or index.shape[0] != 2 or index.dtype.kind not in "iuf":
            raise ValueError("adjacency must be an explicit [2,E] edge index or sparse [N,N] matrix")
        if not np.isfinite(index).all() or not np.equal(index, np.floor(index)).all():
            raise ValueError("edge indices must be finite integers")
        if (index < 0).any() or (index >= n).any():
            raise ValueError("edge index is out of bounds")
        src, dst = index[0].astype(np.int64), index[1].astype(np.int64)
        weights = np.ones(len(src), dtype=float)
    if (src == dst).any():
        raise ValueError("self-edges are not neighbors")
    if any(ids[int(i)] != ids[int(j)] for i, j in zip(src, dst)):
        raise ValueError("adjacency contains an edge crossing groups")
    by_group = {}
    for edge, i in enumerate(src):
        by_group.setdefault(ids[int(i)], []).append(edge)
    return src, dst, weights, by_group


def _neighbor_frequency(types, src, dst, weights, edge_indices):
    q, valid, names, source = types
    selected = edge_indices[valid[src[edge_indices]] & valid[dst[edge_indices]]]
    weight_sum = float(weights[selected].sum())
    value, sparse_pairs, factorized = None, None, None
    output_format = "unavailable"
    if weight_sum and source == "provided_hard_labels":
        pair_weights = {}
        for edge in selected:
            pair = (int(q[src[edge]]), int(q[dst[edge]]))
            pair_weights[pair] = pair_weights.get(pair, 0.0) + float(weights[edge])
        codes = sorted({code for pair in pair_weights for code in pair})
        positions = {code: i for i, code in enumerate(codes)}
        names = [names[code] for code in codes]
        if len(codes) ** 2 <= max(256, 4 * len(selected)):
            matrix = np.zeros((len(codes), len(codes)), dtype=float)
            for (a, b), weight in pair_weights.items():
                matrix[positions[a], positions[b]] = weight / weight_sum
            value, output_format = matrix.tolist(), "dense"
        else:
            sparse_pairs = [{"source_type_index": positions[a], "target_type_index": positions[b],
                             "frequency": weight / weight_sum} for (a, b), weight in sorted(pair_weights.items())]
            output_format = "sparse_pairs"
    elif weight_sum:
        k = len(names)
        if k ** 2 <= max(256, 4 * len(selected)):
            value = ((q[src[selected]].T @ (q[dst[selected]] * weights[selected, None])) / weight_sum).tolist()
            output_format = "dense"
        else:
            # Exact representation sum_e weight_e * outer(q[src_e], q[dst_e]).
            # Reuse each endpoint vector once rather than allocating K squared.
            endpoints = sorted(set(src[selected].tolist()) | set(dst[selected].tolist()))
            positions = {unit: i for i, unit in enumerate(endpoints)}
            factorized = {"unit_indices": endpoints, "type_probabilities": q[endpoints].tolist(),
                          "edges": [{"source_index": positions[int(src[e])], "target_index": positions[int(dst[e])],
                                     "normalized_weight": float(weights[e] / weight_sum)} for e in selected]}
            output_format = "factorized_exact"
    elif source == "provided_hard_labels":
        names = []
    return {"type_names": names, "source": source, "valid_directed_edge_count": len(selected),
            "valid_edge_weight": weight_sum, "frequency": value, "frequency_format": output_format,
            "sparse_pairs": sparse_pairs, "factorized": factorized,
            "interpretation": ("expected ordered type-pair frequency from endpoint probability products (independence approximation); not observed cell contacts"
                               if source == "probability_estimate" else "ordered frequency of supplied hard labels on explicit edges")}


def summarize_spatial(group_ids, *, unit_kind, cell_types=None, type_probabilities=None,
                      type_valid=None, type_names=None, coordinates=None, adjacency=None,
                      region_membership=None):
    """Summarize types, diversity, explicit neighborhoods, and soft regions per group.

    ``unit_kind`` is ``'cell'`` or ``'spot'``. Rows are units; probability
    mass is never called a true cell count. ``type_valid=False`` overrides both
    kinds of type input, and invalid rows may contain arbitrary/NaN values.
    Coordinates, if supplied, are [N,2] and are never used to infer edges.
    Adjacency is directed edge indices [2,E] (the project convention), or a
    nonnegative weighted SciPy sparse [N,N] matrix. Each supplied direction and
    duplicate contributes; self-edges and all cross-group edges are rejected.
    Frequency is normalized over valid directed-edge weight. Small type spaces
    use a dense matrix; larger ones use exact sparse_pairs (hard labels) or an
    exact factorized sum of endpoint outer products (probabilities), as marked
    by frequency_format. Hard-label distribution names are group-observed;
    probability columns retain the caller's vocabulary. Probability-pair
    frequencies use endpoint probability products (an independence
    approximation), not observed contacts.
    Region membership [N,R] contains per-row probabilities; slot indices are
    explicitly local to each group, with no cross-group correspondence assumed.
    Simpson diversity is 1-sum(p**2), Shannon uses natural logarithms.
    """
    if unit_kind not in ("cell", "spot"):
        raise ValueError("unit_kind must be 'cell' or 'spot'")
    ids, groups = _groups(group_ids)
    n = len(ids)
    if coordinates is not None:
        coords = _array(coordinates, "coordinates", dtype=float)
        if coords.shape != (n, 2) or not np.isfinite(coords).all():
            raise ValueError("coordinates must be finite [N,2]")
    soft, hard = _type_inputs(n, cell_types, type_probabilities, type_valid, type_names)
    graph = _edges(adjacency, n, ids)
    regions = None
    if region_membership is not None:
        regions = _array(region_membership, "region_membership", dtype=float)
        if regions.ndim != 2 or regions.shape[0] != n or regions.shape[1] < 1:
            raise ValueError("region_membership must have shape [N,R] with R>0")
        if not np.isfinite(regions).all() or (regions < 0).any() or not np.allclose(regions.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5):
            raise ValueError("region membership rows must be finite, nonnegative and sum to one")
        regions = regions / regions.sum(axis=1, keepdims=True)
    output = []
    for key, indices in groups.items():
        item = {"group_id": key, "unit_kind": unit_kind, "unit_count": len(indices),
                "coordinates_provided": coordinates is not None, "type_summary": None,
                "hard_type_summary": None, "neighborhood": None, "region_occupancy": None}
        if soft is not None:
            item["type_summary"] = _distribution(soft, indices)
            if hard is not None:
                item["hard_type_summary"] = _distribution(hard, indices)
        elif hard is not None:
            item["type_summary"] = _distribution(hard, indices)
        if graph is not None:
            src, dst, weights, grouped = graph
            edge_ix = np.asarray(grouped.get(key, []), dtype=np.int64)
            neighbor = {"directed_edge_count": len(edge_ix), "edge_weight": float(weights[edge_ix].sum()),
                        "type_frequency": None, "hard_type_frequency": None}
            if soft is not None:
                neighbor["type_frequency"] = _neighbor_frequency(soft, src, dst, weights, edge_ix)
                if hard is not None:
                    neighbor["hard_type_frequency"] = _neighbor_frequency(hard, src, dst, weights, edge_ix)
            elif hard is not None:
                neighbor["type_frequency"] = _neighbor_frequency(hard, src, dst, weights, edge_ix)
            item["neighborhood"] = neighbor
        if regions is not None:
            mass = regions[indices].sum(axis=0)
            item["region_occupancy"] = {"local_slot_indices": list(range(regions.shape[1])),
                "membership_mass": mass.tolist(), "proportions": (mass / len(indices)).tolist(),
                "interpretation": "soft memberships of units; slot identities are local to this group and not aligned across groups"}
        output.append(item)
    return {"unit_kind": unit_kind, "groups": output,
            "adjacency_provided": adjacency is not None,
            "notes": "No cell tracking, birth/death, cross-group region matching, or inferred adjacency."}


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def plot_virtual_tissue(*, output_dir, unit_kind, group_ids, coordinates_before=None,
                        coordinates_after=None, before=None, after=None, feature_ids=None,
                        mask_before=None, mask_after=None, cell_types_before=None,
                        cell_types_after=None, gene_sets=None, selected_features=(),
                        selected_pathways=(), uncertainty_before=None, uncertainty_after=None,
                        source_label=None):
    """Render research-only spatial scatter plots and a strict JSON manifest.

    ``group_ids`` may be a single [N] vector used for both supplied stages, or
    {'before': [N0], 'after': [N1]} for different collections. This does not
    imply row pairing. Coordinates must be supplied separately for each stage:
    absent after-coordinates are never inherited from before. Each figure is
    marked PREDICTED, unit kind, RESEARCH USE ONLY, NOT CLINICAL, and NOT H&E.
    The optional source_label explicitly records the caller's provenance claim;
    absent a label, the input source is marked unspecified, not guessed. These
    are point plots, not generated histology. Each group is rendered separately.

    The final directory must not exist and its parent must exist; it is created
    exclusively. Every file is opened exclusively as well. ``selected_features``
    and ``selected_pathways`` must refer to explicit caller-supplied inputs.
    Missing feature/pathway values appear as unmeasured markers, never zeros.
    Returns output paths and stage metadata; manifest.json uses JSON null for
    unavailable/nonfinite results and rejects NaN/Infinity literals.
    """
    if unit_kind not in ("cell", "spot"):
        raise ValueError("unit_kind must be 'cell' or 'spot'")
    if source_label is None:
        source_label = "INPUT SOURCE UNSPECIFIED"
    if not isinstance(source_label, str) or not source_label.strip() or len(source_label) > 160 or "\n" in source_label or "\r" in source_label:
        raise ValueError("source_label must be a nonempty, single-line string of at most 160 characters")
    if isinstance(group_ids, Mapping):
        if any(k not in ("before", "after") for k in group_ids):
            raise ValueError("group_ids mapping keys must be before and/or after")
        group_map = dict(group_ids)
    else:
        group_map = {"before": group_ids, "after": group_ids}
    if isinstance(selected_features, (str, bytes)) or isinstance(selected_pathways, (str, bytes)):
        raise ValueError("selections must be iterables of identifiers, not strings")
    try:
        selected_features = [_scalar(value, "selected_features") for value in selected_features]
        selected_pathways = [_scalar(value, "selected_pathways") for value in selected_pathways]
    except TypeError as exc:
        raise ValueError("selections must be iterables") from exc
    if len(set(selected_features)) != len(selected_features) or len(set(selected_pathways)) != len(selected_pathways):
        raise ValueError("selected feature and pathway names must be unique")
    if any(not isinstance(k, str) for k in selected_pathways):
        raise ValueError("selected pathway names must be strings")
    inputs = {"before": (coordinates_before, before, mask_before, cell_types_before, uncertainty_before),
              "after": (coordinates_after, after, mask_after, cell_types_after, uncertainty_after)}
    if coordinates_before is None and coordinates_after is None:
        raise ValueError("at least one stage needs explicitly supplied coordinates; no coordinates are inferred")
    if any(item[1] is not None for item in inputs.values()) and feature_ids is None:
        raise ValueError("feature_ids are required with expression matrices")
    if (selected_features or selected_pathways) and feature_ids is None:
        raise ValueError("feature_ids are required for feature or pathway selection")
    if selected_pathways and gene_sets is None:
        raise ValueError("selected pathways require caller-supplied gene_sets")
    features, sets = _feature_sets(feature_ids, gene_sets if gene_sets is not None else {}) if feature_ids is not None else ([], {})
    lookup = {value: i for i, value in enumerate(features)}
    if any(value not in lookup for value in selected_features):
        raise ValueError("selected feature not found in feature_ids")
    if any(value not in sets for value in selected_pathways):
        raise ValueError("selected pathway not found in gene_sets")
    stages = {}
    for stage, (coords_in, matrix, mask, labels, uncertainty) in inputs.items():
        if all(x is None for x in (coords_in, matrix, mask, labels, uncertainty)):
            continue
        if stage not in group_map:
            raise ValueError(f"group_ids missing {stage} collection")
        ids, groups = _groups(group_map[stage])
        n = len(ids)
        coords = None
        if coords_in is not None:
            coords = _array(coords_in, f"coordinates_{stage}", dtype=float)
            if coords.shape != (n, 2) or not np.isfinite(coords).all():
                raise ValueError(f"coordinates_{stage} must be finite [N,2]")
        x = measured = None
        if matrix is not None:
            x, measured = _matrix_and_mask(matrix, mask, len(features), stage)
            if x.shape[0] != n:
                raise ValueError(f"{stage} matrix and group_ids have different lengths")
        elif mask is not None:
            raise ValueError(f"mask_{stage} requires a {stage} matrix")
        if labels is not None:
            labels = _array(labels, f"cell_types_{stage}", dtype=object)
            if labels.shape != (n,):
                raise ValueError(f"cell_types_{stage} must have shape [N]")
            for label in labels:
                if not _missing_label(label):
                    _scalar(label, f"cell_types_{stage}")
        if uncertainty is not None:
            uncertainty = _array(uncertainty, f"uncertainty_{stage}", dtype=float)
            if uncertainty.shape != (n,) or np.isinf(uncertainty).any():
                raise ValueError(f"uncertainty_{stage} must have shape [N] and no infinities")
        chosen_sets = {name: sets[name][0] for name in selected_pathways}
        scores = score_pathways(x, features, chosen_sets, measured) if x is not None and selected_pathways else {}
        stages[stage] = {"ids": ids, "groups": groups, "coordinates": coords, "x": x,
                         "mask": measured, "labels": labels, "uncertainty": uncertainty, "scores": scores}
    # Validation precedes the exclusive directory create. No parent or existing
    # output is modified; a racing second caller receives FileExistsError.
    target = Path(output_dir)
    target.mkdir(parents=False, exist_ok=False)
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    manifest = {"schema_version": 1, "label": "PREDICTED", "unit_kind": unit_kind, "source_label": source_label,
                "purpose": "RESEARCH USE ONLY; NOT CLINICAL; point-based spatial abstraction, NOT H&E; input provenance is not inferred",
                "tracking": "No unit pairing or cell birth/death inferred",
                "coordinate_policy": "Coordinates supplied independently per stage; no after-coordinate reuse",
                "stages": {}, "files": []}

    def draw(filename, stage, group_number, key, indices, metric, values=None, valid=None, categories=None):
        coords = stages[stage]["coordinates"][indices]
        fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
        try:
            if categories is not None:
                vals = categories[indices]
                cat_positions = {}
                missing_positions = []
                for position, val in enumerate(vals):
                    if _missing_label(val):
                        missing_positions.append(position)
                    else:
                        cat_positions.setdefault(_scalar(val, "cell type"), []).append(position)
                for cat, positions in cat_positions.items():
                    ax.scatter(coords[positions, 0], coords[positions, 1], s=20, label=str(cat))
                if missing_positions:
                    ax.scatter(coords[missing_positions, 0], coords[missing_positions, 1], s=20, marker="x", label="type unavailable")
                if cat_positions or missing_positions:
                    ax.legend(title="Supplied type", loc="best", fontsize="small")
            elif values is None:
                ax.scatter(coords[:, 0], coords[:, 1], s=20)
            else:
                local_values = values[indices]
                local_valid = valid[indices]
                if (~local_valid).any():
                    ax.scatter(coords[~local_valid, 0], coords[~local_valid, 1], s=25, marker="x", label="unavailable")
                    ax.legend(loc="best", fontsize="small")
                if local_valid.any():
                    scatter = ax.scatter(coords[local_valid, 0], coords[local_valid, 1], c=local_values[local_valid], s=20)
                    fig.colorbar(scatter, ax=ax, label=metric)
            ax.set_title(f"PREDICTED | {stage.upper()} | unit={unit_kind.upper()}\nRESEARCH USE ONLY | NOT CLINICAL | NOT H&E\n{source_label}\n{metric} | group {key}")
            ax.set_xlabel("Provided coordinate 1")
            ax.set_ylabel("Provided coordinate 2")
            ax.set_aspect("equal", adjustable="datalim")
            with (target / filename).open("xb") as handle:
                fig.savefig(handle, format="png", dpi=120)
        finally:
            plt.close(fig)
        record = {"path": filename, "stage": stage, "group_id": key, "group_index": group_number, "metric": metric,
                  "label": "PREDICTED", "unit_kind": unit_kind, "source_label": source_label,
                  "use": "RESEARCH USE ONLY; NOT CLINICAL; NOT H&E"}
        manifest["files"].append(record)
        return record

    for stage, data in stages.items():
        stage_info = {"unit_count": len(data["ids"]), "coordinates_provided": data["coordinates"] is not None,
                      "expression_provided": data["x"] is not None,
                      "groups": [{"group_id": key, "unit_count": len(ix)} for key, ix in data["groups"].items()],
                      "pathways": _json_safe(data["scores"]), "files": []}
        manifest["stages"][stage] = stage_info
        if data["coordinates"] is None:
            stage_info["plot_status"] = "skipped: this stage has no coordinates; no coordinates were inferred"
            continue
        stage_info["plot_status"] = "plotted with supplied coordinates"
        for group_number, (key, indices) in enumerate(data["groups"].items()):
            prefix = f"{stage}_group_{group_number:04d}"
            stage_info["files"].append(draw(f"{prefix}_units.png", stage, group_number, key, indices,
                                            "supplied units", categories=data["labels"]))
            if data["x"] is not None:
                for j, feature in enumerate(selected_features):
                    col = lookup[feature]
                    stage_info["files"].append(draw(f"{prefix}_feature_{j:04d}.png", stage, group_number, key, indices,
                        f"feature {feature}", values=data["x"][:, col], valid=data["mask"][:, col]))
                for j, pathway in enumerate(selected_pathways):
                    score = data["scores"][pathway]["scores"]
                    stage_info["files"].append(draw(f"{prefix}_pathway_{j:04d}.png", stage, group_number, key, indices,
                        f"pathway {pathway} (mean)", values=score, valid=np.isfinite(score)))
            if data["uncertainty"] is not None:
                values = data["uncertainty"]
                stage_info["files"].append(draw(f"{prefix}_uncertainty.png", stage, group_number, key, indices,
                    "supplied uncertainty", values=values, valid=np.isfinite(values)))
    with (target / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(_json_safe(manifest), handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    return {"output_dir": str(target), "manifest": str(target / "manifest.json"),
            "files": [str(target / record["path"]) for record in manifest["files"]],
            "stages": _json_safe(manifest["stages"])}
