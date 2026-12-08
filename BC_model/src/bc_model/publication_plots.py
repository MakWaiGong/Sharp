"""Conservative, provenance-explicit research figures from exported artifacts.

No checkpoint, raw data, outcome labels, or external resources are opened.
Figures are descriptive and are not clinical or causal evidence. The output
folder must not already exist. A failure after creation can leave partial output.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import stat
import textwrap
import zipfile
from pathlib import Path

import numpy as np

NOTICE = ('RESEARCH ONLY | NOT CLINICAL | not a measured treatment effect; '
          'declared sources/identities are not independently verified')
EDGE = ('FOV edges and tissue holes are not corrected; proximity is a proxy, '
        'not observed contact. Exported group IDs may be defaulted, not verified FOVs.')
MEAN_TASKS = {'block:expression_mean', 'block:paired_expression_nll'}
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_NPZ_BYTES = 256 * 1024 * 1024
MAX_NPZ_MEMBERS = 64
ROWS_PER_PAGE = 10
MAX_PAGES_PER_CHART = 100
METRICS = {
    'neighborhood_enrichment': ('Tumor-neighbor CD8 enrichment', 'ratio (unitless)'),
    'tumor_nest_proximity_um': ('Effector to tumor nest, median', 'distance (µm)'),
    'immune_exclusion_distance_um': ('CD8 to tumor boundary, median', 'distance (µm)'),
    'core_stroma_density_ratio': ('Core / stroma immune density', 'ratio (unitless)'),
    'state_weighted_enrichment': ('State-weighted CD8 enrichment', 'ratio (unitless)'),
    'effective_neighbor_frequency': ('Effective neighbor frequency', 'fraction (unitless)'),
}
STYLES = {
    'clean': {'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False},
    'compact': {'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False},
    'presentation': {'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False},
}


def _number(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        v = float(v)
        if math.isfinite(v):
            return v
    return None


def _open_bounded(path, limit):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('input must be a bounded regular file: ' + str(path))
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def _read_bounded(path, limit):
    with _open_bounded(path, limit) as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('input exceeds size limit: ' + str(path))
    return raw


def _sha(path):
    limit = MAX_NPZ_BYTES if Path(path).suffix == '.npz' else MAX_JSON_BYTES
    h, size = hashlib.sha256(), 0
    with _open_bounded(path, limit) as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            size += len(chunk)
            if size > limit:
                raise ValueError('input exceeds size limit: ' + str(path))
            h.update(chunk)
    return h.hexdigest()


def _json_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('nonfinite JSON number')
    return result


def _evaluation_top_level(text, decoder, fields=None):
    """Decode only aggregate fields, skipping the by_dataset patient records."""
    legacy = fields is None
    if fields is None:
        fields = {'notice', 'split', 'validation_status', 'source_hashes', 'response', 'survival'}
    result, seen = {}, set()
    i, size = 0, len(text)
    def whitespace(pos):
        while pos < size and text[pos] in ' \t\r\n':
            pos += 1
        return pos
    i = whitespace(i)
    if i >= size or text[i] != '{':
        raise ValueError('evaluation must be a JSON object')
    i += 1
    while True:
        i = whitespace(i)
        if i >= size:
            raise ValueError('unterminated evaluation object')
        if text[i] == '}':
            i = whitespace(i + 1)
            if i != size:
                raise ValueError('trailing content in evaluation JSON')
            return result
        key, i = decoder.raw_decode(text, i)
        if not isinstance(key, str) or key in seen:
            raise ValueError('invalid or duplicate evaluation key')
        seen.add(key)
        i = whitespace(i)
        if i >= size or text[i] != ':':
            raise ValueError('invalid evaluation JSON separator')
        i = whitespace(i + 1)
        if key in fields and legacy and key in ('response', 'survival') and (i >= size or text[i] != '{'):
            raise ValueError('invalid evaluation aggregate')
        if key in fields and legacy and key in ('response', 'survival'):
            start = i
            depth, quoted, escaped = 0, False, False
            while i < size:
                c = text[i]
                if quoted:
                    if escaped:
                        escaped = False
                    elif c == '\\':
                        escaped = True
                    elif c == '"':
                        quoted = False
                elif c == '"':
                    quoted = True
                elif c in '[{':
                    depth += 1
                elif c in ']}':
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            if depth or quoted:
                raise ValueError('invalid evaluation aggregate')
            result[key] = decoder.decode(_redact_patient_values(text[start:i]))
        elif key in fields:
            result[key], i = decoder.raw_decode(text, i)
        else:
            # Lexically skip values without decoding patient outcome fields.
            start = i
            depth, quoted, escaped = 0, False, False
            while i < size:
                c = text[i]
                if quoted:
                    if escaped:
                        escaped = False
                    elif c == '\\':
                        escaped = True
                    elif c == '"':
                        quoted = False
                elif c == '"':
                    quoted = True
                elif c in '[{':
                    depth += 1
                elif c in ']}':
                    if depth == 0:
                        break
                    depth -= 1
                elif c == ',' and depth == 0:
                    break
                i += 1
            if i == start or quoted or depth:
                raise ValueError('invalid skipped evaluation JSON value')
        i = whitespace(i)
        if i < size and text[i] == ',':
            i = whitespace(i + 1)
            if i >= size or text[i] == '}':
                raise ValueError('invalid trailing comma in evaluation JSON')
            continue
        if i >= size or text[i] != '}':
            raise ValueError('invalid evaluation JSON delimiter')


def _redact_patient_values(text):
    """Lexically replace patient-valued JSON members before any value decoding."""
    out = []
    size = len(text)
    i = 0
    while i < size:
        if text[i] != '"':
            out.append(text[i])
            i += 1
            continue
        start = i
        i += 1
        escaped = False
        while i < size:
            c = text[i]
            i += 1
            if escaped:
                escaped = False
            elif c == '\\':
                escaped = True
            elif c == '"':
                break
        else:
            raise ValueError('unterminated JSON string')
        token = text[start:i]
        j = i
        while j < size and text[j] in ' \t\r\n':
            j += 1
        if j >= size or text[j] != ':' or json.loads(token) != 'patients':
            out.append(token)
            continue
        out.append(text[start:j + 1])
        i = j + 1
        while i < size and text[i] in ' \t\r\n':
            i += 1
        start = i
        depth, quoted, escaped = 0, False, False
        while i < size:
            c = text[i]
            if quoted:
                if escaped:
                    escaped = False
                elif c == '\\':
                    escaped = True
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c in '[{':
                depth += 1
            elif c in ']}':
                if depth == 0:
                    break
                depth -= 1
            elif c == ',' and depth == 0:
                break
            i += 1
        if i == start or quoted or depth:
            raise ValueError('invalid patients JSON value')
        out.append('null')
    return ''.join(out)


def _read_json(path, *, evaluation=False):
    # Never decode by_dataset/samples, which may contain individual labels.
    def pairs(items):
        ignored = {'patients', 'response_label', 'survival_label', 'selected_payloads'} if evaluation else set()
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            if key not in ignored:
                result[key] = value
        return result
    def bad_constant(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    raw = _read_bounded(path, MAX_JSON_BYTES)
    decoder = json.JSONDecoder(object_pairs_hook=pairs, parse_constant=bad_constant, parse_float=_json_float)
    text = raw.decode('utf-8')
    result = _evaluation_top_level(text, decoder) if evaluation else decoder.decode(text)
    if not isinstance(result, dict):
        raise ValueError(str(path) + ': expected JSON object')
    return result


def _artifact(root, name, kind, ext):
    match = re.fullmatch(rf'{kind}_([0-9]{{4,8}})\.{ext}', name) if isinstance(name, str) else None
    if not match or name != f'{kind}_{int(match.group(1)):04d}.{ext}':
        raise ValueError('invalid exported artifact filename: ' + str(name))
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError('missing or symlinked exported artifact: ' + str(path))
    return path


def _options(formats, dpi, style):
    if isinstance(formats, str):
        formats = formats.split(',')
    formats = tuple(str(x).lower().strip() for x in formats)
    if not formats or len(set(formats)) != len(formats) or any(x not in ('png', 'pdf', 'svg') for x in formats):
        raise ValueError('formats must be a nonempty selection of png, pdf, svg without duplicates')
    if type(dpi) is not int or not 72 <= dpi <= 1200:
        raise ValueError('dpi must be an integer between 72 and 1200')
    if style not in STYLES:
        raise ValueError('style must be clean, compact, or presentation')
    return formats


def _target(root, output_dir):
    target = Path(output_dir).expanduser().absolute() if output_dir is not None else root / 'publication_figures'
    if not target.parent.is_dir():
        raise FileNotFoundError('output parent must already exist: ' + str(target.parent))
    if target.exists() or target.is_symlink():
        raise FileExistsError('refusing existing output path: ' + str(target))
    target.mkdir()
    return target


def _manifest(kind, root, output, formats, dpi, style, synthetic):
    return {'schema_version': 1, 'kind': kind, 'input_directory': str(root),
            'output_directory': str(output), 'formats': list(formats), 'dpi': dpi,
            'style': style, 'notice': NOTICE, 'limitations': EDGE,
            'synthetic': bool(synthetic), 'sources': {}, 'figures': [], 'skipped': []}


def _source(manifest, path):
    manifest['sources'][str(path)] = _sha(path)


def _skip(manifest, kind, reason, **meta):
    manifest['skipped'].append({'kind': kind, 'reason': str(reason), **meta})


def _save(fig, out, manifest, name, formats, dpi, **metadata):
    paths = []
    try:
        problem = getattr(fig, '_publication_layout_error', None)
        if problem:
            _skip(manifest, 'figure_layout', problem, figure_id=name, figure_metadata=metadata)
            return
        for extension in formats:
            path = out / (name + '.' + extension)
            with path.open('xb') as handle:
                # Use the explicit figure rectangle: tight bbox would expand for
                # long provenance strings and change physical font proportions.
                fig.savefig(handle, format=extension, dpi=dpi,
                            bbox_inches=fig.bbox_inches, pad_inches=0)
            paths.append(path.name)
        manifest['figures'].append({'id': name, 'files': paths, **metadata})
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


def _wrapped(text, width):
    """Wrap, including long identifiers, without dropping the source characters."""
    wrapper = textwrap.TextWrapper(width=width, replace_whitespace=False,
                                   drop_whitespace=False, break_long_words=True,
                                   break_on_hyphens=False)
    return '\n'.join(part for line in str(text).split('\n')
                     for part in (wrapper.wrap(line) or ['']))


def _footer(fig, lines, synthetic=False):
    """Reserve physical space for wrapped notes, titles and FOV evidence."""
    from matplotlib.ticker import FixedLocator

    prefix = 'SYNTHETIC | ' if synthetic else ''
    text = prefix + NOTICE + '\n' + '\n'.join(str(line) for line in lines)
    width, initial_height = fig.get_size_inches()
    columns = max(25, min(75, int((width - .3) * 72 / (6.4 * 1.10))))
    text = _wrapped(text, columns)
    ax = fig.axes[0]
    ax.set_title(_wrapped(ax.get_title(), 34))
    labels = ax.get_yticklabels()
    fixed = isinstance(ax.yaxis.get_major_locator(), FixedLocator)
    if fixed and labels:
        label_size = labels[0].get_fontsize()
        ax.set_yticklabels([_wrapped(item.get_text(), 24) for item in labels], fontsize=label_size)
        labels = ax.get_yticklabels()
    max_lines = max((item.get_text().count('\n') + 1 for item in labels), default=1) if fixed else 1
    label_size = max((item.get_fontsize() for item in labels), default=8)
    label_height = max_lines * label_size * 1.35 / 72
    row_height = len(labels) * (label_height + .08) if fixed else 0
    note_height = (text.count('\n') + 1) * 6.4 * 1.35 / 72
    title_height = (ax.get_title().count('\n') + 1) * ax.title.get_fontsize() * 1.35 / 72
    bottom = .12 + note_height + max(.55, label_height / 2 + .25)
    top = .2 + title_height
    plot_height = max(2.2, initial_height * .58, row_height)
    height = max(initial_height, bottom + plot_height + top)
    # Extremely long descriptions cannot be displayed legibly in a bounded
    # figure. Skip instead of clipping, silently truncating or allocating a huge
    # bitmap; the manifest retains the explicit reason and source files.
    if height > 30:
        fig._publication_layout_error = 'Text or FOV evidence exceeds the 30-inch layout limit; no content was truncated.'
        return
    fig.set_size_inches(width, height, forward=True)
    fig.subplots_adjust(bottom=bottom / height, top=1 - top / height, left=.18, right=.91)
    footer = fig.text(.02, .08 / height, text, fontsize=6.4, ha='left', va='bottom')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_width = max((item.get_window_extent(renderer).width / fig.dpi for item in labels
                      if item.get_visible() and item.get_text()), default=0)
    left = max(.18 * width, tick_width + .50)
    if left > .55 * width:
        fig._publication_layout_error = 'Wrapped FOV labels do not fit the fixed-width canvas without clipping.'
        return
    fig.subplots_adjust(left=left / width)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = fig.get_tightbbox(renderer)
    if bbox.x0 < -.01 or bbox.y0 < -.01 or bbox.x1 > width + .01 or bbox.y1 > height + .01:
        fig._publication_layout_error = 'Figure text does not fit the fixed canvas without clipping.'
        return
    labels = ax.get_yticklabels()
    visible_labels = [item.get_window_extent(renderer) for item in labels
                      if item.get_visible() and item.get_text()]
    if fixed and any(a.overlaps(b) for i, a in enumerate(visible_labels) for b in visible_labels[i + 1:]):
        fig._publication_layout_error = 'FOV labels would overlap; figure skipped without truncating evidence.'
        return
    footer_top = footer.get_window_extent(renderer).y1
    lower_items = visible_labels + ([ax.xaxis.label.get_window_extent(renderer)] if ax.xaxis.label.get_text() else [])
    if lower_items and footer_top > min(item.y0 for item in lower_items):
        fig._publication_layout_error = 'Footer would overlap plot labels; figure skipped without truncation.'


def _bool_mask(arr, shape, key):
    if key not in arr:
        raise ValueError('missing ' + key)
    mask = np.asarray(arr[key])
    if mask.dtype.kind != 'b':
        raise ValueError(key + ' must be boolean')
    if mask.shape == (shape[1],):
        mask = np.broadcast_to(mask, shape)
    if mask.shape != shape:
        raise ValueError(key + ' shape mismatch')
    return mask


def _preflight_npz(raw):
    # Same resource limits and NPY-header checks as the evaluation reader.
    if len(raw) > MAX_NPZ_BYTES:
        raise ValueError('prediction NPZ exceeds size limit')
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            names = [item.filename for item in entries]
            if (not entries or len(entries) > MAX_NPZ_MEMBERS or len(names) != len(set(names))
                    or sum(item.file_size for item in entries) > MAX_NPZ_BYTES):
                raise ValueError('prediction NPZ has duplicate, too many or oversized members')
            for info in entries:
                if re.fullmatch(r'[A-Za-z0-9_]+\.npy', info.filename) is None:
                    raise ValueError('invalid prediction NPZ member name')
                with archive.open(info) as member:
                    version = np.lib.format.read_magic(member)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(member, max_header_size=10000)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(member, max_header_size=10000)
                    else:
                        raise ValueError('unsupported NPY version')
                    dtype = np.dtype(dtype)
                    if (dtype.hasobject or dtype.kind not in 'bfiuU' or len(shape) > 2
                            or any(type(n) is not int or n <= 0 or n > 100_000 for n in shape)
                            or math.prod(shape) > 16_000_000
                            or (dtype.kind == 'U' and dtype.itemsize > 4 * 1024)
                            or info.file_size - member.tell() != math.prod(shape) * dtype.itemsize):
                        raise ValueError('unsafe or malformed prediction NPY member')
    except (zipfile.BadZipFile, EOFError, OSError, UnicodeError, RuntimeError, OverflowError) as exc:
        raise ValueError('invalid prediction NPZ') from exc


def _sample_arrays(path, unit):
    allowed = ('baseline_expression', 'predicted_expression', 'feature_mask',
               'predicted_expression_mask', 'feature_keys', 'group_ids', 'unit_mask',
               'baseline_coordinates', 'predicted_coordinates', 'spatial_unit')
    raw = _read_bounded(path, MAX_NPZ_BYTES)
    _preflight_npz(raw)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        arr = {k: archive[k] for k in allowed if k in archive.files}
    if str(np.asarray(arr.get('spatial_unit')).item()) != unit or unit not in ('cell', 'spot'):
        raise ValueError('spatial unit missing or inconsistent between JSON and NPZ')
    features = np.asarray(arr.get('feature_keys'))
    x = np.asarray(arr.get('baseline_expression'))
    if features.ndim != 1 or features.dtype.kind not in 'US' or len(set(features.tolist())) != len(features):
        raise ValueError('feature_keys must be unique strings')
    if x.ndim != 2 or x.shape[1] != len(features) or x.dtype.kind not in 'iuf':
        raise ValueError('baseline_expression shape/type mismatch')
    mask = _bool_mask(arr, x.shape, 'feature_mask')
    groups = np.asarray(arr.get('group_ids'))
    units = np.asarray(arr.get('unit_mask'))
    if groups.shape != (len(x),) or groups.dtype.kind not in 'iu' or units.shape != (len(x),) or units.dtype.kind != 'b':
        raise ValueError('group_ids or unit_mask shape/type mismatch')
    if not np.isfinite(x[mask & units[:, None]]).all():
        raise ValueError('measured baseline expression is nonfinite')
    return arr, features.tolist(), x, mask & units[:, None], groups, units


def _coordinates(arr, key, n):
    if key not in arr:
        return None
    coords = np.asarray(arr[key])
    if coords.shape != (n, 2) or coords.dtype.kind not in 'iuf' or not np.isfinite(coords).all():
        return None
    return coords


def _program_values(x, mask, features, entry):
    """Reapply report's inclusive, per-unit feature coverage; fail closed."""
    if not isinstance(entry, dict) or entry.get('status') not in ('available', 'partial'):
        return None
    members = entry.get('gene_set_feature_ids')
    cutoff = _number(entry.get('min_gene_coverage'))
    if (not isinstance(members, list) or not members or any(not isinstance(k, str) for k in members)
            or len(set(members)) != len(members) or entry.get('gene_set_size') != len(members)
            or cutoff is None or not 0 <= cutoff <= 1):
        return None
    lookup = {key: i for i, key in enumerate(features)}
    indices = [lookup[k] for k in members if k in lookup]
    if not indices:
        return None
    measured = mask[:, indices]
    counts = measured.sum(axis=1)
    available = (counts > 0) & (counts / len(members) >= cutoff)
    values = np.zeros(len(x), dtype=float)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        np.divide(np.where(measured, x[:, indices], 0.0).sum(axis=1), counts,
                  out=values, where=counts > 0)
    available &= np.isfinite(values)
    return values, available, cutoff, members


def _map_figure(out, manifest, name, formats, dpi, *, coords, values, valid, group, n_units,
                unit, label, stage, basis, value_unit, vmin, vmax, scale, source_files,
                sample_id, patient_id, coordinate_unit, coverage=None, selection_basis=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.7, 6.0))
    valid = np.asarray(valid, dtype=bool)
    missing = ~valid
    if missing.any():
        ax.scatter(coords[missing, 0], coords[missing, 1], marker='x', s=18,
                   color='0.65', linewidths=0.7, label='unavailable')
        ax.legend(loc='best', fontsize=7, frameon=False)
    points = ax.scatter(coords[valid, 0], coords[valid, 1], c=values[valid], s=20 if unit == 'spot' else 12,
                        marker='s' if unit == 'spot' else 'o', cmap='viridis', vmin=vmin, vmax=vmax,
                        linewidths=0)
    fig.colorbar(points, ax=ax, label=value_unit, shrink=0.84)
    ax.set_title(f'{label}\n{stage} | exported group/FOV {group} | {unit}s {int(valid.sum())}/{n_units}')
    ax.set_xlabel('Coordinate 1 (' + coordinate_unit + ')')
    ax.set_ylabel('Coordinate 2 (' + coordinate_unit + ')')
    ax.set_aspect('equal', adjustable='datalim')
    _footer(fig, [f'Sample {sample_id}; patient {patient_id}; {basis}.',
                  f'{scale} {EDGE}',
                  'Expression scale is caller-supplied; program units can use different feature subsets.',
                  'Mean-supervision/feature coverage is aggregate evidence, not validated unit activity or accuracy.'], manifest['synthetic'])
    meta = {'kind': 'spatial_' + label.split(':', 1)[0].lower(), 'stage': stage,
            'patient_id': patient_id, 'sample_id': sample_id, 'fov_group_id': int(group),
            'n_units': int(n_units), 'n_available_units': int(valid.sum()), 'unit_kind': unit,
            'units': value_unit, 'coordinate_unit': coordinate_unit, 'coordinate_basis': basis,
            'color_range': [float(vmin), float(vmax)], 'color_scale_policy': scale,
            'feature_or_program': label, 'coverage_threshold': coverage,
            'selection_basis': selection_basis, 'source_files': source_files, 'limitations': EDGE}
    _save(fig, out, manifest, name, formats, dpi, **meta)


def _spatial_maps(out, manifest, detail, patient, arr, features, x, mask, groups, units,
                  sample_index, formats, dpi, max_features, max_gene_sets, source_files):
    unit = detail.get('spatial_unit')
    coords = _coordinates(arr, 'baseline_coordinates', len(x))
    if coords is None:
        _skip(manifest, 'spatial_maps', 'Baseline coordinates missing or invalid.', sample_id=detail.get('sample_id'))
        return
    availability = detail.get('availability') if isinstance(detail.get('availability'), dict) else {}
    tasks = patient.get('eligible_tasks_for_condition')
    mean_ok = isinstance(tasks, list) and bool(MEAN_TASKS.intersection(tasks))
    after = after_mask = after_coords = None
    if mean_ok and availability.get('predicted_expression') is True:
        try:
            after = np.asarray(arr['predicted_expression'])
            if after.shape != x.shape or after.dtype.kind not in 'iuf':
                raise ValueError('predicted expression shape/type mismatch')
            after_mask = _bool_mask(arr, x.shape, 'predicted_expression_mask') & mask
            if not np.isfinite(after[after_mask]).all():
                raise ValueError('nonfinite supervised prediction')
            if availability.get('predicted_geometry') is True and isinstance(tasks, list) and 'block:geometry_mean' in tasks:
                after_coords = _coordinates(arr, 'predicted_coordinates', len(x))
                after_basis = 'supervised position proposal; not measured, tracked or independently validated'
            elif availability.get('predicted_geometry') in (True, False):
                after_coords = coords
                after_basis = 'fixed baseline coordinates; NOT predicted geometry'
                if availability.get('predicted_geometry') is True:
                    _skip(manifest, 'predicted_geometry', 'Geometry-mean supervision is not explicitly established; ignoring the geometry proposal and using fixed baseline coordinates.', sample_id=detail.get('sample_id'))
            else:
                after_coords = None
                after_basis = 'unknown coordinate provenance'
            if after_coords is None:
                raise ValueError('predicted coordinate basis unavailable or invalid')
        except (KeyError, ValueError) as exc:
            after = after_mask = after_coords = None
            _skip(manifest, 'predicted_expression_maps', str(exc), sample_id=detail.get('sample_id'))
    else:
        _skip(manifest, 'predicted_expression_maps', 'No explicit condition-specific expression mean or paired-expression supervision; variance-only is insufficient.', sample_id=detail.get('sample_id'))
    analysis = detail.get('analysis') if isinstance(detail.get('analysis'), dict) else {}
    rem = analysis.get('remodeling') if isinstance(analysis.get('remodeling'), dict) else {}
    functional = rem.get('functional') if isinstance(rem.get('functional'), dict) else {}
    before_entry = functional.get('before') if isinstance(functional.get('before'), dict) else {}
    after_entry = functional.get('after') if isinstance(functional.get('after'), dict) else {}
    before_sets = (before_entry.get('gene_sets') if before_entry.get('status') in ('available', 'partial')
                   and isinstance(before_entry.get('gene_sets'), dict) else {})
    after_sets = (after_entry.get('gene_sets') if after_entry.get('status') in ('available', 'partial')
                  and isinstance(after_entry.get('gene_sets'), dict) else {})
    spatial = rem.get('spatial') if isinstance(rem.get('spatial'), dict) else {}
    spatial_before = spatial.get('before') if isinstance(spatial.get('before'), dict) else {}
    coordinate_unit = 'µm (caller declared)' if spatial_before.get('coordinate_basis') == 'baseline, declared micrometres' else 'source unit unspecified'
    if not before_sets:
        _skip(manifest, 'spatial_programs', 'No remodeling gene-set membership and coverage threshold are exported.', sample_id=detail.get('sample_id'))
    requested = detail.get('selected_features')
    selected = []
    if requested is None or requested == []:
        selection_basis = 'first measured features in exported NPZ order (no explicit selection)'
        selected = [i for i in range(len(features)) if mask[:, i].any()][:max_features]
    else:
        selection_basis = 'sample report selected_features order, filtered by measurement and max_features'
        if not isinstance(requested, list):
            _skip(manifest, 'selected_feature', 'Explicit selected_features must be a list; no fallback applied.',
                  sample_id=detail.get('sample_id'))
        else:
            lookup = {key: i for i, key in enumerate(features)}
            seen = set()
            for key in requested:
                if not isinstance(key, str) or not key.strip() or key in seen:
                    _skip(manifest, 'selected_feature', 'Invalid or duplicate explicit feature.',
                          sample_id=detail.get('sample_id'), feature=key)
                    continue
                seen.add(key)
                idx = lookup.get(key)
                if idx is None:
                    reason = 'Explicit feature absent from exported feature_keys.'
                elif not mask[:, idx].any():
                    reason = 'Explicit feature has no measured units.'
                elif len(selected) >= max_features:
                    reason = 'Explicit feature exceeds max_features.'
                else:
                    selected.append(idx)
                    continue
                _skip(manifest, 'selected_feature', reason, sample_id=detail.get('sample_id'), feature=key)
    manifest.setdefault('feature_selection', []).append({
        'patient_id': detail.get('patient_id'), 'sample_id': detail.get('sample_id'),
        'selection_basis': selection_basis, 'requested_features': requested,
        'selected_features': [features[i] for i in selected], 'max_features': max_features})
    series = []
    for i in selected:
        baseline = (x[:, i], mask[:, i], None)
        predicted = (after[:, i], after_mask[:, i], None) if after is not None else None
        series.append(('feature', features[i], baseline, predicted))
    if not selected:
        reason = 'Feature maps disabled by max_features=0.' if max_features == 0 else 'No measured selected feature.'
        _skip(manifest, 'spatial_features', reason, sample_id=detail.get('sample_id'))
    for program in sorted(before_sets)[:max_gene_sets]:
        b = _program_values(x, mask, features, before_sets[program])
        a = _program_values(after, after_mask, features, after_sets.get(program)) if after is not None else None
        if b is None or not b[1].any():
            _skip(manifest, 'spatial_program_before', 'Report gate, membership, threshold, or valid coverage unavailable.', sample_id=detail.get('sample_id'), program=program)
        if after is not None and (a is None or not a[1].any()):
            _skip(manifest, 'spatial_program_after', 'Report gate, membership, threshold, or supervised coverage unavailable.', sample_id=detail.get('sample_id'), program=program)
        series.append(('program', program, b, a))
    for gi, group in enumerate(sorted(set(groups[units].tolist()))):
        ix = (groups == group) & units
        n = int(ix.sum())
        for si, (kind, label, b, a) in enumerate(series):
            candidates = [(v, m & ix) for item in (b, a) if item is not None for v, m in [(item[0], item[1])]]
            values_for_range = [v[m] for v, m in candidates if m.any()]
            if not values_for_range:
                _skip(manifest, 'spatial_' + kind, 'No available units for this exported group.', sample_id=detail.get('sample_id'), fov_group_id=int(group), feature_or_program=label)
                continue
            merged = np.concatenate(values_for_range)
            vmin, vmax = float(merged.min()), float(merged.max())
            if vmin == vmax:
                padding = max(abs(vmin) * 0.01, 1e-9)
                vmin, vmax = vmin - padding, vmax + padding
            scale = ('Shared before/predicted range within this FOV; stage coverage may differ; not directly comparable.'
                     if len(values_for_range) == 2 else 'Range is individual to this FOV/stage; do not compare color across plots.')
            for stage, item, positions, basis in (
                ('Baseline observed', b, coords, 'caller-declared observed baseline coordinates'),
                ('Predicted expression', a, after_coords, after_basis if after is not None else 'unavailable')):
                if item is None or positions is None:
                    continue
                vals, available = item[0], item[1]
                local_valid = available[ix]
                if not local_valid.any():
                    continue
                stage_tag = 'before' if stage.startswith('Baseline') else 'predicted'
                source_value = 'input expression scale' if kind == 'feature' else 'mean input-scale expression; NOT activity'
                _map_figure(out, manifest, f'sample_{sample_index:04d}_group_{gi:04d}_{kind}_{si:04d}_{stage_tag}',
                            formats, dpi, coords=positions[ix], values=vals[ix], valid=local_valid,
                            group=group, n_units=n, unit=unit, label=kind.title() + ': ' + label,
                            stage=stage, basis=basis, value_unit=source_value, vmin=vmin, vmax=vmax,
                            scale=scale, source_files=source_files, sample_id=detail.get('sample_id'),
                            patient_id=detail.get('patient_id'), coordinate_unit=coordinate_unit,
                            coverage=item[2] if kind == 'program' else None,
                            selection_basis=selection_basis if kind == 'feature' else 'reported gene sets in sorted name order')


def _pages(rows, manifest, kind, **context):
    """Bound figure memory; make any page limit explicit, never silently drop."""
    total = (len(rows) + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    if total > MAX_PAGES_PER_CHART:
        first = MAX_PAGES_PER_CHART * ROWS_PER_PAGE
        _skip(manifest, kind, 'Page limit reached; remaining source rows not plotted.',
              first_skipped_page=MAX_PAGES_PER_CHART + 1, last_skipped_page=total,
              skipped_rows=len(rows) - first, total_rows=len(rows), **context)
    for page in range(min(total, MAX_PAGES_PER_CHART)):
        yield page + 1, total, rows[page * ROWS_PER_PAGE:(page + 1) * ROWS_PER_PAGE]


def _group_metric_figure(out, manifest, name, formats, dpi, rows, label, unit, detail, source_files, metric,
                         *, page=1, total_pages=1, total_rows=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, max(4.6, 2.6 + 0.48 * len(rows))))
    ys = np.arange(len(rows))
    ax.scatter([r['value'] for r in rows], ys, s=34)
    ax.set_yticks(ys)
    ax.set_yticklabels([r['label'] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(unit)
    ax.set_title(label + ' | baseline only' + (f' | page {page}/{total_pages}' if total_pages > 1 else ''))
    ax.grid(axis='x', alpha=.2)
    _footer(fig, [f"Sample {detail.get('sample_id')}; patient {detail.get('patient_id')}; source: sample remodeling report.",
                  'Each dot is one exported FOV summary, not a cell distribution or group comparison.',
                  EDGE], manifest['synthetic'])
    _save(fig, out, manifest, name, formats, dpi, kind='remodeling_metric', metric=metric,
          stage='baseline only', patient_id=detail.get('patient_id'), sample_id=detail.get('sample_id'),
          fov_group_ids=[r['group_id'] for r in rows], n_units=[r['n_units'] for r in rows],
          page=page, total_pages=total_pages, total_rows=len(rows) if total_rows is None else total_rows,
          evidence=[r['evidence'] for r in rows], unit_kind='cell', units=unit,
          coordinate_basis='caller-declared baseline coordinates and annotations',
          source_files=source_files, limitations=EDGE)


def _remodeling(out, manifest, detail, index, formats, dpi, source_files):
    analysis = detail.get('analysis') if isinstance(detail.get('analysis'), dict) else {}
    rem = analysis.get('remodeling') if isinstance(analysis.get('remodeling'), dict) else {}
    spatial = rem.get('spatial') if isinstance(rem.get('spatial'), dict) else {}
    baseline = spatial.get('before') if isinstance(spatial.get('before'), dict) else {}
    groups = baseline.get('groups') if isinstance(baseline.get('groups'), list) else []
    if detail.get('spatial_unit') != 'cell' or baseline.get('status') not in ('available', 'partial'):
        reason = baseline.get('reason', 'No available baseline cell-level remodeling report.')
        _skip(manifest, 'remodeling_spatial', reason, sample_id=detail.get('sample_id'))
        groups = []
    for metric, (label, unit) in METRICS.items():
        rows = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            m = group.get(metric)
            value = _number(m.get('value')) if isinstance(m, dict) and m.get('status') == 'available' else None
            if value is None:
                _skip(manifest, 'remodeling_' + metric, m.get('reason', 'Unavailable metric.') if isinstance(m, dict) else 'Metric absent.', sample_id=detail.get('sample_id'), fov_group_id=group.get('group_id'))
                continue
            n = group.get('n_units')
            if type(n) is not int or n < 1 or type(group.get('group_id')) is not int:
                _skip(manifest, 'remodeling_' + metric, 'Missing FOV identifier or unit count.', sample_id=detail.get('sample_id'))
                continue
            evidence_keys = ('n_query_cells', 'n_tumor_centers', 'n_cd8_cells', 'n_centers_with_valid_neighbors',
                             'n_centers_with_eligible_neighbors', 'n_positive_tumor_centers',
                             'n_resolved_tumor_centers', 'n_unresolved_tumor_centers', 'n_cd8_state_excluded',
                             'n_core_immune', 'n_stroma_immune', 'radius_um')
            evidence = {k: m[k] for k in evidence_keys if k in m}
            annotation = ', '.join(f'{k[2:] if k.startswith("n_") else k}={v}' for k, v in evidence.items() if v is not None)
            rows.append({'group_id': group['group_id'], 'n_units': n, 'value': value, 'evidence': evidence,
                         'label': f"FOV {group['group_id']} | n={n}\n{annotation}"})
        if rows:
            rows.sort(key=lambda r: r['group_id'])
            for page, total_pages, subset in _pages(rows, manifest, 'remodeling_page_limit',
                                                     metric=metric, sample_id=detail.get('sample_id')):
                suffix = f'_page_{page:04d}' if total_pages > 1 else ''
                _group_metric_figure(out, manifest, f'sample_{index:04d}_remodeling_{metric}{suffix}',
                                     formats, dpi, subset, label, unit, detail, source_files, metric,
                                     page=page, total_pages=total_pages, total_rows=len(rows))
    _skip(manifest, 'remodeling_sibi', 'SIBI unavailable: no specified validated formula and required ECM/CAF evidence.', sample_id=detail.get('sample_id'))
    _skip(manifest, 'remodeling_after', 'No validated follow-up labels, boundary or region areas; no before/after spatial comparison.', sample_id=detail.get('sample_id'))
    functional = rem.get('functional') if isinstance(rem.get('functional'), dict) else {}
    for phase in ('before', 'after'):
        if phase == 'after' and not detail.get('_mean_supervised'):
            _skip(manifest, 'functional_after', 'Expression mean supervision is not explicitly established for this condition.', sample_id=detail.get('sample_id'))
            continue
        stage = functional.get(phase) if isinstance(functional.get(phase), dict) else {}
        gene_sets = (stage.get('gene_sets') if stage.get('status') in ('available', 'partial')
                     and isinstance(stage.get('gene_sets'), dict) else {})
        rows = []
        for key in sorted(gene_sets):
            item = gene_sets[key]
            v = _number(item.get('mean_score')) if isinstance(item, dict) and item.get('status') in ('available', 'partial') else None
            n = item.get('n_available_units') if isinstance(item, dict) else None
            threshold = _number(item.get('min_gene_coverage')) if isinstance(item, dict) else None
            if v is None or type(n) is not int or n <= 0 or threshold is None or not 0 <= threshold <= 1:
                _skip(manifest, 'functional_' + phase, 'Unavailable score, coverage gate or unit count.', sample_id=detail.get('sample_id'), program=key)
                continue
            rows.append((key, v, n, threshold, item.get('n_units')))
        if not rows:
            _skip(manifest, 'functional_' + phase, 'No available functional gene-set summaries.', sample_id=detail.get('sample_id'))
            continue
        import matplotlib.pyplot as plt
        for page, total_pages, subset in _pages(rows, manifest, 'functional_page_limit',
                                                stage=phase, sample_id=detail.get('sample_id')):
            fig, ax = plt.subplots(figsize=(8, max(4.6, 2.6 + len(subset) * .45)))
            ax.scatter([r[1] for r in subset], np.arange(len(subset)), s=34)
            ax.set_yticks(np.arange(len(subset)))
            ax.set_yticklabels([f'{r[0]} | n={r[2]}/{r[4]}, coverage≥{r[3]:g}' for r in subset], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel('Mean expression on caller input scale')
            title = ('Baseline observed' if phase == 'before' else 'Predicted expression') + ' | RNA program means'
            ax.set_title(title + (f' | page {page}/{total_pages}' if total_pages > 1 else ''))
            _footer(fig, [f"Sample {detail.get('sample_id')}; patient {detail.get('patient_id')}; all FOVs combined.",
                          'Mean over all available units; NOT restricted to CD8; not protein or measured activity.',
                          'Stage feature/unit coverage may differ; no treatment effect is established.', EDGE], manifest['synthetic'])
            suffix = f'_page_{page:04d}' if total_pages > 1 else ''
            _save(fig, out, manifest, f'sample_{index:04d}_functional_{phase}{suffix}', formats, dpi,
                  kind='functional_means', stage=phase, patient_id=detail.get('patient_id'), sample_id=detail.get('sample_id'),
                  fov_group_ids='all exported groups combined', n_units=[r[2] for r in subset],
                  page=page, total_pages=total_pages, total_rows=len(rows),
                  unit_kind=detail.get('spatial_unit'), units='caller input expression scale',
                  coordinate_basis='not used; summary over exported sample', source_files=source_files,
                  programs=[{'name': r[0], 'n_available_units': r[2], 'n_total_units': r[4], 'min_gene_coverage': r[3]} for r in subset],
                  limitations='All available units, not CD8-specific; stage coverage differs; RNA proxy only. ' + EDGE)


def _bound_artifacts(root, overview, hashes, manifest):
    """Check all referenced exported prediction artifacts, not only overview."""
    names = overview.get('patient_reports')
    if not isinstance(names, list):
        return False
    paths = [root / 'overview.json']
    try:
        for name in names:
            patient_path = _artifact(root, name, 'patient', 'json')
            patient = _read_json(patient_path)
            samples = patient.get('sample_reports')
            if not isinstance(samples, list):
                return False
            paths.append(patient_path)
            for sample in samples:
                sample_path = _artifact(root, sample, 'sample', 'json')
                detail = _read_json(sample_path)
                npz = _artifact(root, detail.get('npz'), 'sample', 'npz')
                if npz.stem != sample_path.stem:
                    return False
                paths.extend((sample_path, npz))
        if len({p.name for p in paths}) != len(paths):
            return False
        for path in paths:
            digest = _sha(path)
            if hashes.get(path.name) != digest:
                return False
            manifest['sources'][str(path)] = digest
    except (ValueError, OSError):
        return False
    return True


def _evaluation(out, manifest, evaluation_path, overview_path, overview, formats, dpi):
    if evaluation_path is None:
        _skip(manifest, 'patient_evaluation', 'Optional independent evaluation report not supplied.')
        return
    path = Path(evaluation_path).expanduser().absolute()
    if path.is_dir():
        path = path / 'evaluation.json'
    if path.is_symlink() or not path.is_file():
        _skip(manifest, 'patient_evaluation', 'Evaluation report missing or symlinked.')
        return
    report = _read_json(path, evaluation=True)
    _source(manifest, path)
    hashes = report.get('source_hashes') if isinstance(report.get('source_hashes'), dict) else {}
    artifacts = hashes.get('prediction_artifacts_sha256') if isinstance(hashes.get('prediction_artifacts_sha256'), dict) else {}
    if (report.get('split') != overview.get('split')
            or hashes.get('prediction_checkpoint_sha256') != (overview.get('hashes') or {}).get('checkpoint_sha256')
            or not hashes.get('prediction_checkpoint_sha256')
            or not _bound_artifacts(overview_path.parent, overview, artifacts, manifest)):
        _skip(manifest, 'patient_evaluation', 'Evaluation report is not bound to this prediction overview, referenced artifacts, checkpoint and split by recorded hashes.')
        return
    response = report.get('response') if isinstance(report.get('response'), dict) else {}
    endpoints = (response.get('by_endpoint') if response.get('status') == 'available'
                 and isinstance(response.get('by_endpoint'), dict) else {})
    plotted = 0
    for i, (endpoint, data) in enumerate(sorted(endpoints.items())):
        if not isinstance(data, dict) or type(data.get('n')) is not int or data['n'] <= 0:
            continue
        values = [(key, _number(data.get(key))) for key in ('auroc', 'auprc', 'brier')]
        values = [(key, value) for key, value in values if value is not None and 0 <= value <= 1]
        if not values:
            _skip(manifest, 'patient_response', 'All response metrics unavailable.', endpoint=endpoint)
            continue
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.8, 4.9))
        ax.scatter([v for _, v in values], np.arange(len(values)), s=42)
        ax.set_yticks(np.arange(len(values)))
        ax.set_yticklabels([k.upper() for k, _ in values])
        ax.set_xlim(0, 1)
        ax.set_xlabel('Reported metric (unitless)')
        ax.set_title(f'Patient response evaluation | endpoint {endpoint} | n={data["n"]}\nAll datasets pooled as reported')
        _footer(fig, [f'Evaluation JSON aggregate; split={report.get("split")}; {report.get("validation_status", "independence not verified")}.',
                      'Distinct metrics have different meanings/directions; no ROC curve, uncertainty or causal claim.'], manifest['synthetic'])
        _save(fig, out, manifest, f'evaluation_response_{i:04d}', formats, dpi,
              kind='patient_response_evaluation', endpoint=endpoint, fov_group_ids='not applicable',
              n_patients=data['n'], units='unitless', coordinate_basis='not applicable',
              source_files=[str(path), str(overview_path)], split=report.get('split'),
              dataset_scope='all datasets pooled by the evaluation report',
              limitations='Aggregate metrics only; no individual labels, ROC curve, uncertainty or causal claim. ' + EDGE)
        plotted += 1
    threshold_metrics = (response.get('threshold_metrics') if response.get('status') == 'available'
                         and isinstance(response.get('threshold_metrics'), dict) else {})
    if not threshold_metrics:
        _skip(manifest, 'patient_threshold_metrics', 'No prespecified-threshold response metrics are recorded.')
    for i, (endpoint, data) in enumerate(sorted(threshold_metrics.items())):
        threshold = _number(data.get('threshold')) if isinstance(data, dict) else None
        n = data.get('n') if isinstance(data, dict) else None
        if (not isinstance(data, dict) or data.get('status') != 'available' or threshold is None
                or not 0 <= threshold <= 1 or type(n) is not int or n <= 0):
            _skip(manifest, 'patient_threshold_metrics', 'Threshold or matching patient metrics unavailable.', endpoint=endpoint)
            continue
        names = ('sensitivity', 'specificity')
        values = [_number(data.get(key)) for key in names]
        values = [v if v is not None and 0 <= v <= 1 else None for v in values]
        if all(v is None for v in values):
            _skip(manifest, 'patient_threshold_metrics', 'Sensitivity and specificity both unavailable.', endpoint=endpoint)
            continue
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.8, 4.9))
        for j, value in enumerate(values):
            if value is not None:
                ax.scatter([value], [j], s=42)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([name.title() + (' (NA)' if value is None else '') for name, value in zip(names, values)])
        ax.set_xlim(0, 1)
        ax.set_xlabel('Reported metric (unitless); NA is not zero')
        ax.set_title(f'Fixed-threshold response | endpoint {endpoint} | n={n} | threshold={threshold:g}\nAll datasets pooled as reported')
        _footer(fig, [f'Evaluation JSON aggregate; split={report.get("split")}; {report.get("validation_status", "independence not verified")}.',
                      'Caller-supplied threshold; its pre-specification and independence are not verified.'], manifest['synthetic'])
        _save(fig, out, manifest, f'evaluation_threshold_{i:04d}', formats, dpi,
              kind='patient_threshold_evaluation', endpoint=endpoint, threshold=threshold,
              fov_group_ids='not applicable', n_patients=n, units='unitless', coordinate_basis='not applicable',
              source_files=[str(path), str(overview_path)], split=report.get('split'),
              dataset_scope='all datasets pooled by the evaluation report',
              limitations='Reported fixed threshold; NA is not zero; no threshold selection or clinical claim. ' + EDGE)
        plotted += 1
    _skip(manifest, 'patient_dataset_breakdown', 'Per-dataset patient records are not decoded; only the report-wide pooled aggregates are plotted.')
    _skip(manifest, 'patient_roc_pr_km_curves', 'Individual outcome labels are not read; ROC, PR and Kaplan–Meier curves are not constructed.')
    survival = report.get('survival') if isinstance(report.get('survival'), dict) else {}
    bins = survival.get('by_endpoint_bin') if isinstance(survival.get('by_endpoint_bin'), list) else []
    for i, row in enumerate(bins):
        if not isinstance(row, dict) or row.get('status') != 'available':
            continue
        score, n = _number(row.get('c_index')), row.get('n_patients')
        if score is None or not 0 <= score <= 1 or type(n) is not int or n < 1:
            continue
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        ax.scatter([score], [0], s=42)
        ax.set_yticks([0])
        ax.set_yticklabels([f'Harrell C-index | n={n} | comparable pairs={row.get("comparable_pairs", "unknown")}'])
        ax.set_xlim(0, 1)
        ax.set_xlabel('C-index (unitless)')
        ax.set_title(f'Fixed-bin survival evaluation | endpoint {row.get("endpoint")} | bin {row.get("bin_index")}\nAll datasets pooled as reported')
        _footer(fig, [f'Evaluation JSON aggregate; split={report.get("split")}; {report.get("validation_status", "independence not verified")}.',
                      f'Fixed bin {row.get("bin_start")} to {row.get("bin_end")}; time unit unspecified in report.',
                      'No Kaplan–Meier curve, calibration, interval or clinical claim.'], manifest['synthetic'])
        _save(fig, out, manifest, f'evaluation_survival_{i:04d}', formats, dpi,
              kind='patient_survival_evaluation', endpoint=row.get('endpoint'), bin_index=row.get('bin_index'),
              fov_group_ids='not applicable', n_patients=n, comparable_pairs=row.get('comparable_pairs'),
              units='C-index unitless; time unit unspecified', coordinate_basis='not applicable',
              source_files=[str(path), str(overview_path)], split=report.get('split'),
              dataset_scope='all datasets pooled by the evaluation report',
              limitations='Fixed-bin C-index; no Kaplan–Meier curve, calibration or causal claim. ' + EDGE)
        plotted += 1
    if not plotted:
        _skip(manifest, 'patient_evaluation', 'No available aggregate response or survival values.')


def generate_publication_figures(prediction_dir, output_dir=None, evaluation_report=None, *,
                                 formats=('png', 'pdf', 'svg'), dpi=300, style='clean',
                                 max_features=3, max_gene_sets=6, synthetic=False):
    """Render exported prediction artifacts into a new directory, returning a manifest.

    ``evaluation_report`` is an optional evaluation.json path or its directory.
    Only its bound, precomputed aggregate metrics are used; no original labels or
    test payloads are opened. Explicit sample ``selected_features`` are used in
    their declared order; otherwise the first measured NPZ features are used.
    Missing/unmeasured selections are skipped. Report-supported gene sets are
    sorted by name. Set either cap to zero to disable that map type. Clinical
    validity cannot be inferred from a plotted result.
    """
    formats = _options(formats, dpi, style)
    if type(synthetic) is not bool:
        raise ValueError('synthetic must be boolean')
    for v in (max_features, max_gene_sets):
        if type(v) is not int or v < 0:
            raise ValueError('map caps must be nonnegative integers')
    root = Path(prediction_dir).expanduser().absolute()
    overview_path = root / 'overview.json'
    if root.is_symlink() or not root.is_dir() or overview_path.is_symlink() or not overview_path.is_file():
        raise FileNotFoundError('prediction directory must contain overview.json')
    overview = _read_json(overview_path)
    patients = overview.get('patient_reports')
    if not isinstance(patients, list) or len(set(patients)) != len(patients):
        raise ValueError('overview must list unique patient reports')
    out = _target(root, output_dir)
    manifest = _manifest('prediction', root, out, formats, dpi, style,
                         synthetic or 'SYNTHETIC' in str(overview.get('notice', '')).upper())
    _source(manifest, overview_path)
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    with plt.rc_context({**STYLES[style], 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}):
        seen_samples = set()
        for patient_name in patients:
            try:
                patient_path = _artifact(root, patient_name, 'patient', 'json')
                patient = _read_json(patient_path)
                _source(manifest, patient_path)
            except (ValueError, OSError, UnicodeError) as exc:
                _skip(manifest, 'patient', str(exc), patient_report=str(patient_name))
                continue
            sample_names = patient.get('sample_reports')
            if not isinstance(sample_names, list):
                _skip(manifest, 'patient', 'Patient report has no sample_reports list.', patient_report=patient_name)
                continue
            for sample_name in sample_names:
                if sample_name in seen_samples:
                    raise ValueError('duplicate sample report reference: ' + str(sample_name))
                seen_samples.add(sample_name)
                try:
                    sample_path = _artifact(root, sample_name, 'sample', 'json')
                    detail = _read_json(sample_path)
                    _source(manifest, sample_path)
                except (ValueError, OSError, UnicodeError) as exc:
                    _skip(manifest, 'sample', str(exc), sample_report=str(sample_name))
                    continue
                index = int(sample_name[len('sample_'):-len('.json')])
                if detail.get('patient_id') != patient.get('patient_id') or detail.get('sample_number') != index:
                    _skip(manifest, 'sample', 'Patient or sample index inconsistent.', sample_report=sample_name)
                    continue
                detail['_mean_supervised'] = (isinstance(patient.get('eligible_tasks_for_condition'), list)
                                              and bool(MEAN_TASKS.intersection(patient['eligible_tasks_for_condition']))
                                              and isinstance(detail.get('availability'), dict)
                                              and detail['availability'].get('predicted_expression') is True)
                try:
                    npz_path = _artifact(root, detail.get('npz'), 'sample', 'npz')
                    if npz_path.stem != sample_path.stem:
                        raise ValueError('Sample JSON and NPZ index mismatch.')
                    _source(manifest, npz_path)
                    source_files = [str(patient_path), str(sample_path), str(npz_path)]
                    arr, features, x, mask, groups, units = _sample_arrays(npz_path, detail.get('spatial_unit'))
                    _spatial_maps(out, manifest, detail, patient, arr, features, x, mask, groups, units,
                                  index, formats, dpi, max_features, max_gene_sets, source_files)
                except (ValueError, KeyError, OSError) as exc:
                    _skip(manifest, 'spatial_maps', str(exc), sample_report=sample_name)
                _remodeling(out, manifest, detail, index, formats, dpi, [str(patient_path), str(sample_path)])
        _evaluation(out, manifest, evaluation_report, overview_path, overview, formats, dpi)
    with (out / 'manifest.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return manifest


def generate_evaluation_figures(prediction_dir, evaluation_report, output_dir=None, *,
                                formats=('png', 'pdf', 'svg'), dpi=300, style='clean', synthetic=False,
                                manifest_path=None, registry_path=None, curve_config_path=None, expected_split=None,
                                expected_report_sha256=None):
    """Render only bound, precomputed evaluation aggregates; return a manifest.

    Curve reuse requires a caller-provided expected report SHA-256. Its trust
    depends on its independent origin; a digest proves no prospective freezing,
    patient identity, or clinical validity. The automatic CLI derives its digest
    from the same-process evaluation result and is not independent attestation.
    Named patients members in response and survival are skipped before JSON
    value decoding. Source
    files are still read for binding; this is not a general privacy guarantee.
    Default output is ``publication_figures`` under the evaluation directory.
    """
    formats = _options(formats, dpi, style)
    if type(synthetic) is not bool:
        raise ValueError('synthetic must be boolean')
    context = (manifest_path, registry_path, curve_config_path, expected_split, expected_report_sha256)
    if any(value is not None for value in context):
        from .experiment_binding import verify_context
        from .experiment_curve_plots import render_curves
        verified = verify_context(prediction_dir, evaluation_report, manifest_path, registry_path,
                                  curve_config_path, expected_split=expected_split,
                                  expected_report_sha256=expected_report_sha256)
        if not verified['ok']:
            raise ValueError('curve binding verification failed: ' + '; '.join(verified['reasons']))
        eval_path = Path(evaluation_report).expanduser().absolute()
        eval_file = eval_path / 'evaluation.json' if eval_path.is_dir() else eval_path
        root = Path(prediction_dir).expanduser().absolute()
        out = _target(eval_file.parent, output_dir)
        manifest = _manifest('evaluation_curves', root, out, formats, dpi, style, synthetic)
        manifest['binding_limitations'] = ('Report digest compared; trust depends on digest origin. '
            'Same-process CLI digest is not independent attestation; no proof of freezing, identity or clinical validity.')
        import matplotlib.pyplot as plt
        with plt.rc_context({**STYLES[style], 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}):
            rendered = render_curves(verified['aggregate'], out, formats=formats, dpi=dpi)
        for figure in rendered['figures']:
            figure['files'] = [Path(path).name for path in figure['files']]
        manifest['figures'] = rendered['figures']
        manifest['skipped'] = rendered['skipped']
        with (out / 'manifest.json').open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
        return manifest
    root = Path(prediction_dir).expanduser().absolute()
    overview_path = root / 'overview.json'
    if root.is_symlink() or not root.is_dir() or not overview_path.is_file() or overview_path.is_symlink():
        raise FileNotFoundError('prediction directory must be real and contain overview.json')
    overview = _read_json(overview_path)
    eval_path = Path(evaluation_report).expanduser().absolute()
    eval_file = eval_path / 'evaluation.json' if eval_path.is_dir() else eval_path
    if not eval_file.is_file() or eval_file.is_symlink():
        raise FileNotFoundError('evaluation report is missing or symlinked')
    out = _target(eval_file.parent, output_dir)
    manifest = _manifest('evaluation', root, out, formats, dpi, style,
                         synthetic or 'SYNTHETIC' in str(overview.get('notice', '')).upper())
    _source(manifest, overview_path)
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    with plt.rc_context({**STYLES[style], 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}):
        _evaluation(out, manifest, eval_file, overview_path, overview, formats, dpi)
    with (out / 'manifest.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return manifest


def generate_training_figures(training_dir, output_dir=None, *, formats=('png', 'pdf', 'svg'), dpi=300, style='clean', synthetic=False):
    """Render only recorded training/validation history; return a manifest."""
    formats = _options(formats, dpi, style)
    if type(synthetic) is not bool:
        raise ValueError('synthetic must be boolean')
    root = Path(training_dir).expanduser().absolute()
    path = root / 'history.json'
    if root.is_symlink() or not root.is_dir() or not path.is_file() or path.is_symlink():
        raise FileNotFoundError('training directory must be real and contain history.json')
    history = _read_json(path)
    rounds = history.get('rounds')
    if not isinstance(rounds, list):
        raise ValueError('history rounds must be a list')
    out = _target(root, output_dir)
    manifest = _manifest('training', root, out, formats, dpi, style,
                         synthetic or 'SYNTHETIC' in str(history.get('notice', '')).upper() or history.get('mode') == 'synthetic')
    _source(manifest, path)
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    with plt.rc_context({**STYLES[style], 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}):
        for key, title, yunit in (('mean_patient_loss', 'Mean training loss per patient', 'recorded loss (model scale)'),
                                  ('max_gradient_norm', 'Maximum training gradient norm', 'gradient norm (model scale)'),
                                  ('validation.score', 'Validation selection score', 'selection score (report scale)')):
            points = []
            for row in rounds:
                if not isinstance(row, dict):
                    continue
                step = row.get('round')
                value = (row.get('validation') or {}).get('score') if key == 'validation.score' and isinstance(row.get('validation'), dict) else row.get(key)
                number = _number(value)
                if type(step) is int and step > 0 and number is not None:
                    points.append((step, number, row.get('optimizer_steps')))
            if not points:
                _skip(manifest, 'training_' + key, 'No recorded finite values in history.json.')
                continue
            points.sort(key=lambda row: row[0])
            if len({p[0] for p in points}) != len(points):
                _skip(manifest, 'training_' + key, 'Duplicate round identifiers; no curve drawn.')
                continue
            fig, ax = plt.subplots(figsize=(7, 4.8))
            # Scatter only: never interpolate over missing recorded rounds.
            ax.scatter([p[0] for p in points], [p[1] for p in points], s=28)
            ax.set_xlabel('Recorded round')
            ax.set_ylabel(yunit)
            ax.set_title(title + f' | {len(points)} recorded rounds')
            steps = [p[2] for p in points if type(p[2]) is int]
            patient_note = (f'Training optimizer steps/patients per round: {min(steps)}–{max(steps)}.'
                            if steps and key != 'validation.score' else 'Patient count not established by this plot.')
            _footer(fig, [patient_note, 'Training, gradient and validation selection scores are separate quantities;',
                          'no interpolation, test metric, statistical interval or clinical claim.'], manifest['synthetic'])
            _save(fig, out, manifest, 'training_' + key.replace('.', '_'), formats, dpi,
                  kind='training_history', metric=key, fov_group_ids='not applicable',
                  n_recorded_rounds=len(points), optimizer_steps=steps, units=yunit,
                  coordinate_basis='not applicable', source_files=[str(path)],
                  limitations='Validation selection is not independent test performance; no missing values imputed. ' + EDGE)
    with (out / 'manifest.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prediction_dir', help='directory containing prediction overview.json')
    parser.add_argument('--output-dir', help='new output directory (default: prediction_dir/publication_figures)')
    parser.add_argument('--evaluation-report', help='optional evaluation.json or directory')
    parser.add_argument('--formats', default='png,pdf,svg')
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--style', choices=sorted(STYLES), default='clean')
    parser.add_argument('--max-features', type=int, default=3)
    parser.add_argument('--max-gene-sets', type=int, default=6)
    parser.add_argument('--synthetic', action='store_true', help='explicitly mark all figures SYNTHETIC')
    args = parser.parse_args(argv)
    result = generate_publication_figures(args.prediction_dir, args.output_dir, args.evaluation_report,
        formats=args.formats, dpi=args.dpi, style=args.style, max_features=args.max_features,
        max_gene_sets=args.max_gene_sets, synthetic=args.synthetic)
    print(json.dumps({'output_directory': result['output_directory'], 'figures': len(result['figures']),
                      'skipped': len(result['skipped'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
