"""Controlled baseline-only snapshots for the virtual manifest loader.

Declarations are assertions by the caller, not authenticated evidence of biological
origin or authorization. Source files are checked individually, not atomically as a
set. Snapshot directories must be private/trusted and must not be concurrently
modified while loading; SHA256 is integrity checking, not a signature.

Each selected baseline.provenance must explicitly contain input_layer, audited_by,
evidence and source_sha256. Only relative, non-traversing paths under the manifest
parent are accepted. The snapshot loader never permits the test split.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from . import virtual_data as vd

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_CHUNK = 1024 * 1024


def _parts(path):
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise ValueError("invalid relative path")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts) or path.startswith("/"):
        raise ValueError("path must be relative without traversal")
    return parts


def _open_dir(path):
    """Open each directory component without following symbolic links."""
    absolute = os.path.abspath(os.fspath(path))
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in absolute.split('/')[1:]:
            if not part:
                continue
            new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_relative(parent_fd, path):
    parts = _parts(path)
    fd = os.dup(parent_fd)
    try:
        for part in parts[:-1]:
            new = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    finally:
        os.close(fd)


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _read_checked(fd, limit, sink=None):
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or before.st_size > limit or before.st_size < 0 or before.st_nlink != 1:
        raise ValueError("source must be a bounded regular file without hard links")
    digest = hashlib.sha256()
    chunks = [] if sink is None else None
    total = 0
    while True:
        chunk = os.read(fd, min(_CHUNK, limit + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ValueError("file exceeds byte limit")
        digest.update(chunk)
        if sink is None:
            chunks.append(chunk)
        else:
            sink.write(chunk)
    if total != before.st_size or _identity(before) != _identity(os.fstat(fd)):
        raise ValueError("source changed during read")
    return digest.hexdigest(), b''.join(chunks) if chunks is not None else None


def _read_path(parent_fd, path, limit):
    fd = _open_relative(parent_fd, path)
    try:
        result = _read_checked(fd, limit)
        check = _open_relative(parent_fd, path)
        try:
            if _identity(os.fstat(fd)) != _identity(os.fstat(check)):
                raise ValueError('file path changed during read')
        finally:
            os.close(check)
        return result
    finally:
        os.close(fd)


def _json(raw):
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=vd._unique_object,
                          parse_constant=vd._invalid_constant, parse_float=vd._finite_json_float)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('invalid strict JSON') from exc


def _encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def _write_new(fd, name, raw):
    out = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    with os.fdopen(out, 'wb') as handle:
        handle.write(raw)


def _declaration(base):
    provenance = base.get('provenance')
    if not isinstance(provenance, dict):
        raise ValueError('baseline.provenance must contain explicit input provenance')
    for key in ('input_layer', 'audited_by', 'evidence'):
        vd._id(provenance.get(key), 'baseline.provenance.' + key)
    digest = provenance.get('source_sha256')
    if not isinstance(digest, str) or not _HEX.fullmatch(digest):
        raise ValueError('baseline.provenance.source_sha256 must be a lowercase SHA256')
    return digest


def _structure(document, config):
    vd._object(document, 'manifest', {'records', 'cell_type_names', 'condition_names', 'response_endpoint_names'}, {'records'})
    records = document['records']
    if not isinstance(records, list) or not records or len(records) > vd.MAX_RECORDS:
        raise ValueError('records must be a nonempty bounded array')
    # Refuse unsupported resources even on held-out records: no implicit stripping.
    for row in records:
        if not isinstance(row, dict):
            raise ValueError('record must be an object')
        if any(row.get(field) is not None for field in ('post', 'ecm', 'post_ecm', 'survival')):
            raise ValueError('post, ecm and survival are not supported')
        base = row.get('baseline')
        if not isinstance(base, dict):
            raise ValueError('baseline must be an object')
        _parts(base.get('path'))
        if not base['path'].endswith('.npz'):
            raise ValueError('baseline path must name an NPZ')
    vd._validate_manifest_declarations(records, config, for_training=True)


def create_snapshot(manifest_path, output_dir, registry, config):
    """Create a new snapshot directory; no overwrite or cleanup on failure.

    Returns its path. Selected source declarations must have distinct paths and
    matching hashes. The original and derived manifest and audit ledger are saved.
    """
    manifest_path = Path(os.path.abspath(os.fspath(manifest_path)))
    output_dir = Path(os.path.abspath(os.fspath(output_dir)))
    source_dir = _open_dir(manifest_path.parent)
    out_parent = _open_dir(output_dir.parent)
    out_fd = None
    try:
        original_hash, raw = _read_path(source_dir, manifest_path.name, vd.MAX_MANIFEST_BYTES)
        document = _json(raw)
        config.validate()
        if config.feature_registry_sha256 != registry.sha256 or config.n_features != registry.n_features:
            raise ValueError('config and registry mismatch')
        _structure(document, config)
        chosen = [r for r in document['records'] if r['split'] in ('train', 'validation')]
        if not chosen:
            raise ValueError('snapshot requires train or validation records')
        paths = [r['baseline']['path'] for r in chosen]
        if len(set(paths)) != len(paths):
            raise ValueError('duplicate source path')
        if set(paths) & {r['baseline']['path'] for r in document['records'] if r['split'] == 'test'}:
            raise ValueError('selected and test paths must be distinct')
        for row in chosen:
            _declaration(row['baseline'])
        # Fixed generated names cannot alias an unchanged test declaration.
        generated = [f'baseline-{i:05d}.npz' for i in range(len(chosen))]
        if set(generated) & {r['baseline']['path'] for r in document['records'] if r['split'] == 'test'}:
            raise ValueError('test path collides with snapshot resource')
        os.mkdir(output_dir.name, 0o700, dir_fd=out_parent)
        out_fd = os.open(output_dir.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=out_parent)
        derived = copy.deepcopy(document)
        selected_derived = [r for r in derived['records'] if r['split'] in ('train', 'validation')]
        files = []
        _write_new(out_fd, 'original-manifest.json', raw)
        for row, newrow, name in zip(chosen, selected_derived, generated):
            path = row['baseline']['path']
            fd = _open_relative(source_dir, path)
            try:
                dest = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=out_fd)
                with os.fdopen(dest, 'wb') as sink:
                    digest, _ = _read_checked(fd, vd.MAX_NPZ_BYTES, sink)
                # Verify the source pathname still names the opened file.
                check = _open_relative(source_dir, path)
                try:
                    if _identity(os.fstat(fd)) != _identity(os.fstat(check)):
                        raise ValueError('source path changed during copy')
                finally:
                    os.close(check)
            finally:
                os.close(fd)
            if digest != _declaration(row['baseline']):
                raise ValueError('source SHA256 does not match declaration')
            newrow['baseline']['path'] = name
            files.append({'sample_id': row['sample_id'], 'split': row['split'], 'source_path': str(manifest_path.parent / path),
                          'snapshot_path': name, 'sha256': digest})
        derived_raw = _encoded(derived)
        _write_new(out_fd, 'manifest.json', derived_raw)
        ledger = {'version': 1, 'source_manifest_path': str(manifest_path), 'original_manifest_sha256': original_hash,
                  'derived_manifest_sha256': hashlib.sha256(derived_raw).hexdigest(), 'files': files,
                  'notice': 'Caller declarations are not authenticated; files were checked separately, not atomically.'}
        _write_new(out_fd, 'snapshot.json', _encoded(ledger))
        # The original loader checks all declarations and selected NPZs and authorizations.
        for split in ('train', 'validation'):
            vd.load_virtual_manifest(output_dir / 'manifest.json', registry, config, split=split,
                                     include_followup=False, for_training=True)
        return output_dir
    finally:
        os.close(source_dir)
        os.close(out_parent)
        if out_fd is not None:
            os.close(out_fd)


def load_snapshot(snapshot_dir, registry, config, *, split):
    """Verify snapshot integrity, then load train or validation through the real loader.

    A writable snapshot must not be modified concurrently. Hashes are not signatures;
    a party able to change both ledger and files can replace the entire snapshot.
    """
    if split not in ('train', 'validation'):
        raise ValueError('snapshot permits only train or validation')
    snapshot_dir = Path(os.path.abspath(os.fspath(snapshot_dir)))
    fd = _open_dir(snapshot_dir)
    try:
        _, ledger_raw = _read_path(fd, 'snapshot.json', vd.MAX_MANIFEST_BYTES)
        ledger = _json(ledger_raw)
        vd._object(ledger, 'snapshot', {'version', 'source_manifest_path', 'original_manifest_sha256',
                   'derived_manifest_sha256', 'files', 'notice'},
                   {'version', 'source_manifest_path', 'original_manifest_sha256', 'derived_manifest_sha256', 'files', 'notice'})
        if ledger['version'] != 1 or not isinstance(ledger['files'], list):
            raise ValueError('invalid snapshot ledger')
        orig_hash, original = _read_path(fd, 'original-manifest.json', vd.MAX_MANIFEST_BYTES)
        derived_hash, derived_raw = _read_path(fd, 'manifest.json', vd.MAX_MANIFEST_BYTES)
        if orig_hash != ledger['original_manifest_sha256'] or derived_hash != ledger['derived_manifest_sha256']:
            raise ValueError('manifest hash mismatch')
        original_doc, derived = _json(original), _json(derived_raw)
        _structure(original_doc, config)
        _structure(derived, config)
        expected = copy.deepcopy(original_doc)
        selected = [r for r in expected['records'] if r['split'] in ('train', 'validation')]
        if not selected or len(selected) != len(ledger['files']):
            raise ValueError('snapshot file ledger mismatch')
        seen = set()
        for index, (row, entry) in enumerate(zip(selected, ledger['files'])):
            vd._object(entry, 'snapshot file', {'sample_id', 'split', 'source_path', 'snapshot_path', 'sha256'},
                       {'sample_id', 'split', 'source_path', 'snapshot_path', 'sha256'})
            name = f'baseline-{index:05d}.npz'
            source = str(Path(ledger['source_manifest_path']).parent / row['baseline']['path'])
            if (entry['sample_id'] != row['sample_id'] or entry['split'] != row['split'] or
                    entry['snapshot_path'] != name or entry['source_path'] != source or
                    entry['sha256'] != _declaration(row['baseline']) or row['baseline']['path'] in seen):
                raise ValueError('snapshot file declaration mismatch')
            seen.add(row['baseline']['path'])
            digest, _ = _read_path(fd, name, vd.MAX_NPZ_BYTES)
            if digest != entry['sha256']:
                raise ValueError('snapshot file hash mismatch')
            row['baseline']['path'] = name
        if expected != derived:
            raise ValueError('derived manifest differs beyond authorized path rewriting')
        if {f'baseline-{i:05d}.npz' for i in range(len(selected))} & {
                r['baseline']['path'] for r in expected['records'] if r['split'] == 'test'}:
            raise ValueError('test path collides with snapshot resource')
        records = vd.load_virtual_manifest(snapshot_dir / 'manifest.json', registry, config, split=split,
                                           include_followup=False, for_training=True)
        declared_layers = {row['sample_id']: row['baseline']['provenance']['input_layer']
                           for row in derived['records'] if row['split'] == split}
        if len(records) != len(declared_layers) or {record.sample_id for record in records} != set(declared_layers):
            raise ValueError('loaded records do not match verified snapshot declarations')
        for record in records:
            record.baseline.metadata['staig_input_layer'] = declared_layers[record.sample_id]
            record.baseline.metadata['staig_input_layer_provenance'] = 'caller-declared; not authenticated'
        return records
    finally:
        os.close(fd)
