"""Explicit lexical relocation of experiment paths; never grants data access.

Frozen manifests/checkpoint logs retain their historical bytes and hashes.
Only filesystem access locations are translated. Scope and file-SHA checks
remain the responsibility of the original loader. No symlink or file IO is
performed by resolve_artifact_path itself; configuration is read at import.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG = Path(__file__).parent.parent.parent / 'configs' / 'artifact_relocations.json'
VERSION = 'bc_artifact_relocations_v1'


def validate_relocations(document):
    if not isinstance(document, dict) or set(document) != {'version', 'mappings'} or document['version'] != VERSION:
        raise ValueError('unsupported artifact relocation configuration')
    entries = document['mappings']
    if not isinstance(entries, list) or len(entries) > 16:
        raise ValueError('relocation mappings must be a bounded list')
    rules = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'old_root', 'new_root'}:
            raise ValueError('relocation entries require old_root/new_root only')
        values = []
        for key in ('old_root', 'new_root'):
            value = entry[key]
            if (not isinstance(value, str) or not value or value != value.strip()
                    or not os.path.isabs(value) or os.path.normpath(value) != value
                    or value == os.path.sep or any(ord(c) < 32 for c in value)):
                raise ValueError('relocation roots must be normalized non-root absolute paths')
            values.append(value)
        old, new = values
        if old == new or old in seen:
            raise ValueError('duplicate or identity relocation')
        seen.add(old)
        rules.append((old, new))
    # Do not accept implicit chains or cycles. A later relocation must flatten
    # its mapping explicitly so the current destination is unambiguous.
    for old, new in rules:
        if any(new == other or new.startswith(other + os.path.sep) for other, _ in rules):
            raise ValueError('chained/cyclic relocation is not allowed')
    return tuple(sorted(rules, key=lambda item: len(item[0]), reverse=True))


def _load_config():
    if not CONFIG.is_file():
        return ()
    with CONFIG.open(encoding='utf-8') as handle:
        return validate_relocations(json.load(handle))


_RULES = _load_config()


def resolve_artifact_path(path, *, rules=None):
    """Translate a complete path-component prefix, without stat/resolve/open.

    Unknown paths are unchanged except lexical absolute normalization. This
    does not remap metadata values or rewrite a historical access ledger.
    """
    value = os.path.abspath(os.path.expanduser(os.fspath(path)))
    selected = _RULES if rules is None else validate_relocations({'version': VERSION, 'mappings': rules})
    for old, new in selected:
        if value == old:
            return Path(new)
        if value.startswith(old + os.path.sep):
            return Path(new) / value[len(old) + 1:]
    return Path(value)
