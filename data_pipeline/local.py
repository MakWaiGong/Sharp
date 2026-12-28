"""Small, strict readers for operator-controlled local exports (Python 3.10+)."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

import yaml


def check(ok, message):
    if not ok:
        raise ValueError(message)


def token(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)
          and not value.endswith(".") and ".." not in value, "invalid identifier")
    return value


def fingerprint(value):
    check(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def numeric(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def unique(pairs):
    obj = {}
    for key, value in pairs:
        check(isinstance(key, str) and key not in obj, "invalid or repeated field")
        obj[key] = value
    return obj


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return unique(self.construct_pairs(node, deep=True))


def mapping(raw):
    try:
        obj = yaml.load(raw, Loader=_Loader)
    except yaml.YAMLError:
        raise ValueError("invalid YAML") from None
    check(isinstance(obj, dict), "expected YAML mapping")
    return obj


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def regular(path: Path):
    # Approved exports are standalone files, never aliases into raw data or truth.
    check(path.resolve(strict=True) == path, "symbolic paths not allowed")
    st = path.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "not a standalone file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    if not os.path.samestat(st, os.fstat(fd)):
        os.close(fd)
        raise ValueError("file changed during open")
    return os.fdopen(fd, "rb")


def read(path, expected=None, limit=32 * 1024 * 1024):
    with regular(path) as f:
        data = f.read(limit + 1)
    check(len(data) <= limit, "document too large")
    if expected is not None:
        check(hashlib.sha256(data).hexdigest() == fingerprint(expected), "digest mismatch")
    return data


def root(config, name):
    value = config.get(name)
    check(isinstance(value, str) and value, f"{name} not configured")
    path = Path(value)
    check(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir(),
          f"{name} must be a real absolute directory")
    return path


def grants(config, section, keys):
    entries = config.get(section, [])
    check(isinstance(entries, list), "invalid grant list")
    result = {}
    for item in entries:
        check(isinstance(item, dict) and item.keys() == set(keys) | {"sha256"}, "invalid grant")
        key = tuple(token(item[k]) for k in keys)
        check(key not in result, "duplicate grant")
        result[key] = fingerprint(item["sha256"])
    return result
