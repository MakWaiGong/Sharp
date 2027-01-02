"""Strict local I/O for custodian-approved, immutable clinical input exports."""
from __future__ import annotations

import csv
from functools import wraps
import hashlib
from io import StringIO
import math
import os
from pathlib import PurePosixPath
import zipfile

from data_pipeline.local import check, fingerprint, parse, read, regular


def guarded(fn):
    @wraps(fn)
    def operation(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except FileNotFoundError:
            raise ValueError('missing clinical export; supervision requires separate train and validation files') from None
        except (OSError, EOFError, csv.Error, zipfile.BadZipFile, KeyError, IndexError, TypeError,
                AttributeError, OverflowError, RuntimeError, ValueError):
            # Parser diagnostics can include an internal path, record, ID or value.
            raise ValueError('invalid clinical request or export; check protocol, alignment and integrity') from None
    return operation


def member(folder, name, suffix):
    """Only relative product members. local.regular rejects file and ancestor links."""
    check(isinstance(name, str) and name.endswith(suffix) and '\\' not in name and ':' not in name
          and '\x00' not in name, 'unsafe clinical artifact')
    relative = PurePosixPath(name)
    check(not relative.is_absolute() and str(relative) == name and '..' not in relative.parts
          and all(s.rstrip(' .') == s for s in relative.parts), 'unsafe clinical artifact')
    return folder / name


def document(path, expected=None):
    return parse(read(path, expected))


def table(path, columns):
    # Read only the headers and rows of an independently released narrow view;
    # never filter a mixed label table after loading it.
    with regular(path) as raw:
        header = raw.readline(4097)
        check(len(header) <= 4096 and header.endswith(b'\n'), 'invalid clinical header')
        fields = next(csv.reader([header.decode('utf-8-sig')], strict=True))
        check(len(fields) == len(columns) and set(fields) == set(columns), 'unexpected clinical columns')
        body = raw.read(32 * 1024**2 + 1)
    check(len(body) <= 32 * 1024**2, 'clinical table too large')
    return [dict(zip(fields, row, strict=True)) for row in csv.reader(StringIO(body.decode()), strict=True)]


def verify(stream, digest):
    h = hashlib.sha256()
    for data in iter(lambda: stream.read(1024**2), b''):
        h.update(data)
    check(h.hexdigest() == fingerprint(digest), 'clinical digest mismatch')
    stream.seek(0)


def shape2(shape):
    check(isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape),
          'invalid clinical shape')
    return shape


def matrix(path, shape, *, digest=None, cell_bag=False):
    """Standalone numeric NPY. A descriptor-backed read-only map has no filename."""
    import numpy as np

    with regular(path) as stream:
        if digest is not None:
            verify(stream, digest)
        version = np.lib.format.read_magic(stream)
        check(version in ((1, 0), (2, 0)), 'unsupported clinical array')
        header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        dims, fortran, dtype = header(stream)
        check(list(dims) == shape2(shape) and dtype.kind in 'iuf' and dtype.itemsize <= 8
              and stream.tell() + math.prod(dims) * dtype.itemsize == os.fstat(stream.fileno()).st_size,
              'wrong clinical matrix shape, type or length')
        if cell_bag:
            check(dtype == np.dtype('float64') and fortran, 'expected deposited float64 cell bag')
        data = np.memmap(stream, mode='r', dtype=dtype, shape=dims, offset=stream.tell(),
                         order='F' if fortran else 'C')
        check(data.filename is None and not data.flags.writeable, 'unsafe clinical memory map')
        return data
