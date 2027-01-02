"""Method-local synthetic checkpoints. Ordinary arrays and UTF-8 JSON, never pickle."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch

from .config import METHOD
from .inputs import require


LIMIT = 128 * 1024 * 1024


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8')


def digest(raw):
    return sha256(raw).hexdigest()


def source_digest():
    files = [METHOD / '__init__.py', METHOD / 'environment.yaml']
    for directory, suffix in [('src', '*.py'), ('scripts', '*.py'), ('configs', '*.yaml')]:
        files.extend((METHOD / directory).rglob(suffix))
    return digest(encode({p.relative_to(METHOD).as_posix(): digest(p.read_bytes()) for p in files}))


def outside_project(path):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_relative_to(METHOD.parents[1])
            and path.parent.is_dir(), 'use a real absolute external path with an existing parent')
    return path


def write_json(path, doc):
    with path.open('xb') as out:
        out.write(encode(doc) + b'\n')


def save_checkpoint(path, meta, models, optimizer):
    arrays = {f'net.{stage}.{key}': val.detach().cpu().numpy() for stage, model in models.items()
              for key, val in model.state_dict().items()}
    for index, state in optimizer['state'].items():
        for name, val in state.items():
            arrays[f'opt.{index}.{name}'] = val.detach().cpu().numpy()
    info = encode(dict(meta=meta, groups=optimizer['param_groups']))
    arrays['info'] = np.frombuffer(info, dtype=np.uint8)
    require(sum(v.nbytes for v in arrays.values()) < LIMIT - 1024**2, 'checkpoint too large')
    with path.open('xb') as out:
        np.savez(out, **arrays)
    pin = digest(path.read_bytes())
    restored = read_checkpoint(path, pin)
    for stage, model in models.items():
        for k, v in model.state_dict().items():
            require(torch.equal(v, restored['models'][stage][k]), 'checkpoint readback failed')
    for index, state in optimizer['state'].items():
        for name, value in state.items():
            require(torch.equal(value, restored['optimizer']['state'][index][name]), 'optimizer readback failed')
    return pin


def read_checkpoint(path, expected):
    path = outside_project(path)
    require(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected), 'expected saved SHA-256 receipt')
    require(path.suffix == '.npz' and path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size <= LIMIT,
            'invalid checkpoint')
    raw = path.read_bytes()
    require(digest(raw) == expected, 'checkpoint digest mismatch')
    with ZipFile(BytesIO(raw)) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())) <= 2048 and
                sum(x.file_size for x in archive.infolist()) <= LIMIT, 'invalid checkpoint archive')
    models, states = {}, {}
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        info = json.loads(data['info'].tobytes())
        for key in data.files:
            if key == 'info':
                continue
            kind, index, name = key.split('.', 2)
            require(kind in ('net', 'opt') and index.isdecimal(), 'invalid tensor key')
            table = models if kind == 'net' else states
            tensor = torch.from_numpy(data[key])
            require(tensor.dtype == torch.float32 and torch.isfinite(tensor).all(), 'invalid checkpoint tensor')
            table.setdefault(int(index), {})[name] = tensor
    meta = info['meta']
    require(meta['schema'] == 1 and meta['purpose'] == 'synthetic' and meta['method'] == 'tme_jepa'
            and meta['source_sha256'] == source_digest() and meta['torch'] == str(torch.__version__)
            and meta['config_sha256'] == digest(encode(meta['recipes'])), 'incompatible checkpoint provenance')
    require(type(meta['stage']) is int and meta['stage'] in (1, 2, 3)
            and set(models) == set(range(1, meta['stage'] + 1)), 'invalid model chain')
    return dict(meta=meta, models=models, optimizer=dict(state=states, param_groups=info['groups']))
