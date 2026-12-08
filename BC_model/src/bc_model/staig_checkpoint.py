"""Standalone joint STAIG/virtual-model training checkpoints.

Only load checkpoints from a trusted source. The caller supplies already constructed
models, optimizer, a stable architecture identifier, and the identifier of the exact
fitted preprocessing artifact. Identifiers attest identity; they do not store or
verify the external preprocessing artifact, data ordering, sampler, scheduler, or
training-loop position. Save at a quiescent boundary and persist those separately.
This format is independent of the existing model checkpoint and CLI formats.
"""
from __future__ import annotations

import copy
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .staig_context import STAIGContext
from .staig_virtual_bridge import STAIGVirtualBCModel

_FORMAT = 'bc-staig-joint-training-v1'


def _identity(obj):
    cls = type(obj)
    return cls.__module__ + '.' + cls.__qualname__


def _objects(model, context, optimizer, architecture_id, preprocessing_id):
    if type(model) is not STAIGVirtualBCModel or type(context) is not STAIGContext:
        raise TypeError('expected STAIGVirtualBCModel and STAIGContext')
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError('expected torch optimizer')
    if not isinstance(architecture_id, str) or not architecture_id.strip():
        raise ValueError('explicit STAIG architecture_id required')
    if not isinstance(preprocessing_id, str) or not preprocessing_id.strip() or preprocessing_id != context.preprocessing_id:
        raise ValueError('preprocessing binding differs from context')
    model._config_unchanged()
    if context.d_model != model.config.d_model:
        raise ValueError('context and virtual model width differ')
    named = [('model.' + n, p) for n, p in model.named_parameters()] + [('context.' + n, p) for n, p in context.named_parameters()]
    by_id = {id(p): n for n, p in named}
    if len(by_id) != len(named):
        raise ValueError('shared parameters across models are unsupported')
    groups, seen = [], set()
    for group in optimizer.param_groups:
        names = []
        for p in group['params']:
            name = by_id.get(id(p))
            if name is None or name in seen:
                raise ValueError('optimizer contains foreign or duplicate parameters')
            seen.add(name)
            names.append(name)
        groups.append(names)
    if seen != {n for n, p in named if p.requires_grad}:
        raise ValueError('optimizer must own every trainable parameter and no frozen parameters')
    return named, groups


def _contract(model, context, optimizer, architecture_id, preprocessing_id, named, groups):
    def signature(module):
        return [(name, _identity(m), m.extra_repr()) for name, m in module.named_modules()]
    return {'architecture_id': architecture_id, 'net_class': _identity(context.net),
            'net_structure': signature(context.net),
            'virtual_structure': signature(model),
            'virtual_contract': model.get_extra_state(),
            'feature_names': list(context.feature_names), 'preprocessing_id': preprocessing_id,
            'embedding': context.embedding, 'n_neighbors': context.n_neighbors,
            'd_model': context.d_model, 'optimizer_class': _identity(optimizer),
            'optimizer_groups': groups,
            'parameters': [(n, list(p.shape), str(p.dtype)) for n, p in named]}


def _rng_state():
    n = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': (n[0], n[1].tolist(), n[2], n[3], n[4]),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(rng):
    random.setstate(rng['python'])
    n = rng['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(rng['torch'].cpu())
    if rng['cuda']:
        if not torch.cuda.is_available() or len(rng['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count differs')
        torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])
    elif torch.cuda.is_available() and torch.cuda.device_count():
        raise ValueError('checkpoint has no CUDA RNG state for this environment')


def _module_modes(model, context):
    return {prefix + name: m.training for prefix, obj in (('model.', model), ('context.', context))
            for name, m in obj.named_modules()}


def save_joint_checkpoint(path, model, context, optimizer, *, architecture_id, preprocessing_id, seed, epoch):
    """Create a new checkpoint without replacing an existing file or symlink.

    ``epoch`` is the caller-defined completed epoch; a loop must separately save its
    batch/sampler/scheduler state if necessary. Seed is metadata, not a substitute
    for the captured RNG state. Do not call concurrently with model mutation.
    """
    if type(seed) is not int or type(epoch) is not int or seed < 0 or epoch < 0:
        raise ValueError('seed and epoch must be nonnegative integers')
    named, groups = _objects(model, context, optimizer, architecture_id, preprocessing_id)
    payload = copy.deepcopy({'format': _FORMAT,
        'contract': _contract(model, context, optimizer, architecture_id, preprocessing_id, named, groups),
        'model': model.state_dict(), 'context': context.state_dict(),
        'optimizer': optimizer.state_dict(), 'seed': seed, 'epoch': epoch,
        'modes': _module_modes(model, context),
        'gradients': {n: None if p.grad is None else p.grad.detach() for n, p in named},
        'rng': _rng_state()})
    dest = Path(path)
    fd, tmp = tempfile.mkstemp(prefix='.staig-checkpoint-', dir=str(dest.parent))
    try:
        with os.fdopen(fd, 'wb') as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, dest)  # atomic create, never replace even a symlink
    finally:
        os.unlink(tmp)


def _apply(payload, model, context, optimizer, named):
    model.load_state_dict(payload['model'], strict=True)
    context.load_state_dict(payload['context'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    modes = _module_modes(model, context)
    if set(modes) != set(payload['modes']) or any(type(v) is not bool for v in payload['modes'].values()):
        raise ValueError('module mode contract differs')
    for prefix, obj in (('model.', model), ('context.', context)):
        for name, module in obj.named_modules():
            module.training = payload['modes'][prefix + name]
    gradients = payload['gradients']
    if set(gradients) != {n for n, _ in named}:
        raise ValueError('gradient contract differs')
    for name, p in named:
        grad = gradients[name]
        if grad is not None and (not isinstance(grad, torch.Tensor) or grad.shape != p.shape or grad.dtype != p.dtype):
            raise ValueError('gradient shape or dtype differs')
        p.grad = None if grad is None else grad.detach().to(p.device).clone()


def load_joint_checkpoint(path, model, context, optimizer, *, architecture_id, preprocessing_id, map_location='cpu'):
    """Restore a trusted checkpoint into matching objects; return seed and epoch.

    Preflight uses deep copies to reject incompatible state before touching the
    supplied objects. RNG is restored last. Explicit external architecture and
    preprocessing IDs must identify the exact implementation/configuration and
    fitted transform, respectively; structural checks alone cannot prove identity.
    """
    named, groups = _objects(model, context, optimizer, architecture_id, preprocessing_id)
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get('format') != _FORMAT:
        raise ValueError('unsupported joint checkpoint')
    expected = _contract(model, context, optimizer, architecture_id, preprocessing_id, named, groups)
    if payload.get('contract') != expected:
        raise ValueError('joint checkpoint configuration contract differs')
    if any(type(payload.get(k)) is not int or payload[k] < 0 for k in ('seed', 'epoch')):
        raise ValueError('invalid training metadata')
    # Validate RNG without changing caller RNG even on an invalid checkpoint.
    original_rng = _rng_state()
    try:
        _restore_rng(payload['rng'])
    finally:
        _restore_rng(original_rng)
    m, c, o = copy.deepcopy((model, context, optimizer))
    copied_named, _ = _objects(m, c, o, architecture_id, preprocessing_id)
    _apply(payload, m, c, o, copied_named)
    _apply(payload, model, context, optimizer, named)
    _restore_rng(payload['rng'])
    return {'seed': payload['seed'], 'epoch': payload['epoch']}
