#!/usr/bin/env python3
"""Archived hospital ablation. State hashing is retained for synthetic tests."""
if __name__ == '__main__':
    raise SystemExit('Archived: hospital data are sealed. See docs/TASK_PROTOCOL.md.')
import hashlib
import json
import torch


def state_hash(module):
    h = hashlib.sha256()
    def add(value):
        if isinstance(value, torch.Tensor):
            a = value.detach().cpu().contiguous().numpy()
            h.update(b'tensor:'); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        elif isinstance(value, dict):
            h.update(b'dict:')
            for key in sorted(value): add(key); add(value[key])
            h.update(b'enddict')
        elif isinstance(value, (list, tuple)):
            h.update(type(value).__name__.encode())
            for item in value: add(item)
            h.update(b'endsequence')
        else:
            h.update(json.dumps(value, sort_keys=True, allow_nan=False).encode()); h.update(b';')
    add(module.state_dict())
    return h.hexdigest()


def main():
    raise PermissionError('Hospital data are sealed')
