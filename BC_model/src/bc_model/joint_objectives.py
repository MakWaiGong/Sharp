"""Names of existing trainer objectives, not claims of research-task support.

The private trainer keys are bound to v1 checkpoint digests and sampler seeds.
Translate only known objective fields, never patient, source or endpoint IDs.
"""
RECONSTRUCTION = 'masked_reconstruction'
MOMENTS = 'expression_moments'
DIRECT_RESPONSE = 'direct_response'
V1_KEYS = {RECONSTRUCTION: 'A', MOMENTS: 'B', DIRECT_RESPONSE: 'C'}
_NAMES = {key: name for name, key in V1_KEYS.items()}


def objective_name(value):
    if isinstance(value, str):
        if value in V1_KEYS:
            return value
        if value in _NAMES:
            return _NAMES[value]
    raise ValueError('invalid engineering objective')


def named_rows(rows):
    return [{**row, 'task': objective_name(row['task'])} for row in rows]
