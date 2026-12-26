"""Strict stdlib JSON input shared by both protocol CLIs."""
import json
import sys


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def read_json(path):
    if path == '-':
        text = sys.stdin.read()
    else:
        with open(path, encoding='utf-8') as handle:
            text = handle.read()
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_constant)
