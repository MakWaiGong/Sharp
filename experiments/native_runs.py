"""Typed submissions: write once, bind the whole view, never open answers."""
import json
from importlib import import_module
from pathlib import Path

from data_pipeline.local import check, fingerprint, parse, read, token
from data_pipeline.native import exact
from data_pipeline.native_views import MAX_DOCUMENT, bounded_document, operator_view
from .submission import seal


RUN_KEYS = {'run_id', 'method', 'code_sha256', 'config_sha256'}


def run_identity(item):
    exact(item, RUN_KEYS)
    token(item['run_id'])
    token(item['method'])
    fingerprint(item['code_sha256'])
    fingerprint(item['config_sha256'])
    return item


def validation(view, predictions):
    view.require_evaluable()
    exact(predictions, {'units'})
    check(type(predictions['units']) is dict and predictions['units'].keys() == view.roster['units'].keys(),
          'incomplete or unexpected prediction units')
    # This import can only resolve built-in names checked by Catalog. Validators are pure.
    module = import_module('evaluation.' + view.row['family'])
    module.validate(view.protocol, view.roster, predictions)
    return module


def receipt(run_id, view, sha):
    units = view.roster['units']
    return dict(run_id=run_id, view_sha256=view.pin, entry_id=view.row['entry_id'], sha256=sha,
                units=len(units), rows=sum(len(u['sample_ids']) for u in units.values()),
                scored=False, truth_opened=False, rankable=False, purpose=view.doc['purpose'])


def submit(settings, view_id, *, method, run_id, predictions):
    view = operator_view(settings, view_id, method)
    view.verify_inputs()
    if isinstance(predictions, (str, Path)):
        predictions = parse(read(Path(predictions).absolute(), limit=MAX_DOCUMENT))
    exact(predictions, {'view_sha256', 'code_sha256', 'config_sha256', 'units'})
    check(predictions['view_sha256'] == view.pin, 'predictions for a different view')
    identity = run_identity(dict(method=method, run_id=run_id, code_sha256=predictions['code_sha256'],
                                 config_sha256=predictions['config_sha256']))
    # Validate the serialized representation, not potentially mutable Python inputs.
    body = {'schema': 2, **view.binding, **identity, 'units': predictions['units']}
    payload = (json.dumps(body, allow_nan=False, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    check(len(payload) <= MAX_DOCUMENT, 'submission too large')
    validation(view, {'units': parse(payload)['units']})
    return receipt(run_id, view, seal(view.runs, run_id, payload))


def checked(view, run_id, method, pin, *, planned=None):
    view.require_evaluable()
    body = bounded_document(view.runs / token(run_id) / 'submission.json', pin)
    exact(body, view.binding.keys() | RUN_KEYS | {'schema', 'units'})
    identity = run_identity({k: body[k] for k in RUN_KEYS})
    check(type(body['schema']) is int and body['schema'] == 2 and body['run_id'] == run_id
          and body['method'] == token(method) and all(type(body[k]) is type(v) and body[k] == v
                                                     for k, v in view.binding.items()),
          'native submission binding mismatch')
    check(planned is None or planned == identity, 'frozen method or configuration changed')
    pred = {'units': body['units']}
    validator = validation(view, pred)
    return pred, validator


def verify(settings, view_id, *, method, run_id, expected_sha256):
    view = operator_view(settings, view_id, method)
    view.verify_inputs()
    checked(view, run_id, method, expected_sha256)
    return receipt(run_id, view, expected_sha256)
