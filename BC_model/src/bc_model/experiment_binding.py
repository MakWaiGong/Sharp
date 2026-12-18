"""Read-only consistency checks for aggregate evaluation provenance.

Hashes are not signatures: without an independently trusted report digest they
cannot authenticate aggregate values, identities, or prospective rule freezing.
"""
import math
import hashlib
import hmac
import re
import json
from pathlib import Path

from . import experiment_curves, publication_plots as plots, virtual_evaluate as ev
from .feature_registry import FeatureRegistry



def _obj(v, required, optional=()):
    if not isinstance(v, dict) or not set(required) <= set(v) or set(v) - set(required) - set(optional):
        raise ValueError('invalid aggregate schema')
    return v


def _num(v, nullable=False):
    if v is None and nullable:
        return None
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError('invalid number')
    return v


def _id(v):
    if not isinstance(v, str) or not v.strip() or len(v) > 128 or any(ord(c) < 32 for c in v):
        raise ValueError('invalid identifier')
    return v


def _status(v):
    allowed = {'available', 'per endpoint', 'per endpoint/bin', 'unavailable: requires both classes',
               'unavailable: no fixed calibration edges', 'unavailable: no matching patients',
               'unavailable: missing explicit risk rule', 'unavailable: empty risk group',
               'unavailable: no matching response', 'unavailable: no matching survival',
               'unavailable: no matched sample'}
    if v not in allowed:
        raise ValueError('invalid status')
    return v


def _points(v, fields, nullable=()):
    if not isinstance(v, list):
        raise ValueError('invalid list')
    return [{k: _num(_obj(row, fields)[k], k in nullable) for k in fields} for row in v]


def _project_moments(moments, datasets):
    """Return only validated patient-level errors. Never treat moments as sampled W1."""
    _obj(moments, datasets.keys())
    for dataset, group in moments.items():
        _obj(group, ('mean', 'variance'))
        projected = datasets[dataset]['patient_moment_controls'] = {}
        for moment, entry in group.items():
            counts = ('samples_total', 'samples_evaluable', 'patients_total', 'patients_evaluable')
            _obj(entry, (*counts, 'aggregation', 'status', 'metrics'))
            if any(type(entry[k]) is not int or entry[k] < 0 for k in counts):
                raise ValueError('invalid moment counts')
            total, eligible, patients, measured = (entry[k] for k in counts)
            if not (measured <= patients == datasets[dataset]['patients_total'] <= total
                    and measured <= eligible <= total and bool(measured) == bool(eligible)
                    and total == datasets[dataset]['matched_no_change']['prediction_vs_followup']['samples_total']
                    and patients-measured <= total-eligible):
                raise ValueError('inconsistent moment coverage')
            expected = 'available' if measured else 'unavailable: no evaluable patients'
            if entry['aggregation'] != ev.MOMENT_AGGREGATION or entry['status'] != expected:
                raise ValueError('invalid moment scope')
            errors = {}
            for kind, item in _obj(entry['metrics'], ('mae', 'mse')).items():
                _obj(item, ('model', 'no_change', 'ratio', 'ratio_unavailable_reason'))
                model, base, ratio = (_num(item[k], True) for k in ('model','no_change','ratio'))
                if measured:
                    if model is None or base is None or min(model, base) < 0:
                        raise ValueError('invalid moment errors')
                elif model is not None or base is not None:
                    raise ValueError('unsupported moment errors')
                reason = 'no evaluable patients' if not measured else 'zero no-change baseline' if base == 0 else None
                expected_ratio = None if reason else model / base
                if item['ratio_unavailable_reason'] != reason or ratio != expected_ratio:
                    raise ValueError('invalid moment ratio')
                errors[kind] = {'model': model, 'no_change': base}
            projected[moment] = {**{k: entry[k] for k in counts}, 'metrics': errors, 'status': expected}


def _project(aggregate):
    _obj(aggregate, ('schema_version', 'by_dataset', 'binding', 'config'), ('notice','moment_comparisons_by_dataset'))
    if type(aggregate['schema_version']) is not int or aggregate['schema_version'] != 1 or not isinstance(aggregate['by_dataset'], dict):
        raise ValueError('invalid aggregate')
    out = {'schema_version': 1, 'by_dataset': {}}
    for dataset, data in aggregate['by_dataset'].items():
        _id(dataset)
        _obj(data, ('patients_total', 'response_by_endpoint', 'response_status', 'survival_by_endpoint_bin', 'survival_status', 'matched_no_change'))
        if not isinstance(data['response_by_endpoint'], dict) or not isinstance(data['survival_by_endpoint_bin'], list):
            raise ValueError('invalid endpoints')
        entry = {'patients_total': _num(data['patients_total']), 'response_status': _status(data['response_status']), 'survival_status': _status(data['survival_status']), 'response_by_endpoint': {}, 'survival_by_endpoint_bin': []}
        for endpoint, response in data['response_by_endpoint'].items():
            _id(endpoint)
            _obj(response, ('n', 'positive', 'negative', 'roc', 'pr', 'calibration', 'patients_total', 'patients_missing'))
            r = {k: _num(response[k]) for k in ('n', 'positive', 'negative', 'patients_total', 'patients_missing')}
            for name, fields in (('roc', ('fpr', 'tpr')), ('pr', ('recall', 'precision'))):
                curve = _obj(response[name], ('status', 'points'), ('average_precision', 'method') if name == 'pr' else ())
                r[name] = {'status': _status(curve['status']), 'points': _points(curve['points'], fields)}
                if 'average_precision' in curve:
                    r[name]['average_precision'] = _num(curve['average_precision'], True)
            cal = _obj(response['calibration'], ('status', 'bins'), ('edges',))
            r['calibration'] = {'status': _status(cal['status']), 'bins': _points(cal['bins'], ('lower', 'upper', 'n', 'mean_probability', 'observed_fraction'), ('mean_probability', 'observed_fraction'))}
            if 'edges' in cal:
                if not isinstance(cal['edges'], list): raise ValueError('invalid edges')
                r['calibration']['edges'] = [_num(x) for x in cal['edges']]
            entry['response_by_endpoint'][endpoint] = r
        for km in data['survival_by_endpoint_bin']:
            _obj(km, ('n', 'status', 'groups', 'endpoint', 'bin_index', 'time_edges', 'patients_total', 'patients_missing'), ('rule', 'notice'))
            ep = _obj(km['endpoint'], ('type', 'value'))
            if ep['type'] == 'string': _id(ep['value'])
            elif ep['type'] != 'integer' or type(ep['value']) is not int or ep['value'] < 0: raise ValueError('invalid endpoint')
            if not isinstance(km['time_edges'], list): raise ValueError('invalid edges')
            groups = km['groups']
            if not isinstance(groups, dict) or set(groups) not in (set(), {'low', 'high'}): raise ValueError('invalid groups')
            k = {key: _num(km[key]) for key in ('n', 'bin_index', 'patients_total', 'patients_missing')}
            k.update({'status': _status(km['status']), 'endpoint': dict(ep), 'time_edges': [_num(x) for x in km['time_edges']], 'groups': {}})
            for group, values in groups.items():
                _obj(values, ('n', 'points'))
                k['groups'][group] = {'n': _num(values['n']), 'points': _points(values['points'], ('time', 'at_risk', 'events', 'censored', 'survival'))}
            if 'rule' in km:
                rule = _obj(km['rule'], ('threshold', 'source', 'bin_index', 'time_edges', 'terminal_definition'))
                experiment_curves.km_curve([], rule)
                k['rule'] = {'threshold': _num(rule['threshold']), 'bin_index': _num(rule['bin_index']), 'time_edges': [_num(x) for x in rule['time_edges']]}
            entry['survival_by_endpoint_bin'].append(k)
        comps = _obj(data['matched_no_change'], ('prediction_vs_followup', 'ecm_vs_followup'))
        entry['matched_no_change'] = {}
        for name, comp in comps.items():
            _obj(comp, ('status', 'samples_total', 'samples_evaluable', 'patients_evaluable', 'aggregation', 'metrics'))
            if comp['aggregation'] != 'equal matched sample weight; same feature mask':
                raise ValueError('invalid aggregation method')
            metrics = _obj(comp['metrics'], ('mean_absolute_mean_error', 'mean_absolute_variance_error', 'mean_wasserstein_1'))
            c = {key: _num(comp[key]) for key in ('samples_total', 'samples_evaluable', 'patients_evaluable')}
            c.update({'status': _status(comp['status']), 'aggregation': 'equal matched sample weight; same feature mask', 'metrics': {}})
            for key, value in metrics.items():
                _obj(value, ('model', 'no_change'))
                c['metrics'][key] = {x: _num(value[x], True) for x in ('model', 'no_change')}
            entry['matched_no_change'][name] = c
        out['by_dataset'][dataset] = entry
    if 'moment_comparisons_by_dataset' in aggregate:
        _project_moments(aggregate['moment_comparisons_by_dataset'], out['by_dataset'])
    return out


def verify_context(prediction_dir, evaluation_path, manifest_path, registry_path, curve_config_path, *, expected_split, expected_report_sha256):
    """Return ok, reasons and aggregate; aggregate is withheld on any failure."""
    failure = {'ok': False, 'reasons': ['binding verification failed'], 'aggregate': None}
    if not isinstance(expected_report_sha256, str) or re.fullmatch(r'[0-9a-f]{64}', expected_report_sha256) is None:
        return {'ok': False, 'reasons': ['invalid expected report digest'], 'aggregate': None}
    if expected_split not in ('train', 'validation', 'test'):
        return {'ok': False, 'reasons': ['invalid expected split'], 'aggregate': None}
    if any(x is None or str(x) == '' for x in (prediction_dir, evaluation_path, manifest_path, registry_path, curve_config_path)):
        return {'ok': False, 'reasons': ['missing required context'], 'aggregate': None}
    try:
        root = Path(prediction_dir).expanduser().absolute()
        ev._reject_symlinks(root)
        report_path = Path(evaluation_path).expanduser().absolute()
        if report_path.is_dir():
            report_path = report_path / 'evaluation.json'
        with plots._open_bounded(report_path, plots.MAX_JSON_BYTES) as handle:
            digest = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                size += len(chunk)
                if size > plots.MAX_JSON_BYTES:
                    return failure
                digest.update(chunk)
            if not hmac.compare_digest(digest.hexdigest(), expected_report_sha256):
                return failure
            handle.seek(0)
            raw = handle.read(plots.MAX_JSON_BYTES + 1)
            if len(raw) > plots.MAX_JSON_BYTES or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_report_sha256):
                return failure
        decoder = json.JSONDecoder(object_pairs_hook=ev._unique_pairs, parse_constant=ev._bad_constant, parse_float=ev._finite_float)
        report = plots._evaluation_top_level(raw.decode('utf-8'), decoder, {'split', 'experiment_aggregates'})
        aggregate = report['experiment_aggregates']
        binding = _obj(aggregate['binding'], ('manifest_sha256', 'registry_sha256', 'prediction_checkpoint_sha256', 'prediction_artifacts_sha256', 'split', 'selected_payload_sha256', 'config_sha256'))
        split = report['split']
        if split != expected_split or binding['split'] != split:
            return failure
        mp = Path(manifest_path).expanduser().resolve(strict=True)
        rp = Path(registry_path).expanduser().resolve(strict=True)
        cp = Path(curve_config_path).expanduser().resolve(strict=True)
        document, manifest_hash = ev._read_json_path(mp, 'manifest')
        config, config_hash = ev._read_json_path(cp, 'curve config')
        experiment_curves.validate_config(config)
        registry_file_hash = plots._sha(rp)
        registry = FeatureRegistry.load(rp)
        if plots._sha(rp) != registry_file_hash:
            return failure
        overview = plots._read_json(root / 'overview.json')
        oh = overview['hashes']
        if (overview['split'] != split or oh['manifest_sha256'] != manifest_hash or
                oh['registry_sha256'] != registry.sha256 or oh['registry_file_sha256'] != registry_file_hash or
                binding['manifest_sha256'] != manifest_hash or binding['registry_sha256'] != registry.sha256 or
                binding['config_sha256'] != config_hash or aggregate['config'] != config or
                not oh['checkpoint_sha256'] or binding['prediction_checkpoint_sha256'] != oh['checkpoint_sha256']):
            return failure
        artifacts = binding['prediction_artifacts_sha256']
        if not isinstance(artifacts, dict) or not plots._bound_artifacts(root, overview, artifacts, {'sources': {}}):
            return failure
        # Reject stale/extra artifact entries rather than accepting a subset.
        expected = {'overview.json'}
        for name in overview['patient_reports']:
            patient = plots._read_json(plots._artifact(root, name, 'patient', 'json'))
            expected.add(name)
            for sample in patient['sample_reports']:
                detail = plots._read_json(plots._artifact(root, sample, 'sample', 'json'))
                expected.update((sample, detail['npz']))
        if set(artifacts) != expected:
            return failure
        sources = ev._source_paths(document, mp, split)
        if not sources:
            return failure
        selected = sorted(({'kind': kind, 'sha256': digest} for _, kind, _, digest in sources), key=lambda x: (x['kind'], x['sha256']))
        if binding['selected_payload_sha256'] != selected:
            return failure
        if plots._sha(mp) != manifest_hash or plots._sha(cp) != config_hash or any(plots._sha(p) != digest for _, _, p, digest in sources):
            return failure
        return {'ok': True, 'reasons': [], 'aggregate': _project(aggregate)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, OverflowError, RecursionError):
        return failure
