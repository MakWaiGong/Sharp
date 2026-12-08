"""Aggregate-only evaluation helpers; no fitting or patient-level output."""
import math


def response_curve(rows, edges=None):
    """Rows are unique (patient_id, binary label, probability) tuples."""
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('duplicate patient in response endpoint')
    if any(type(y) not in (int, float, bool) or y not in (0, 1) or
           type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
           for _, y, p in rows):
        raise ValueError('invalid binary response or probability')
    n = len(rows)
    positive = sum(int(r[1]) for r in rows)
    negative = n - positive
    result = {'n': n, 'positive': positive, 'negative': negative,
              'roc': {'status': 'unavailable: requires both classes', 'points': []},
              'pr': {'status': 'unavailable: requires both classes', 'points': [], 'average_precision': None},
              'calibration': {'status': 'unavailable: no fixed calibration edges', 'bins': []}}
    if positive and negative:
        tp = fp = 0
        roc = [{'fpr': 0., 'tpr': 0.}]
        pr = [{'recall': 0., 'precision': 1.}]
        ap = 0.
        for score in sorted({r[2] for r in rows}, reverse=True):
            group = [r for r in rows if r[2] == score]
            dt = sum(int(r[1]) for r in group)
            tp += dt
            fp += len(group) - dt
            roc.append({'fpr': fp / negative, 'tpr': tp / positive})
            pr.append({'recall': tp / positive, 'precision': tp / (tp + fp)})
            ap += dt / positive * tp / (tp + fp)
        result['roc'] = {'status': 'available', 'points': roc}
        result['pr'] = {'status': 'available', 'points': pr, 'average_precision': ap,
                        'method': 'non-interpolated average precision; ties grouped'}
    if edges is not None:
        if (not isinstance(edges, list) or len(edges) < 2 or edges[0] != 0 or edges[-1] != 1 or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in edges) or
            any(a >= b for a, b in zip(edges, edges[1:]))):
            raise ValueError('calibration edges must increase from 0 to 1')
        bins = []
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            selected = [(y, p) for _, y, p in rows if lo <= p and (p < hi or (i == len(edges)-2 and p == hi))]
            count = len(selected)
            bins.append({'lower': lo, 'upper': hi, 'n': count,
                         'mean_probability': sum(p for _, p in selected)/count if count else None,
                         'observed_fraction': sum(y for y, _ in selected)/count if count else None})
        result['calibration'] = {'status': 'available' if n else 'unavailable: no matching patients',
                                 'edges': edges, 'bins': bins}
    return result


def km_curve(rows, rule):
    """Rows are unique (patient_id, time, event, risk) tuples."""
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('duplicate patient in survival endpoint/bin')
    result = {'n': len(rows), 'status': 'unavailable: missing explicit risk rule', 'groups': {}}
    if rule is None:
        return result
    required = {'threshold', 'source', 'bin_index', 'time_edges', 'terminal_definition'}
    if not isinstance(rule, dict) or set(rule) != required:
        raise ValueError('KM rule must provide threshold, source, bin_index, time_edges and terminal_definition')
    t = rule['threshold']
    if (type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= 1 or
        not isinstance(rule['source'], str) or not rule['source'].strip() or
        not isinstance(rule['terminal_definition'], str) or not rule['terminal_definition'].strip() or
        type(rule['bin_index']) is not int or rule['bin_index'] < 0 or
        not isinstance(rule['time_edges'], list) or len(rule['time_edges']) < 2 or
        rule['bin_index'] >= len(rule['time_edges'])-1 or
        any(type(x) not in (int, float) or not math.isfinite(x) for x in rule['time_edges']) or
        rule['time_edges'][0] != 0 or any(a >= b for a, b in zip(rule['time_edges'], rule['time_edges'][1:]))):
        raise ValueError('invalid or incomplete KM rule')
    if any(type(time) not in (int, float) or not math.isfinite(time) or time < 0 or
           type(event) not in (int, float, bool) or event not in (0, 1) or
           type(risk) not in (int, float) or not math.isfinite(risk) or not 0 <= risk <= 1
           for _, time, event, risk in rows):
        raise ValueError('invalid survival record')
    groups = {}
    for name, high in (('low', False), ('high', True)):
        subset = [(time, int(event)) for _, time, event, risk in rows if (risk >= t) == high]
        survival = 1.
        points = []
        for time in sorted({time for time, _ in subset}):
            at_risk = sum(x >= time for x, _ in subset)
            events = sum(e for x, e in subset if x == time)
            censored = sum(1-e for x, e in subset if x == time)
            survival *= 1 - events / at_risk
            points.append({'time': time, 'at_risk': at_risk, 'events': events,
                           'censored': censored, 'survival': survival})
        groups[name] = {'n': len(subset), 'points': points}
    result.update({'rule': rule, 'groups': groups,
                   'status': 'available' if all(g['n'] for g in groups.values()) else 'unavailable: empty risk group',
                   'notice': 'Descriptive only, not causal. Rule source is caller-declared; hashing does not prove prospective freezing.'})
    return result


def validate_config(config):
    if not isinstance(config, dict) or set(config) - {'calibration_edges', 'km_rules'}:
        raise ValueError('invalid curve config keys')
    if 'calibration_edges' in config:
        response_curve([], config['calibration_edges'])
    rules = config.get('km_rules', [])
    if not isinstance(rules, list):
        raise ValueError('km_rules must be a list')
    seen = set()
    for entry in rules:
        if not isinstance(entry, dict) or set(entry) != {'dataset_id', 'endpoint', 'rule'}:
            raise ValueError('KM entry requires dataset_id, endpoint and rule')
        ep = entry['endpoint']
        if (not isinstance(entry['dataset_id'], str) or not entry['dataset_id'].strip() or
            not isinstance(ep, dict) or set(ep) != {'type', 'value'} or
            not ((ep['type'] == 'string' and isinstance(ep['value'], str) and ep['value'].strip()) or
                 (ep['type'] == 'integer' and type(ep['value']) is int and ep['value'] >= 0))):
            raise ValueError('invalid dataset or typed endpoint')
        rule = entry['rule']
        km_curve([], rule)
        if rule is None:
            raise ValueError('KM rule cannot be null')
        key = (entry['dataset_id'], ep['type'], ep['value'], rule['bin_index'], tuple(rule['time_edges']))
        if key in seen:
            raise ValueError('duplicate KM rule')
        seen.add(key)


def aggregate(records, samples, response_rows, survival_groups, config):
    validate_config(config)
    result = {'schema_version': 1, 'by_dataset': {},
              'notice': 'Aggregate only; hashes do not prove prospective freezing or independence.'}
    for dataset in sorted({r.dataset_id for r in records}):
        ids = {r.patient_id for r in records if r.dataset_id == dataset}
        response = {}
        for endpoint in sorted({x[1] for x in response_rows if x[0] in ids}):
            rows = [(pid, label, probability) for pid, ep, label, probability in response_rows if pid in ids and ep == endpoint]
            item = response_curve(rows, config.get('calibration_edges'))
            item.update({'patients_total': len(ids), 'patients_missing': len(ids)-len(rows)})
            response[str(endpoint)] = item
        km = []
        for (kind, value, index, edges), all_rows in sorted(survival_groups.items(), key=lambda x: (x[0][0], str(x[0][1]), x[0][2:])):
            rows = [row for row in all_rows if row[0] in ids]
            if not rows:
                continue
            matching = [x['rule'] for x in config.get('km_rules', []) if x['dataset_id'] == dataset and
                        x['endpoint'] == {'type': kind, 'value': value} and x['rule']['bin_index'] == index and
                        x['rule']['time_edges'] == list(edges)]
            item = km_curve(rows, matching[0] if matching else None)
            item.update({'endpoint': {'type': kind, 'value': value}, 'bin_index': index,
                         'time_edges': list(edges), 'patients_total': len(ids), 'patients_missing': len(ids)-len(rows)})
            km.append(item)
        comparison = {}
        for pred, base, mask in [('prediction_vs_followup', 'no_change_vs_followup', 'same as prediction'),
                                 ('ecm_vs_followup', 'ecm_no_change_vs_followup', 'same as ECM prediction')]:
            paired = [x for x in samples if x['dataset_id'] == dataset and x[pred]['status'] == 'available'
                      and x[base]['status'] == 'available' and x[base].get('mask_basis') == mask]
            metrics = {}
            for name in ('mean_absolute_mean_error', 'mean_absolute_variance_error', 'mean_wasserstein_1'):
                values = [(x[pred][name], x[base][name]) for x in paired]
                metrics[name] = {'model': sum(a for a, b in values)/len(values) if values else None,
                                 'no_change': sum(b for a, b in values)/len(values) if values else None}
            comparison[pred] = {'status': 'available' if paired else 'unavailable: no matched sample',
                'samples_total': sum(x['dataset_id'] == dataset for x in samples), 'samples_evaluable': len(paired),
                'patients_evaluable': len({x['patient_id'] for x in paired}),
                'aggregation': 'equal matched sample weight; same feature mask', 'metrics': metrics}
        result['by_dataset'][dataset] = {'patients_total': len(ids), 'response_by_endpoint': response,
            'response_status': 'per endpoint' if response else 'unavailable: no matching response',
            'survival_by_endpoint_bin': km,
            'survival_status': 'per endpoint/bin' if km else 'unavailable: no matching survival',
            'matched_no_change': comparison}
    return result
