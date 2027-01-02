"""One row per method and metric, without pooling endpoints or choosing winners."""
import csv
import io
import json
import math

from data_pipeline.local import check, fingerprint, token
from evaluation.native_batch import digest


def compare(report, *, expected_sha256):
    """Only an independently pinned, internally complete single batch is comparable."""
    pin = fingerprint(expected_sha256)
    check(type(report) is dict and report.get('report_sha256') == pin and
          digest({k: v for k, v in report.items() if k != 'report_sha256'}) == pin,
          'unverified native report')
    check(report.get('scored') is True and report.get('complete') is True
          and report.get('rankable') is False and report['purpose'] in ('development', 'synthetic')
          and report['runs'] and report['n_runs'] == len(report['runs']), 'incomplete native report')
    rows = []
    metrics = list(report['runs'][0]['metrics'])
    seen = set()
    for run in report['runs']:
        rid = token(run['run_id'])
        check(rid not in seen and run['complete'] is True and metrics
              and set(metrics) == run['metrics'].keys(), 'mixed metrics or incomplete runs')
        seen.add(rid)
        for name in metrics:
            value = run['metrics'][name]
            check(type(value) in (float, int) and math.isfinite(value), 'undefined value; no comparison')
            rows.append({'batch_id': token(report['batch_id']), 'purpose': report['purpose'],
                         'entry_id': token(report['entry_id']), 'protocol_id': token(report['protocol_id']),
                          'data_version': token(report['data_version']), 'split_version': token(report['split_version']),
                         'fold': report['fold'], 'effective_fold': report['effective_fold'],
                         'view_sha256': fingerprint(report['view_sha256']), 'run_id': rid,
                         'method': token(run['method']), 'metric': name, 'value': value,
                         'counts': run['counts'], 'report_sha256': pin})
    return {'count': len(rows), 'rows': rows, 'rankable': False}


def as_tsv(result):
    def safe(v):
        if isinstance(v, dict):
            return json.dumps(v, ensure_ascii=False, allow_nan=False, sort_keys=True)
        if isinstance(v, str) and v.lstrip().startswith(('=', '-', '+', '@')):
            return "'" + v
        return v
    stream = io.StringIO(newline='')
    columns = list(result['rows'][0])
    writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
    writer.writerow(columns)
    for row in result['rows']:
        writer.writerow([safe(row[k]) for k in columns])
    return stream.getvalue()
