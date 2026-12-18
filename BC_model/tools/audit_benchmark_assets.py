"""Offline integrity audit and re-aggregation of published, nonclinical CSV tables.

Never imports upstream projects, loads weights, extracts archives, deserializes
pickles, or reads a patient table. Large data files are hashed as bytes only.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile

LOCK = Path(__file__).resolve().parents[1] / 'configs' / 'benchmark_assets_v1.json'


def checked(root, name, sha, size=None):
    path = root / name
    if (root not in path.resolve().parents or path != path.resolve() or not path.is_file()
            or (size is not None and path.stat().st_size != size)):
        raise ValueError(f'Unexpected file or size: {name}')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise ValueError(f'Hash mismatch: {name}')
    return path


def csv_rows(archive, name):
    if archive.getinfo(name).file_size > 1024 * 1024:
        raise ValueError('Unexpected results file size')
    with archive.open(name) as handle:
        return list(csv.DictReader(io.TextIOWrapper(handle, encoding='utf-8-sig')))


def public_results(probe_zip, dynamics_zip):
    with zipfile.ZipFile(probe_zip) as archive:
        rows = csv_rows(archive, 'zenodo_release_20261210/benchmark/linear_probe_per_cohort.csv')
    groups = {}
    for row in rows:
        scores = groups.setdefault(row['representation'], {})
        value = float(row['macro_f1'])
        if row['cohort'] in scores or not 0 <= value <= 1:
            raise ValueError('Duplicate cohort or invalid F1')
        scores[row['cohort']] = value
    if len(groups) != 3 or any(len(s) != 9 or s.keys() != next(iter(groups.values())).keys()
                               for s in groups.values()):
        raise ValueError('Expected three representations over the same nine cohorts')
    probe = {name: {'nine_cohort_equal_mean': statistics.fmean(scores.values()),
                    'danenberg2022breast': scores['danenberg2022breast']} for name, scores in groups.items()}
    dynamic = {}
    with zipfile.ZipFile(dynamics_zip) as archive:
        for model in ('NicheFlow', 'RPCFlow', 'SPFlow'):
            rows = csv_rows(archive, f'eval_main/{model}_GLVFM_MED.csv')
            if len(rows) != 5 or len({r['run_id'] for r in rows}) != 5:
                raise ValueError('Expected five distinct original runs')
            dynamic[model] = {}
            for key in ('test/x/mae', 'test/nn_class/f1', 'test/spd/mean'):
                values = [float(r[key]) for r in rows]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError('Nonfinite result')
                dynamic[model][key] = statistics.fmean(values)
    return {'published_probe_macro_f1': probe, 'published_med_glvfm_five_run_mean': dynamic}


def audit(root):
    root = root.resolve(strict=True)
    lock = json.loads(LOCK.read_bytes())
    total = 0
    for repo in lock['sources']:
        manifest = json.loads(checked(root, repo['manifest'], repo['sha256']).read_bytes())
        if any(repo[k] != manifest[k] for k in ('repo', 'commit', 'scope', 'license', 'included_blob_count')):
            raise ValueError('Source receipt does not match lock')
        directory = root / 'upstream' / repo['repo'].replace('/', '__')
        if directory.resolve() != directory or root not in directory.parents:
            raise ValueError('Unexpected source path')
        expected = {item['path'] for item in manifest['files']}
        actual = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file() or p.is_symlink()}
        if actual != expected or len(expected) != repo['included_blob_count']:
            raise ValueError('Source inventory changed: ' + repo['repo'])
        for item in manifest['files']:
            checked(directory, item['path'], item['sha256'], item['bytes'])
            total += 1
    results = {}
    for entry in lock['artifacts']:
        path = checked(root, entry['path'], entry['sha256'], entry['bytes'])
        if entry['kind'].startswith('published_'):
            results[entry['kind']] = path
    return {'scope': 'inventory_and_published_aggregates_only', 'models_executed': False,
            'repositories': len(lock['sources']), 'source_files': total, 'artifacts': len(lock['artifacts']),
            **public_results(results['published_probe_results'], results['published_dynamics_results'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
