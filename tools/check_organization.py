"""Read-only candidate audit. Do not execute code from a data release or follow its links."""
import argparse
import csv
import json
import os
from pathlib import Path
import stat
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.catalog import catalog
from data_pipeline.local import check, fingerprint, mapping, parse, read, root, token
from data_pipeline.registry import organization


def relative(value):
    p = Path(value)
    check(not p.is_absolute() and p.parts and '..' not in p.parts and p.as_posix() == value,
          'invalid inventory path')
    return p


def audit(settings):
    check(not any(settings.get(k) for k in ('views', 'weights', 'observation_exports')),
          'not a discovery-only release')
    data = root(settings, 'data_root')
    release = data.parent
    source = root(settings, 'source_root')
    check(data.name == 'data' and root(settings, 'weights_root') == release / 'weights'
          and root(settings, 'run_root') == release / 'runs', 'wrong release roots')
    check(not release.is_relative_to(source) and not source.is_relative_to(release), 'overlapping roots')
    check({x.name for x in release.iterdir()} == {'README.md', 'index.html', 'data', 'weights', 'runs'},
          'unexpected release root')
    check({x.name for x in data.iterdir()} == {'raw', 'processed', 'targets', 'splits', 'restricted',
          'references', 'manifests', 'downloads'}, 'unexpected data layout')
    manifest = data / 'manifests'
    seal = manifest / 'checksums/organization.sha256'
    lines = read(seal, fingerprint(settings['organization_seal_sha256'])).decode().splitlines()
    sealed = {}
    for line in lines:
        digest, name = line.split('  ', 1)
        rel = relative(name)
        check(rel not in sealed, 'duplicate inventory entry')
        sealed[rel] = fingerprint(digest)
    actual, links = set(), set()
    for folder, dirs, files in os.walk(release, followlinks=False, onerror=_raise):
        base = Path(folder)
        check(not base.stat().st_mode & 0o077, 'public candidate directory')
        for name in dirs:
            check(not (base / name).is_symlink(), 'unexpected directory link')
        for name in files:
            p = base / name
            if p.is_symlink():
                links.add(p.relative_to(release))
            elif p != seal:
                actual.add(p.relative_to(release))
    check(actual == sealed.keys(), 'candidate file set changed')
    for rel, digest in sealed.items():
        check(not (release / rel).stat().st_mode & 0o077, 'public candidate metadata')
        read(release / rel, digest)
    version, studies = catalog(settings)
    check(all(x['training_approved'] == 'no' for x in studies.values()), 'candidate is not closed')
    by_id = organization(settings, version, studies)
    check(by_id, 'missing organization index')
    header = parse(read(manifest / 'catalog.json', settings['catalog_sha256']))
    for name, digest in header['files'].items():
        read(manifest / name, digest)
    record = parse(read(manifest / 'releases' / token(version) / 'release.json'))
    check(record['catalog_sha256'] == settings['catalog_sha256'] and
          record['organization_sha256'] == settings['organization_sha256'] and
          record['status'] == 'discovery_only' and record['version'] == version,
          'publication identity mismatch')
    check([source.stat().st_dev, source.stat().st_ino] == record['source_identity'],
          'source root changed')
    for key, item in by_id.items():
        for product in item['products']:
            info = parse(read(data / 'processed' / key / product / 'manifest.json'))
            check(info.get('dataset_id') == key and info.get('product_id') == product
                  and info.get('canonical_id') == item['canonical_id'] and info.get('state') == 'unverified'
                  and info.get('training_approved') is False, 'unverified product changed')
    expected, identities = set(), set()
    roles = {'raw': 'data/raw/', 'processed': 'data/processed/', 'reference': 'data/references/',
             'report': 'data/manifests/provenance/legacy_reports/'}
    with (manifest / 'files.tsv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t', strict=True):
            rel, origin = relative(row['view_path']), relative(row['source_rel'])
            key = row['dataset_id']
            check(rel not in expected and rel.as_posix().startswith(roles[row['role']]),
                  'unexpected source role or duplicate path')
            if row['role'] in ('raw', 'processed'):
                check(key in studies and studies[key]['scope'] != 'restricted', 'invalid study link')
            else:
                check(not key, 'unexpected study binding')
            path, raw = release / rel, source / origin
            check(path.is_symlink() and os.readlink(path) == str(raw) and raw.resolve(strict=True) == raw,
                  'changed link target')
            s = raw.lstat()
            identity = (s.st_dev, s.st_ino)
            check(stat.S_ISREG(s.st_mode) and identity not in identities and
                  (*identity, s.st_size, s.st_mtime_ns) == tuple(int(row[k]) for k in
                  ('dev', 'ino', 'bytes', 'mtime_ns')), 'source identity changed')
            check(not any(os.path.lexists(str(raw) + ext) for ext in
                          ('.aria2', '.part', '.tmp', '.partial', '.lftp-pget-status')), 'partial source')
            expected.add(rel)
            identities.add(identity)
    check(expected == links, 'candidate link set changed')
    return dict(version=version, studies=len(studies), links=len(links), sealed_files=len(actual),
                aliases=sum(k != v['canonical_id'] for k, v in by_id.items()),
                unverified_products=sum(len(v['products']) for v in by_id.values()),
                scope_review=sum(v['scope_review'] for v in by_id.values()),
                source_content_rehashed=False, training_approved=0)


def _raise(error):
    raise error


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(mapping(read(args.config.absolute(), limit=1024 * 1024)))))
    except (OSError, ValueError, KeyError, TypeError, csv.Error, RuntimeError) as exc:
        sys.exit(str(exc) if type(exc) is ValueError else 'invalid candidate or inaccessible asset')
