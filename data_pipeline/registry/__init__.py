"""Study-level discovery and local download destinations. No automatic import."""
import os
import stat

from ..catalog import catalog
from ..local import check, fingerprint, grants, parse, read, root, token


def organization(settings, version, studies):
    """Validate a separate, optional, digest-pinned inventory. Never open a matrix."""
    pin = settings.get('organization_sha256')
    if pin is None:
        return {}
    raw = read(root(settings, 'data_root') / 'manifests/organization.json', fingerprint(pin))
    obj = parse(raw)
    check(isinstance(obj, dict) and set(obj) == {'schema', 'version', 'catalog_sha256', 'studies'}
          and type(obj['schema']) is int and obj['schema'] == 1 and obj['version'] == version
          and obj['catalog_sha256'] == settings['catalog_sha256'] and isinstance(obj['studies'], list),
          'organization binding mismatch')
    by_id, aliases = {}, set()
    for item in obj['studies']:
        check(isinstance(item, dict) and item.keys() == {
            'dataset_id', 'canonical_id', 'products', 'scope_review'}, 'invalid inventory row')
        key, alias = token(item['dataset_id']), token(item['canonical_id'])
        check(key in studies and key not in by_id and alias not in aliases
              and (alias == key or alias not in studies), 'ambiguous study alias')
        products = item['products']
        check(type(item['scope_review']) is bool and isinstance(products, list)
              and len(products) == len({token(p) for p in products}), 'invalid product inventory')
        if studies[key]['scope'] == 'restricted':
            check(alias == key and not products and not item['scope_review'], 'restricted study detail')
        by_id[key] = item
        aliases.add(alias)
    check(by_id.keys() == studies.keys(), 'incomplete study inventory')
    return by_id


def discover(version, records, *, scope=None, search='', platform=None):
    hits = []
    terms = search.casefold().split()
    for row in records.values():
        if scope and row['scope'] != scope:
            continue
        if platform and platform.casefold() not in row['platform'].casefold():
            continue
        text = ' '.join(str(v) for v in row.values()).casefold()
        if all(term in text for term in terms):
            hits.append(row)
    return {'version': version, 'count': len(hits), 'datasets': hits}


class Data:
    def __init__(self, settings):
        self._settings = settings

    def prepare_download(self, batch):
        """Prepare a local destination and a matching log, preserving existing bytes."""
        batch = token(batch)
        settings = self._settings()
        check(settings.get('organization_seal_sha256') is None, 'discovery-only release')
        base = root(settings, 'data_root') / 'downloads'
        check(base.is_dir() and base.resolve() == base, 'expected a real downloads directory')
        folder = base / 'staging' / batch
        log = base / 'logs' / (batch + '.log')
        for path in (base / 'staging', base / 'logs', folder):
            check(path.resolve() == path, 'linked download directory')
            path.mkdir(mode=0o700, exist_ok=True)
            check(path.resolve() == path and path.is_dir(), 'invalid download directory')
        try:
            fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            info = log.lstat()
            check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and log.resolve() == log,
                  'expected a standalone download log')
        else:
            os.close(fd)
        return {'directory': str(folder), 'log': str(log)}

    def _inventory(self):
        settings = self._settings()
        version, records = catalog(settings)
        for key, extra in organization(settings, version, records).items():
            records[key].update(extra)
        return version, records

    def search(self, *, scope=None, search='', platform=None):
        """Filters apply to study metadata only; no patient or measurement claims."""
        return discover(*self._inventory(), scope=scope, search=search, platform=platform)

    def describe(self, dataset_id, *, version):
        actual, records = self._inventory()
        check(actual == version, 'catalog version mismatch')
        token(dataset_id)
        for key, row in records.items():
            if dataset_id in (key, row.get('canonical_id')):
                return {'version': actual, **row}
        raise ValueError('unknown dataset')

    def read_observation(self, dataset_id, *, version, product_id, obs_ids=None, feature_ids=None):
        """Read one separately approved research export, not a training view or raw path."""
        settings = self._settings()
        key = token(dataset_id), token(version), token(product_id)
        allowed = grants(settings, 'observation_exports', ('dataset_id', 'version', 'product_id'))
        check(key in allowed and settings.get('organization_seal_sha256') is None,
              'no observation export grant')
        actual, records = catalog(settings)
        study = records.get(dataset_id)
        check(actual == version and study and study['scope'] != 'restricted'
              and study['status'] == 'verified', 'study not eligible for research export')
        folder = root(settings, 'data_root') / 'processed' / dataset_id / product_id
        manifest = parse(read(folder / 'manifest.json', allowed[key], limit=65536))
        binding = dict(dataset_id=dataset_id, version=version, product_id=product_id,
                       catalog_sha256=settings['catalog_sha256'], status='approved_research_export')
        check(isinstance(manifest, dict) and manifest.keys() == binding.keys() | {
            'schema', 'h5ad_sha256', 'assay', 'unit', 'layer', 'value_unit', 'spatial', 'missingness'}
            and type(manifest['schema']) is int and manifest['schema'] == 1
            and all(manifest[k] == v for k, v in binding.items()), 'research export binding mismatch')
        from ..adapters.h5ad import read_export
        return read_export(folder, manifest, obs_ids=obs_ids, feature_ids=feature_ids)

    def status(self):
        """Root topology and pinned discovery only, not an integrity certification."""
        settings = self._settings()
        roots = [root(settings, k) for k in ('data_root', 'run_root', 'weights_root', 'benchmark_root')]
        check(all(not a.is_relative_to(b) for i, a in enumerate(roots)
                  for j, b in enumerate(roots) if i != j), 'configured roots overlap')
        data, runs, weights, _ = roots
        version, records = catalog(settings)
        index = organization(settings, version, records)
        expected = {'raw', 'processed', 'references', 'restricted', 'targets', 'splits', 'manifests', 'downloads'}
        siblings = data.parent == runs.parent == weights.parent
        expected_root = {data.name, runs.name, weights.name, 'README.md', 'index.html'}
        return dict(version=version, studies=len(records),
                    training_approved=sum(r['training_approved'] == 'yes' for r in records.values()),
                    aliases=sum(k != x['canonical_id'] for k, x in index.items()),
                    unverified_products=sum(len(x['products']) for x in index.values()),
                    scope_review=sum(x['scope_review'] for x in index.values()),
                    data_layout_ok={x.name for x in data.iterdir()} == expected and
                    all((data / k).is_dir() and not (data / k).is_symlink() for k in expected),
                    root_layout_ok=({x.name for x in data.parent.iterdir()} == expected_root) if siblings else None,
                    audit='topology_and_index_only')
