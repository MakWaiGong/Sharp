"""Native study registry. Reading a definition never imports a model or opens data."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

from .local import check, fingerprint, mapping, parse, read, token


# Static code capabilities are distinct from the list of datasets in the release.
TASKS = {
    'spatial_domain_identification': 'spatial',
    'cell_type_annotation': 'annotation',
    'batch_integration': 'representation',
    'rna_to_protein_prediction': 'representation',
    'frozen_cell_embedding': 'representation',
    'perturbation_distribution_prediction': 'perturb',
    'treatment_response_prediction': 'clinical',
    'drfs_risk_prediction': 'clinical',
    'pfs_risk_prediction': 'clinical',
}
FIELDS = {'entry_id', 'dataset_id', 'protocol_id', 'source_protocol_sha256',
          'protocol_sha256', 'task_key', 'family', 'scope', 'status', 'data_version'}


def exact(obj, keys):
    check(type(obj) is dict and obj.keys() == set(keys), 'incorrect fields in native document')


class Catalog:
    """A short-lived, verified snapshot; callers re-open it for privileged operations."""
    def __init__(self, benchmark_root, expected=None):
        self.base = Path(benchmark_root).absolute() / 'native'
        raw = read(self.base / 'registry.json', expected)
        self.digest = sha256(raw).hexdigest()
        data = parse(raw)
        exact(data, {'schema', 'source_commit', 'release_sha256', 'entries'})
        check(type(data['schema']) is int and data['schema'] == 1 and type(data['entries']) is list
              and data['entries'] and re.fullmatch('[0-9a-f]{40}', str(data['source_commit'])),
              'invalid native registry')
        fingerprint(data['release_sha256'])
        self.entries = {}
        self.protocols = {}
        for row in data['entries']:
            exact(row, FIELDS)
            entry = token(row['entry_id'])
            check(re.fullmatch(r'[a-z]+(?:_[a-z]+)+', entry), 'expected a descriptive benchmark name')
            pid = token(row['protocol_id'])
            token(row['dataset_id'])
            check(entry not in self.entries and pid not in self.protocols, 'duplicate scope or protocol')
            fingerprint(row['source_protocol_sha256'])
            fingerprint(row['protocol_sha256'])
            family, key, scope = row['family'], row['task_key'], row['scope']
            check(entry.startswith('input_') == (scope == 'input_only'), 'ambiguous input resource name')
            check(family in TASKS.values() and scope in ('evaluation', 'input_only', 'wmc_only'),
                  'unknown type of native scope')
            if scope == 'input_only':
                check(key is None and family in ('clinical', 'representation'), 'invalid input resource')
            else:
                check(TASKS.get(key) == family, 'unknown task or inconsistent implementation')
            check((entry == 'frozen_embedding_wmc') == (scope == 'wmc_only') == (key == 'frozen_cell_embedding'),
                  'unrecognized WMC scope')
            check(row['status'] in ('approved', 'pending'), 'invalid native admission')
            if row['status'] == 'approved' or row['data_version'] is not None:
                token(row['data_version'])
            self.entries[entry] = row
            self.protocols[pid] = entry
        other_keys = set(self.protocols) | set(TASKS) | {r['dataset_id'] for r in self.entries.values()}
        check(self.entries.keys().isdisjoint(other_keys), 'scope name collides with another lookup key')

    def select(self, name, *, dataset_id=None):
        name = token(name)
        hits = [r for r in self.entries.values()
                if name in (r['entry_id'], r['protocol_id'], r['task_key'], r['dataset_id'])
                and (dataset_id is None or r['dataset_id'] == dataset_id)]
        check(len(hits) == 1, 'unknown or ambiguous scope; select an entry_id or pass dataset_id')
        return hits[0]

    def protocol(self, row):
        path = self.base / 'protocols' / (row['protocol_id'] + '.yaml')
        doc = mapping(read(path, row['protocol_sha256']))
        check(doc.get('dataset_id') == row['dataset_id'] and doc.get('protocol_id') == row['protocol_id']
              and all(k in doc for k in ('split', 'model_input', 'metrics', 'prediction')),
              'protocol identity or contract mismatch')
        # Source status is historical, not a grant. Do not send the full protocol to a model.
        return dict(doc, entry_id=row['entry_id'], task_key=row['task_key'])

    def summary(self):
        return {'tasks': len({r['task_key'] for r in self.entries.values()} - {None}),
                'evaluation_scopes': sum(r['scope'] != 'input_only' for r in self.entries.values()),
                'input_only': sum(r['scope'] == 'input_only' for r in self.entries.values()),
                'approved_evaluations': sum(r['status'] == 'approved' and r['scope'] != 'input_only'
                                            for r in self.entries.values()),
                'registry_sha256': self.digest}

    def audit(self):
        files = {p.stem for p in (self.base / 'protocols').iterdir() if p.suffix == '.yaml'}
        check(files == self.protocols.keys(), 'unregistered or missing native protocol')
        for row in self.entries.values():
            self.protocol(row)
        return self.summary()


def listing(*, project='.', include_inputs=False, task_key=None):
    cat = Catalog(Path(project) / 'benchmarks')
    if task_key is not None:
        check(task_key in TASKS, 'unknown task key')
    scopes = [row for row in cat.entries.values() if (include_inputs or row['scope'] != 'input_only')
              and (task_key is None or row['task_key'] == task_key)]
    return {'count': len(scopes), 'entries': scopes, 'inventory': cat.audit()}


class Task:
    """A public descriptor. Input methods require a separate, explicitly granted view."""
    def __init__(self, name, *, settings, project='.', dataset_id=None, method=None, view_id=None):
        self._settings = settings
        self._project = Path(project).absolute()
        cat = Catalog(self._project / 'benchmarks')
        row = cat.select(name, dataset_id=dataset_id)
        cat.protocol(row)
        self.entry_id = row['entry_id']
        self._pin = cat.digest
        self._method, self._view_id = method, view_id

    def describe(self):
        cat = Catalog(self._project / 'benchmarks', self._pin)
        row = cat.select(self.entry_id)
        spec = cat.protocol(row)
        return {**row, 'registry_sha256': cat.digest, 'evaluation_mode': spec['evaluation_mode'],
                'oracle_k': spec.get('labels', {}).get('oracle_k', False),
                'metrics': spec['metrics'] if row['scope'] != 'input_only' else {},
                'rankable': False, 'grants_access': False}

    def _access(self, fold):
        from .native_views import operator_view
        check(self._settings is not None, 'explicit native operator configuration required')
        view = operator_view(self._settings(), self._view_id, self._method)
        check(view.row['entry_id'] == self.entry_id and view.catalog.digest == self._pin,
              'different task or release; reopen the authorized view')
        check(type(fold) == type(view.doc['fold']) and fold == view.doc['fold'], 'unauthorized fold')
        return view

    def get_split(self, fold=None):
        return self._access(fold).get_split()

    def list_units(self, *, fold=None):
        return self._access(fold).reader().list_units()

    def load(self, split, *, fold=None, unit_id=None, load_expression=True):
        return self._access(fold).load(split, unit_id, load_expression)
