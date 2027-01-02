"""Host-owned, method-granted view manifests. No directory discovery outside a sealed export."""
from __future__ import annotations

from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
import re

from .local import check, fingerprint, grants, parse, read, regular, root, token
from .native import Catalog, exact
from .native_exports import check_products, effective_fold


MAX_DOCUMENT = 512 * 1024 * 1024  # v2 only; v1's 32 MiB limit is unchanged
WMC_MEMBERS_SHA256 = '44d3aec8be0fd35bb39e1616643c3c0fa7d8247446fe2c9bff53bd1ba3a80fce'
ADT_MEMBERS = {'SLN111': (20177, 'fd96af937de9b8d7ce000477ddb931ac80f7001127c7aac0683cd09062529162'),
               'SLN208': (19698, '9f7289835384b60abeec06f1863cc4429c07dad1be9a686109b135672db50346')}
STAGES = {'train', 'validation', 'test', 'all'}
COMMON = {'role', 'purpose', 'benchmark_root', 'registry_sha256', 'view_root', 'run_root'}
VIEW_FIELDS = {'schema', 'view_id', 'entry_id', 'protocol_sha256', 'purpose', 'data_version',
               'split_version', 'fold', 'stages', 'files', 'roster'}


def bounded_document(path, pin):
    return parse(read(path, fingerprint(pin), limit=MAX_DOCUMENT))


def roots(settings, *, evaluator=False):
    if evaluator:
        exact(settings, COMMON | {'evaluation_root', 'evaluations', 'receipts'})
    else:
        exact(settings, COMMON | {'views'})
    role = 'native_evaluator_v1' if evaluator else 'native_operator_v1'
    check(settings['role'] == role and settings['purpose'] in ('synthetic', 'development'),
          'wrong native role or purpose')
    dirs = [root(settings, k) for k in ('benchmark_root', 'view_root', 'run_root')]
    if evaluator:
        dirs.append(root(settings, 'evaluation_root'))
    check(all(not p.is_relative_to(q) for i, p in enumerate(dirs) for j, q in enumerate(dirs) if i != j),
          'native roots must be disjoint')
    return dirs


def verify_files(payload, declared):
    """Exact, non-linked contents. Source exports must additionally be mounted read-only."""
    check(bool(declared), 'no files in authorized input export')
    seen = set()
    check(payload.resolve(strict=True) == payload and payload.is_dir(), 'invalid input export')
    def stop(exc):
        raise exc
    for folder, dirs, files in os.walk(payload, onerror=stop, followlinks=False):
        base = Path(folder)
        for name in dirs:
            path = base / name
            check(not path.is_symlink() and path.resolve(strict=True) == path, 'linked export directory')
        for name in files:
            path = base / name
            key = path.relative_to(payload).as_posix()
            check(key in declared, 'unlisted file in input export')
            h = sha256()
            with regular(path) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
                check(os.path.samestat(os.fstat(stream.fileno()), path.lstat()), 'input replacement')
            check(h.hexdigest() == declared[key], 'input file digest mismatch')
            seen.add(key)
    check(seen == declared.keys(), 'incomplete input export')


class View:
    def __init__(self, settings, paths, view_id, pin):
        bench, views, self.runs = paths[:3]
        self.catalog = Catalog(bench, fingerprint(settings['registry_sha256']))
        self.folder = views / token(view_id)
        self.pin = fingerprint(pin)
        data = self.doc = bounded_document(self.folder / 'view.json', self.pin)
        exact(data, VIEW_FIELDS)
        row = self.row = self.catalog.select(data['entry_id'])
        check(type(data['schema']) is int and data['schema'] == 1 and data['view_id'] == view_id
              and data['entry_id'] == row['entry_id'] and data['protocol_sha256'] == row['protocol_sha256']
              and data['purpose'] == settings['purpose'], 'view binding mismatch')
        token(data['split_version'])
        version = token(data['data_version'])
        if data['purpose'] == 'synthetic':
            check(version.startswith('synthetic-'), 'synthetic data version required')
        else:
            check(not version.startswith('synthetic-') and row['status'] == 'approved'
                  and row['data_version'] == version, 'native scope not approved for this data version')
        f = data['fold']
        check(f is None or (type(f) is int and f >= 0) or
              (isinstance(f, str) and re.fullmatch(r'[a-zA-Z0-9:_-]{1,80}', f)), 'invalid native fold')
        self.protocol = dict(self.catalog.protocol(row), fold=f)
        self.effective_fold = effective_fold(self.protocol, row['family'])
        self.stage = ('all' if row['scope'] == 'input_only' or row['family'] == 'spatial'
                      or row['entry_id'] in ('batch_integration_lung', 'frozen_embedding_wmc') else 'test')
        stages = data['stages']
        check(isinstance(stages, list) and all(isinstance(s, str) and s in STAGES for s in stages)
              and len(stages) == len(set(stages)) and stages, 'invalid stage grants')
        check(isinstance(data['files'], dict), 'invalid file set')
        for path, digest in data['files'].items():
            check(path and not path.startswith('/') and not set(':\\').intersection(path)
                  and all(p not in ('', '.', '..') for p in path.split('/')), 'invalid payload path')
            fingerprint(digest)
        if data['purpose'] != 'synthetic':
            check(data['files'], 'an approved view must pin the input files')
        check_products(self.protocol, row['family'], stages, data['files'], self.effective_fold)
        self.roster = data['roster']
        exact(self.roster, {'units'})
        units = self.roster['units']
        check(isinstance(units, dict), 'expected a unit roster')
        for unit, part in units.items():
            check(unit.strip() and isinstance(part, dict) and part.keys() <= {
                'sample_ids', 'feature_names', 'target_sample_ids', 'fold', 'source_sample_ids',
                'species', 'reference_namespace'}, 'invalid roster fields')
            ids = part.get('sample_ids')
            check(type(ids) is list and ids and all(type(x) is str and x.strip() for x in ids)
                  and len(ids) == len(set(ids)), 'invalid frozen sample IDs')
        if row['scope'] == 'wmc_only' and data['purpose'] != 'synthetic':
            expected = read(self.folder / 'wmc_ids.txt', WMC_MEMBERS_SHA256).decode('utf-8').splitlines()
            members = [i for unit in units.values() for i in unit['sample_ids']]
            check(len(units) == 149 and len(members) == len(expected) == len(set(expected)) == 57216
                  and members == expected and all(i.startswith(u + '::') for u, r in units.items()
                                                   for i in r['sample_ids']), 'incomplete WMC release')
        self.binding = {k: data[k] for k in ('entry_id','view_id','purpose','protocol_sha256',
                                             'data_version','split_version','fold')}
        self.binding.update(view_sha256=self.pin, registry_sha256=self.catalog.digest, effective_fold=self.effective_fold,
                            dataset_id=row['dataset_id'], protocol_id=row['protocol_id'])

    def reader(self):
        check(not (self.row['entry_id'] == 'cell_type_baron' and self.doc['fold'] is None),
              'the out-of-fold roster is not a model input view')
        payload = self.folder / 'payload'
        verify_files(payload, self.doc['files'])
        module = import_module('data_pipeline.readers.' + self.row['family'])
        reader = module.make_reader(self.row['dataset_id'], payload, self.protocol)
        if self.row['entry_id'] == 'rna_to_adt_citeseq' and self.doc['purpose'] != 'synthetic':
            split = reader.get_split(fold=self.doc['fold'])
            for stage in ('train', 'test'):
                uid, = split[stage + '_units']
                count, pin = ADT_MEMBERS[uid]
                ids = read(self.folder / (uid + '_ids.txt'), pin).decode('utf-8').splitlines()
                check(len(ids) == len(set(ids)) == count and ids == split[stage], 'wrong frozen ADT members')
        if self.row['family'] == 'representation' and self.row['entry_id'] not in ('input_single_cell_platforms', 'rna_to_adt_citeseq'):
            check(reader.required_files() == self.doc['files'].keys(), 'incomplete expression products')
        if self.row['entry_id'] in ('batch_integration_lung', 'frozen_embedding_wmc'):
            check({u['unit_id'] for u in reader.list_units()} == self.roster['units'].keys(),
                  'different expression unit inventory')
        return reader

    def get_split(self):
        split = self.reader().get_split(fold=self.doc['fold'])
        stages = self.doc['stages']
        for item in [split, *split.get('units', {}).values()]:
            for key in list(item):
                role = key.removesuffix('_units')
                if role == 'ignored' or (role in STAGES and role not in stages):
                    del item[key]
        return split

    def load(self, split, unit_id, load_expression):
        split = 'validation' if split == 'val' else split
        check(split in self.doc['stages'] and type(load_expression) is bool, 'stage not granted')
        return self._load(self.reader(), split, unit_id, load_expression)

    def _load(self, reader, split, unit_id, load_expression):
        entry = self.row['entry_id']
        arg = None if entry == 'input_single_cell_platforms' and split == 'all' else split
        result = reader.load(split=arg, fold=self.doc['fold'], unit_id=unit_id, load_expression=load_expression)
        check(isinstance(result, dict) and isinstance(result.get('inputs'), dict)
              and (result.get('split') == split or (entry in ('input_tonic_imaging', 'input_nsclc_spatial')
                   and split == 'all' and result.get('split') is None)),
              'invalid reader payload')
        if split in ('test', 'all'):
            check(result.get('targets') is None, 'labels in evaluation input')
            # The view is frozen independently; never derive the evaluation list from submissions.
            units = self.roster['units']
            if self.row['scope'] != 'input_only' and split == self.stage:
                expected = {unit_id} if unit_id is not None else set(units)
                check(expected and expected <= units.keys() and expected == result['inputs'].keys(),
                      'unexpected input units')
                for unit, record in result['inputs'].items():
                    ref = units[unit]
                    ids = record['cell_ids'] if self.row['family'] == 'annotation' else record['sample_ids']
                    check(list(ids) == ref['sample_ids'], 'input ID order mismatch')
                    if 'feature_names' in ref:
                        axis = 'target_feature_names' if entry == 'rna_to_adt_citeseq' else 'feature_names'
                        check(list(record[axis]) == ref['feature_names'], 'feature order mismatch')
                    if entry == 'response_melanoma_pre':
                        check('source_sample_ids' in ref, 'missing PRE specimen mapping')
                    for key in ('species', 'reference_namespace', 'source_sample_ids'):
                        if key in ref:
                            check(key in record and record[key] == ref[key], 'input provenance mismatch')
                    if 'fold' in ref:
                        check(ref['fold'] == result['fold'], 'different input and roster folds')
            elif split == 'all' and entry == 'rna_to_adt_citeseq':
                plan = reader.get_split(fold=self.doc['fold'])
                for uid, record in result['inputs'].items():
                    role = 'test' if uid in plan['test_units'] else 'train'
                    check(record['sample_ids'] == plan[role], 'wrong source-batch membership')
                    if role == 'test':
                        check(units.keys() == {uid} and units[uid]['sample_ids'] == plan[role]
                              and units[uid]['feature_names'] == record['target_feature_names'], 'wrong ADT axes')
        return {**result, 'view_sha256': self.pin, 'entry_id': self.row['entry_id'],
                'protocol_sha256': self.row['protocol_sha256'], 'test_labels_included': False}

    def require_evaluable(self):
        check(self.row['scope'] != 'input_only' and self.roster['units']
              and self.stage in self.doc['stages'], 'no evaluation scope')

    def verify_inputs(self):
        self.require_evaluable()
        if not self.doc['files']:
            check(self.doc['purpose'] == 'synthetic', 'missing export')
            return
        if self.row['entry_id'] == 'cell_type_baron' and self.doc['fold'] is None:
            from .readers.annotation import make_reader
            payload = self.folder / 'payload'
            verify_files(payload, self.doc['files'])
            seen = set()
            for number in range(1, 5):
                reader = make_reader(self.row['dataset_id'], payload / f'fold_{number}',
                                     dict(self.protocol, fold=number))
                donor, = reader.get_split(fold=number)['test']
                result = reader.load('test', fold=number, load_expression=False)
                ref = self.roster['units'].get(donor)
                check(donor not in seen and result['targets'] is None and ref and ref.get('fold') == number
                      and result['inputs'][donor]['cell_ids'] == ref['sample_ids'], 'wrong OOF roster')
                seen.add(donor)
            check(seen == self.roster['units'].keys(), 'wrong OOF coverage')
            return
        reader = self.reader()
        if self.row['family'] == 'perturb':
            plan = reader.get_split(fold=self.doc['fold'])['units']
            for name, ref in self.roster['units'].items():
                check(name in plan and 'target_sample_ids' in ref and
                      len(ref['target_sample_ids']) == plan[name]['test']['target_count'],
                      'unexpected target population size')
        if self.row['family'] == 'clinical':
            check(reader.required_matrices() <= self.doc['files'].keys(), 'missing clinical matrix')
        if self.row['entry_id'] == 'spatial_domain_dlpfc':
            for row in reader.list_units():
                self._load(reader, self.stage, row['unit_id'], False)
        else:
            self._load(reader, self.stage, None, False)


def operator_view(settings, view_id, method):
    paths = roots(settings)
    pin = grants(settings, 'views', ('view_id', 'method')).get((token(view_id), token(method)))
    check(pin is not None, 'method has no view grant')
    return View(settings, paths, view_id, pin)
