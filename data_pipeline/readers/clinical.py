"""Clinical model views: prepared observations, not raw clinical or scoring tables."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re

from data_pipeline.local import check, fingerprint, parse, read, regular
from .clinical_contract import (
    DRUG_SIZES, EXTERNAL, FEATURE_POLICY, SURVIVAL, contract, fixed_fold, identifiers, public_text,
)
from .clinical_io import document, guarded, matrix, member, shape2, table, verify


_MONTH = r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'
_DAY = r'(?:0?[1-9]|[12][0-9]|3[01])'
_DATE = re.compile(rf'(?:{_DAY}[-/]{_MONTH}|{_MONTH}[-/]{_DAY}|\d{{4}}-\d{{2}}-\d{{2}})', re.I)
_OBS = ('sample_id', 'patient_id', 'timepoint', 'split')
_ROLES = ('train', 'validation', 'test')
_PRE = {'pre', 'pre-treatment', 'pretreatment', 'pre treatment'}
_MANIFEST = {'drfs_breast_neoadjuvant': 'clinical_manifest_z_holdout.json',
             'response_deeppt': 'clinical_manifest_predicted_response.json'}


def _selection(names):
    """Keep source order. Never resolve duplicate or spreadsheet-mangled names by guessing."""
    check(isinstance(names, list) and all(isinstance(s, str) for s in names), 'invalid source IDs')
    counts = Counter(names)
    indices = [j for j, name in enumerate(names) if name.strip() and counts[name] == 1 and not _DATE.fullmatch(name)]
    check(indices, 'no unambiguous features')
    return indices


def _features(folder, unit, view):
    data = read(member(folder, unit['features'], '.json'))
    names = parse(data)
    selected = _selection(names)
    if unit.get('feature_identity_selection'):
        record = document(member(folder, unit['feature_identity_selection'], '.json'))
        check(record['policy'] == FEATURE_POLICY and record['selected_indices'] == selected
              and all(type(j) is int for j in record['selected_indices'])
              and record['source_features_sha256'] == hashlib.sha256(data).hexdigest(),
              'stale clinical feature selection')
    namespace = view['feature_identifier_namespace']
    check(view['source_feature_count'] == len(names) and view['excluded_feature_count'] == len(names) - len(selected)
          and shape2(view['shape'])[1] == len(selected)
          and unit.get('feature_identifier_namespace', namespace) == namespace, 'clinical feature view mismatch')
    return selected, {'feature_names': [names[j] for j in selected], 'feature_identifier_namespace': namespace,
                      'source_feature_count': len(names), 'feature_selection_policy': FEATURE_POLICY}


def _observations(folder, unit, entry, name, n_expected):
    path = unit['observations']
    check(path.casefold().endswith(('observations.csv', 'obs.csv')),
          'export a dedicated observations table')
    rows = table(member(folder, path, '.csv'), _OBS)
    identifiers([r['sample_id'] for r in rows])
    groups, roles = defaultdict(list), {}
    for pos, row in enumerate(rows):
        patient, phase, split = row['patient_id'], row['timepoint'], row['split']
        check(public_text(patient).casefold() != 'nan', 'missing patient ID')
        if phase:
            public_text(phase)
        if entry == 'response_melanoma_pre':
            # Historical holdout roles have no standing in this external protocol.
            check(phase == 'PRE Immune Checkpoint Blockade Therapy', 'strict PRE specimens required')
            split = row['split'] = 'test'
        elif entry == 'response_deeppt':
            check(split == 'test' and patient == row['sample_id'], 'expected pre-aggregated external patient')
        elif entry == 'input_nsclc_geomx':
            check(split == 'all', 'no validated ROI holdout')
        else:
            check(split in _ROLES, 'missing or unknown frozen role')
            if entry in ('response_nsclc_immunotherapy', 'response_melanoma_prcr', 'response_melanoma_tcells', 'response_melanoma_hugo'):
                check(phase.casefold() in _PRE, 'pretreatment observations required')
            if entry == 'response_melanoma_tcells':
                check(re.fullmatch(r'P[0-9]+', patient) and row['sample_id'] == 'Pre_' + patient,
                      'expected a single PRE sample per patient')
        check(roles.setdefault(patient, split) == split, 'patient spans multiple frozen roles')
        groups[patient].append(pos)
    if entry == 'response_melanoma_pre':
        check(len(rows) == 11 and len(groups) == n_expected == 7, 'incomplete PRE patient set')
    else:
        check(len(rows) == n_expected, 'clinical observation count mismatch')
        if entry == 'response_deeppt':
            check(n_expected == DRUG_SIZES[name], 'incomplete external drug cohort')
        elif entry != 'input_nsclc_geomx':
            check(set(roles.values()) == set(_ROLES), 'missing holdout role')
        if entry == 'response_melanoma_tcells':
            check(len(groups) == 19 and Counter(roles.values()) == {'train': 11, 'validation': 4, 'test': 4},
                  'incomplete PRE patient partition')
    return rows, groups


def _supervision(root, entry, name, split, ids):
    """Never open the old joint train/validation table, even to select a subset."""
    import numpy as np

    fields = ('time', 'event') if entry in SURVIVAL else ('label',)
    rows = table(root / 'clinical_supervision_v1' / entry / name / (split + '.csv'), ('sample_id', *fields))
    check(set(identifiers([r['sample_id'] for r in rows])) == set(ids), 'supervision scope mismatch')
    indexed = {r['sample_id']: r for r in rows}
    out = {'sample_ids': list(ids)}
    for key in fields:
        values = [float(indexed[s][key]) for s in ids]
        check(all(math.isfinite(v) and (v >= 0 if key == 'time' else v in (0, 1)) for v in values),
              'invalid supervision')
        out[key] = np.asarray(values, dtype=float if key == 'time' else int)
    return out


class _CellBags:
    """Verify the entire identity namespace before exposing even one patient's bag."""

    def __init__(self, root, dataset, unit, rows, features, spec):
        self.folder = root / 'cellbags_v1'
        doc = document(self.folder / 'cellbags_manifest.json')
        names = features['feature_names']
        check(doc['dataset_id'] == dataset and doc['post_reference'] is False
              and doc['feature_selection_policy'] == FEATURE_POLICY and doc['n_genes'] == len(names)
              and [doc['n_cells'], len(names)] == shape2(spec['cell_matrix_shape'])
              and doc['patients'].keys() == {r['patient_id'] for r in rows}, 'invalid cell bag coverage')
        sources = {unit[k] for k in ('observations', 'features', 'expression', 'feature_identity_selection')}
        check(doc['clinical_source_sha256'].keys() == sources, 'wrong clinical source inventory')
        for key, suffix in (('observations', '.csv'), ('features', '.json'), ('expression', '.npy'),
                            ('feature_identity_selection', '.json')):
            with regular(member(root / 'zplatform_v1', unit[key], suffix)) as stream:
                verify(stream, doc['clinical_source_sha256'][unit[key]])
        digests = doc['artifact_sha256']
        genes = doc['gene_names']
        check(document(member(self.folder, genes, '.json'), digests[genes]) == names,
              'cell bag gene order disagrees with patient expression')
        seen = set()
        self.bags = {}
        for row in rows:
            patient = row['patient_id']
            bag = doc['patients'][patient]
            name, path = bag['cell_ids'], bag['expression']
            check(name == patient + '_cell_ids.json' and path == patient + '.npy', 'wrong bag identity')
            cells = identifiers(document(member(self.folder, name, '.json'), digests[name]))
            expected = [len(cells), len(names)]
            check(not seen.intersection(cells) and bag['split'] == row['split'] and bag['timepoint'] == 'PRE'
                  and shape2(bag['shape']) == expected, 'invalid PRE cell identities, role or shape')
            seen.update(cells)
            self.bags[patient] = (cells, expected, fingerprint(digests[path]))
        check(len(seen) == doc['n_cells'], 'incorrect cell count')

    def select(self, patients, names, load_expression):
        result = {}
        for patient in patients:
            ids, dims, digest = self.bags[patient]
            x = None
            if load_expression:
                x = matrix(self.folder / (patient + '.npy'), dims, digest=digest, cell_bag=True)
            result[patient] = {'cell_ids': list(ids), 'shape': list(dims), 'gene_names': names,
                               'timepoint': 'PRE', 'expression': x,
                               'expression_scale': 'deposited TPM source values unchanged'}
        return result


class _Clinical:
    def __init__(self, dataset, root, protocol, entry, units):
        self.dataset, self.root, self.entry = dataset, root, entry
        self.folder = root / 'zplatform_v1'
        manifest = _MANIFEST.get(entry, 'clinical_manifest.json')
        check(protocol.get('clinical_manifest', 'clinical_manifest.json') == manifest, 'wrong clinical manifest')
        doc = document(self.folder / manifest)
        check(doc['dataset_id'] == dataset and doc['units'].keys() == set(units), 'wrong clinical units')
        if entry == 'response_deeppt':
            check(doc['variant'] == 'predicted_expression_response', 'wrong external expression stage')
        spec = protocol['model_input']
        check(spec['feature_selection_policy'] == FEATURE_POLICY, 'unsupported feature policy')
        self.units = {}
        self.bags = None
        forbidden = {str(u.get(key, '')).casefold() for u in doc['units'].values()
                     for key in ('training_targets', 'evaluation_targets', 'author_baseline_predictions')}
        for name in units:
            unit = doc['units'][name]
            kind = None if entry == 'input_nsclc_geomx' else ('survival' if entry in SURVIVAL else 'binary')
            check(unit.get('target_kind') == kind, 'wrong clinical target')
            check(all(str(unit[k]).casefold() not in forbidden
                      for k in ('observations', 'features', 'expression', 'feature_identity_selection') if unit.get(k)),
                  'input aliases a clinical target or an author prediction')
            if entry == 'response_melanoma_tcells':
                shape = shape2(spec['patient_mean_shape'])
                view = {'shape': shape, 'source_feature_count': shape[1], 'excluded_feature_count': 0,
                        'feature_identifier_namespace': 'submitted_gene_label'}
            else:
                view = spec['feature_identity_views'][name]
            cols, features = _features(self.folder, unit, view)
            rows, groups = _observations(self.folder, unit, entry, name, view['shape'][0])
            scale = ('Arithmetic mean of deposited counts across strictly PRE samples per patient'
                     if entry == 'response_melanoma_pre' else unit['expression_scale'])
            self.units[name] = (rows, groups, features, cols, public_text(scale), unit['expression'])
            if entry == 'response_melanoma_tcells':
                self.bags = _CellBags(root, dataset, unit, rows, features, spec)

    def list_units(self):
        return [{'unit_id': name} for name in self.units]

    def required_matrices(self):
        paths = {'prepared/zplatform_v1/' + rec[-1] for rec in self.units.values()}
        if self.bags is not None:
            paths.update('prepared/cellbags_v1/' + key + '.npy' for key in self.bags.bags)
        return paths

    def get_split(self, fold=None):
        if self.entry == 'input_nsclc_geomx':
            check(fold is None, 'ROI inputs have no fold')
            return {'dataset_id': self.dataset, 'applicable': False, 'uses_train_val_test': False,
                    'split_unit': None, 'fold': None}
        fixed_fold(fold)
        result = {}
        for name, (rows, groups, *_) in self.units.items():
            if self.entry == 'response_melanoma_pre':
                result[name] = {'train': [], 'validation': [], 'test': sorted(groups), 'all': sorted(groups)}
            else:
                result[name] = {s: [r['sample_id'] for r in rows if r['split'] == s] for s in (*_ROLES, 'all')}
        return {'dataset_id': self.dataset, 'fold': 0, 'split_unit': 'patient_id',
                'seed': None if self.entry in EXTERNAL else 42, 'units': result}

    def _input(self, name, split, load_expression):
        import numpy as np

        rows, groups, features, cols, scale, filename = self.units[name]
        payload = dict(features, feature_names=list(features['feature_names']), expression_scale=scale, expression=None)
        if self.entry == 'response_melanoma_pre':
            ids = sorted(groups) if split in ('test', 'all') else []
            source = {p: [rows[i]['sample_id'] for i in groups[p]] for p in ids}
            payload.update(sample_ids=ids, patient_ids=list(ids), timepoints=['PRE'] * len(ids), source_sample_ids=source)
        else:
            selected = [i for i, r in enumerate(rows) if split == 'all' or r['split'] == split]
            ids = [rows[i]['sample_id'] for i in selected]
            payload.update(sample_ids=ids, patient_ids=[rows[i]['patient_id'] for i in selected],
                           timepoints=[rows[i]['timepoint'] for i in selected])
        payload['shape'] = [len(ids), len(cols)]
        if load_expression:
            x = matrix(member(self.folder, filename, '.npy'), [len(rows), features['source_feature_count']])
            try:
                if self.entry == 'response_melanoma_pre':
                    values = np.empty(payload['shape'], dtype=float)
                    for i, patient in enumerate(ids):
                        counts = x[np.ix_(groups[patient], cols)]
                        check((counts >= 0).all(), 'invalid deposited counts')
                        values[i] = counts.mean(axis=0, dtype=float)
                else:
                    values = np.asarray(x[np.ix_(np.asarray(selected, dtype=int), cols)])
                check(np.isfinite(values).all(), 'nonfinite clinical expression')
                payload['expression'] = values
            finally:
                x._mmap.close()
        if self.bags is not None:
            payload['cell_bags'] = self.bags.select(payload['patient_ids'], payload['feature_names'], load_expression)
        return payload

    @guarded
    def load(self, split=None, *, fold=None, unit_id=None, load_expression=True):
        check(type(load_expression) is bool and (unit_id is None or unit_id in self.units), 'invalid clinical unit')
        if self.entry == 'input_nsclc_geomx':
            check(fold is None and split in (None, 'all'), 'ROI inputs have no split')
            split = 'all'
        else:
            fixed_fold(fold)
            fold = 0
            if split is None:
                split = 'test' if self.entry in EXTERNAL else 'train'
            if split == 'val':
                split = 'validation'
            check(split in (*_ROLES, 'all'), 'unknown clinical split')
        inputs, targets = {}, {}
        for name in self.units if unit_id is None else (unit_id,):
            inputs[name] = self._input(name, split, load_expression)
            if split in ('train', 'validation') and self.entry not in EXTERNAL:
                targets[name] = _supervision(self.root, self.entry, name, split, inputs[name]['sample_ids'])
        return {'dataset_id': self.dataset, 'inputs': inputs, 'targets': targets or None, 'split': split, 'fold': fold}


@guarded
def make_reader(dataset_id: str, data_root: Path, protocol: dict):
    entry, units = contract(protocol)
    check(protocol['dataset_id'] == dataset_id, 'clinical dataset mismatch')
    root = Path(data_root) / 'prepared'
    check(root.is_absolute() and root.resolve(strict=True) == root, 'expected real approved clinical directory')
    if entry in ('input_tonic_imaging', 'input_nsclc_spatial'):
        from .clinical_assets import SpatialInputs
        return SpatialInputs(root / 'input_access_v1', dataset_id, entry)
    return _Clinical(dataset_id, root, protocol, entry, units)
