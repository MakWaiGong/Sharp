#!/data/conda/miniconda3/envs/yat_bc/bin/python
"""Append-only source-declared exact-symbol research panel; no fitting/training.

Only metadata determines columns. Existing payload unit IDs determine rows.
JOINT_SYMBOL_V1 is NOT independently verified HGNC canonicalization.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import copy
import csv
import json
from pathlib import Path
import sys
import tarfile
from urllib.parse import quote

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_joint_public as public

IMMUNE36 = 'NKG7 GNLY PRF1 GZMB GZMH CTSW STAT1 IRF1 ISG15 IFIT1 CXCL9 CXCL10 B2M HLA-A HLA-B HLA-C TAP1 TAP2 CD3D CD3E TRAC CD247 CD8A CD8B PDCD1 LAG3 TIGIT HAVCR2 CTLA4 TOX LST1 TYROBP FCER1G S100A8 S100A9 CTSS'.split()
HCC32 = 'EPCAM KRT8 KRT19 ALB AFP GPC3 CD3D CD3E CD4 CD8A TRAC CD68 CD163 MS4A1 NKG7 GNLY IFNG CXCL9 CXCL10 GZMB PDCD1 CD274 CTLA4 LAG3 HAVCR2 TIGIT FOXP3 MKI67 VIM COL1A1 ACTA2 PECAM1'.split()
CANDIDATES = list(dict.fromkeys(IMMUNE36 + HCC32))
ROOT = Path('/data/yat/BC')
RUN = ROOT / 'output/output_1st_full_1208/joint_dev_20261208_v1'
DEFAULT_MANIFEST = RUN / 'prepared/public_v1/full_manifest_probe_v2.json'
DEFAULT_PLAN = RUN / 'split_plan_probe_v2.json'
DEFAULT_OUTPUT = RUN / 'prepared/fusion_panel_v1'
RNA_SOURCES = (public.HCC, public.PCR, public.BRAF, public.TNBC, 'GSE302960', 'GSE249568')
BRAF_MAP = ROOT / 'braf_gbm_nuclei_spatial/braf_gbm_nuclei_spatial_geneID_unify/feature_map.tsv'
GEO302_TAR = ROOT / 'lung_cancer_GSE302960/GSE302960_RAW.tar'
ROI = ROOT / 'output_base/geo_gse249568_adapter_20261208/roi.npz'
SEMANTICS = 'exclusive original annotation symbol sharing; exact unique source-declared gene symbols; research assumption, NOT independently verified full HGNC unification'


def key(symbol):
    return 'RNA:JOINT_SYMBOL_V1:' + quote(symbol, safe='')


def unique_indices(original, requested):
    """Exact full strings only, in requested order; duplicate identities fail closed."""
    locations = defaultdict(list)
    for i, value in enumerate(original):
        locations[str(value)].append(i)
    selected = []
    for value in requested:
        hit = locations.get(str(value), [])
        if len(hit) != 1:
            raise ValueError('unit identity missing or nonunique: ' + str(value))
        selected.append(hit[0])
    return np.asarray(selected, dtype=np.int64)


def select_features(symbols, raw_ids=None, *, source, matrix, member, basis,
                    blocked=None, raw_indices=None, raw_names=None):
    """No aliases/case folding/compound splitting; duplicate symbols excluded."""
    symbols = [str(v) for v in symbols]
    raw_ids = symbols if raw_ids is None else [str(v) for v in raw_ids]
    raw_names = symbols if raw_names is None else [str(v) for v in raw_names]
    raw_indices = list(range(len(symbols))) if raw_indices is None else list(raw_indices)
    if not (len(symbols) == len(raw_ids) == len(raw_names) == len(raw_indices)):
        raise ValueError('feature annotation axes disagree')
    counts = Counter(symbols)
    id_counts = Counter(raw_ids)
    positions = {v: i for i, v in enumerate(symbols)}
    blocked = blocked or {}
    indices, entries, audit = [], [], []
    for symbol in CANDIDATES:
        hits = [i for i, value in enumerate(symbols) if value == symbol]
        reasons = list(blocked.get(symbol, []))
        status = 'available'
        if not hits:
            status = 'missing'; reasons.append('no exact full-symbol annotation')
        elif counts[symbol] != 1:
            status = 'ambiguous'; reasons.append('same exact symbol labels multiple columns; not summed')
        elif id_counts[raw_ids[hits[0]]] != 1:
            status = 'ambiguous'; reasons.append('same original ID labels multiple columns; name/id identity uncertain')
        elif reasons:
            status = 'ambiguous'
        row = {'symbol': symbol, 'status': status, 'matching_columns': hits, 'reasons': reasons}
        audit.append(row)
        if status != 'available':
            continue
        i = positions[symbol]
        indices.append(i)
        entries.append({'feature_key': key(symbol), 'exact_symbol': symbol,
                        'source_id': source, 'matrix': str(matrix), 'member': member,
                        'raw_feature_index': int(raw_indices[i]), 'matrix_feature_index': int(i),
                        'raw_id': raw_ids[i], 'raw_name': raw_names[i],
                        'mapping_basis': basis, 'reference_verified': False,
                        'sharing_assumption': SEMANTICS})
    return {'indices': indices, 'symbols': [e['exact_symbol'] for e in entries],
            'feature_keys': [e['feature_key'] for e in entries], 'features': entries,
            'candidate_audit': audit, 'matrix': str(matrix), 'member': member,
            'source_id': source, 'mapping_basis': basis}


def braf_conflicts(feature_ids, symbols, mapping_rows):
    """Inspect actual raw targets, not merely mapping_status."""
    wanted = {str(fid) for fid, s in zip(feature_ids, symbols) if str(s) in CANDIDATES}
    evidence = defaultdict(lambda: defaultdict(set))
    for row in mapping_rows:
        fid = row.get('source_feature_id', '')
        if fid not in wanted:
            continue
        for field in ('source_feature_name', 'hgnc_symbol', 'ensembl_gene_id',
                      'hgnc_id', 'mapping_status', 'source_file', 'feature_type', 'modality'):
            value = row.get(field, '')
            if value:
                evidence[fid][field].add(value)
    blocked = defaultdict(list)
    for fid, symbol in zip(feature_ids, symbols):
        fid, symbol = str(fid), str(symbol)
        if symbol not in CANDIDATES:
            continue
        e = evidence.get(fid)
        if not e:
            blocked[symbol].append('no original feature-map evidence for original feature_id')
            continue
        if e.get('source_feature_name', set()) != {symbol}:
            blocked[symbol].append('original source name/id conflict')
        if len(e.get('hgnc_symbol', set())) != 1 or e.get('hgnc_symbol', set()) != {symbol}:
            blocked[symbol].append('original ID has multiple/conflicting/missing HGNC symbol targets')
        if len(e.get('hgnc_id', set())) != 1:
            blocked[symbol].append('original ID has multiple/missing HGNC ID targets')
        if e.get('ensembl_gene_id', set()) != {fid}:
            blocked[symbol].append('original Ensembl ID/target conflict')
        if e.get('modality', set()) != {'RNA'}:
            blocked[symbol].append('original feature map has non-RNA or unknown modality')
        if not e.get('mapping_status') or not e['mapping_status'] <= {'ensembl_id_direct', 'exact_approved_symbol'}:
            blocked[symbol].append('alias/previous/nonexact mapping cannot authorize source sharing')
        if e.get('feature_type', set()) != {'gene_symbol'}:
            blocked[symbol].append('original feature map has non-gene or uncertain feature type')
    serial = {fid: {k: sorted(v) for k, v in e.items()} for fid, e in evidence.items()}
    return dict(blocked), serial


def read_tnbc_annotations(archive):
    result = defaultdict(dict)
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(('/features.tsv.gz', '/barcodes.tsv.gz')):
                continue
            prefix = member.name.rsplit('/', 1)[0]
            with public.text_magic(tar.extractfile(member)) as text:
                rows = list(csv.reader(text, delimiter='\t'))
            if member.name.endswith('/features.tsv.gz'):
                if not rows or any(len(row) != 1 for row in rows):
                    raise ValueError('TNBC original features must be exactly one symbol column')
                result[prefix]['names'] = [row[0] for row in rows]
                result[prefix]['feature_member'] = member.name
            else:
                if any(len(row) != 1 for row in rows):
                    raise ValueError('TNBC barcode annotation must have one column')
                result[prefix]['barcodes'] = [row[0] for row in rows]
    return dict(result)


def read_geo302_annotations(archive):
    """Only the already selected GSM; seek TAR headers without unpacking files."""
    result = {}
    with tarfile.open(archive, 'r:') as tar:
        members = [m for m in tar if m.isfile() and m.name.startswith('GSM9114808_')]
        for suffix, output in (('features.tsv.gz', 'features'), ('barcodes.tsv.gz', 'barcodes'), ('matrix.mtx.gz', 'matrix')):
            matches = [m for m in members if m.name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError('GSE302 selected GSM member missing/nonunique: ' + suffix)
            member = matches[0]; result[output + '_member'] = member.name
            if output == 'matrix':
                continue
            with public.text_magic(tar.extractfile(member)) as text:
                result[output] = list(csv.reader(text, delimiter='\t'))
    if any(len(row) < 3 or row[2] != 'Gene Expression' for row in result['features']):
        raise ValueError('GSE302 selected original features include non-gene/unknown feature types')
    if any(len(row) != 1 for row in result['barcodes']):
        raise ValueError('GSE302 barcode annotation must have one column')
    result['barcodes'] = [r[0] for r in result['barcodes']]
    return result


def describe_sources(manifest):
    """Read original feature/identity annotations, not outcomes or expression."""
    records = manifest['observations']
    specs, aux = {}, {}
    for source in (public.HCC, public.PCR, public.BRAF):
        record = next(r for r in records if r['source_id'] == source)
        path = public.resolve_artifact_path(record['provenance']['input']['path'])
        with h5py.File(path, 'r') as f:
            field = '_index' if source == public.HCC else 'gene_symbol'
            names = public.h5col(f['var'], field).astype(str)
            ids = public.h5col(f['var'], 'feature_id').astype(str) if source == public.BRAF else names
            blocked, mapping = {}, {}
            if source == public.BRAF:
                with BRAF_MAP.open() as stream:
                    blocked, mapping = braf_conflicts(ids, names, csv.DictReader(stream, delimiter='\t'))
                # The input annotation itself must not disagree with the raw map.
                annotated = public.h5col(f['var'], 'hgnc_symbol').astype(str)
                for i, symbol in enumerate(names):
                    if symbol in CANDIDATES and annotated[i] != symbol:
                        blocked.setdefault(symbol, []).append('input var hgnc_symbol differs from gene_symbol')
            spec = select_features(names, ids, source=source, matrix=path, member='var/' + field,
                                   basis='unique exact original H5AD var/' + field + '; no alias inference', blocked=blocked)
            if source == public.BRAF:
                spec['raw_mapping_evidence'] = mapping
                spec['raw_mapping_file'] = public.source_stat(BRAF_MAP)
            specs[source] = spec
    archive = ROOT / 'tnbc_4739739/filtered_count_matrices.tar.gz'
    aux[public.TNBC] = read_tnbc_annotations(archive)
    for record in records:
        if record['source_id'] != public.TNBC:
            continue
        prefix = record['provenance']['matrix_member'].rsplit('/', 1)[0]
        ann = aux[public.TNBC][prefix]
        specs[record['record_id']] = select_features(ann['names'], source=public.TNBC, matrix=archive,
            member=ann['feature_member'], basis='original features TSV single-column exact symbol; unique within this matrix')
    aux['GSE302960'] = read_geo302_annotations(GEO302_TAR)
    ann = aux['GSE302960']
    specs['GSE302960'] = select_features([r[1] for r in ann['features']], [r[0] for r in ann['features']],
        source='GSE302960', matrix=GEO302_TAR, member=ann['features_member'],
        basis='original features TSV column 2 exact symbol, Gene Expression; unique within selected GSM')
    with np.load(ROI, allow_pickle=False) as z:
        specs['GSE249568'] = select_features(z['feature_original_ids'], source='GSE249568', matrix=ROI,
            member='feature_original_ids', raw_indices=z['feature_source_indices'],
            basis='original ID_REF exact whole single symbol; compound IDs never split')
    return specs, aux


def spec_for(record, specs):
    return specs[record['record_id'] if record['source_id'] == public.TNBC else record['source_id']]


def safe_path(root, relative):
    root = public.resolve_artifact_path(root).resolve()
    path = root / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError('unsafe payload path')
    return path


def read_old(root, record):
    path = safe_path(root, record['path'])
    if public.sha256(path) != record['file_sha256']:
        raise ValueError('old payload SHA mismatch: ' + record['record_id'])
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def apply_transform(x, transform):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite source values; no imputation')
    if transform.startswith('log1p'):
        if (x < 0).any():
            raise ValueError('negative values in declared log1p source')
        return np.log1p(x).astype(np.float32)
    if transform not in ('sourceX_scale_unknown_preserved', 'existing_input_X_preserved_no_second_log',
                         'processed_series_matrix_scale_unknown_preserved', 'source_X_preserved'):
        raise ValueError('unknown source adapter value_transform: ' + transform)
    return x


def h5_extract(record, spec, units):
    source = record['source_id']
    with h5py.File(spec['matrix'], 'r') as f:
        unit_field = 'index' if source == public.HCC else '_index'
        original_units = public.h5col(f['obs'], unit_field).astype(str)
        if source in (public.HCC, public.BRAF):
            samples = public.h5col(f['obs'], 'sample_id').astype(str)
            pool = np.flatnonzero(samples == record['sample_id'])
            rows = pool[unique_indices(original_units[pool], units)]
        else:
            rows = unique_indices(original_units, units)
        if 'selected_row_indices' in record['provenance'] and rows.tolist() != record['provenance']['selected_row_indices']:
            raise ValueError('unit-ID rejoin differs from prior selected rows')
        x = public.h5_matrix_rows(f['X'], rows, spec['indices'])
    return x, {'selected_row_indices': rows.tolist(), 'row_join': 'existing unit_ids exact original obs ID; sample+unit for HCC/BRAF'}


def extract_other(record, spec, units, aux):
    source = record['source_id']
    if source == 'GSE249568':
        with np.load(ROI, allow_pickle=False) as z:
            rows = unique_indices(z['sample_ids'], units)
            x = z['x'][np.ix_(rows, spec['indices'])]
        return x, {'selected_unit_indices': rows.tolist(), 'row_join': 'existing unit_ids exact roi.npz sample_ids'}
    if source == 'GSE302960':
        ann = aux[source]
        rows = unique_indices(ann['barcodes'], units)
        with tarfile.open(GEO302_TAR, 'r:') as tar:
            with public.text_magic(tar.extractfile(ann['matrix_member'])) as text:
                x = public.read_mtx_slice(text, len(ann['features']), len(ann['barcodes']), spec['indices'], rows)
        return x, {'selected_unit_indices': rows.tolist(), 'matrix_member': ann['matrix_member'], 'row_join': 'existing 100 barcodes exact original selected GSM barcode list'}
    raise ValueError('unsupported source')


def compare_plans(old, new):
    if old['base_assignments'] != new['base_assignments']:
        raise ValueError('base split assignments changed')
    previous = {r['run_id']: r['assignments'] for r in old['runs']}
    current = {r['run_id']: r['assignments'] for r in new['runs']}
    if previous != current:
        raise ValueError('fold assignments changed')
    return {'base_assignments_identical': True, 'all_run_assignments_identical': True,
            'runs_checked': len(current), 'records_sha256_identical': old['records_sha256'] == new['records_sha256']}


def panel_document(manifest, specs, payloads, errors):
    spatial = [r for r in manifest['observations'] if r['source_id'] in RNA_SOURCES and 'pos' in payloads[r['record_id']]]
    common = set(CANDIDATES)
    for record in spatial:
        common &= set(spec_for(record, specs)['symbols'])
    symbols = [s for s in CANDIDATES if s in common] if spatial and not errors else []
    return {'version': 'joint_symbol_panel_v1', 'namespace': 'RNA:JOINT_SYMBOL_V1:',
        'semantics': SEMANTICS, 'reference_verified': False,
        'candidate_symbols': CANDIDATES, 'symbols': symbols, 'feature_keys': [key(s) for s in symbols],
        'n_features': len(symbols), 'minimum_native_encoder_features': 8,
        'native_encoder_static_eligible': len(symbols) >= 8 and not errors,
        'no_hidden_extra_genes': True, 'bc_staig_same_input_keys_required': True,
        'scope': 'intersection of every already-adapted RNA record with genuine pos; metadata only',
        'spatial_record_ids': [r['record_id'] for r in spatial],
        'excluded_sources': {public.PCR: 'no coordinates; own exact candidate panel only',
            'GSE249568': 'ROI without coordinates; own exact candidate panel only',
            public.HNSCC: 'PROBE not genes; byte-copy; not STAIG', public.TONIC: 'PROTEIN not genes; byte-copy; not STAIG'},
        'source_matrix_coverage': list(specs.values()), 'errors': errors,
        'risks': ['Source-declared exact symbols are an explicit research sharing assumption, not a verified reference.',
                  'No genome/build equivalence or complete HGNC unification is established.',
                  'Different source measurement scales remain; only later train-only scaler may fit.',
                  'No outcome/HVG/expression ranking, fitting, training, prediction or evaluation performed.']}


def prepare(manifest_path, plan_path, output):
    manifest_path = public.resolve_artifact_path(manifest_path)
    plan_path = public.resolve_artifact_path(plan_path)
    output = public.resolve_artifact_path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not output.parent.is_dir():
        raise ValueError('output parent must already exist')
    old = json.loads(Path(manifest_path).read_text())
    old_plan = json.loads(Path(plan_path).read_text())
    if len(old['observations']) != 458 or len({r['record_id'] for r in old['observations']}) != 458:
        raise ValueError('expected original 458 unique record IDs')
    if any(r['source_role'] != 'public' for r in old['observations']):
        raise ValueError('non-public record; no payload access')
    if Counter(r['source_id'] for r in old['observations'])[public.HNSCC] != 96:
        raise ValueError('expected original 96 HNSCC PROBE records')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from bc_model.joint_data import split_records, validate_manifest
    from bc_model.joint_split import propose_splits
    # Check role contract BEFORE creation and preserve every path in the new root.
    plan = propose_splits(split_records(old), seed=20261208, large_min=20)
    split_check = compare_plans(old_plan, plan)
    payloads = {r['record_id']: read_old(old['data_root'], r) for r in old['observations']}
    for r in old['observations']:
        z = payloads[r['record_id']]
        if r['source_id'] == public.HNSCC and not all(str(k).startswith('PROBE:') for k in z['feature_keys']):
            raise ValueError('HNSCC was not converted to PROBE')
    # Claim the new root exclusively before source extraction; errors remain here.
    output.mkdir(mode=0o700)
    new = copy.deepcopy(old); new['data_root'] = str(output)
    errors = []; completed = []; unchanged = []; specs = {}; aux = {}
    try:
        specs, aux = describe_sources(old)
    except Exception as exc:
        errors.append({'stage': 'original_feature_metadata', 'error': repr(exc)})
    def save_record(record, raw=None, row_evidence=None, error=None):
        rid = record['record_id']; z = payloads[rid]
        destination = safe_path(output, record['path']); destination.parent.mkdir(parents=True, exist_ok=True)
        if raw is None:
            source = safe_path(old['data_root'], record['path'])
            with source.open('rb') as reader, destination.open('xb') as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b''):
                    writer.write(chunk)
            if public.sha256(destination) != record['file_sha256']:
                raise ValueError('byte-copy SHA mismatch')
            unchanged.append(rid)
            if error is not None:
                record['provenance']['fusion_panel_error'] = error
            return
        spec = spec_for(record, specs)
        if not spec['indices']:
            raise ValueError('no confidently measured candidate genes')
        if z['feature_mask'].shape != (z['x'].shape[1],) or not z['feature_mask'].all():
            raise ValueError('old nontrivial feature mask needs explicit source mask rejoin; cannot fabricate')
        new_x = apply_transform(raw, record['value_transform'])
        if new_x.shape != (len(z['unit_ids']), len(spec['indices'])):
            raise ValueError('re-extracted shape mismatch')
        source_feature_keys = ['RNA:' + source_id + ':' + quote(entry['raw_id'], safe='')
                               for entry in spec['features'] for source_id in [record['source_id']]]
        if len(source_feature_keys) != len(set(source_feature_keys)):
            raise ValueError('source_feature_keys not unique')
        arrays = dict(z, x=new_x, feature_keys=np.asarray(spec['feature_keys']),
                      source_feature_keys=np.asarray(source_feature_keys),
                      feature_mask=np.ones(len(spec['indices']), dtype=bool))
        with destination.open('xb') as writer:
            np.savez_compressed(writer, **arrays)
        with np.load(destination, allow_pickle=False) as written:
            for field in set(z) - {'x', 'feature_keys', 'feature_mask'}:
                if written[field].dtype != z[field].dtype or written[field].shape != z[field].shape or written[field].tobytes() != z[field].tobytes():
                    raise ValueError('non-feature payload mutation: ' + field)
        prov = record['provenance']
        previous = {'path': record['path'], 'file_sha256': record['file_sha256'],
                    'selected_feature_indices': prov.get('selected_feature_indices'),
                    'feature_namespace': prov.get('feature_namespace'), 'input': prov.get('input')}
        record['file_sha256'] = public.sha256(destination)
        record['feature_namespace'] = 'RNA'
        prov.update({'input': public.source_stat(spec['matrix']), 'feature_selection': 'fixed ordered 36+32 union; unique exact original source symbols only; no fitting',
                     'feature_namespace': 'JOINT_SYMBOL_V1_source_declared_research_assumption',
                     'feature_namespace_type': 'RNA', 'reference_verified': False,
                     'selected_feature_indices': spec['indices'], 'feature_provenance': spec['features'],
                     'previous_preparation': previous, 'max_features': len(CANDIDATES),
                     'global_parameter_fit': False, 'training_performed': False,
                     'mask_evidence': 'All retained columns occur exactly once in original gene feature annotation; sparse absent entries are measured zeros, absent genes are omitted.',
                     'value_transform_applied_once_from_source': record['value_transform'], **(row_evidence or {})})
        completed.append(rid)
    # Sequential source processing avoids reading a TAR once per record.
    for record in new['observations']:
        source = record['source_id']; rid = record['record_id']
        if source == public.TNBC and specs:
            continue
        if source not in RNA_SOURCES or not specs:
            save_record(record, error='metadata extraction failed; original RNA retained, not a fusion panel' if source in RNA_SOURCES else None)
            continue
        try:
            spec = spec_for(record, specs); units = payloads[rid]['unit_ids']
            raw, evidence = h5_extract(record, spec, units) if source in (public.HCC, public.PCR, public.BRAF) else extract_other(record, spec, units, aux)
            save_record(record, raw, evidence)
        except Exception as exc:
            error = {'record_id': rid, 'source_id': source, 'error': repr(exc)}; errors.append(error)
            if not safe_path(output, record['path']).exists():
                save_record(record, error=error)
    if specs:
        tnbc_records = {r['provenance']['matrix_member']: r for r in new['observations'] if r['source_id'] == public.TNBC}
        archive = ROOT / 'tnbc_4739739/filtered_count_matrices.tar.gz'
        try:
            with tarfile.open(archive, 'r|gz') as tar:
                for member in tar:
                    if member.name not in tnbc_records:
                        continue
                    record = tnbc_records.pop(member.name); rid = record['record_id']
                    try:
                        ann = aux[public.TNBC][member.name.rsplit('/', 1)[0]]
                        spec = spec_for(record, specs); rows = unique_indices(ann['barcodes'], payloads[rid]['unit_ids'])
                        with public.text_magic(tar.extractfile(member)) as text:
                            raw = public.read_mtx_slice(text, len(ann['names']), len(ann['barcodes']), spec['indices'], rows)
                        save_record(record, raw, {'selected_unit_indices': rows.tolist(), 'matrix_member': member.name,
                                                  'row_join': 'exact prior unit_ids to original matrix barcodes, same order'})
                    except Exception as exc:
                        error = {'record_id': rid, 'source_id': public.TNBC, 'error': repr(exc)}; errors.append(error)
                        if not safe_path(output, record['path']).exists():
                            save_record(record, error=error)
        except Exception as exc:
            errors.append({'stage': 'TNBC_TAR_stream', 'error': repr(exc)})
        for record in tnbc_records.values():
            error = {'record_id': record['record_id'], 'error': 'original matrix member not extracted'}; errors.append(error)
            save_record(record, error=error)
    # Exact identity/label/group/path preservation is checked, not recomputed.
    immutable = set(old['observations'][0]) - {'file_sha256', 'provenance', 'feature_namespace'}
    for before, after in zip(old['observations'], new['observations']):
        for field in immutable:
            if before.get(field) != after.get(field):
                raise ValueError('record contract changed: ' + field)
    for field in ('distribution_groups', 'clinical_endpoints', 'source_coverage'):
        if old[field] != new[field]:
            raise ValueError('old task groups/coverage changed: ' + field)
    new['fusion_panel_preparation'] = {'semantics': SEMANTICS, 'old_manifest': str(Path(manifest_path).resolve()),
        'old_manifest_sha256': public.sha256(manifest_path), 'candidate_symbols': CANDIDATES,
        'no_training': True, 'no_fitting': True, 'no_prediction_or_test_results_read': True,
        'no_hospital_payload_access': True, 'status': 'failed_no_training' if errors else 'static_prepared', 'errors': errors}
    panel = panel_document(new, specs, payloads, errors) if specs else {'version': 'joint_symbol_panel_v1',
        'semantics': SEMANTICS, 'candidate_symbols': CANDIDATES, 'feature_keys': [], 'n_features': 0,
        'native_encoder_static_eligible': False, 'errors': errors}
    validate_manifest(new)
    generated_plan = propose_splits(split_records(new), seed=20261208, large_min=20)
    split_check = compare_plans(old_plan, generated_plan)
    validation = {'status': 'failed_no_training' if errors else 'static_prepared', 'records': len(new['observations']),
        'source_counts': dict(Counter(r['source_id'] for r in new['observations'])),
        'rna_updated': len(completed), 'payloads_byte_copied': len(unchanged), 'same_record_ids_and_order': True,
        'same_units_order_coords_groups_extra_arrays': not errors, 'same_patient_isolation_phase_labels_paths': True,
        'same_B_C_groups_and_source_coverage': True, 'split_check': split_check,
        'staig_common_features': panel['n_features'], 'native_encoder_static_eligible': panel['native_encoder_static_eligible'],
        'training_performed': False, 'statistics_fitted': False, 'errors': errors,
        'original_manifest_sha256': public.sha256(manifest_path), 'original_plan_sha256': public.sha256(plan_path)}
    for name, doc in [('full_manifest.json', new), ('split_plan.json', generated_plan), ('staig_panel.json', panel), ('validation.json', validation)]:
        public.write_json(output / name, doc)
    print(json.dumps(validation, indent=2), flush=True)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--split-plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--inspect-only', action='store_true', help='metadata-only coverage; no output directory creation')
    parser.add_argument('--legacy-replay', action='store_true', help='historical public panel only, not current evaluation')
    args = parser.parse_args()
    if not args.legacy_replay:
        parser.error('Archived panel; explicit --legacy-replay required')
    args.manifest = public.resolve_artifact_path(args.manifest)
    if args.inspect_only:
        manifest = json.loads(args.manifest.read_text()); specs, aux = describe_sources(manifest)
        # Pos presence only, not expression or outcomes.
        spatial = [r for r in manifest['observations'] if r['source_id'] in RNA_SOURCES and r.get('coordinate_evidence')]
        common = set(CANDIDATES)
        for record in spatial:
            common &= set(spec_for(record, specs)['symbols'])
        print(json.dumps({'candidate_count': len(CANDIDATES), 'spatial_record_count': len(spatial),
            'expected_shared_symbols': [s for s in CANDIDATES if s in common],
            'coverage': {k: {'n': len(v['symbols']), 'missing_or_ambiguous': [a for a in v['candidate_audit'] if a['status'] != 'available']} for k, v in specs.items()}}, indent=2), flush=True)
        return
    result = prepare(args.manifest, args.split_plan, args.output)
    if result['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
