#!/data/conda/miniconda3/envs/yat_bc/bin/python
"""Fixed, model-independent public source slices; no split, fit, prediction or training.

Writes only a newly created output directory. Raw inputs and previous outputs are
read-only. Source-local feature namespaces deliberately do NOT imply HGNC joins.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import tarfile
from urllib.parse import quote
import zipfile

import h5py
import numpy as np

# Import only the stdlib path helper, without bc_model's model initialization.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'bc_model'))
from artifact_paths import resolve_artifact_path

ROOT = Path('/data/yat/BC')
CATALOG = Path('/home/yat/BC_model/configs/task_sources_v1.json')
HCC_CACHE = ROOT / 'output/output_1st_full_1208/joint_dev_20261208_v1/source_cache/visium_all_retry.h5ad'
DEFAULT_OUT = ROOT / 'output/output_1st_full_1208/joint_dev_20261208_v1/prepared/public_v1'
HCC = 'HCC_ZENODO_19123188'
TNBC = 'TNBC_ZENODO_4739739'
PCR = 'TNBC_GSE246613'
TONIC = 'TONIC_MIBI_ZENODO_17065908'
HNSCC = 'HNSCC_GEOMX_GSE226134'
BRAF = 'BRAF_GBM_ZENODO_19852973'
PROTEINS = ['CD11c','CD14','CD163','CD20','CD3','CD31','CD38','CD4','CD45','CD45RB','CD45RO','CD56','CD57','CD68','CD69','CD8','CK17','Calprotectin','ChyTr','Collagen1','ECAD','FAP','FOXP3','Fe','Fibronectin','GLUT1','H3K27me3','H3K9ac','HLA1','HLADR','IDO','Ki67','LAG3','PD1','PDL1','SMA','TBET','TCF1','TIM3','Vim']
DEFERRED = {
 'GSE111672': 'Six spatial sample identity groups; patient crosswalk not verified; duplicate PDAC-D coordinates and alternate same-GSM matrices require policy.',
 'CSCC_COSMX': 'RDS cell/FOV to patient crosswalk absent; no large RDS conversion authorized.',
 'MELANOMA_SLIDESEQ_GSE216055': 'Three spatial slices readable, but patient linkage and overlap with mixed GSE216069 remain unverified.',
 'PANCANCER_ZENODO_19586163': 'Four spatial samples; no verified patient crosswalk; qs2 compatibility unresolved.',
 'STHELAR_S_BIAD2146': '31 local slide ZIPs are not 31 patients; transcript-to-cell and donor crosswalk unresolved; no large extraction.',
 'SMART_GSE331245_S_BIAD3655': '5695 expression columns exist, but AOI-patient-timepoint mapping unresolved and DCC discrepancies documented.',
 'GSE338696': '408 DCC linked to GSM and eight TAR groups/three paired candidates; authority of TAR patient key and endpoint semantics need final review.',
 'GSE296517': 'FOV-to-GSM/patient linkage and QC unresolved; RAW archive incomplete.',
 'HCC_GSE238264': 'Seven postoperative samples, not baseline; possible overlap with HCC Zenodo unresolved.',
 'HNSCC_S_BIAD4011': 'Partial Xenium matrix exists; patient/coordinate join not verified, MERFISH completeness not established; overlap with other HNSCC unknown.',
}


def sha256(path):
    h = hashlib.sha256()
    with resolve_artifact_path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def source_stat(path):
    p = resolve_artifact_path(path)
    st = p.stat()
    return {'path': str(p.resolve()), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def source_keys(source, names, modality='rna', feature_namespace=None):
    values = [str(v) for v in names]
    if not all(values) or len(values) != len(set(values)):
        raise ValueError('source feature identifiers must be nonempty and unique')
    namespace = feature_namespace or modality.upper()
    allowed = {'rna': {'RNA', 'PROBE'}, 'protein': {'PROTEIN'}, 'image_embedding': {'IMAGE_EMBEDDING'}}
    if modality not in allowed or namespace not in allowed[modality]:
        raise ValueError('feature namespace does not match its measured modality')
    return np.asarray([namespace + ':' + source + ':' + quote(v, safe='') for v in values])


def first_unique(names, limit):
    seen = set()
    result = []
    for i, name in enumerate(names):
        if str(name) and str(name) not in seen:
            seen.add(str(name))
            result.append(i)
            if len(result) == limit:
                break
    if not result:
        raise ValueError('empty feature selection')
    return np.asarray(result, dtype=np.int64)


def h5col(group, key):
    item = group[key]
    if isinstance(item, h5py.Group):
        cats = item['categories']
        values = cats.asstr()[:] if cats.dtype.kind in 'OSU' else cats[:]
        return np.asarray([str(values[i]) if i >= 0 else '' for i in item['codes'][:]])
    return item.asstr()[:] if item.dtype.kind in 'OSU' else item[:]


def h5_feature_names(handle):
    var = handle['var']
    key = var.attrs.get('_index', '_index')
    return h5col(var, key).astype(str)


def h5_matrix_rows(matrix, row_ids, feature_ids):
    """Read only selected CSR rows, never the full X or fitted reductions."""
    rows = np.asarray(row_ids, dtype=np.int64)
    cols = np.asarray(feature_ids, dtype=np.int64)
    if len(rows) > 128 or len(cols) > 128:
        raise ValueError('slice exceeds resource bound')
    out = np.zeros((len(rows), len(cols)), dtype=np.float32)
    if isinstance(matrix, h5py.Dataset):
        for j, row in enumerate(rows):
            out[j] = np.asarray(matrix[int(row), :])[cols]
        return out
    encoding = matrix.attrs.get('encoding-type')
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    if encoding != 'csr_matrix':
        raise ValueError('only row-sliceable CSR X accepted')
    feature_map = {int(c): j for j, c in enumerate(cols)}
    for j, row in enumerate(rows):
        lo, hi = matrix['indptr'][int(row):int(row) + 2]
        ids = matrix['indices'][int(lo):int(hi)]
        vals = matrix['data'][int(lo):int(hi)]
        for col, val in zip(ids, vals):
            target = feature_map.get(int(col))
            if target is not None:
                out[j, target] += val
    return out


class NonSeekingReader(io.RawIOBase):
    """tarfile streaming ExFileObject.seekable() is broken on some Python builds."""
    def __init__(self, raw):
        super().__init__()
        self.raw = raw

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, buffer):
        data = self.raw.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        if not self.closed:
            self.raw.close()
        super().close()


@contextmanager
def text_magic(raw):
    """Suffixes in TNBC473 are misleading; inspect bytes instead."""
    buffered = io.BufferedReader(NonSeekingReader(raw))
    stream = gzip.GzipFile(fileobj=buffered) if buffered.peek(2)[:2] == b'\x1f\x8b' else buffered
    text = io.TextIOWrapper(stream, encoding='utf-8-sig', newline='')
    try:
        yield text
    finally:
        text.close()


def read_mtx_slice(text, n_features, n_units, feature_ids, unit_indices):
    """Stream all entries; no assumption that unselected coordinates are ordered."""
    import pandas as pd
    header = text.readline().strip()
    if header != '%%MatrixMarket matrix coordinate integer general':
        raise ValueError('expected integer MatrixMarket source')
    line = text.readline()
    while line.startswith('%'):
        line = text.readline()
    dims = tuple(map(int, line.split()))
    if len(dims) != 3 or dims[:2] != (n_features, n_units):
        raise ValueError('matrix and annotation dimensions disagree')
    fmap = np.full(n_features + 1, -1, dtype=np.int32)
    umap = np.full(n_units + 1, -1, dtype=np.int32)
    fmap[np.asarray(feature_ids) + 1] = np.arange(len(feature_ids))
    umap[np.asarray(unit_indices) + 1] = np.arange(len(unit_indices))
    out = np.zeros((len(unit_indices), len(feature_ids)), dtype=np.float32)
    total = 0
    for part in pd.read_csv(text, sep=r'\s+', names=['f','u','v'], header=None, chunksize=200000, dtype=np.int64):
        f = part.f.to_numpy(); u = part.u.to_numpy(); v = part.v.to_numpy()
        if ((f < 1) | (f > n_features) | (u < 1) | (u > n_units) | (v < 0)).any():
            raise ValueError('invalid MatrixMarket coordinate/count')
        fi = fmap[f]; ui = umap[u]; keep = (fi >= 0) & (ui >= 0)
        np.add.at(out, (ui[keep], fi[keep]), v[keep].astype(np.float32))
        total += len(part)
    if total != dims[2]:
        raise ValueError('MatrixMarket nnz does not match header')
    return out


class Package:
    def __init__(self, output, catalog, max_units=128, max_features=128):
        self.output = resolve_artifact_path(output).absolute()
        if self.output.exists() or self.output.is_symlink():
            raise FileExistsError(self.output)
        if not 1 <= max_units <= 128 or not 1 <= max_features <= 128:
            raise ValueError('bounds must be within 1..128')
        if not self.output.parent.is_dir():
            raise ValueError('output parent must already exist')
        self.catalog = {s['source_id']: s for s in catalog['sources']}
        self.max_units = max_units
        self.max_features = max_features
        self.output.mkdir(mode=0o700)
        (self.output / 'observations').mkdir(mode=0o700)
        self.obs = []; self.dist = []; self.endpoints = []; self.details = {}

    @classmethod
    def from_manifest(cls, manifest_path, catalog, max_units=128, max_features=128):
        """Explicit recovery of our new package; never rewrites its old manifest/NPZ."""
        path = resolve_artifact_path(manifest_path).resolve()
        with path.open() as f:
            old = json.load(f)
        if old.get('version') != 'bc_joint_manifest_v1' or resolve_artifact_path(old['data_root']).resolve() != path.parent:
            raise ValueError('recovery manifest/data_root mismatch')
        if not 1 <= max_units <= 128 or not 1 <= max_features <= 128:
            raise ValueError('bounds must be within 1..128')
        obj = cls.__new__(cls)
        obj.output = path.parent
        target = obj.output / 'full_manifest_complete.json'
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        obj.catalog = {s['source_id']: s for s in catalog['sources']}
        obj.max_units = max_units; obj.max_features = max_features
        obj.obs = old['observations']; obj.dist = old['distribution_groups']; obj.endpoints = old['clinical_endpoints']
        derived = {'source_id','source_role','prepared_records','prepared_patient_keys','unknown_identity_records',
                   'clinical_endpoints','distribution_groups','prepared_units','trained'}
        obj.details = {c['source_id']:{k:v for k,v in c.items() if k not in derived} for c in old['source_coverage']}
        for record in obj.obs:
            source = obj.catalog[record['source_id']]
            payload = obj.output / record['path']
            if source['role'] != 'public' or not payload.resolve().is_relative_to(obj.output) or payload.is_symlink():
                raise ValueError('unsafe recovery source/path')
            if sha256(payload) != record['file_sha256']:
                raise ValueError('prior payload hash mismatch')
        return obj

    def add(self, source, sample, x, names, units, *, patient=None, isolation=None,
            identity=None, phase='unknown', modality='rna', unit='spot', pos=None,
            coordinate_unit=None, coordinate_evidence=None, transform='source_scale_unknown_preserved',
            provenance=None, stratum=None, extra_arrays=None, feature_namespace=None):
        if self.catalog[source]['role'] != 'public':
            raise ValueError('sealed or non-public source cannot produce observations')
        if phase not in ('baseline','post','on_treatment','unknown'):
            raise ValueError('unrecognized phase')
        x = np.asarray(x, dtype=np.float32)
        units = np.asarray(units, dtype=str)
        if x.ndim != 2 or not 1 <= x.shape[0] <= self.max_units or not 1 <= x.shape[1] <= self.max_features:
            raise ValueError('invalid bounded expression shape')
        if len(units) != len(x) or len(set(units.tolist())) != len(units) or not np.isfinite(x).all():
            raise ValueError('invalid units or nonfinite measurements; refusing imputation')
        if transform.startswith('log1p'):
            if (x < 0).any():
                raise ValueError('log1p requested for negative measurements')
            x = np.log1p(x).astype(np.float32)
        keys = source_keys(source, names, modality, feature_namespace=feature_namespace)
        if len(keys) != x.shape[1]:
            raise ValueError('feature shape mismatch')
        rid = source + '::' + str(sample)
        if any(o['record_id'] == rid for o in self.obs):
            raise ValueError('duplicate record id')
        arrays = {'x': x, 'feature_keys': keys, 'feature_mask': np.ones(x.shape[1], dtype=bool),
                  'unit_ids': units, 'group_ids': np.zeros(len(x), dtype=np.int64)}
        if pos is not None:
            pos = np.asarray(pos, dtype=np.float32)
            if pos.shape != (len(x), 2) or not np.isfinite(pos).all() or not coordinate_evidence:
                raise ValueError('invalid coordinates or absent evidence')
            arrays['pos'] = pos
        elif coordinate_unit is not None or coordinate_evidence is not None:
            raise ValueError('coordinate claim without positions')
        if extra_arrays:
            if set(extra_arrays) & set(arrays):
                raise ValueError('extra arrays cannot overwrite measurements')
            arrays.update(extra_arrays)
        filename = 'observations/' + hashlib.sha256(rid.encode()).hexdigest()[:24] + '.npz'
        dest = self.output / filename
        with dest.open('xb') as f:
            np.savez_compressed(f, **arrays)
        prov = dict(provenance or {})
        prov.setdefault('feature_selection', 'first_unique_source_order_not_fitted')
        prov.update({'feature_namespace': 'source_local_not_crosscanonical',
                     'feature_namespace_type': str(keys[0]).split(':', 1)[0],
                     'max_units_per_record': self.max_units, 'max_features': self.max_features,
                     'global_parameter_fit': False, 'training_performed': False})
        self.obs.append({'record_id': rid, 'source_id': source, 'patient_key': patient,
                         'identity_evidence': identity, 'isolation_key': isolation or patient,
                         'source_role': 'public', 'sample_id': str(sample), 'phase': phase,
                         'modality': modality, 'unit': unit, 'path': filename,
                         'file_sha256': sha256(dest), 'value_transform': transform,
                         'coordinate_unit': coordinate_unit, 'coordinate_evidence': coordinate_evidence,
                         'provenance': prov, 'stratum': stratum})
        return rid

    def finish(self, filename='full_manifest.json'):
        if filename not in ('full_manifest.json', 'full_manifest_complete.json'):
            raise ValueError('manifest filename must be an approved package basename')
        ids = {r['record_id']: r for r in self.obs}
        for group in self.dist + self.endpoints:
            refs = group['baseline_record_ids'] + group.get('post_record_ids', [])
            if not refs or any(r not in ids for r in refs):
                raise ValueError('invalid supervision references')
            if any(ids[r]['patient_key'] != group['patient_key'] for r in refs):
                raise ValueError('supervision crosses patients')
            if any(ids[r]['phase'] != 'baseline' for r in group['baseline_record_ids']):
                raise ValueError('non-baseline clinical/distribution input')
        coverage = []
        for sid, source in self.catalog.items():
            rows = [r for r in self.obs if r['source_id'] == sid]
            detail = self.details.get(sid, {})
            if source['role'] != 'public':
                status = 'sealed_external_not_accessed'
                reason = 'No hospital directory, labels or payload accessed.'
            else:
                status = detail.get('status', 'prepared_static_slices' if rows else 'not_adapted')
                reason = detail.get('current_blocker', DEFERRED.get(sid, 'No observations prepared.'))
            entry = {'source_id': sid, 'source_role': source['role'], 'status': status,
                     'current_blocker': reason, 'prepared_records': len(rows),
                     'prepared_patient_keys': len({r['patient_key'] for r in rows if r['patient_key']}),
                     'unknown_identity_records': sum(r['patient_key'] is None for r in rows),
                     'clinical_endpoints': sum(e['source_id'] == sid for e in self.endpoints),
                     'distribution_groups': sum(d['source_id'] == sid for d in self.dist),
                     'prepared_units': sum(int(np.load(self.output / r['path'], allow_pickle=False)['x'].shape[0]) for r in rows),
                     'trained': False}
            entry.update(detail)
            coverage.append(entry)
        manifest = {'version': 'bc_joint_manifest_v1', 'data_root': str(self.output),
                    'observations': self.obs, 'distribution_groups': self.dist,
                    'clinical_endpoints': self.endpoints, 'source_coverage': coverage,
                    'preparation_policy': {'model_independent': True, 'split_assigned': False,
                     'global_fit': False, 'performance_read': False, 'source_order_sampling': True,
                     'test_static_cache_not_evaluation': True,
                     'unresolved_cross_source_overlap': ['HCC_ZENODO_19123188 / HCC_GSE238264', 'HNSCC_GEOMX_GSE226134 / HNSCC_S_BIAD4011', 'MELANOMA_SLIDESEQ_GSE216055 / mixed GSE216069'],
                     'unknown_identity_policy': 'null patient_key plus conservative whole-source isolation; not patient-generalization evidence'}}
        write_json(self.output / filename, manifest)
        return manifest


def prepare_hcc(pkg, path=HCC_CACHE):
    path = resolve_artifact_path(path)
    with h5py.File(path, 'r') as f:
        obs = f['obs']; names = h5_feature_names(f); fi = first_unique(names, pkg.max_features)
        a = {k: h5col(obs, k) for k in ['patient_id','sample_id','diagnosis','tissue_type','Response','treatment','index']}
        pairs = defaultdict(dict)
        for sample in dict.fromkeys(a['sample_id']):
            allrows = np.flatnonzero(a['sample_id'] == sample); rows = allrows[:pkg.max_units]
            values = {k: {str(v) for v in a[k][allrows]} for k in ['patient_id','diagnosis','tissue_type','Response','treatment']}
            if any(len(v) != 1 for v in values.values()):
                raise ValueError('inconsistent HCC sample metadata')
            value = {k: next(iter(v)) for k,v in values.items()}
            phase = {'Pre':'baseline','Post':'post'}[value['diagnosis']]
            patient = HCC + '::' + value['patient_id']
            rid = pkg.add(HCC, sample, h5_matrix_rows(f['X'], rows, fi), names[fi], a['index'][rows],
                patient=patient, identity='raw H5AD obs/patient_id=' + value['patient_id'], phase=phase,
                pos=f['obsm/spatial'][rows], coordinate_unit='source_spatial_units_unverified',
                coordinate_evidence='raw H5AD obsm/spatial aligned to obs/index',
                transform='log1p(sourceX);raw_counts_not_proven', stratum=value['Response'],
                provenance={'input':source_stat(path),'raw_sample_rows':len(allrows),'selected_row_indices':rows.tolist(),
                            'selected_feature_indices':fi.tolist(),'raw_condition':value['treatment'],'tissue_type':value['tissue_type']})
            pairs[patient][phase] = (rid, value)
        for patient, phases in pairs.items():
            if set(phases) != {'baseline','post'}:
                raise ValueError('HCC patient lacks both declared phases')
            br,b = phases['baseline']; pr,p = phases['post']
            if b['Response'] != p['Response']:
                raise ValueError('HCC response inconsistent between phases')
            pkg.endpoints.append({'endpoint_key':patient+'::HCC_source_response','source_id':HCC,'patient_key':patient,
                'endpoint_name':'HCC_source_response','response':{'Responder':1,'Non_Responder':0}[b['Response']],
                'baseline_record_ids':[br],'condition_name':None,'transition_mode':'disabled',
                'label_evidence':'raw H5AD obs/Response, within-patient consistent; native HCC endpoint, not pCR'})
            if b['tissue_type'] == p['tissue_type'] and b['patient_id'] != '85567':
                if b['treatment'] != p['treatment']:
                    raise ValueError('HCC condition mismatch')
                pkg.dist.append({'distribution_id':patient+'::pre_post','source_id':HCC,'patient_key':patient,
                    'baseline_record_ids':[br],'post_record_ids':[pr],
                    'condition_name':'HCC::'+b['treatment'].replace(' ',''),'transition_mode':'cohort',
                    'pair_evidence':'same original patient_id and diagnosis Pre/Post; no spot correspondence',
                    'same_organ_evidence':'tissue_type='+b['tissue_type']+' both phases; same lesion not established',
                    'aggregation':'pooled_units'})
    pkg.details[HCC] = {'current_blocker':'Drug identity and clinical endpoint definition remain source-specific; no causal claim.',
        'available_patient_keys':11,'available_units':104418,'excluded_B_patient_keys':[HCC+'::85567'],
        'B_exclusion_reason':'baseline Liver, post Lymph_node; not outcome-based', 'complete_patient_coverage':True}


def prepare_tnbc(pkg):
    root = ROOT / 'tnbc_4739739'; info = {}
    with tarfile.open(root/'metadata.tar.gz','r|gz') as t:
        for m in t:
            if m.isfile() and m.name.endswith('_metadata.csv'):
                with text_magic(t.extractfile(m)) as f:
                    rr = list(csv.DictReader(f))
                pid = rr[0]['patientid']
                if any(r['patientid'] != pid for r in rr) or len({r[''] for r in rr}) != len(rr):
                    raise ValueError('TNBC metadata identity/barcode conflict')
                info[pid] = {'meta':{r['']:r for r in rr},'subtype':rr[0]['subtype']}
    with tarfile.open(root/'spatial.tar.gz','r|gz') as t:
        for m in t:
            if m.isfile() and m.name.endswith('/tissue_positions_list.csv'):
                pid = m.name.split('/')[1].removesuffix('_spatial')
                with text_magic(t.extractfile(m)) as f:
                    rr = list(csv.reader(f))
                if len({r[0] for r in rr}) != len(rr):
                    raise ValueError('TNBC duplicate coordinates')
                info[pid]['pos'] = {r[0]:r for r in rr}
    archive = root/'filtered_count_matrices.tar.gz'
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            if not m.isfile() or m.name.endswith('/matrix.mtx.gz'):
                continue
            pid = m.name.split('/')[1].removesuffix('_filtered_count_matrix')
            with text_magic(t.extractfile(m)) as f:
                if m.name.endswith('/features.tsv.gz'):
                    info[pid]['features'] = np.asarray([row[0] for row in csv.reader(f,delimiter='\t')])
                elif m.name.endswith('/barcodes.tsv.gz'):
                    info[pid]['barcodes'] = [line.strip() for line in f]
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            if not m.isfile() or not m.name.endswith('/matrix.mtx.gz'):
                continue
            pid = m.name.split('/')[1].removesuffix('_filtered_count_matrix'); a = info[pid]
            barcodes = a['barcodes']; names = a['features']; fi = first_unique(names, pkg.max_features)
            if len(set(barcodes)) != len(barcodes) or any(b not in a['meta'] or b not in a['pos'] for b in barcodes):
                raise ValueError('TNBC barcode join failed')
            selected = np.arange(min(len(barcodes),pkg.max_units),dtype=np.int64)
            with text_magic(t.extractfile(m)) as f:
                x = read_mtx_slice(f,len(names),len(barcodes),fi,selected)
            units = [barcodes[i] for i in selected]
            labels = np.asarray([a['meta'][b]['Classification'] for b in units])
            label_mask = ~np.isin(labels,['','NA','Uncertain'])
            pkg.add(TNBC,pid,x,names[fi],units,patient=TNBC+'::'+pid,
                identity='metadata.csv patientid, all filtered barcodes exact metadata/position join',
                pos=[[float(a['pos'][b][4]),float(a['pos'][b][5])] for b in units],
                coordinate_unit='full_resolution_image_pixels',coordinate_evidence='six-column Visium tissue_positions_list.csv columns 5/6',
                transform='log1p(integer_MatrixMarket_counts)',
                provenance={'input':source_stat(archive),'matrix_member':m.name,'raw_sample_rows':len(barcodes),
                    'subtype':a['subtype'],'selected_unit_indices':selected.tolist(),'selected_feature_indices':fi.tolist(),
                    'sampling':'first source barcodes; no classification/outcome selection','region_labels':'raw Classification; no response interpretation'},
                extra_arrays={'source_region_labels':labels,'source_region_label_mask':label_mask})
    pkg.details[TNBC] = {'current_blocker':'No verified treatment phases or clinical response; A only.',
                         'available_patient_keys':6,'available_units':15611,'complete_patient_coverage':True,
                         'subtype_patient_counts':{'TNBC':4,'ER':2}}


def pcr_evidence(h5_rows, tcr_rows):
    """Exact IDs only. Conflicting/unknown clinical labels never become supervision."""
    index = {r['cell_id']:r for r in h5_rows}
    if len(index) != len(h5_rows):
        raise ValueError('duplicate H5AD cell ids')
    groups = defaultdict(list); labels = defaultdict(set); blocked = set(); seen = set()
    for t in tcr_rows:
        cid = t['index']
        if cid not in index:
            continue
        if cid in seen:
            raise ValueError('duplicate exact TCR cell identity')
        seen.add(cid); h = index[cid]; patient = t['Patient_Number'].strip()
        if not patient or patient.lower() in ('unknown','nan','na'):
            continue
        if t['treatment'] != 'Base' or h['treatment'] != 'Base':
            continue
        if t['cohort'] != h['cohort'] or patient != t['cohort'] or t['patient_treatment'] != h['patient_treatment'] or not h['patient_treatment']:
            raise ValueError('exact cell ID has inconsistent patient or phase mapping')
        groups[patient].append(h)
        if t['pCR'] not in ('R','NR') or h['pCR'] != t['pCR']:
            blocked.add(patient)
        else:
            labels[patient].add(t['pCR'])
    ambiguous = {'Patient03T1','Patient03T2'}
    eligible = {p:next(iter(v)) for p,v in labels.items() if len(v)==1 and p not in blocked|ambiguous}
    return groups,eligible,blocked,ambiguous


def prepare_pcr(pkg):
    root = ROOT/'tnbc_singlecell_tcr_spacial'; path = root/'GSE246613_cell_typist_annotated_cnv.h5ad'
    tcr = root/'GSE246613_TCRtable_annotation_expansion_detection.csv.gz'
    with h5py.File(path,'r') as f:
        obs=f['obs']; cols={k:h5col(obs,k) for k in ['_index','cohort','patient_treatment','pCR','treatment']}
        rows=[{'cell_id':cols['_index'][i], 'row_index':i, **{k:cols[k][i] for k in cols if k!='_index'}} for i in range(len(cols['_index']))]
        with gzip.open(tcr,'rt') as stream:
            groups,labels,blocked,ambiguous=pcr_evidence(rows,csv.DictReader(stream))
        names=h5_feature_names(f); fi=first_unique(names,pkg.max_features)
        for pid, group in sorted(groups.items()):
            group=sorted(group,key=lambda r:r['row_index']); selected=group[:pkg.max_units]
            sample=selected[0]['patient_treatment']
            if any(r['patient_treatment']!=sample for r in group):
                raise ValueError('multiple baseline identities unexpectedly merged')
            patient=PCR+'::'+pid
            isolation=PCR+'::Patient03_identity_uncertainty_cluster' if pid in ambiguous else patient
            indices=np.asarray([r['row_index'] for r in selected],dtype=np.int64)
            rid=pkg.add(PCR,sample,h5_matrix_rows(f['X'],indices,fi),names[fi],[r['cell_id'] for r in selected],
                patient=patient,isolation=isolation,identity='exact TCR index=H5AD obs/_index; Patient_Number=cohort; patient_treatment and Base agree',
                phase='baseline',unit='cell',transform='sourceX_scale_unknown_preserved',stratum=labels.get(pid),
                provenance={'input':source_stat(path),'identity_input':source_stat(tcr),'eligible_exact_join_rows':len(group),
                    'selected_row_indices':indices.tolist(),'selected_feature_indices':fi.tolist(),
                    'sampling':'first source rows among exact identity-linked Base cells; not outcome-dependent',
                    'clinical_supervision_enabled':pid in labels,'clinical_blocked_unknown_or_conflict':pid in blocked,
                    'independent_patient_ambiguity':pid in ambiguous})
            if pid in labels:
                pkg.endpoints.append({'endpoint_key':patient+'::pCR','source_id':PCR,'patient_key':patient,
                    'endpoint_name':'GSE246613_pCR','response':{'R':1,'NR':0}[labels[pid]],'baseline_record_ids':[rid],
                    'condition_name':None,'transition_mode':'disabled',
                    'label_evidence':'exact TCR Patient_Number and Base cell IDs; TCR pCR agrees with H5AD pCR throughout linked patient; excludes unknown/conflict and 03T1/T2 ambiguity'})
    pkg.details[PCR]={'current_blocker':'No spatial coordinates or expression follow-up in this H5AD; response_group is NOT pCR.',
        'available_identity_linked_patient_labels':len(groups),'available_exact_join_cells':sum(len(g) for g in groups.values()),
        'independent_pCR_patient_labels':len(labels),'pCR_patient_counts':dict(Counter(labels.values())),
        'C_excluded_unknown_or_conflict':sorted(blocked),'C_excluded_identity_ambiguity':sorted(ambiguous),
        'reference_cells_excluded':48157,'Patient15_reason':'No exact Base TCR cell-ID intersection; no cohort-only expansion used.',
        'identity_note':'33 named patient labels are not asserted 33 independent people; 03T1/T2 share one conservative isolation cluster.'}


def prepare_braf(pkg):
    path=ROOT/'braf_gbm_nuclei_spatial_input/model_input.h5ad'
    with h5py.File(path,'r') as f:
        obs=f['obs']; sample=h5col(obs,'sample_id'); units=h5col(obs,'_index')
        names=h5col(f['var'],'feature_id').astype(str); fi=first_unique(names,pkg.max_features)
        for sid in dict.fromkeys(sample):
            allrows=np.flatnonzero(sample==sid); rows=allrows[:pkg.max_units]
            pkg.add(BRAF,sid,h5_matrix_rows(f['X'],rows,fi),names[fi],units[rows],
                patient=None,isolation=BRAF+'::whole_source_unresolved_identity',identity=None,
                pos=f['obsm/spatial'][rows],coordinate_unit='source_spatial_units_unverified',
                coordinate_evidence='existing source input obsm/spatial; no cross-sample registration claim',
                transform='existing_input_X_preserved_no_second_log',
                provenance={'input':source_stat(path),'raw_sample_rows':len(allrows),'selected_row_indices':rows.tolist(),
                    'selected_feature_indices':fi.tolist(),'raw_condition':str(sid),'patient_time_response_fields_empty':True})
    pkg.details[BRAF]={'current_blocker':'patient_id/timepoint/response empty; entire source isolated as case-only, no invented unknown patient.',
        'available_samples':4,'available_units':11000,'independent_patient_count_verified':None}


def geo_series(path, max_features=None):
    meta=defaultdict(list); names=[]; vals=[]; header=None; inside=False
    with gzip.open(path,'rt') as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'):
                inside=True;continue
            if line.startswith('!series_matrix_table_end'):
                break
            fields=next(csv.reader([line],delimiter='\t'))
            if not inside:
                if fields and fields[0].startswith('!'):
                    meta[fields[0]].append(fields[1:])
            elif header is None:
                header=fields[1:]
            elif max_features is None or len(names)<max_features:
                if fields[0] not in names:
                    names.append(fields[0]);vals.append([float(v) for v in fields[1:]])
            elif max_features is not None:
                break
    return meta,header,np.asarray(names),np.asarray(vals,dtype=np.float32).T


def prepare_geo249(pkg):
    sid='GSE249568';path=ROOT/'lung_cancer_GSE249568/GSE249568_series_matrix.txt.gz'
    meta,gsm,names,x=geo_series(path,pkg.max_features);titles=meta['!Sample_title'][0]
    design=' '.join(meta['!Series_overall_design'][0])
    if 'same patient' not in design or 'pre-treatment biopsy (15)' not in design:
        raise ValueError('single-patient pairing evidence absent')
    phase=np.asarray(['baseline' if t.startswith('Pre-treatment,') else 'post' if t.startswith('Tepotinib-treated,') else 'unknown' for t in titles])
    if 'unknown' in phase or len(gsm)!=x.shape[0]:
        raise ValueError('unrecognized ROI phase')
    patient=sid+'::documented_single_case';rids={}
    for p in ('baseline','post'):
        allrows=np.flatnonzero(phase==p);rows=allrows[:pkg.max_units]
        # A record is a source-declared specimen/phase ROI collection, not a synthetic ROI correspondence.
        sample='Pre-treatment biopsy' if p=='baseline' else 'Tepotinib-treated surgical resection'
        rids[p]=pkg.add(sid,sample,x[rows],names,np.asarray(gsm)[rows],patient=patient,
            identity='GEO Series_overall_design explicitly same patient and paired pretreatment biopsy/resection',
            phase=p,unit='roi',transform='processed_series_matrix_scale_unknown_preserved',
            provenance={'input':source_stat(path),'original_ROI_titles':[titles[i] for i in rows],
                'source_declared_specimen':sample,'raw_phase_ROIs':len(allrows),'selected_unit_indices':rows.tolist(),
                'feature_selection':'first source-order gene rows; no variance ranking'})
    pkg.dist.append({'distribution_id':patient+'::tepotinib','source_id':sid,'patient_key':patient,
        'baseline_record_ids':[rids['baseline']],'post_record_ids':[rids['post']],
        'condition_name':'tepotinib','transition_mode':'drug','pair_evidence':design,
        'same_organ_evidence':'GEO describes same NSCLC patient pretreatment biopsy and treated surgical resection; not ROI correspondence',
        'aggregation':'pooled_units'})
    pkg.details[sid]={'current_blocker':'Single case only; no cross-patient generalization; no coordinates or C endpoint.',
                      'available_patient_keys':1,'available_baseline_ROIs':15,'available_post_ROIs':79}


def prepare_geo302(pkg):
    sid='GSE302960';path=ROOT/'output_base/visium_basic_gsm9114808_trial_20261208/spot_block.npz'
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata'].item()))
        if meta['study']!=sid or meta['value']!='original integer counts represented exactly as float32':
            raise ValueError('cached transform/evidence differs from audited contract')
        nu=min(pkg.max_units,len(z['x']));nf=min(pkg.max_features,z['x'].shape[1])
        pkg.add(sid,meta['sample'],z['x'][:nu,:nf],z['feature_ids'][:nf],z['barcodes'][:nu],
            isolation=sid+'::whole_source_unresolved_identity',pos=z['pos'][:nu],
            coordinate_unit='full_resolution_image_pixels',coordinate_evidence='audited static cache metadata + raw tissue_positions barcode alignment',
            transform='log1p(original_integer_count_cache)',
            provenance={'input':source_stat(path),'source_file_sha256':sha256(path),'prior_preparation_metadata':meta,
                'cached_unknown_patient_replaced_by_null':True,'available_samples':15,'adapted_samples':1})
    pkg.details[sid]={'status':'partial_static_slice','current_blocker':'Only one existing model-independent block reused; patient/time/outcome unknown. Remaining 14 raw samples unadapted.',
                      'available_samples':15,'adapted_samples':1,'independent_patient_count_verified':None}


def prepare_hnscc(pkg):
    root=ROOT/'hnscc_geomx';soft=root/'GSE226134/GSE226134_GSM.soft'
    samples=[];current=None
    with soft.open() as f:
        for line in f:
            if line.startswith('^SAMPLE = '):
                if current:samples.append(current)
                current={'gsm':line.strip().split(' = ',1)[1],'char':{}}
            elif line.startswith('!Sample_characteristics_ch1 = '):
                k,v=line.strip().split(' = ',1)[1].split(': ',1);current['char'][k]=v
            elif line.startswith('!Sample_title = '):current['title']=line.strip().split(' = ',1)[1]
            elif line.startswith('!Sample_supplementary_file'):
                current['file']=line.strip().rsplit('/',1)[-1]
        if current:samples.append(current)
    selected=defaultdict(list)
    for s in sorted(samples,key=lambda s:s['gsm']):
        pid=s['char'].get('patient')
        if not pid:raise ValueError('HNSCC patient metadata absent')
        if len(selected[pid])<2:selected[pid].append(s)
    for pid,ss in selected.items():
        for s in ss:
            path=root/'GSE226134_processed/GSE226134'/s['file'];names=[];values=[];inside=False
            with gzip.open(path,'rt') as f:
                for line in f:
                    if line.strip()=='<Code_Summary>':inside=True;continue
                    if line.strip()=='</Code_Summary>':break
                    if inside:
                        row=next(csv.reader([line]))
                        if len(row)!=2 or not row[1].isdigit():raise ValueError('invalid DCC count')
                        if len(names)<pkg.max_features:names.append(row[0]);values.append(int(row[1]))
            pkg.add(HNSCC,s['gsm'],[values],names,[s['gsm']],patient=HNSCC+'::'+pid,
                identity='GEO GSM explicit patient field + exact supplementary DCC filename',unit='roi',
                transform='log1p(integer_DCC_probe_counts)', feature_namespace='PROBE',
                provenance={'input':source_stat(path),'metadata_input':source_stat(soft),'source_AOI_title':s['title'],
                    'raw_characteristics':s['char'],'sampling':'first two GSM by source accession per patient',
                    'feature_type':'RTS probe ids; no unverified crosscanonical aggregation',
                    'available_patient_AOIs':sum(q['char'].get('patient')==pid for q in samples)})
    pkg.details[HNSCC]={'current_blocker':'No coordinates/clinical response; phase left unknown unless directly established per sample; A ROI only.',
        'available_patient_keys':48,'available_ROIs':240,'selected_max_ROIs_per_patient':2,
        'feature_mapping_note':'Local PKC exists; current adapter preserves RTS probe namespace instead of guessing aggregation.'}


def prepare_tonic(pkg):
    import pandas as pd
    path=ROOT/'tnbc_tonic_imaging/TONIC_Cohort.zip';prefix='TONIC_Cohort/analysis_files/'
    with zipfile.ZipFile(path) as z:
        with z.open(prefix+'harmonized_metadata.csv') as raw:
            meta=list(csv.DictReader(io.TextIOWrapper(raw)))
        with z.open('TONIC_Cohort/intermediate_files/metadata/imaged_fovs.csv') as raw:
            imaged={r['imaged_fovs'] for r in csv.DictReader(io.TextIOWrapper(raw))}
        mapping={};seen=set()
        for r in meta:
            key=(r['Patient_ID'],r['Timepoint'])
            if r['fov'] in imaged and key not in seen:
                if not r['Patient_ID'] or r['Patient_ID'].lower()=='unknown':raise ValueError('TONIC identity absent')
                seen.add(key);mapping[r['fov']]=r
        selected=defaultdict(list);counts=Counter();features=PROTEINS[:pkg.max_features]
        columns=['fov','label','centroid-0','centroid-1']+features
        member=prefix+'combined_cell_table_normalized_cell_labels_updated.csv'
        scanned=0
        with z.open(member) as raw:
            for chunk in pd.read_csv(raw,usecols=columns,chunksize=40000,low_memory=False):
                scanned+=len(chunk)
                part=chunk[chunk['fov'].isin(mapping)]
                for fov,rows in part.groupby('fov',sort=False):
                    need=pkg.max_units-counts[fov]
                    if need>0:
                        block=rows.iloc[:need].copy();selected[fov].append(block);counts[fov]+=len(block)
                if len(counts)==len(mapping) and all(v>=pkg.max_units for v in counts.values()):break
        for fov in mapping:
            if not counts[fov]:continue
            r=mapping[fov];data=pd.concat(selected[fov],ignore_index=True)
            phase={'baseline':'baseline','on_nivo':'on_treatment'}.get(r['Timepoint'],'unknown')
            pkg.add(TONIC,fov,data[features].to_numpy(dtype=np.float32),features,
                [fov+'::'+str(v) for v in data['label']],patient=TONIC+'::'+r['Patient_ID'],
                identity='raw cell table fov joins harmonized_metadata Patient_ID, listed in imaged_fovs',
                phase=phase,modality='protein',unit='cell',pos=data[['centroid-0','centroid-1']].to_numpy(),
                coordinate_unit='source_centroid_units_unverified',coordinate_evidence='same FOV cell centroid-0/1; no across-FOV edges',
                transform='source_normalized_protein_preserved',
                provenance={'input':source_stat(path),'member':member,'raw_timepoint':r['Timepoint'],
                    'Tissue_ID':r['Tissue_ID'],'selection':'first imaged FOV per Patient_ID/raw Timepoint in metadata order; first source cells',
                    'coordinates_local_to_FOV':True,'protein_panel':'explicit source protein channels; not RNA',
                    'feature_selection':'fixed documented protein channel list, no fitting'})
    pkg.details[TONIC]={'current_blocker':'A only: same-organ longitudinal evidence and clinical outcomes not verified. pre_nivo/primary retained as raw timepoint with phase unknown.',
        'available_cell_identity_rows':1984723,'available_FOVs':678,'available_patient_keys':111,
        'selected_FOVs':len(mapping),'observed_selected_FOVs':len(selected),'matrix_rows_streamed':scanned,
        'selected_missing_numeric_FOVs':sorted(set(mapping)-set(selected)),
        'max_FOVs_per_patient_raw_timepoint':1,'coordinate_units_verified':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--catalog',type=Path,default=CATALOG)
    parser.add_argument('--hcc-cache',type=Path,default=HCC_CACHE)
    parser.add_argument('--max-units',type=int,default=128)
    parser.add_argument('--max-features',type=int,default=128)
    parser.add_argument('--include-tonic',action='store_true')
    parser.add_argument('--complete-tnbc-from',type=Path,default=None,
                        help='Explicit append-only recovery into the original new package, preserving its first manifest')
    args=parser.parse_args(argv)
    args.catalog = resolve_artifact_path(args.catalog)
    if args.complete_tnbc_from is not None:
        args.complete_tnbc_from = resolve_artifact_path(args.complete_tnbc_from)
    with args.catalog.open() as f:catalog=json.load(f)
    if args.complete_tnbc_from is not None:
        pkg=Package.from_manifest(args.complete_tnbc_from,catalog,args.max_units,args.max_features)
        if any(r['source_id']==TNBC for r in pkg.obs):
            raise ValueError('TNBC already present; refusing duplicate recovery')
        old_sha=sha256(args.complete_tnbc_from)
        prior_error=pkg.details.get(TNBC,{}).copy()
        before=len(pkg.obs)
        print(json.dumps({'event':'tnbc_recovery_start','prior_observations':before}),flush=True)
        prepare_tnbc(pkg)
        pkg.details[TNBC].update({'status':'recovered_static_slices',
            'recovery_audit':{'prior_manifest':str(args.complete_tnbc_from.resolve()),
                              'prior_manifest_sha256':old_sha,'prior_status':prior_error,
                              'fix':'non-seeking adapter for streaming tar ExFileObject; no source data changed'}})
        if sha256(args.complete_tnbc_from)!=old_sha:
            raise ValueError('original manifest changed during recovery')
        result=pkg.finish('full_manifest_complete.json')
        print(json.dumps({'event':'tnbc_recovery_complete','manifest':str(pkg.output/'full_manifest_complete.json'),
                          'observations':len(pkg.obs),'new_tnbc_records':len(pkg.obs)-before,
                          'distribution_groups':len(pkg.dist),'clinical_endpoints':len(pkg.endpoints),
                          'original_manifest_sha256':old_sha}),flush=True)
        return result
    pkg=Package(args.output,catalog,args.max_units,args.max_features)
    adapters=[(HCC,lambda p:prepare_hcc(p,args.hcc_cache)),(PCR,prepare_pcr),
              (BRAF,prepare_braf),('GSE249568',prepare_geo249),('GSE302960',prepare_geo302),
              (HNSCC,prepare_hnscc),(TNBC,prepare_tnbc)]
    if args.include_tonic:adapters.append((TONIC,prepare_tonic))
    else:pkg.details[TONIC]={'status':'not_adapted','current_blocker':'Streaming protein pass not requested; metadata evidence exists, no numeric payload produced.'}
    for sid,adapter in adapters:
        before=len(pkg.obs)
        print(json.dumps({'event':'source_start','source_id':sid}),flush=True)
        try:
            adapter(pkg)
        except Exception as exc:
            pkg.details[sid]={'status':'partial_adapter_error' if len(pkg.obs)>before else 'adapter_error',
                              'current_blocker':type(exc).__name__+': '+str(exc)}
            print(json.dumps({'event':'source_error','source_id':sid,'error':str(exc)}),flush=True)
        print(json.dumps({'event':'source_complete','source_id':sid,'records':len(pkg.obs)-before}),flush=True)
    manifest=pkg.finish()
    print(json.dumps({'manifest':str(pkg.output/'full_manifest.json'),'observations':len(pkg.obs),
                      'distribution_groups':len(pkg.dist),'clinical_endpoints':len(pkg.endpoints),
                      'sources':[{k:c[k] for k in ['source_id','status','prepared_records','prepared_patient_keys']} for c in manifest['source_coverage']]}),flush=True)
    return manifest


if __name__=='__main__':
    main()
