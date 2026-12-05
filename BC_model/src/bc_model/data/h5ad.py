"""Bounded, read-only H5AD smoke adapter; it does not invent clinical mappings."""
from __future__ import annotations
from pathlib import Path
import hashlib
from typing import Optional
import h5py
import numpy as np
from scipy import sparse
import torch
from ..schemas import ObservationBlock


def _decode(values):
    return np.asarray([v.decode('utf-8') if isinstance(v,bytes) else str(v) for v in values],dtype=object)


def _column(node):
    if isinstance(node,h5py.Dataset):
        vals=node[:]
        return _decode(vals) if vals.dtype.kind in ('S','O','U') else vals
    if 'categories' in node and 'codes' in node:
        cats=_column(node['categories']);codes=node['codes'][:]
        return np.asarray([cats[int(i)] if i>=0 else '' for i in codes],dtype=object)
    if 'values' in node:
        vals=_column(node['values'])
        if 'mask' in node:
            vals=np.asarray(vals,dtype=object);vals[node['mask'][:]]=None
        return vals
    raise ValueError('Unsupported H5AD vector encoding')


def _index(group):
    key=group.attrs.get('_index','_index')
    if isinstance(key,bytes):key=key.decode()
    if key not in group:
        key='_index' if '_index' in group else 'index'
    if key not in group:raise ValueError('Missing H5AD dataframe index')
    return _decode(_column(group[key]))


def _matrix_subset(node,rows,cols,counts=False,measured_full=None):
    """Read selected cells/genes; count sums use only measured source genes.

    measured_full, when present, covers only selected rows x all source genes.
    Never materialize the full input expression matrix as a dense array.
    """
    rows=np.asarray(rows,dtype=np.int64);cols=np.asarray(cols,dtype=np.int64)
    sums=np.zeros(len(rows),dtype=np.float64)
    selected=np.zeros((len(rows),len(cols)),dtype=np.float32)
    def checked(values):
        if counts and (not np.isfinite(values).all() or np.any(values<0)):
            raise ValueError('counts layer contains negative/nonfinite measured values')
    if isinstance(node,h5py.Dataset):
        if node.ndim!=2:raise ValueError('Expression matrix must be two-dimensional')
        if measured_full is not None and measured_full.shape!=(len(rows),node.shape[1]):
            raise ValueError('measured mask shape differs from expression matrix')
        for ir,r in enumerate(rows):
            full=np.asarray(node[int(r),:])
            mask=measured_full[ir] if measured_full is not None else np.ones(full.shape,dtype=bool)
            checked(full[mask])
            if counts:sums[ir]=full[mask].sum(dtype=np.float64)
            selected[ir]=np.where(mask[cols],full[cols],0)
        return selected,sums
    shape=tuple(int(x) for x in node.attrs.get('shape',()))
    if len(shape)!=2:raise ValueError('Missing sparse matrix shape')
    if measured_full is not None and measured_full.shape!=(len(rows),shape[1]):
        raise ValueError('measured mask shape differs from expression matrix')
    encoding=node.attrs.get('encoding-type','')
    if isinstance(encoding,bytes):encoding=encoding.decode()
    ptr=node['indptr'][:]
    if encoding=='csr_matrix' or (not encoding and len(ptr)==shape[0]+1):
        col_lookup=np.full(shape[1],-1,dtype=np.int64);col_lookup[cols]=np.arange(len(cols))
        for ir,r in enumerate(rows):
            start,end=int(ptr[r]),int(ptr[r+1]);values=np.asarray(node['data'][start:end]);indices=node['indices'][start:end]
            valid=measured_full[ir,indices] if measured_full is not None else np.ones(len(indices),dtype=bool)
            checked(values[valid])
            if counts:sums[ir]=values[valid].sum(dtype=np.float64)
            local=col_lookup[indices];keep=(local>=0)&valid
            np.add.at(selected[ir],local[keep],values[keep])
    elif encoding=='csc_matrix' or (not encoding and len(ptr)==shape[1]+1):
        row_lookup=np.full(shape[0],-1,dtype=np.int64);row_lookup[rows]=np.arange(len(rows))
        if counts:
            # Recover each nonzero's column from indptr, then apply mask before summing.
            for start in range(0,len(node['data']),1_000_000):
                end=min(start+1_000_000,len(node['data']))
                ids=node['indices'][start:end];values=np.asarray(node['data'][start:end]);local=row_lookup[ids];keep=local>=0
                if measured_full is not None and keep.any():
                    colids=np.searchsorted(ptr,np.arange(start,end),side='right')-1
                    keep_indices=np.flatnonzero(keep)
                    keep[keep_indices]=measured_full[local[keep_indices],colids[keep_indices]]
                checked(values[keep]);np.add.at(sums,local[keep],values[keep])
        for ic,c in enumerate(cols):
            start,end=int(ptr[c]),int(ptr[c+1]);values=np.asarray(node['data'][start:end]);ids=node['indices'][start:end];local=row_lookup[ids];keep=local>=0
            if measured_full is not None and keep.any():
                keep_indices=np.flatnonzero(keep)
                keep[keep_indices]=measured_full[local[keep_indices],c]
            np.add.at(selected[:,ic],local[keep],values[keep])
    else:
        raise ValueError(f'Unsupported sparse matrix encoding: {encoding}')
    return selected,sums


def load_h5ad_block(path, sample_id: Optional[str] = None, max_units: int = 128,
                    max_genes: int = 128, seed: int = 0, layer: Optional[str] = 'counts',
                    use_pi: bool = False, registry=None,
                    canonical_column: str = 'canonical_gene_id', namespace: str = 'RNA'):
    path=Path(path).resolve()
    if max_units<1 or max_genes<1:raise ValueError('max_units/max_genes must be positive')
    stat=path.stat()
    with h5py.File(path,'r') as h:
        if 'obs' not in h or 'var' not in h:raise ValueError('H5AD must contain obs and var')
        obs=h['obs'];var=h['var'];obs_names=_index(obs);gene_ids=_index(var)
        if len(set(obs_names))!=len(obs_names):raise ValueError('Observation index must be unique')
        if len(set(gene_ids))!=len(gene_ids):raise ValueError('Feature axis must be unique; retain duplicate provenance before aggregation')
        if 'sample_id' in obs:
            samples=_decode(_column(obs['sample_id']));unique=list(dict.fromkeys(samples.tolist()))
            if sample_id is None:
                if len(unique)!=1:raise ValueError('Multiple samples present; specify sample_id explicitly')
                chosen=unique[0]
            else:chosen=str(sample_id)
            candidates=np.flatnonzero(samples==chosen)
            if not len(candidates):raise ValueError(f'Unknown sample_id: {chosen}')
        else:
            if sample_id is not None:raise ValueError('sample_id requested but source has no sample_id column')
            chosen=path.stem;candidates=np.arange(len(obs_names))
        patient_vals=_decode(_column(obs['patient_id'])) if 'patient_id' in obs else np.asarray(['']*len(obs_names),dtype=object)
        # Check the entire candidate sample, not just its subsampled rows.
        # A missing/placeholder ID may not inherit another row's patient ID.
        missing_patient={'','nan','none','na','unknown','null','<na>'}
        candidate_patient=[str(patient_vals[r]).strip() for r in candidates]
        patient_set={v for v in candidate_patient if v.casefold() not in missing_patient}
        if len(patient_set)>1:raise ValueError('One sample_id maps to multiple patients; crosswalk required')
        patient=(next(iter(patient_set)) if len(patient_set)==1
                 and all(v.casefold() not in missing_patient for v in candidate_patient) else '')
        rng=np.random.default_rng(seed)
        rows=np.sort(rng.choice(candidates,size=min(max_units,len(candidates)),replace=False))
        cols=np.arange(min(max_genes,len(gene_ids)),dtype=np.int64)
        # Global IDs require an explicit pre-fitted, versioned training registry.
        # Never infer a canonical identity from symbol spelling or a local index.
        allowed_namespaces=('RNA','PROTEIN','PROBE','IMAGE_EMBEDDING')
        if namespace not in allowed_namespaces:raise ValueError('Unsupported feature namespace')
        feature_ids=np.arange(len(cols),dtype=np.int64)
        registry_metadata={'feature_index_scope':'local_smoke_only','selected_canonical_keys':None}
        if registry is not None:
            if canonical_column not in var:raise ValueError(f'Missing explicit canonical feature column: {canonical_column}')
            raw_canonical=_column(var[canonical_column])[cols]
            keys=[]
            for value in raw_canonical:
                if value is None:raise ValueError('Selected canonical feature ID is missing')
                value=value.decode('utf-8') if isinstance(value,bytes) else str(value)
                if not value or value.lower() in ('nan','none','null'):
                    raise ValueError('Selected canonical feature ID is missing')
                head=value.split(':',1)[0]
                if head in allowed_namespaces:
                    if head!=namespace:raise ValueError('Selected canonical ID namespace does not match adapter namespace')
                    keys.append(value)
                else:keys.append(namespace+':'+value)
            if len(set(keys))!=len(keys):raise ValueError('Duplicate selected canonical features must be resolved before loading')
            feature_ids=np.asarray(registry.encode(keys),dtype=np.int64)
            registry_metadata={'feature_index_scope':'frozen_train_registry','selected_canonical_keys':keys,
                'registry_reference_version':registry.reference_version,'registry_sha256':registry.sha256,
                'registry_source_scope':registry.source_scope,'registry_n_features':registry.n_features,
                'registry_validation_scope':'selected features only; mapping and training provenance are caller responsibilities'}
        source_layer='X' if layer is None else str(layer)
        if layer is None:
            if 'X' not in h:raise ValueError('Source X missing')
            node=h['X']
        else:
            if 'layers' not in h or layer not in h['layers']:raise ValueError(f'Requested layer {layer!r} absent; no silent fallback to X')
            node=h['layers'][layer]
        # Determine measurement over ALL source genes before computing library totals.
        # A false mask means not measured, not a numerical zero observation.
        measured_full=None
        if 'measured' in var:
            var_mask=np.asarray(_column(var['measured']))
            if var_mask.shape!=(len(gene_ids),) or not np.isin(var_mask,[0,1,False,True]).all():
                raise ValueError('var measured mask must contain boolean values for every source gene')
            measured_full=np.broadcast_to(var_mask.astype(bool),(len(rows),len(gene_ids))).copy()
        if 'layers' in h and 'measured_mask' in h['layers']:
            layer_mask,_=_matrix_subset(h['layers']['measured_mask'],rows,np.arange(len(gene_ids)),counts=False)
            if not np.isfinite(layer_mask).all() or not np.isin(layer_mask,[0,1]).all():
                raise ValueError('layer measured_mask must contain only boolean values')
            layer_mask=layer_mask.astype(bool)
            measured_full=layer_mask if measured_full is None else (measured_full & layer_mask)
        values,library=_matrix_subset(node,rows,cols,counts=(layer=='counts'),measured_full=measured_full)
        transform='stored_identity'
        if layer=='counts':
            scale=np.divide(1e4,library,out=np.zeros_like(library),where=library>0)
            values=np.log1p(values*scale[:,None]).astype(np.float32)
            transform='log1p_cp10k_all_source_genes'
        measured=np.ones(values.shape,dtype=bool) if measured_full is None else measured_full[:,cols].copy()
        position=None
        if 'obsm' in h and 'spatial' in h['obsm']:
            node=h['obsm']['spatial']
            if not isinstance(node,h5py.Dataset) or node.ndim!=2 or node.shape[1]!=2:
                raise ValueError('Expected dense obsm[spatial] with shape N,2; provide an explicit adapter otherwise')
            position=np.asarray(node[rows,:],dtype=np.float32)
        # Preserve every available physical parent scope: an FOV or local
        # spatial_group_id can repeat on another slide or acquisition run.
        group_fields=[k for k in ('slide_ID_numeric','Run_Tissue_name','spatial_group_id','fov') if k in obs]
        if group_fields:
            parts=[_decode(_column(obs[k]))[rows] for k in group_fields]
            # Tuple keys cannot collide when FOV/slide names contain delimiters.
            key_to_id={}; codes=[]
            for i in range(len(rows)):
                key=tuple(str(a[i]) for a in parts)
                if key not in key_to_id:key_to_id[key]=len(key_to_id)
                codes.append(key_to_id[key])
            groups=np.asarray(codes,dtype=np.int64)
        else:groups=np.zeros(len(rows),dtype=np.int64)
        pi=None;pi_valid=None;pi_types=[]
        if use_pi:
            if 'obsm' not in h or 'pi' not in h['obsm']:raise ValueError('use_pi requested but no provided pi field exists')
            pi=np.asarray(h['obsm']['pi'][rows,:],dtype=np.float32)
            if 'pi_valid' in obs:
                raw_valid=np.asarray(_column(obs['pi_valid'])[rows])
                # Strings like 'False' must not be coerced to True by numpy.
                if raw_valid.dtype.kind not in ('b','i','u') or not np.isin(raw_valid,[0,1,False,True]).all():
                    raise ValueError('pi_valid must contain actual boolean or 0/1 values, not text')
                pi_valid=raw_valid.astype(bool)
            else:pi_valid=np.ones(len(rows),dtype=bool)
            if 'uns' in h and 'pi_cell_types' in h['uns']:pi_types=_decode(_column(h['uns']['pi_cell_types'])).tolist()
            if not pi_types:pi_types=[f'source_type_{i}' for i in range(pi.shape[1])]
            if len(pi_types)!=pi.shape[1]:raise ValueError('pi cell type names do not match K')
        spotids=_decode(_column(obs['spot_id']))[rows].tolist() if 'spot_id' in obs else obs_names[rows].tolist()
        symbols=_decode(_column(var['gene_symbol']))[cols].tolist() if 'gene_symbol' in var else ['']*len(cols)
        source_input_metadata={}
        if 'uns' in h and 'input_metadata' in h['uns'] and isinstance(h['uns']['input_metadata'],h5py.Group):
            for key in ('dataset','unit','coordinate_unit','pi_source','X_transform','condition_status'):
                value=h['uns']['input_metadata'].get(key)
                if isinstance(value,h5py.Dataset) and value.shape==():
                    item=value[()]
                    if isinstance(item,bytes):item=item.decode('utf-8')
                    if isinstance(item,(str,int,float,bool)):source_input_metadata[key]=item
        metadata={
            'input_path':str(path),'source_layer':source_layer,'transform':transform,
            'selected_obs_names':obs_names[rows].tolist(),'selected_spot_ids':spotids,
            'selected_gene_ids':gene_ids[cols].tolist(),'gene_symbols':symbols,
            'sample_id':chosen,'patient_id':patient,'patient_mapping_verified':bool(patient),
            'patient_mapping_basis':'within-source sample rows only; not external clinical crosswalk',
            'source_size_bytes':stat.st_size,'source_mtime_ns':stat.st_mtime_ns,
            'pi_cell_types':pi_types,'selection_seed':int(seed),'group_fields':group_fields,
            'synthetic':False,'clinical_labels_loaded':False,'input_phase':'unknown',
            'source_input_metadata':source_input_metadata,
            'panel_mask_basis':'explicit mask if present; otherwise source feature axis (not nonzero expression)',
            'library_size_basis':'all source genes for selected observations' if layer=='counts' else 'not inferred',
            'zero_library_rows':int(np.sum(library==0)) if layer=='counts' else None,
            'scope':'bounded data read; canonical mapping and clinical provenance must be validated upstream',
        }
        metadata.update(registry_metadata)
    modality={'RNA':'rna','PROBE':'rna','PROTEIN':'protein','IMAGE_EMBEDDING':'image_embedding'}[namespace]
    block=ObservationBlock(
        x=torch.tensor(values,dtype=torch.float32),feature_ids=torch.tensor(feature_ids,dtype=torch.long),
        feature_mask=torch.tensor(measured,dtype=torch.bool),modality=modality,
        pos=torch.tensor(position,dtype=torch.float32) if position is not None else None,
        group_ids=torch.tensor(groups,dtype=torch.long),sample_id=chosen,patient_id=patient,
        pi_prior=torch.tensor(pi,dtype=torch.float32) if pi is not None else None,
        pi_valid=torch.tensor(pi_valid,dtype=torch.bool) if pi_valid is not None else None,
        pi_source=source_input_metadata.get('pi_source','source_h5ad_obsm_pi') if pi is not None else 'unavailable',
        pi_kind='provided_estimate_not_ground_truth' if pi is not None else 'unavailable',
        condition_id=-1,transition_mode='disabled',targets={},target_masks={},metadata=metadata,
    )
    return block.validate(),metadata
