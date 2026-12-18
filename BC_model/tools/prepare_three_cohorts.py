#!/data/conda/miniconda3/envs/yat_bc/bin/python
"""Prepare full TONIC cell/FOV observations; no training or forward pass."""
import csv, hashlib, io, json, random, sys, zipfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('/data/yat/BC')
BASE=ROOT/'output/three_cohort_preparation/v2'
OUT=BASE/'tonic_ready'
ZIP=ROOT/'tnbc_tonic_imaging/TONIC_Cohort.zip'
META='TONIC_Cohort/analysis_files/harmonized_metadata.csv'
CELLS='TONIC_Cohort/analysis_files/combined_cell_table_normalized_cell_labels_updated.csv'
# Explicit source channel names, not inferred cross-assay gene identity.
FEATURES=['CD11c','CD14','CD163','CD20','CD3','CD31','CD38','CD4','CD45','CD45RB','CD45RO','CD56','CD57','CD68','CD69','CD8','CK17','Calprotectin','ChyTr','Collagen1','ECAD','FAP','FOXP3','Fe','Fibronectin','GLUT1','H3K27me3','H3K9ac','HLA1','HLADR','IDO','Ki67','LAG3','PD1','PDL1','SMA','TBET','TCF1','TIM3','Vim']
KEYS=['PROTEIN:TONIC:'+s for s in FEATURES]


def split_patients(patients,seed=7):
    ids=sorted(set(patients))
    if len(ids)<7: raise ValueError('at least seven paired patients required')
    random.Random(seed).shuffle(ids)
    n=len(ids); nval=round(n*.15); ntest=round(n*.15)
    ntrain=n-nval-ntest
    if min(ntrain,nval,ntest)<1: raise ValueError('empty split')
    return {p:('train' if i<ntrain else 'validation' if i<ntrain+nval else 'test') for i,p in enumerate(ids)}


def token(prefix,value):
    return prefix+hashlib.sha256(str(value).encode()).hexdigest()[:24]


def meta_mapping(z):
    with z.open(META) as f:
        rows=list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline='')))
    m={}
    for row in rows:
        fov=row['fov'].strip(); patient=row['Patient_ID'].strip(); phase=row['Timepoint'].strip()
        if not fov or not patient or fov in m: raise ValueError('invalid or duplicate FOV metadata')
        if phase in ('baseline','on_nivo'): m[fov]=(patient,phase)
    return m


def prepare():
    if not BASE.is_dir(): raise ValueError('v2 directory must already exist')
    if OUT.exists() or OUT.is_symlink(): raise FileExistsError('refusing existing '+str(OUT))
    groups=defaultdict(list); observed_fovs=set(); total=0
    with zipfile.ZipFile(ZIP) as z:
        mapping=meta_mapping(z)
        columns=['fov','centroid-0','centroid-1']+FEATURES
        with z.open(CELLS) as raw:
            for chunk in pd.read_csv(raw,usecols=columns,chunksize=40000,low_memory=False):
                total+=len(chunk); chunk=chunk[chunk['fov'].isin(mapping)]
                for fov,part in chunk.groupby('fov',sort=False):
                    values=part[FEATURES].to_numpy(dtype=np.float32)
                    pos=part[['centroid-0','centroid-1']].to_numpy(dtype=np.float32)
                    if not np.isfinite(values).all() or not np.isfinite(pos).all():
                        raise ValueError('nonfinite source measurements; refusing imputation')
                    groups[fov].append((values,pos)); observed_fovs.add(fov)
    patient_fovs=defaultdict(lambda:defaultdict(list))
    for fov in sorted(observed_fovs):
        patient,phase=mapping[fov];patient_fovs[patient][phase].append(fov)
    pairs={p:q for p,q in patient_fovs.items() if q['baseline'] and q['on_nivo']}
    split=split_patients(pairs)
    OUT.mkdir(mode=0o700)
    payload=OUT/'payload';payload.mkdir(mode=0o700)
    from bc_model.feature_registry import FeatureRegistry
    from bc_model.schemas import ModelConfig
    from bc_model.virtual_training import _read_config
    from bc_model.virtual_data import load_virtual_manifest
    from bc_model.virtual_validation import read_validation_config
    registry=FeatureRegistry.from_training_keys(KEYS,'TONIC-source-channel-panel-v1')
    registry.save(OUT/'registry.json')
    cfg={'n_features':registry.n_features,'feature_registry_sha256':registry.sha256,
         'n_cell_types':2,'n_phenotypes':2,'d_model':16,'n_regions':2,
         'n_layers_base':1,'n_layers_transition':1,'n_conditions':1,
         'n_programs':2,'n_spatial_stats':2,'n_distribution_points':4,
         'u_dim':2,'k_neighbors':1,'dropout':0.0}
    (OUT/'model.json').write_text(json.dumps(cfg,indent=2))
    records=[]; counts=Counter(); ncell=Counter()
    for patient in sorted(pairs):
        p=token('tonic-p-',patient); postfovs=pairs[patient]['on_nivo']
        postx=[]; postpos=[]; postgroup=[]
        for group_id,fov in enumerate(postfovs):
            x=np.concatenate([a for a,b in groups[fov]]);pos=np.concatenate([b for a,b in groups[fov]])
            postx.append(x);postpos.append(pos);postgroup.append(np.full(len(x),group_id,dtype=np.int64))
        px=np.concatenate(postx); pp=np.concatenate(postpos); pg=np.concatenate(postgroup)
        if len(px)>100000 or px.size>16000000: raise ValueError('followup exceeds loader bounds; no truncation')
        postname=p+'-post.npz'
        np.savez_compressed(payload/postname,x=px,feature_keys=np.array(KEYS),feature_mask=np.ones(len(KEYS),dtype=bool),pos=pp,group_ids=pg)
        ncell['followup']+=len(px)
        for fov in pairs[patient]['baseline']:
            x=np.concatenate([a for a,b in groups[fov]]); pos=np.concatenate([b for a,b in groups[fov]])
            if len(x)>100000 or x.size>16000000: raise ValueError('baseline exceeds loader bounds; no truncation')
            sid=token('tonic-fov-',fov);filename=sid+'.npz'
            np.savez_compressed(payload/filename,x=x,feature_keys=np.array(KEYS),feature_mask=np.ones(len(KEYS),dtype=bool),pos=pos)
            records.append({'dataset_id':'tonic','patient_id':p,'sample_id':sid,'split':split[patient],
              'endpoint_id':0,'transition_mode':'cohort','condition_id':-1,'response':None,
              'baseline':{'path':'payload/'+filename,'input_phase':'baseline','unit':'cell','modality':'protein'},
              'post':{'path':'payload/'+postname,'input_phase':'post','unit':'cell','sample_id':sid+'-post',
                      'physical_group_correspondence_declared':False,'paired_unit_correspondence_declared':False}})
            ncell['baseline']+=len(x); counts[split[patient]]+=1
    manifest={'records':records}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    validation={'groups':[{'dataset':'tonic','task':'expression_mean','weight':1}],
                'min_patients':1,'baseline_min':1e-12,'patience':3,'min_delta':0.0}
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2))
    cfgobj,_=_read_config(OUT/'model.json',registry)
    read_validation_config(OUT/'validation.json')
    loaded={}
    for phase in ('train','validation','test'):
        data=load_virtual_manifest(OUT/'manifest.json',registry,cfgobj,split=phase,for_training=(phase=='train'))
        loaded[phase]=len(data)
    status={'enabled':['tonic'],'disabled':{'hcc':'H5AD obs spot IDs match but region ambiguity and pairing not resolved','hnscc':'DCC to AOI/clinical linkage unresolved'},
      'formal_three_cohort_main_experiment':False,'training_performed':False,'forward_performed':False,
      'supervision':'baseline to on_nivo expression mean/variance; no paired cell, physical ROI, clinical response or survival',
      'split':{'policy':'patient_level_unstratified','seed':7,'patient_counts':dict(Counter(split.values())),'block_counts':dict(counts)},
      'cell_rows_source':total,'paired_patients':len(pairs),'selected_cell_rows':dict(ncell),'validated_split_records':loaded,
      'hcc_h5ad_obs_rows':104418,'hcc_spot_rows_matched':54133,
      'notice':'Research-only preparatory package; patient identity and biological pairing require independent audit.'}
    (OUT/'status.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status))

if __name__=='__main__':prepare()
