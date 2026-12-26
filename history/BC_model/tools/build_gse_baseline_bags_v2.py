#!/usr/bin/env python3
"""Build bounded, nonspatial GSE baseline/TCR-linked bags; no raw labels or training."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import uuid
import h5py
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bc_model.data.h5ad import _index, _column
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ObservationBlock
from bc_model.patient_input_v2 import PatientBlockInput, build_patient_bags, validate_split_isolation
from bc_model.task_protocol import RESPONSE
SOURCE_ID='TNBC_GSE246613'
ROOT=Path('/data/yat/BC')
SOURCE=ROOT/'tnbc_singlecell_tcr_spacial/GSE246613_cell_typist_annotated_cnv.h5ad'
TCR=ROOT/'tnbc_singlecell_tcr_spacial/GSE246613_TCRtable_annotation_expansion_detection.csv.gz'
CONTRACT_DIR=ROOT/'output/gse246613_contract_20261213'
ROSTER=ROOT/'output/data_preparation_20261209/gse_c_experiment_plan_v1/protected_test_roster.json'
OUTPUT=ROOT/'output/gse_baseline_bags_v2_20261216'
SEED=20261216
IDENTITY_COLS=('cohort','patient_treatment','treatment')
TCR_COLS=('index','Patient_Number','cohort','patient_treatment','treatment')

def require(ok,message):
    if not ok: raise ValueError(message)

def sha(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): d.update(chunk)
    return d.hexdigest()

def digest_json(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def stat(path):
    s=Path(path).stat()
    return dict(path=str(Path(path).resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev)

def put_json(path,data):
    with Path(path).open('x',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def put_npz(path,**data):
    with Path(path).open('xb') as f: np.savez_compressed(f,**data)

def reserve_output(path):
    base=Path(path)
    while True:
        try: Path(path).mkdir(exist_ok=False);return Path(path)
        except FileExistsError: path=Path(str(base)+'__'+uuid.uuid4().hex[:12])

def check_contract(records,split_rows,mapping_rows,protected):
    for rows in (records,split_rows,mapping_rows):
        require(len(rows)==22 and len({r['record_id'] for r in rows})==22,'duplicate/missing record IDs')
        require(len({r['patient_key'] for r in rows})==22,'duplicate/missing patient IDs')
    split={r['record_id']:r for r in split_rows}; mapping={r['record_id']:r for r in mapping_rows}
    require(set(split)==set(mapping)=={r['record_id'] for r in records},'contract record mismatch')
    require(isinstance(protected,list) and all(set(r)=={'patient_key','record_id','partition','status'} and all(isinstance(v,str) for v in r.values()) for r in protected),'protected roster must contain identity/status only')
    require(not {r['patient_key'] for r in protected}&{r['patient_key'] for r in records},'protected patient overlap')
    require(not {r['record_id'] for r in protected}&{r['record_id'] for r in records},'protected record overlap')
    require(Counter(r['partition'] for r in records)=={'train':18,'validation':4},'18/4 split changed or forbidden split')
    for r in records:
        require(all(r[k]==split[r['record_id']][k] for k in ('record_id','patient_key','isolation_key','partition')),'split mismatch')
        m=mapping[r['record_id']]
        require(m['patient_key']==r['patient_key'] and m['unit_prefix_verified'] is True and m['public_sample_title']==r['unit_prefix'] and m['treatment']=='Baseline' and r['baseline_verified'] is True and r['public_sample_treatment']==['Baseline'] and m['gsm_accession'].startswith('GSM'),'GSM baseline mapping mismatch')
    require(len({r['unit_prefix'] for r in records})==22,'duplicate sample prefixes')
    return mapping

def exact_feature_columns(names,symbols):
    require(len(set(names))==len(names),'source feature duplicate')
    require(len(set(symbols))==len(symbols),'selected feature duplicate')
    lookup={name:i for i,name in enumerate(names)}
    require(all(s in lookup for s in symbols),'missing exact source feature')
    return np.asarray([lookup[s] for s in symbols],dtype=np.int64)

def select_identity(ids,columns,record,tcr):
    require(len(set(ids))==len(ids),'duplicate source cell ID')
    patient=record['patient_key'].split('::',1)[1];sample=record['record_id'].split('::',1)[1]
    candidates=[i for i,uid in enumerate(ids) if uid.startswith(record['unit_prefix']+'_')]
    accepted=[];quarantine=[]
    for i in candidates:
        values=tuple(str(columns[k][i]) for k in IDENTITY_COLS);reason=None
        if any(not v or v.lower() in ('nan','unknown','none','na') for v in values): reason='missing_source_identity'
        elif values!=(patient,sample,'Base'): reason='source_identity_or_phase_conflict'
        elif ids[i] not in tcr: reason='no_exact_TCR_identity_join'
        elif tcr[ids[i]]!=(patient,patient,sample,'Base'): reason='TCR_identity_or_phase_conflict'
        if reason: quarantine.append({'row_index':i,'unit_id':ids[i],'reason':reason})
        else: accepted.append(i)
    return accepted,quarantine,len(candidates)

def ranked_rows(rows,ids,record,seed=SEED):
    # Exact v2 JSON fields/encoding. Full identity pool sorted BEFORE expression IO.
    def key(i):
        fields=[seed,record['patient_key'],record['isolation_key'],SOURCE_ID,record['record_id'],str(ids[i])]
        return hashlib.sha256(json.dumps(fields,ensure_ascii=False).encode()).digest(),str(ids[i])
    return sorted(rows,key=key)[:512]

def csr_subset(node,rows,cols,audit):
    require(isinstance(node,h5py.Group) and node.attrs.get('encoding-type')=='csr_matrix','only explicit CSR supported')
    shape=tuple(map(int,node.attrs['shape']))
    require(len(rows)<=512 and len(cols)<=54,'bounded payload limit exceeded')
    require(len(set(rows))==len(rows) and all(0<=r<shape[0] for r in rows),'invalid selected rows')
    result=np.zeros((len(rows),len(cols)),dtype=node['data'].dtype);lookup={int(c):j for j,c in enumerate(cols)}
    for j,row in enumerate(rows):
        lo,hi=map(int,node['indptr'][int(row):int(row)+2]);ix=node['indices'][lo:hi]
        require(len(set(ix.tolist()))==len(ix),'duplicate CSR feature coordinates')
        require(np.all((ix>=0)&(ix<shape[1])),'invalid CSR columns')
        vals=node['data'][lo:hi]  # One selected sparse row only; never full data[:].
        for src,value in zip(ix,vals):
            if int(src) in lookup: result[j,lookup[int(src)]]=value
        audit.append({'row_index':int(row),'start':lo,'end':hi})
    return result

def make_item(record,ids,values,mask,registry,keys,rows):
    b=ObservationBlock(x=torch.from_numpy(values.copy()),feature_ids=torch.tensor(registry.encode(keys)),feature_mask=torch.from_numpy(mask.copy()),sample_id=record['record_id'],patient_id=record['patient_key'],metadata={'input_phase':'baseline','spatial_unit':'cell'})
    n=len(ids)
    return PatientBlockInput(b,SOURCE_ID,str(SOURCE),'sourceX_scale_unknown_preserved',record['patient_key'],'baseline','baseline',record['partition'],record['isolation_key'],'cell',tuple(ids),(record['patient_key'],)*n,('baseline',)*n,(SOURCE_ID,)*n,row_metadata={'source_row_index':list(map(int,rows))})

def run(output=OUTPUT,seed=SEED):
    paths=[CONTRACT_DIR/x for x in ('development_input_contract_v1.json','development_split_index_v1.json','development_public_sample_mapping_v1.json')]
    contract,split,mapping=[json.loads(p.read_text()) for p in paths];protected=json.loads(ROSTER.read_text())
    records=contract['records'];mappings=check_contract(records,split['records'],mapping['rows'],protected)
    source_before,tcr_before=stat(SOURCE),stat(TCR)
    # Gzip physically decompresses mixed bytes; only identity columns are projected.
    td=pd.read_csv(TCR,usecols=list(TCR_COLS),dtype=str,keep_default_na=False)
    require(not td['index'].duplicated().any(),'duplicate exact TCR cell ID')
    tcr={row[0]:tuple(row[1:]) for row in td[list(TCR_COLS)].itertuples(index=False,name=None)}
    tcr_hash=digest_json(sorted(tcr.items()));del td
    train=next(r for r in records if r['partition']=='train')
    require(sha(train['path'])==train['file_sha256'],'old train hash mismatch')
    with np.load(train['path'],allow_pickle=False) as z: keys=z['feature_keys'].tolist();source_keys=z['source_feature_keys'].tolist()
    require(len(keys)==54 and len(set(keys))==54,'fixed 54 feature axis required')
    prefix='RNA:'+SOURCE_ID+':'
    require(all(k.startswith(prefix) for k in source_keys),'unknown source namespace')
    symbols=[k[len(prefix):] for k in source_keys]
    require(keys==['RNA:JOINT_SYMBOL_V1:'+s for s in symbols],'frozen source/key mapping differs')
    registry=FeatureRegistry.from_training_keys(keys,'gse-baseline-v2-frozen-54-from-old-train-20261216')
    old={}
    for r in records:
        require(sha(r['path'])==r['file_sha256'],'old development block hash mismatch')
        with np.load(r['path'],allow_pickle=False) as z:
            require(z['feature_keys'].tolist()==keys and z['source_feature_keys'].tolist()==source_keys,'old axis mismatch')
            require(z['feature_mask'].dtype==np.bool_ and z['feature_mask'].shape==(54,),'unsupported old feature mask')
            old[r['record_id']]={'ids':z['unit_ids'].tolist(),'mask':z['feature_mask'].copy()}
    out=reserve_output(output);(out/'patients').mkdir();(out/'bags').mkdir();registry.save(out/'feature_registry.json')
    put_json(out/'frozen_development_labels.json',{'source':str(paths[0]),'sha256':sha(paths[0]),'endpoint':contract['endpoint'],'endpoint_notice':contract['endpoint_notice'],'records':[{k:r[k] for k in ('patient_key','record_id','partition','source_R_NR','response','label_status')} for r in records]})
    put_json(out/'development_split_index.json',split)
    manifest=[];coverage=[];all_items=[];all_selected=set();audits=[];indices={};identity_hash=hashlib.sha256()
    with h5py.File(SOURCE,'r') as h:
        require(h['X'].attrs.get('encoding-type')=='csr_matrix','source must be CSR')
        ids=_index(h['obs']).tolist();require(len(set(ids))==len(ids),'duplicate source cell ID')
        cols={k:_column(h['obs'][k]) for k in IDENTITY_COLS}
        for i,uid in enumerate(ids): identity_hash.update((json.dumps([uid]+[str(cols[k][i]) for k in IDENTITY_COLS],ensure_ascii=False)+'\n').encode())
        names=_index(h['var']).tolist();fi=exact_feature_columns(names,symbols)
        require(tuple(h['X'].attrs['shape'])==(len(ids),len(names)),'matrix axes mismatch')
        put_json(out/'feature_mapping.json',{'keys':keys,'source_keys':source_keys,'source_symbols':symbols,'source_var_indices':fi.tolist(),'source_var_index_sha256':digest_json(names),'training_anchor':train['record_id'],'training_anchor_sha256':train['file_sha256'],'registry_sha256':registry.sha256,'no_validation_feature_selection':True})
        # All 22 identity indices are completed before ANY X payload read.
        for r in records:
            allowed,quarantine,count=select_identity(ids,cols,r,tcr);require(allowed,'no authorized baseline cells')
            selected=ranked_rows(allowed,ids,r,seed);old_ids=old[r['record_id']]['ids']
            require(len(set(old_ids))==len(old_ids) and set(old_ids)<={ids[i] for i in allowed},'old IDs not covered by authorized index')
            require(not all_selected.intersection(selected),'cross-patient duplicate row');all_selected.update(selected)
            indices[r['record_id']]=(allowed,selected)
            pid=r['patient_key'].split('::')[1]
            put_json(out/'patients'/f'{pid}_index.json',{'patient_key':r['patient_key'],'record_id':r['record_id'],'partition':r['partition'],'gsm':mappings[r['record_id']],'source_stat':source_before,'available_baseline_cells':len(allowed),'prefix_rows':count,'all_available_baseline_rows':[{'row_index':i,'unit_id':ids[i]} for i in allowed],'selected_rows':[{'row_index':i,'unit_id':ids[i]} for i in selected],'quarantine':quarantine})
        preflight={'status':'identity_preflight_passed','all_patients_indexed_before_X':True,'patients':22,'split_counts':dict(Counter(r['partition'] for r in records)),'available_baseline_cells':sum(len(v[0]) for v in indices.values()),'selected_cells':len(all_selected),'source_shape':list(map(int,h['X'].attrs['shape'])),'source_stat':source_before,'obs_columns_read':['index',*IDENTITY_COLS],'TCR_columns_read':list(TCR_COLS),'source_identity_sha256':identity_hash.hexdigest(),'TCR_identity_projection_sha256':tcr_hash,'source_full_file_sha256':None,'source_full_file_hash_policy':'not computed: do not read unselected/protected expression or labels','shared_container_note':'HDF5 global identity columns used only for exclusion; gzip physically decompresses mixed CSV bytes but only five identity columns are logically projected. No raw clinical column materialized or used.','contract_sha256':{str(p):sha(p) for p in paths},'roster_sha256':sha(ROSTER),'protection_check':{'patient_overlap':0,'record_overlap':0,'roster_records':len(protected),'protected_isolation_key_check':'not independently available in roster; development isolation matches frozen split'},'selection':'verified GSM prefix+source cohort/patient_treatment/Base+exact TCR ID and Patient_Number/cohort/patient_treatment/Base','unmatched_policy':'all other rows excluded; no X or labels accessed','seed':seed,'bag_size':128,'max_bags':4,'celltype_stratification':False}
        preflight['X_read_semantics']='Logical CSR spans for selected rows only; each span includes all nonzero source genes, reduced in memory to 54. HDF5 may physically read containing chunks; no physical no-adjacent-byte claim.'
        preflight['mask_semantics']='Frozen per-feature mask broadcast per selected cell, intersected with source measured masks only if present; not inferred missingness.'
        preflight['source_measurement_masks_present']={'var_measured':'measured' in h['var'],'layer_measured_mask':'measured_mask' in h['layers']}
        from types import SimpleNamespace
        validate_split_isolation([SimpleNamespace(patient_id=r['patient_key'],split=r['partition'],isolation_key=r['isolation_key']) for r in records])
        put_json(out/'preflight.json',preflight)
        print(json.dumps({'output':str(out),'preflight':preflight['available_baseline_cells'],'selected':len(all_selected)}),flush=True)
        for r in records:
            allowed,selected=indices[r['record_id']];values=csr_subset(h['X'],selected,fi,audits)
            require(values.dtype in (np.dtype('float32'),np.dtype('float64')),'source floating dtype must be preserved')
            mask=np.broadcast_to(old[r['record_id']]['mask'],values.shape).copy()
            if 'measured' in h['var']:
                vm=np.asarray(_column(h['var']['measured']));require(np.isin(vm,[0,1]).all(),'invalid var mask');mask&=vm[fi].astype(bool)[None,:]
            if 'measured_mask' in h['layers']:
                ma=csr_subset(h['layers/measured_mask'],selected,fi,[]);require(np.isin(ma,[0,1]).all(),'invalid layer mask');mask&=ma.astype(bool)
            require(np.isfinite(values).all(),'nonfinite source value; no imputation permitted');require(mask.any(axis=1).all(),'entirely unmeasured row')
            selected_ids=[ids[i] for i in selected];item=make_item(r,selected_ids,values,mask,registry,keys,selected);all_items.append(item)
            result=build_patient_bags([item],registry,bag_size=128,n_bags=4,seed=seed,task=RESPONSE)
            require([uid for b in result.bags for uid in b.metadata['patient_input_v2']['unit_ids']]==selected_ids,'v2 preselection mismatch')
            patient_bags=[]
            for j,b in enumerate(result.bags):
                meta=b.metadata['patient_input_v2'];relative='bags/'+r['patient_key'].split('::')[1]+f'_bag{j:02d}.npz'
                a=b.x.numpy();bm=b.expanded_feature_mask.numpy();source_rows=np.asarray(meta['row_metadata']['source_row_index'],dtype=np.int64)
                put_npz(out/relative,x=a,feature_mask=bm,feature_keys=np.asarray(keys),feature_ids=b.feature_ids.numpy(),source_feature_keys=np.asarray(source_keys),source_var_indices=fi,unit_ids=np.asarray(meta['unit_ids']),source_row_indices=source_rows)
                entry={'path':relative,'sha256':sha(out/relative),'sample_id':b.sample_id,'patient_key':r['patient_key'],'partition':r['partition'],'isolation_key':r['isolation_key'],'original_record_id':r['record_id'],'bag_index':j,'n_cells':len(a),'n_features':54,'x_dtype':str(a.dtype),'selected_values_sha256':hashlib.sha256(a.tobytes(order='C')).hexdigest(),'mask_sha256':hashlib.sha256(bm.tobytes(order='C')).hexdigest(),'unit_ids':meta['unit_ids'],'source_row_indices':source_rows.tolist(),'input_phase':'baseline','transform':'sourceX_scale_unknown_preserved','spatial':False,'availability':result.availability,'patient_input_v2':b.metadata}
                manifest.append(entry);patient_bags.append(entry)
                with np.load(out/relative,allow_pickle=False) as check: require(np.array_equal(check['x'],a) and np.array_equal(check['feature_mask'],bm),'NPZ roundtrip mismatch')
                require(not b.targets and not b.target_masks and b.pos is None,'unexpected targets/spatial payload')
            pid=r['patient_key'].split('::')[1];put_json(out/'patients'/f'{pid}_bags.json',patient_bags)
            old_ids=set(old[r['record_id']]['ids']);new_ids=set(selected_ids);overlap=old_ids&new_ids
            # Only old frozen development payload is opened; no extra raw X reads.
            with np.load(r['path'],allow_pickle=False) as z:
                old_lookup={str(uid):i for i,uid in enumerate(z['unit_ids'])};new_lookup={uid:i for i,uid in enumerate(selected_ids)}
                diffs=[float(np.max(np.abs(values[new_lookup[uid]].astype(np.float64)-z['x'][old_lookup[uid]].astype(np.float64)))) for uid in sorted(overlap)]
                same=all(np.allclose(values[new_lookup[uid]],z['x'][old_lookup[uid]],rtol=1e-6,atol=1e-7) for uid in overlap)
            require(same,'same-cell old/new values differ; investigate transformation before acceptance')
            coverage.append({'patient_key':r['patient_key'],'partition':r['partition'],'available_baseline_cells':len(allowed),'selected_cells':len(selected),'num_bags':len(result.bags),'bag_sizes':[b.n_obs for b in result.bags],'old_cells':len(old_ids),'overlap':len(overlap),'new_only_cells':len(new_ids-old_ids),'old_only_cells':len(old_ids-new_ids),'old_in_available_count':len(old_ids),'old_in_available_fraction':1.0,'old_selected_overlap_fraction':len(overlap)/len(old_ids),'selected_available_fraction':len(selected)/len(allowed),'old_new_values_allclose':same,'old_new_values_max_abs_difference':max(diffs,default=0.0)})
        validate_split_isolation(all_items)
    require(stat(SOURCE)==source_before and stat(TCR)==tcr_before,'source changed during run')
    require(len(audits)==len(all_selected) and {a['row_index'] for a in audits}==all_selected,'CSR access audit mismatch')
    put_json(out/'csr_read_audit.json',{'X_selected_row_spans':audits,'no_unselected_X_reads':True})
    put_json(out/'coverage.json',coverage)
    put_json(out/'manifest.json',{'status':'passed','scope':'sampled nonspatial baseline TCR-identity-linked RNA cell bags','registry':'feature_registry.json','registry_sha256':registry.sha256,'bags':manifest})
    summary={'status':'passed','output':str(out),'patients':22,'split_counts':dict(Counter(r['partition'] for r in records)),'available_baseline_cells':sum(v['available_baseline_cells'] for v in coverage),'selected_cells':sum(v['selected_cells'] for v in coverage),'bags':len(manifest),'old_cells':sum(v['old_cells'] for v in coverage),'old_new_overlap':sum(v['overlap'] for v in coverage),'new_only_cells':sum(v['new_only_cells'] for v in coverage),'source_stat_unchanged':True,'raw_clinical_columns_read':[],'protected_expression_rows_read':0,'normalization_fit':False,'celltype_stratification':False,'training_started':False,'split_isolation_api_passed':True,'v2_sampling_identity_equal':True,'npz_roundtrip_passed':True,'old_new_overlap_values_allclose':True,'limitations':['TCR-matchable subset, potentially biased toward immune/specific cells; not all tumor/stromal cells','Missing identities/conflicts/nonmatching rows quarantined','Source X scale unknown and unchanged; no log, normalization or fit','No celltype stratification, coordinates, spatial/LR/typed-cell claims','Equal-bag pooling gives short bags equal weight; no unbiased estimator claimed','Frozen R/NR source proxy labels only, not strict pCR; no raw clinical columns read','API construction/validation only, no model forward or training']}
    put_json(out/'acceptance.json',summary)
    put_json(out/'source_metadata.json',{'source_stat_before':source_before,'source_stat_after':stat(SOURCE),'TCR_stat_before':tcr_before,'TCR_stat_after':stat(TCR),'hash_policy':preflight,'builder_sha256':sha(__file__),'patient_input_v2_sha256':sha(Path(__file__).resolve().parents[1]/'src/bc_model/patient_input_v2.py')})
    with (out/'README.md').open('x') as f: f.write('# Sampled nonspatial GSE baseline bags v2 — no training\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    put_json(out/'artifact_hashes.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT);parser.add_argument('--seed',type=int,default=SEED)
    args=parser.parse_args();run(args.output,args.seed)
