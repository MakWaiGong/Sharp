"""Synthetic safety tests only; never open real GSE payloads."""
import importlib.util
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
import h5py

spec=importlib.util.spec_from_file_location('gse_builder',Path(__file__).parents[1]/'tools/build_gse_baseline_bags_v2.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
R={'patient_key':'TNBC_GSE246613::Patient01','record_id':'TNBC_GSE246613::Patient01_Base','isolation_key':'TNBC_GSE246613::Patient01','partition':'train','unit_prefix':'h01A_P'}

def fixture(n=5):
    ids=[f'h01A_P_cell{i}' for i in range(n)]
    cols={'cohort':['Patient01']*n,'patient_treatment':['Patient01_Base']*n,'treatment':['Base']*n}
    tcr={uid:('Patient01','Patient01','Patient01_Base','Base') for uid in ids}
    return ids,cols,tcr

def item(n=5):
    ids,_,_=fixture(n);reg=b.FeatureRegistry.from_training_keys(['RNA:g1','RNA:g2'],'synthetic')
    v=np.arange(n*2,dtype=np.float32).reshape(n,2);mask=np.ones_like(v,dtype=bool);mask[0,1]=False
    return b.make_item(R,ids,v,mask,reg,['RNA:g1','RNA:g2'],range(n)),reg

def test_exact_identity_excludes_phase_missing_and_tcr_conflicts():
    ids,c,t=fixture(6);c['treatment'][1]='Post';c['patient_treatment'][2]='';t.pop(ids[3]);t[ids[4]]=('Other','Other','Other_Base','Base');ids[5]='h01A_Pextra_cell5'
    rows,q,count=b.select_identity(ids,c,R,t)
    assert rows==[0] and count==5
    assert {r['reason'] for r in q}=={'source_identity_or_phase_conflict','missing_source_identity','no_exact_TCR_identity_join','TCR_identity_or_phase_conflict'}

def test_duplicate_source_cell_rejected():
    ids,c,t=fixture();ids[1]=ids[0]
    with pytest.raises(ValueError,match='duplicate source cell'):b.select_identity(ids,c,R,t)

def test_source_feature_duplicate_and_missing_rejected():
    with pytest.raises(ValueError,match='source feature duplicate'):b.exact_feature_columns(['A','A'],['A'])
    with pytest.raises(ValueError,match='missing exact'):b.exact_feature_columns(['A'],['B'])
    assert b.exact_feature_columns(['B','A'],['A','B']).tolist()==[1,0]

@pytest.mark.parametrize('split',['test','hold','protected'])
def test_forbidden_split_rejected(split):
    x,reg=item();x=replace(x,split=split)
    with pytest.raises(ValueError,match='split|test/hold'):b.build_patient_bags([x],reg,bag_size=128,n_bags=4,task=b.RESPONSE)

def test_phase_conflict_rejected_by_api():
    x,reg=item();x=replace(x,input_phase='post')
    with pytest.raises(ValueError,match='input_phase'):b.build_patient_bags([x],reg,bag_size=128,n_bags=4,task=b.RESPONSE)

def test_short_bags_and_mask_without_duplication():
    x,reg=item(205);out=b.build_patient_bags([x],reg,bag_size=128,n_bags=4,seed=7,task=b.RESPONSE)
    ids=[u for v in out.bags for u in v.metadata['patient_input_v2']['unit_ids']]
    assert [v.n_obs for v in out.bags]==[128,77] and len(ids)==len(set(ids))==205
    for bag in out.bags:
        for j,u in enumerate(bag.metadata['patient_input_v2']['unit_ids']):
            orig=x.unit_ids.index(u)
            assert np.array_equal(bag.x[j].numpy(),x.block.x[orig].numpy())
            assert np.array_equal(bag.expanded_feature_mask[j].numpy(),x.block.expanded_feature_mask[orig].numpy())
        assert not bag.targets and not bag.target_masks

def test_preselection_stable_and_exactly_matches_v2():
    x,reg=item(600);ids=list(x.unit_ids)
    order=b.ranked_rows(list(range(600)),ids,R,9)
    out=b.build_patient_bags([x],reg,bag_size=128,n_bags=4,seed=9,task=b.RESPONSE)
    assert [ids[i] for i in order]==[u for bag in out.bags for u in bag.metadata['patient_input_v2']['unit_ids']]
    assert order==b.ranked_rows(list(reversed(range(600))),ids,R,9)

def test_split_isolation_cross_partition_rejected():
    x,reg=item()
    with pytest.raises(ValueError,match='overlap'):b.validate_split_isolation([x,replace(x,split='validation')])

def test_csr_only_selected_rows_and_exact_dtype(tmp_path):
    p=tmp_path/'s.h5'
    with h5py.File(p,'x') as f:
        x=f.create_group('X');x.attrs['encoding-type']='csr_matrix';x.attrs['shape']=(3,3)
        x.create_dataset('indptr',data=[0,1,3,4]);x.create_dataset('indices',data=[0,0,2,1]);x.create_dataset('data',data=np.array([999,2,4,888],dtype=np.float64))
    with h5py.File(p,'r') as f:
        audit=[];v=b.csr_subset(f['X'],[1],np.array([2,0]),audit)
    assert v.dtype==np.float64 and v.tolist()==[[4.,2.]] and audit==[{'row_index':1,'start':1,'end':3}]

def synthetic_contract():
    records=[];mapping=[]
    for i in range(22):
        patient=f'TNBC_GSE246613::P{i}'
        r={'record_id':patient+'_Base','patient_key':patient,'isolation_key':patient,'partition':'train' if i<18 else 'validation','unit_prefix':f'h{i}A_P','baseline_verified':True,'public_sample_treatment':['Baseline']}
        records.append(r)
        mapping.append({'record_id':r['record_id'],'patient_key':patient,'unit_prefix_verified':True,'public_sample_title':r['unit_prefix'],'treatment':'Baseline','gsm_accession':f'GSM{i}'})
    return records,mapping

def test_protected_roster_overlap_rejected_before_payload():
    records,mapping=synthetic_contract()
    roster=[{'patient_key':records[0]['patient_key'],'record_id':records[0]['record_id'],'partition':'test','status':'protected'}]
    with pytest.raises(ValueError,match='protected patient overlap'):b.check_contract(records,records,mapping,roster)

def test_contract_forbidden_split_rejected():
    records,mapping=synthetic_contract();records[0]['partition']='test'
    with pytest.raises(ValueError,match='forbidden split'):b.check_contract(records,records,mapping,[])

def test_exclusive_output_never_overwrites(tmp_path):
    p=tmp_path/'a.json';b.put_json(p,{'x':1})
    with pytest.raises(FileExistsError):b.put_json(p,{'x':2})
    a=b.reserve_output(tmp_path/'out');c=b.reserve_output(tmp_path/'out');assert a!=c
