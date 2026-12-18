#!/usr/bin/env python3
"""Hospital development-only C pilot. Private data stay on host; no public dataset IO."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, io, json, os, random, sys, time
from pathlib import Path
from dataclasses import replace
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.patient_input_v2 import PatientBlockInput, build_patient_bags, validate_split_isolation
from bc_model.joint_model import JointBCModel
ROOT=Path('/data/yat/BC')
SOURCE=ROOT/'TNBC_hospital_40/YKKY0441_20250127_27_01_2025_14_32_44_600/flatFiles/YKKY0441_20250118'
META=SOURCE/'YKKY0441_20250118_metadata_file.csv.gz'
EXPR=SOURCE/'YKKY0441_20250118_exprMat_file.csv.gz'
MAP=ROOT/'output/hospital_tma_mapping_20261208'
REG=ROOT/'output/gse_baseline_bags_v2_20261216/feature_registry.json'
OUT=ROOT/'output/hospital_c_morphology_pilot_20261216'
MORPH=['Area','AspectRatio','Circularity','Eccentricity','Solidity']
EXPECTED={'sample_mapping.csv':'754f581cf272a95f0c95b3a0bc4679d77bc9b08839a65147da5215e165122bf2','fov_mapping.csv':'d53d472af8e339224cc1b9bc83aba535a20dbdab35b9aa3612091bb99ef1848a'}
ENDPOINT='hospital_reported_pCR'
PLAN={'version':1,'dataset_role':'development','endpoint':ENDPOINT,'endpoint_source':'hospital user explanation; ypT0/is ypN0 not independently verified','seed':0,'folds':3,'split':'StratifiedKFold(shuffle=True, random_state=0), patients sorted by pseudonym','max_cells':512,'bag_size':128,'max_bags':4,'minimum_exact_genes':27,'registry_features':54,'morphology':MORPH,'morphology_aggregation':'mean of selected cells; log1p Area only before mean','RNA_transform':'log1p nonnegative counts; train-fold cell scaler for BC; patient mean plus train-fold patient scaler for logistic','optimizer':'Adam','learning_rate':0.001,'weight_decay':0.0,'optimizer_steps':25,'batch':'full training patients; loss mean per patient; one optimizer step per full batch','C_head':[21,8,1],'RNA_latent':16,'RNA_only_morphology_channels':'five exact zeros after scaling','threshold':0.5,'models':['train_fraction','RNA_mean_L2_C0.1','BC_RNA_only','BC_RNA_morphology'],'device':'cpu','dropout':0.0,'no_best_selection':True,'no_public_protected_access':True,'raw_image_branch':'not tested','initialization':'random JointBCModel shared seed reset per fit, no pretrained checkpoint','unknown_gene_values':'NaN on disk plus false mask; only explicitly masked transport placeholders become zero','selection':'stable sha256 [0, raw patient, raw sample, fov, cell_ID], no replacement; no expression/QC/labels involved'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def put(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def load(p):return json.loads(Path(p).read_text())
def private_dir(p):p.mkdir(mode=0o700,parents=True,exist_ok=False)
def pseudo(kind,value):return kind+'_'+hashlib.sha256(('hospital-development-v1:'+str(value)).encode()).hexdigest()[:16]
def header(path):
    with gzip.open(path,'rt') as f:return next(csv.reader(f))
def seed_all():
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def parameter_hash(m):
    h=hashlib.sha256()
    for n,p in m.named_parameters():h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class FilteredCSV(io.TextIOBase):
    """Filter raw lines BEFORE pandas numeric parsing. Numeric ID prefix only."""
    def __init__(self,path,fovs,selected=None):
        self.f=gzip.open(path,'rt',newline='');self.buffer=self.f.readline();self.fovs=set(map(str,fovs));self.selected=selected
        h=next(csv.reader([self.buffer]));require(h[0]=='fov','fov must be first CSV column')
        if selected is not None:require(h[:2]==['fov','cell_ID'],'expression IDs must be first columns')
        self.raw_rows=0;self.passed=0;self.done=False
    def readable(self):return True
    def read(self,size=-1):
        while not self.done and (size<0 or len(self.buffer)<size):
            line=self.f.readline()
            if not line:self.done=True;self.f.close();break
            self.raw_rows+=1
            prefix=line.split(',',2);fov=prefix[0]
            require(fov.isdigit(),'CSV fov must be unquoted decimal ID')
            if fov not in self.fovs:continue
            if self.selected is not None:
                require(len(prefix)==3 and prefix[1].isdigit(),'CSV cell_ID must be unquoted decimal ID')
                if (fov,prefix[1]) not in self.selected:continue
            self.passed+=1;self.buffer+=line
        if size<0:out,self.buffer=self.buffer,''
        else:out,self.buffer=self.buffer[:size],self.buffer[size:]
        return out
    def close(self):
        if not self.f.closed:self.f.close()
        super().close()

def ranked(frame):
    keys=[hashlib.sha256(json.dumps([0,str(r.patient_code),str(r.sample_name),str(r.fov),str(r.cell_ID)],ensure_ascii=False).encode()).hexdigest() for r in frame.itertuples()]
    return frame.assign(_rank=keys).sort_values(['_rank','fov','cell_ID']).iloc[:512].copy()

def verify_audit(receipt):
    a=load(receipt)
    required=['xlsx_35_source_rows_match_mapping','original_metadata_fov_set_equals_1_to_200','every_fov_cell_count_matches_mapping','sample_and_fov_links_match','within_patient_treatment_and_outcome_codes_consistent']
    require(a.get('gate',{}).get('pre_export_allowed') is True and a.get('gate',{}).get('development_only') is True and all(a.get('assertions',{}).get(k) is True for k in required),'safe metadata/mapping audit PASS assertions missing')
    require(a.get('morphology_feature_allowlist')==MORPH,'audit morphology allowlist differs')
    for n,h in EXPECTED.items():require(sha(MAP/n)==h,'mapping hash changed')
    old=load(MAP/'audit.json');require(sha(old['source_xlsx'])==old['source_xlsx_sha256'],'xlsx hash differs')
    require(old['source_xlsx_sha256']=='ed4f5d5a68bfc990f3cb9d3b05eaf2688348a5d0e3a53c5e4c39faa9539fb8ad','unexpected xlsx')
    return {'receipt_path':str(receipt),'receipt_sha256':sha(receipt),'receipt':a,'xlsx_sha256':old['source_xlsx_sha256'],'mapping_sha256':EXPECTED}

def export(receipt):
    audit=verify_audit(receipt)
    require(not OUT.exists(),'exclusive output already exists; no overwrite')
    os.umask(0o077);private_dir(OUT);private_dir(OUT/'private');private_dir(OUT/'patients')
    put(OUT/'frozen_plan.json',PLAN);put(OUT/'audit_gate.json',audit)
    reg=FeatureRegistry.load(REG);require(reg.n_features==54 and all(k.startswith('RNA:JOINT_SYMBOL_V1:') for k in reg.keys),'frozen registry invalid');reg.save(OUT/'feature_registry.json')
    symbols=[k.split(':')[-1] for k in reg.keys];eh=header(EXPR);mh=header(META)
    require(len(eh)==len(set(eh)) and len(mh)==len(set(mh)),'duplicate CSV column')
    require(all(k in mh for k in ['fov','cell_ID']+MORPH),'required morphology/identity column missing')
    present=[s for s in symbols if s in eh];require(len(present)>=PLAN['minimum_exact_genes'],'insufficient exact frozen genes; STOP')
    fm=pd.read_csv(MAP/'fov_mapping.csv',dtype=str,encoding='utf-8-sig',keep_default_na=False)
    sm=pd.read_csv(MAP/'sample_mapping.csv',dtype=str,encoding='utf-8-sig',keep_default_na=False)
    require(not fm.fov.duplicated().any(),'duplicate mapped FOV')
    require(set(fm.phase)=={'pre','post'} and set(fm.phase_code)=={'Q','H'},'unknown phase')
    require(((fm.phase=='pre')==(fm.phase_code=='Q')).all(),'phase mismatch')
    allowed=fm[fm.phase.eq('pre') & fm.phase_code.eq('Q')].copy();pre=sm[sm.phase.eq('pre') & sm.phase_code.eq('Q')].copy()
    require(len(pre)==pre.patient_code.nunique()==17,'unexpected baseline patient/sample counts')
    require(set(allowed.patient_code)==set(pre.patient_code),'sample/FOV patient mismatch')
    require(set(allowed.fov).isdisjoint(set(fm[fm.phase.eq('post')].fov)),'post overlap')
    for k in ('patient_code','sample_name','phase','phase_code','pcr_label'):
        expected=dict(zip(pre.sample_name,pre[k]));require(all(expected.get(r.sample_name)==getattr(r,k) for r in allowed.itertuples()),'FOV/sample mapping mismatch')
    # Private label spelling is checked without ever printing individual labels.
    vals=set(pre.pcr_label);require(vals<={'pCR','non-pCR','1','0','pcr','non_pcr'},'unrecognized pcr label encoding')
    labels={str(r.patient_code):int(r.pcr_label in ('pCR','1','pcr')) for r in pre.itertuples()}
    require(Counter(labels.values())=={0:9,1:8},'baseline label aggregate changed')
    stream=FilteredCSV(META,set(allowed.fov));parts=[]
    for chunk in pd.read_csv(stream,usecols=['fov','cell_ID']+MORPH,dtype={'fov':str,'cell_ID':str},chunksize=20000):parts.append(chunk)
    meta=pd.concat(parts,ignore_index=True);stream.close();del parts
    require(not meta.duplicated(['fov','cell_ID']).any(),'duplicate metadata cell key')
    require(set(meta.fov)==set(allowed.fov),'metadata FOV mismatch')
    counts=meta.groupby('fov').size().to_dict();require(all(counts[r.fov]==int(r.cell_count) for r in allowed.itertuples()),'metadata FOV count mismatch')
    require(np.isfinite(meta[MORPH].to_numpy(float)).all(),'nonfinite morphology')
    require((meta.Area>=0).all(),'negative Area')
    meta=meta.merge(allowed[['fov','patient_code','sample_name']],on='fov',validate='many_to_one')
    chosen=pd.concat([ranked(g) for _,g in meta.groupby('patient_code',sort=True)],ignore_index=True)
    require(not chosen.duplicated(['fov','cell_ID']).any(),'cross-patient selected cell duplicate')
    selected=set(zip(chosen.fov,chosen.cell_ID));require(len(selected)<=17*512,'selection budget exceeded')
    traces=[];patients=[]
    for raw,g in chosen.groupby('patient_code',sort=True):
        p=pseudo('patient',raw);sample=pseudo('sample',g.sample_name.iloc[0]);patients.append({'patient_id':p,'sample_id':sample,'y':labels[raw]})
        traces.append({'patient_id':p,'sample_id':sample,'source_patient':raw,'source_sample':g.sample_name.iloc[0],'y':labels[raw],'allowed_fovs':sorted(allowed.loc[allowed.patient_code.eq(raw),'fov'].tolist(),key=int),'selected_cells':[{'fov':r.fov,'cell_ID':r.cell_ID} for r in g.itertuples()]})
    patients=sorted(patients,key=lambda r:r['patient_id']);y=np.array([r['y'] for r in patients]);fold=np.full(len(y),-1)
    for k,(_,te) in enumerate(StratifiedKFold(3,shuffle=True,random_state=0).split(np.zeros(len(y)),y)):fold[te]=k
    for i,p in enumerate(patients):p['fold']=int(fold[i])
    put(OUT/'private/traceability.json',traces);put(OUT/'private/patient_targets.json',patients)
    pd.DataFrame([{k:r[k] for k in ('patient_id','sample_id','fold')} for r in patients]).to_csv(OUT/'folds.csv',index=False)
    put(OUT/'pre_export_identity.json',{'patients':17,'positive':8,'negative':9,'baseline_cells':len(meta),'selected_cells':len(chosen),'allowed_fovs':len(allowed),'post_fovs_excluded':int(fm.phase.eq('post').sum()),'matched_genes':len(present),'missing_symbols':[s for s in symbols if s not in present],'plan_sha256':sha(OUT/'frozen_plan.json'),'folds_sha256':sha(OUT/'folds.csv'),'selection_before_expression':True})
    print(json.dumps({'stage':'identity_passed','patients':17,'baseline_cells':len(meta),'selected_cells':len(chosen),'matched_genes':len(present)}),flush=True)
    del meta
    start=time.monotonic();stream=FilteredCSV(EXPR,set(allowed.fov),selected);parts=[]
    for c in pd.read_csv(stream,usecols=['fov','cell_ID']+present,dtype={'fov':str,'cell_ID':str,**{s:np.float32 for s in present}},chunksize=1024):parts.append(c)
    exp=pd.concat(parts,ignore_index=True);raw_rows=stream.raw_rows;passed=stream.passed;stream.close()
    require(not exp.duplicated(['fov','cell_ID']).any(),'duplicate expression key')
    require(set(zip(exp.fov,exp.cell_ID))==selected and len(exp)==len(chosen),'selected exact key coverage mismatch')
    joined=chosen.merge(exp,on=['fov','cell_ID'],how='left',validate='one_to_one',indicator=True);require(joined._merge.eq('both').all(),'join failure')
    require(np.isfinite(joined[present].to_numpy()).all() and (joined[present].to_numpy()>=0).all(),'nonfinite/negative expression')
    manifest=[]
    for raw,g in joined.groupby('patient_code',sort=True):
        g=g.sort_values('_rank');pid=pseudo('patient',raw);sample=pseudo('sample',g.sample_name.iloc[0]);n=len(g)
        x=np.full((n,54),np.nan,dtype=np.float32);mask=np.zeros_like(x,dtype=bool)
        for j,s in enumerate(symbols):
            if s in present:x[:,j]=g[s].to_numpy(np.float32);mask[:,j]=True
        morph=g[MORPH].to_numpy(np.float32);units=np.array([pseudo('cell',str(r.fov)+':'+str(r.cell_ID)) for r in g.itertuples()])
        path=OUT/'patients'/f'{sample}.npz'
        with path.open('xb') as f:np.savez_compressed(f,x=x,mask=mask,morph=morph,unit_ids=units)
        manifest.append({'patient_id':pid,'sample_id':sample,'path':str(path.relative_to(OUT)),'sha256':sha(path),'cells':n,'phase':'baseline'})
    sources={str(p):sha(p) for p in [META,EXPR,REG,MAP/'sample_mapping.csv',MAP/'fov_mapping.csv',Path(__file__)]}
    result={'status':'pre_export_complete_not_trained','patients':17,'positive':8,'negative':9,'selected_cells':len(chosen),'matched_genes':len(present),'source_hashes':sources,'registry_sha256':reg.sha256,'plan_sha256':sha(OUT/'frozen_plan.json'),'folds_sha256':sha(OUT/'folds.csv'),'patients_manifest':manifest,'expression_stream_raw_rows':raw_rows,'expression_numeric_rows_retained':passed,'expression_seconds':time.monotonic()-start,'CSV_stream_notice':'gzip physically decompresses all rows including post bytes. Raw lines are filtered by allowed Q/pre FOV and selected exact cell key before pandas chunk/usecols numeric parsing. Only selected pre expression values are parsed/retained. Source-file SHA256 hashes compressed bytes, not decoded expression.','no_public_data_opened':'only frozen registry JSON read, no public raw data/labels/protected roster','image_notice':'raw image branch not tested; metadata morphology is not an image CNN'}
    put(OUT/'manifest.json',result)
    (OUT/'README.md').write_text('# 医院 C 形态辅助试点\n\n医院本次为 development，不是外部盲测。已完成 baseline 预导出；正式训练待 lead 确认。\n\n终点 hospital_reported_pCR 来源于用户医院解释，不宣称 ypT0/is ypN0 已核。仅使用冻结54基因的精确匹配与指定5项形态。原图分支未测试，不是 image CNN。\n\nCSV 流物理经过 post 字节；在 pandas 数值解析前按允许 FOV 和选定 cell_ID 过滤，数值保留仅 pre。缺失基因在导出中为 NaN + false mask，不当作生物学零。\n\nprivate/ 保存内部可追溯映射及逐患者标签，禁止外传；公开摘要不含逐患者标签。\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','patients','positive','negative','selected_cells','matched_genes','expression_seconds']}),flush=True)

class PilotModel(nn.Module):
    def __init__(self,reg,fusion):
        super().__init__();self.fusion=fusion
        cfg=ModelConfig(n_features=reg.n_features,feature_registry_sha256=reg.sha256,d_model=16,n_regions=4,n_layers_base=1,n_layers_transition=1,n_conditions=1,n_response_endpoints=1,use_pi_branch=False,dropout=0.,k_neighbors=4)
        self.joint=JointBCModel(cfg,reg,condition_names=['__no_trained_condition__'],response_endpoint_names=[ENDPOINT])
        self.c_head=nn.Sequential(nn.Linear(21,8),nn.ReLU(),nn.Linear(8,1))
    def forward(self,bags,morph):
        out=self.joint.forward_context(bags,transition_mode='disabled')
        z=torch.cat([b['baseline'].z for b in out['blocks']],dim=0).mean(0)
        require(z.shape==(16,),'unexpected RNA latent')
        m=morph if self.fusion else torch.zeros_like(morph)
        return self.c_head(torch.cat([z,m])).squeeze(-1)

def make_bags(row,dat,x,reg,split):
    pid=row['patient_id'];sid=row['sample_id'];ids=tuple(dat['unit_ids'].tolist());n=len(ids)
    b=ObservationBlock(x=torch.tensor(x,dtype=torch.float32),feature_ids=torch.arange(54),feature_mask=torch.tensor(dat['mask'],dtype=torch.bool),sample_id=sid,patient_id=pid,metadata={'input_phase':'baseline','spatial_unit':'cell'})
    item=PatientBlockInput(b,'hospital_development_v1',str(OUT/row['path']),'log1p_train_fold_standardize_masked_v1',pid,'baseline','baseline',split,pid,'cell',ids,(pid,)*n,('baseline',)*n,('hospital_development_v1',)*n)
    result=build_patient_bags([item],reg,bag_size=128,n_bags=4,seed=0,task='C')
    require(sum(b.n_obs for b in result.bags)==n,'patient bag coverage loss')
    require(all(b.pos is None and not b.targets for b in result.bags),'unsafe bag payload')
    ready=tuple(replace(b,metadata={**b.metadata,'condition_names':['__no_trained_condition__'],'response_endpoint_names':[ENDPOINT]}) for b in result.bags)
    return item,ready

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel();sens=tp/(tp+fn);spec=tn/(tn+fp)
    return {'logloss':float(log_loss(y,p,labels=[0,1])),'Brier':float(brier_score_loss(y,p)),'AUROC':float(roc_auc_score(y,p)),'sensitivity':float(sens),'specificity':float(spec),'balanced_acc':float((sens+spec)/2),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'n':len(y)}
def scaler_json(s):return {'mean':s.mean_.tolist(),'scale':s.scale_.tolist(),'var':s.var_.tolist(),'n_samples_seen':int(s.n_samples_seen_)}

def fit(approval):
    app=load(approval);man=load(OUT/'manifest.json');plan=load(OUT/'frozen_plan.json')
    require(app.get('lead_continue') is True and app.get('manifest_sha256')==sha(OUT/'manifest.json'),'explicit lead approval for exact export required')
    require(plan==PLAN and sha(OUT/'frozen_plan.json')==man['plan_sha256'],'plan changed after freeze')
    require(sha(OUT/'folds.csv')==man['folds_sha256'],'folds changed')
    require(sha(Path(__file__))==man['source_hashes'][str(Path(__file__))],'script changed after export; explicit prefit repair approval needed')
    require(not (OUT/'fit_started.json').exists(),'fit already started; refuse rerun/model selection')
    verify_audit(OUT/'audit_gate.json' if False else load(OUT/'audit_gate.json')['receipt_path'])
    put(OUT/'fit_started.json',{'approval':app,'approval_sha256':sha(approval),'time_unix':time.time()});private_dir(OUT/'models');private_dir(OUT/'scalers')
    reg=FeatureRegistry.load(OUT/'feature_registry.json');patients=load(OUT/'private/patient_targets.json');rows={r['patient_id']:r for r in man['patients_manifest']}
    ds=[]
    for p in patients:
        r=rows[p['patient_id']];require(sha(OUT/r['path'])==r['sha256'],'export hash mismatch')
        with np.load(OUT/r['path'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        require(np.isnan(d['x'][~d['mask']]).all() and np.isfinite(d['x'][d['mask']]).all(),'missingness changed')
        ds.append(d)
    y=np.array([p['y'] for p in patients]);fold=np.array([p['fold'] for p in patients]);available=ds[0]['mask'][0]
    require(all(np.array_equal(d['mask'],np.broadcast_to(available,d['mask'].shape)) for d in ds),'variable mask requires new frozen design')
    logx=[np.log1p(d['x'][:,available]) for d in ds];means=np.array([x.mean(0) for x in logx])
    morph=[]
    for d in ds:
        m=d['morph'].copy();m[:,0]=np.log1p(m[:,0]);morph.append(m.mean(0))
    morph=np.asarray(morph);pred={m:np.full(len(y),np.nan) for m in PLAN['models']};losses=[];evidence=[];foldmetrics=[];coverage=[]
    started=time.monotonic()
    for k in range(3):
        tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k);names=[patients[i]['patient_id'] for i in tr]
        pred['train_fraction'][te]=y[tr].mean()
        ls=StandardScaler().fit(means[tr]);seed_all();lr=LogisticRegression(C=.1,penalty='l2',solver='lbfgs',max_iter=1000,random_state=0).fit(ls.transform(means[tr]),y[tr]);pred['RNA_mean_L2_C0.1'][te]=lr.predict_proba(ls.transform(means[te]))[:,1]
        require(int(lr.n_iter_[0])<1000,'logistic did not converge')
        put(OUT/'models'/f'fold{k}_RNA_mean_L2_C0.1.json',{'coef':lr.coef_.tolist(),'intercept':lr.intercept_.tolist(),'classes':lr.classes_.tolist(),'n_iter':lr.n_iter_.tolist()})
        put(OUT/'models'/f'fold{k}_train_fraction.json',{'probability':float(y[tr].mean()),'train_n':len(tr)})
        rs=StandardScaler().fit(np.concatenate([logx[i] for i in tr]));ms=StandardScaler().fit(morph[tr]);mt=torch.tensor(ms.transform(morph),dtype=torch.float32)
        put(OUT/'scalers'/f'fold{k}.json',{'train_patients':names,'heldout_patients':[patients[i]['patient_id'] for i in te],'present_registry_indices':np.flatnonzero(available).tolist(),'RNA_cell_scaler':scaler_json(rs),'RNA_patient_mean_scaler':scaler_json(ls),'morph_patient_scaler':scaler_json(ms),'fitted_train_only':True})
        bags=[];items=[]
        for i,p in enumerate(patients):
            x=np.zeros(ds[i]['x'].shape,dtype=np.float32);x[:,available]=rs.transform(logx[i]);item,b=make_bags(rows[p['patient_id']],ds[i],x,reg,'train' if i in tr else 'validation');items.append(item);bags.append(b)
        validate_split_isolation(items)
        init_hash=None
        for method,fusion in [('BC_RNA_only',False),('BC_RNA_morphology',True)]:
            seed_all();model=PilotModel(reg,fusion);initial=parameter_hash(model)
            if init_hash is None:init_hash=initial
            require(initial==init_hash,'paired initialization differs')
            before={n:p.detach().clone() for n,p in model.named_parameters()};opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
            for step in range(25):
                model.train();opt.zero_grad(set_to_none=True);total=0.
                for i in tr:
                    logit=model(bags[i],mt[i]);loss=nn.functional.binary_cross_entropy_with_logits(logit,torch.tensor(float(y[i])))/len(tr)
                    require(torch.isfinite(loss).item(),'nonfinite training loss');loss.backward();total+=float(loss.detach())
                active=[(n,p) for n,p in model.named_parameters() if p.grad is not None];finite=all(torch.isfinite(p.grad).all().item() for _,p in active);require(finite and active,'nonfinite/no gradients')
                norm=float(sum(p.grad.detach().double().square().sum().item() for _,p in active)**.5);require(norm>0,'zero gradient')
                opt.step();losses.append({'fold':k,'model':method,'step':step+1,'train_loss':total,'gradient_finite':finite,'gradient_norm':norm,'active_parameter_tensors':len(active)})
            changes={n:float((p.detach()-before[n]).abs().max()) for n,p in model.named_parameters()};require(any(v>0 for n,v in changes.items() if n.startswith('joint.')) and any(v>0 for n,v in changes.items() if n.startswith('c_head.')),'RNA/head parameters failed to update')
            model.eval()
            with torch.no_grad():
                for i in te:pred[method][i]=float(torch.sigmoid(model(bags[i],mt[i])))
            ck=OUT/'models'/f'fold{k}_{method}.pt';torch.save({'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'config':model.joint.config.to_dict(),'registry_sha256':reg.sha256,'fusion':fusion,'endpoint':ENDPOINT,'steps':25,'plan_sha256':man['plan_sha256']},ck)
            evidence.append({'fold':k,'model':method,'initial_parameters_sha256':initial,'final_parameters_sha256':parameter_hash(model),'same_paired_initialization':True,'changed_tensors':sum(v>0 for v in changes.values()),'parameter_max_abs_updates':changes,'model_sha256':sha(ck),'gradient_finite_all_steps':True,'optimizer_steps':25})
            print(json.dumps({'stage':'fit_complete','fold':k,'model':method,'steps':25,'train_loss_first':losses[-25]['train_loss'],'train_loss_last':losses[-1]['train_loss'],'elapsed_seconds':time.monotonic()-started}),flush=True)
        for m in pred:foldmetrics.append({'fold':k,'model':m,**metrics(y[te],pred[m][te])})
        for i in te:coverage.append({'patient_id':patients[i]['patient_id'],'sample_id':patients[i]['sample_id'],'fold':k,'cells':len(ds[i]['x']),'bags':len(bags[i]),'predictions':4,'baseline_only':True,'heldout_from_training':True})
    require(all(np.isfinite(p).all() for p in pred.values()) and len(coverage)==len(y),'OOF coverage failure')
    summary=[{'model':m,**metrics(y,p)} for m,p in pred.items()];summary_by={r['model']:r for r in summary};deltas=[]
    for k in [-1,0,1,2]:
        cur=summary_by if k==-1 else {r['model']:r for r in foldmetrics if r['fold']==k}
        for ref in ['train_fraction','RNA_mean_L2_C0.1','BC_RNA_only']:
            deltas.append({'fold':'OOF' if k==-1 else k,'comparison':'BC_RNA_morphology minus '+ref,**{metric:cur['BC_RNA_morphology'][metric]-cur[ref][metric] for metric in ['logloss','Brier','AUROC','sensitivity','specificity','balanced_acc']}})
    pd.DataFrame(summary).to_csv(OUT/'oof_metrics.csv',index=False);pd.DataFrame(foldmetrics).to_csv(OUT/'fold_metrics.csv',index=False);pd.DataFrame(deltas).to_csv(OUT/'paired_deltas.csv',index=False);pd.DataFrame(losses).to_csv(OUT/'training_loss.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'heldout_coverage.csv',index=False)
    oof=pd.DataFrame({'patient_id':[p['patient_id'] for p in patients],'fold':fold,'y':y,**pred});oof.to_csv(OUT/'private/oof_predictions.csv',index=False)
    put(OUT/'parameter_update_evidence.json',evidence)
    report={'status':'completed','dataset_role':'development','endpoint':ENDPOINT,'n_patients':17,'n_positive':8,'n_negative':9,'oof_unweighted':summary,'paired_deltas':deltas,'each_patient_heldout_once':True,'threshold':.5,'fit_seconds':time.monotonic()-started,'no_selection_no_rerun':True,'raw_image_branch':'not tested','limitations':['n=17, 3-fold development OOF; no external blind test','hospital-reported pCR, not independently verified ypT0/is ypN0','metadata morphology only, not CNN/raw-image model','one fixed split and one fit per fold/model, no best fold/model selection','no comparison with public GSE benchmark']}
    put(OUT/'result.json',report)
    with (OUT/'README.md').open('a',encoding='utf-8') as f:
        f.write('\n## 已完成固定预算训练\n\n患者层内 seed=0 三折，阈值固定0.5，每个 BC 分支25个 full-patient batch optimizer steps。相同骨干/21→8→1头/初始化，RNA-only形态通道为零；全部scaler仅训练折拟合。结果为17人development OOF，不能解释为外部泛化或临床证明。\n\n四项完整OOF指标见 oof_metrics.csv，各折见 fold_metrics.csv；配对差值见 paired_deltas.csv（负logloss/Brier为改善，正AUROC为改善）。无选best，无后验调参。\n\n模型及optimizer状态见 models/，训练scalers见 scalers/，梯度/参数更新见 training_loss.csv 和 parameter_update_evidence.json。逐患者标签只在private/内部追溯。\n')
    hashes={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()};put(OUT/'artifact_hashes.json',hashes)
    print(json.dumps({'status':'completed','oof':summary,'fit_seconds':report['fit_seconds']}),flush=True)

def selftest():
    import tempfile, unittest
    class Safety(unittest.TestCase):
        def test_filter_pre_before_numeric(self):
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'x.csv.gz'
                with gzip.open(p,'wt') as f:f.write('fov,cell_ID,A\n1,1,3\n2,2,POST_NOT_NUMERIC\n1,3,UNSELECTED_NOT_NUMERIC\n')
                s=FilteredCSV(p,{'1'},{('1','1')});d=pd.read_csv(s,usecols=['fov','cell_ID','A'],dtype={'A':float},chunksize=1);rows=pd.concat(list(d));self.assertEqual(rows.A.tolist(),[3.]);self.assertEqual(s.raw_rows,3);s.close()
        def test_hash_selection_no_replacement(self):
            d=pd.DataFrame({'patient_code':['x']*600,'sample_name':['q']*600,'fov':['1']*600,'cell_ID':list(map(str,range(600)))})
            a=ranked(d);b=ranked(d.sample(frac=1,random_state=9));self.assertEqual(a.cell_ID.tolist(),b.cell_ID.tolist());self.assertEqual(a.cell_ID.nunique(),512)
        def test_split_and_scaler(self):
            y=np.array([0]*9+[1]*8);seen=[]
            for tr,te in StratifiedKFold(3,shuffle=True,random_state=0).split(np.zeros(17),y):self.assertFalse(set(tr)&set(te));self.assertEqual(len(set(y[te])),2);seen.extend(te)
            self.assertEqual(sorted(seen),list(range(17)));s=StandardScaler().fit([[0.],[2.]]);self.assertEqual(float(s.mean_[0]),1.);self.assertGreater(float(s.transform([[100.]])[0,0]),90)
        def test_metric_threshold(self):
            m=metrics([0,1],[.49,.5]);self.assertEqual(m['TN'],1);self.assertEqual(m['TP'],1)
        def test_fusion_initialization_and_update(self):
            reg=FeatureRegistry.from_training_keys(['RNA:JOINT_SYMBOL_V1:G'+str(i) for i in range(54)],'synthetic')
            seed_all();a=PilotModel(reg,False);seed_all();b=PilotModel(reg,True);self.assertEqual(parameter_hash(a),parameter_hash(b))
            row={'patient_id':'synthetic_p','sample_id':'synthetic_s','path':'synthetic'};d={'unit_ids':np.array(['u'+str(i) for i in range(8)]),'mask':np.ones((8,54),bool)};item,bags=make_bags(row,d,np.ones((8,54),np.float32),reg,'train')
            before=parameter_hash(a);opt=torch.optim.Adam(a.parameters(),lr=.001);loss=nn.functional.binary_cross_entropy_with_logits(a(bags,torch.zeros(5)),torch.tensor(1.));loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in a.parameters() if p.grad is not None));opt.step();self.assertNotEqual(before,parameter_hash(a));self.assertTrue(torch.isfinite(b(bags,torch.ones(5))))
        def test_missing_mask(self):
            x=np.array([[np.nan,0.,2.]],np.float32);mask=np.isfinite(x);transport=np.where(mask,x,0);self.assertFalse(mask[0,0]);self.assertTrue(mask[0,1]);self.assertEqual(transport[0,0],0)
    res=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Safety));require(res.wasSuccessful(),'synthetic tests failed')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['selftest','export','fit']);ap.add_argument('--audit-receipt',type=Path);ap.add_argument('--approval',type=Path);a=ap.parse_args()
    if a.stage=='selftest':selftest()
    elif a.stage=='export':require(a.audit_receipt is not None,'audit receipt required');export(a.audit_receipt)
    else:require(a.approval is not None,'lead approval required');fit(a.approval)
