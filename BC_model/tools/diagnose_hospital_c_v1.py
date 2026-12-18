#!/usr/bin/env python3
"""Read-only hospital C checkpoint diagnosis. No export, fit, backward or optimizer."""
from pathlib import Path
import os, json, hashlib, importlib.util
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
SRC=Path('/data/yat/BC/output/hospital_c_morphology_pilot_20261216')
OUT=Path('/data/yat/BC/output/hospital_c_diagnosis_20261216')
PILOT=Path('/home/yat/BC_model/tools/hospital_c_morphology_pilot_v1.py')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def geometry(a):
 a=np.asarray(a,dtype=np.float64);c=a-a.mean(0);s=np.linalg.svd(c,compute_uv=False);v=s*s;pr=v/v.sum() if v.sum()>0 else v
 active=pr[pr>1e-14];ids=np.triu_indices(len(a),1)
 # All pairs for patients; bounded deterministic cell subsample for cell geometry.
 norm=np.linalg.norm(a,axis=1);dist=np.linalg.norm(a[ids[0]]-a[ids[1]],axis=1)
 cosine=np.sum(a[ids[0]]*a[ids[1]],axis=1)/np.maximum(norm[ids[0]]*norm[ids[1]],1e-30)
 rms=np.sqrt(np.mean(norm**2));var=np.mean(c*c,axis=0)
 return {'n':len(a),'dim':a.shape[1],'mean_coordinate_variance':float(var.mean()),'total_variance':float(var.sum()),'row_rms_norm':float(rms),'centered_rms_norm':float(np.sqrt(var.sum())),'centered_to_total_rms':float(np.sqrt(var.sum())/max(rms,1e-30)),'pairwise_distance_mean':float(dist.mean()),'relative_pairwise_distance':float(dist.mean()/max(rms,1e-30)),'cosine_mean':float(cosine.mean()),'effective_rank_variance_entropy':float(np.exp(-np.sum(active*np.log(active)))) if len(active) else 0.,'participation_rank':float(1/np.sum(pr**2)) if v.sum()>0 else 0.,'numerical_rank':int(np.sum(s>max(s[0]*1e-6,1e-12))) if len(s) else 0}
def cells_and_means(arrs,idx):
 a=[np.asarray(arrs[i],dtype=np.float64) for i in idx];means=np.array([x.mean(0) for x in a]);within=np.array([np.mean((x-x.mean(0))**2) for x in a]);allcells=np.concatenate(a);sub=allcells[np.linspace(0,len(allcells)-1,min(256,len(allcells)),dtype=int)]
 return {'patient_means':geometry(means),'cells_deterministic_subsample':geometry(sub),'mean_within_patient_coordinate_variance':float(within.mean()),'between_to_within_coordinate_variance':float(np.var(means,axis=0).mean()/max(within.mean(),1e-30)),'cells':len(allcells)}
def metrics(y,logits):
 logits=np.asarray(logits);p=1/(1+np.exp(-logits));loss=np.mean(np.logaddexp(0,logits)-y*logits)
 return {'n':len(y),'positive_count':int(y.sum()),'logloss':float(loss),'AUROC':float(roc_auc_score(y,p)),'Brier':float(brier_score_loss(y,p)),'logit_std':float(logits.std()),'logit_min':float(logits.min()),'logit_max':float(logits.max()),'probability_std':float(p.std()),'probability_min':float(p.min()),'probability_max':float(p.max())}
def check_scaler(s,saved):
 out={key:float(np.max(np.abs(getattr(s,key+'_')-saved[key]))) for key in ['mean','scale','var']}
 assert max(out.values())<1e-10
 assert int(s.n_samples_seen_)==saved['n_samples_seen']
 return out

def main():
 os.umask(0o077);OUT.mkdir(exist_ok=False)
 spec=importlib.util.spec_from_file_location('pilot_diag_import',PILOT);pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
 # Never call export/fit/verify_audit: those touch raw data.
 inputs={str(p):sha(p) for p in [PILOT,SRC/'manifest.json',SRC/'feature_registry.json',SRC/'private/patient_targets.json',SRC/'private/oof_predictions.csv',SRC/'training_loss.csv',SRC/'parameter_update_evidence.json']}
 man=read(SRC/'manifest.json');assert inputs[str(PILOT)]==man['source_hashes'][str(PILOT)]
 targets=read(SRC/'private/patient_targets.json');rows={r['patient_id']:r for r in man['patients_manifest']};reg=pilot.FeatureRegistry.load(SRC/'feature_registry.json')
 ds=[]
 for t in targets:
  r=rows[t['patient_id']];p=SRC/r['path'];assert p.resolve().parent==SRC/'patients' and r['phase']=='baseline';assert sha(p)==r['sha256'];inputs[str(p)]=sha(p)
  with np.load(p,allow_pickle=False) as f:ds.append({k:f[k].copy() for k in f.files})
 y=np.array([t['y'] for t in targets]);fold=np.array([t['fold'] for t in targets]);available=ds[0]['mask'][0]
 assert all(np.array_equal(d['mask'],np.broadcast_to(available,d['mask'].shape)) for d in ds)
 logx=[np.log1p(d['x'][:,available]) for d in ds];means=np.array([x.mean(0) for x in logx]);rawmeans=np.array([d['x'][:,available].mean(0) for d in ds])
 morph=[]
 for d in ds:
  m=d['morph'].copy();m[:,0]=np.log1p(m[:,0]);morph.append(m.mean(0))
 morph=np.asarray(morph);evidence=read(SRC/'parameter_update_evidence.json');history=pd.read_csv(SRC/'training_loss.csv');original=pd.read_csv(SRC/'private/oof_predictions.csv').set_index('patient_id').loc[[t['patient_id'] for t in targets]]
 results=[];scaler_checks=[];oof={m:np.zeros(len(y)) for m in ['BC_RNA_only','BC_RNA_morphology']};init_oof={m:np.zeros(len(y)) for m in oof};baseline_oof=np.zeros(len(y))
 for k in range(3):
  tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k);p=SRC/'scalers'/f'fold{k}.json';inputs[str(p)]=sha(p);saved=read(p)
  assert saved['train_patients']==[targets[i]['patient_id'] for i in tr] and saved['heldout_patients']==[targets[i]['patient_id'] for i in te]
  rs=StandardScaler().fit(np.concatenate([logx[i] for i in tr]));ms=StandardScaler().fit(morph[tr]);ls=StandardScaler().fit(means[tr]);mt=torch.tensor(ms.transform(morph),dtype=torch.float32)
  scaler_checks.append({'fold':k,'RNA_cell':check_scaler(rs,saved['RNA_cell_scaler']),'morph':check_scaler(ms,saved['morph_patient_scaler']),'RNA_patient_mean':check_scaler(ls,saved['RNA_patient_mean_scaler'])})
  scaled=[rs.transform(x) for x in logx];bags=[]
  for i,t in enumerate(targets):
   x=np.zeros(ds[i]['x'].shape,dtype=np.float32);x[:,available]=scaled[i];_,b=pilot.make_bags(rows[t['patient_id']],ds[i],x,reg,'train' if i in tr else 'validation');bags.append(b)
  frac=float(y[tr].mean());entropy=float(-frac*np.log(frac)-(1-frac)*np.log(1-frac));baseline_oof[te]=frac
  for method,fusion in [('BC_RNA_only',False),('BC_RNA_morphology',True)]:
   pilot.seed_all();model=pilot.PilotModel(reg,fusion);initial={n:p.detach().clone() for n,p in model.named_parameters()};initial_hash=pilot.parameter_hash(model)
   e=next(r for r in evidence if r['fold']==k and r['model']==method);assert initial_hash==e['initial_parameters_sha256']
   p=SRC/'models'/f'fold{k}_{method}.pt';assert p.resolve().parent==SRC/'models' and sha(p)==e['model_sha256'];inputs[str(p)]=sha(p)
   ck=torch.load(p,map_location='cpu',weights_only=False) # Own trusted checkpoint, exact SHA verified against local provenance.
   assert ck['steps']==25 and ck['registry_sha256']==reg.sha256 and ck['fusion']==fusion and ck['plan_sha256']==man['plan_sha256']
   runs={}
   for phase in ['initialization','checkpoint']:
    if phase=='checkpoint':model.load_state_dict(ck['model_state_dict']);assert pilot.parameter_hash(model)==e['final_parameters_sha256']
    model.eval();enc=[];zs=[];pooled=[];pre=[];hidden=[];logits=[];captured=[]
    encmods=[m for m in model.modules() if m.__class__.__name__=='FeatureEncoder'];assert len(encmods)==1
    hook=encmods[0].register_forward_hook(lambda module,args,out:captured.append(out.detach().cpu().numpy().copy()))
    with torch.no_grad():
     for i in range(len(y)):
      captured.clear();context=model.joint.forward_context(bags[i],transition_mode='disabled');z=torch.cat([b['baseline'].z for b in context['blocks']],dim=0);zmean=z.mean(0);headin=torch.cat([zmean,mt[i] if fusion else torch.zeros(5)]);hpre=model.c_head[0](headin);h=model.c_head[1](hpre);l=model.c_head[2](h).squeeze(-1)
      enc.append(np.concatenate(captured));zs.append(z.numpy());pooled.append(zmean.numpy());pre.append(hpre.numpy());hidden.append(h.numpy());logits.append(float(l))
    hook.remove();logits=np.array(logits);pre=np.array(pre);hidden=np.array(hidden);pooled=np.array(pooled)
    runs[phase]={}
    for split,idx in [('train',tr),('OOF',te)]:
     runs[phase][split]={'metrics':metrics(y[idx],logits[idx]),'RNA_raw_patient_means':geometry(rawmeans[idx]),'RNA_log1p_patient_means':geometry(means[idx]),'RNA_scaled':cells_and_means(scaled,idx),'FeatureEncoder':cells_and_means(enc,idx),'backbone_z':cells_and_means(zs,idx),'patient_mean_z':geometry(pooled[idx]),'c_head_pre_relu':geometry(pre[idx]),'c_head_relu':geometry(hidden[idx]),'relu_positive_fraction':float(np.mean(pre[idx]>0)),'dead_relu_units_for_subset':int(np.sum(np.all(pre[idx]<=0,axis=0))),'relu_unit_positive_fraction':np.mean(pre[idx]>0,axis=0).tolist()}
    if phase=='checkpoint':
     oof[method][te]=logits[te];err=float(np.max(np.abs(1/(1+np.exp(-logits[te]))-original[method].to_numpy()[te])))
     assert err<1e-6
    else:init_oof[method][te]=logits[te]
   hist=history[(history.fold==k)&(history.model==method)].sort_values('step');assert len(hist)==25 and hist.gradient_finite.all()
   changes={n:float((p.detach()-initial[n]).abs().max()) for n,p in model.named_parameters()}
   assert all(abs(v-e['parameter_max_abs_updates'][n])<1e-10 for n,v in changes.items())
   group_updates={}
   for prefix in ['joint.','c_head.']:
    names=[n for n in changes if n.startswith(prefix)];group_updates[prefix]={'tensors':len(names),'changed_tensors':sum(changes[n]>0 for n in names),'max_abs_update':max(changes[n] for n in names)}
   results.append({'fold':k,'model':method,'train_fraction':frac,'train_fraction_entropy':entropy,'OOF_probability_max_abs_reproduction_error':err,'training_record':{'steps':len(hist),'pre_update_loss_first':float(hist.train_loss.iloc[0]),'pre_update_loss_step25':float(hist.train_loss.iloc[-1]),'checkpoint_post_update_train_loss':runs['checkpoint']['train']['metrics']['logloss'],'all_gradient_finite':bool(hist.gradient_finite.all()),'gradient_norm_min':float(hist.gradient_norm.min()),'gradient_norm_max':float(hist.gradient_norm.max()),'update_groups':group_updates,'saved_update_values_reproduced':True},'representations':runs})
   print(json.dumps({'fold':k,'model':method,'entropy':entropy,'train':runs['checkpoint']['train']['metrics'],'OOF':runs['checkpoint']['OOF']['metrics'],'reproduction_error':err}),flush=True)
 summary={'scope':'hospital development n=17; read-only existing baseline exports and own trusted checkpoints; no raw/post/public IO, no fit, backward or optimizer steps','n':len(y),'positive':int(y.sum()),'source_script_unchanged':sha(PILOT)==inputs[str(PILOT)],'scaler_checks':scaler_checks,'geometry_definitions':{'variance':'population variance over rows; centered, unstandardized within representation','relative_pairwise_distance':'mean Euclidean pairwise distance / RMS row norm; scale invariant but sensitive to shared offset','effective_rank':'exp entropy of normalized squared centered singular values; bounded by n-1; dimension/sample-size dependent','cosine':'uncentered; shared offset can dominate, not standalone evidence of destroyed information','cell_geometry':'256 deterministic evenly spaced cells, no random search; within/between variance uses all cells','train_OOF':'OOF per fold is heldout only; combined metrics use one checkpoint per heldout patient'},'fold_results':results,'combined_OOF':{m:{'checkpoint':metrics(y,oof[m]),'same_seed_initialization':metrics(y,init_oof[m])} for m in oof},'train_fraction_OOF':{'logloss':float(log_loss(y,baseline_oof)),'AUROC':float(roc_auc_score(y,baseline_oof))},'all_input_files_unchanged':all(sha(p)==h for p,h in inputs.items()),'input_hashes':inputs}
 assert summary['all_input_files_unchanged'];put(OUT/'diagnosis.json',summary)
 rowsout=[]
 for r in results:
  for phase in ['initialization','checkpoint']:
   for split in ['train','OOF']:
    d=r['representations'][phase][split]
    for stage in ['RNA_raw_patient_means','RNA_log1p_patient_means','patient_mean_z','c_head_pre_relu','c_head_relu']:
     rowsout.append({'fold':r['fold'],'model':r['model'],'phase':phase,'split':split,'stage':stage,**d[stage]})
    for stage in ['RNA_scaled','FeatureEncoder','backbone_z']:
     rowsout.append({'fold':r['fold'],'model':r['model'],'phase':phase,'split':split,'stage':stage+'_patient_means',**d[stage]['patient_means'],'within_patient_variance':d[stage]['mean_within_patient_coordinate_variance'],'between_to_within':d[stage]['between_to_within_coordinate_variance']})
 pd.DataFrame(rowsout).to_csv(OUT/'representation_summary.csv',index=False)
 print(json.dumps({'status':'complete','all_input_files_unchanged':summary['all_input_files_unchanged'],'combined_OOF':summary['combined_OOF']}),flush=True)
if __name__=='__main__':main()
