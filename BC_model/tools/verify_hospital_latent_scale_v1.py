"""Independent saved-evidence verification; no training or raw clinical data access."""
import json,csv,math
from pathlib import Path
import numpy as np
P=Path('/data/yat/BC/output/hospital_c_latent_scale_ablation_20261216')
def j(p):return json.loads(p.read_text())
def metrics(y,logits):
 p=1/(1+np.exp(-logits));pos=int(y.sum());neg=len(y)-pos;d=p>=.5;tp=int(((y==1)&d).sum());tn=int(((y==0)&~d).sum())
 return {'logloss':float(np.mean(np.logaddexp(0,logits)-y*logits)),'Brier':float(np.mean((p-y)**2)),'AUROC':sum((a>b)+.5*(a==b) for a in p[y==1] for b in p[y==0])/(pos*neg),'balanced_acc':(tp/pos+tn/neg)/2}
def main():
 out=P/'independent_verification.json'
 if out.exists():raise FileExistsError(out)
 summary=j(P/'summary.json');assert summary['status']=='complete' and summary['total_steps']==150
 with (P/'private/oof_predictions.csv').open() as f:rows=list(csv.DictReader(f))
 ids=[r['patient_id'] for r in rows];assert len(ids)==len(set(ids))==17
 y=np.array([int(r['y']) for r in rows]);assert y.sum()==8
 values={}
 for b in ['frozen_z_raw','frozen_z_train_standardized']:
  l=np.array([float(r[b+'_logit']) for r in rows]);assert np.isfinite(l).all();values[b]=metrics(y,l)
  for key,v in values[b].items():assert abs(v-summary['combined_OOF'][b][key])<1e-8
 for fold in range(3):
  p=P/'private'/f'fold{fold}';fit=j(p/'fit_ids.json');sc=j(p/'latent_scaler.json');fr=j(P/f'fold{fold}_summary.json')
  assert set(fit['train']).isdisjoint(fit['heldout']) and set(fit['train'])|set(fit['heldout'])==set(ids)
  assert set(fit['heldout'])=={r['patient_id'] for r in rows if int(r['fold'])==fold}
  assert sc['fit_ids']==fit['train'] and sc['heldout_ids']==fit['heldout']
  with np.load(p/'frozen_patientmean_z.npz',allow_pickle=False) as z:pid=z['patient_ids'].tolist();v=z['z'].astype(np.float64)
  tr=[pid.index(i) for i in fit['train']];np.testing.assert_allclose(v[tr].mean(0),sc['mean'],atol=1e-12,rtol=1e-12);np.testing.assert_allclose(np.maximum(v[tr].std(0),1e-6),sc['scale'],atol=1e-12,rtol=1e-10)
  assert fr['encoder_state_sha256_before']==fr['encoder_state_sha256_after'] and fr['entire_source_model_state_unchanged'] and fr['scaler_unchanged_during_fits']
  bs=fr['branches'];assert bs['frozen_z_raw']['initial_state_sha256']==bs['frozen_z_train_standardized']['initial_state_sha256']
 result={'status':'passed','unique_OOF_patients':17,'fits':6,'steps':150,'train_only_scaler_independently_recalculated':True,'fold_isolation_checked':True,'paired_head_initialization_and_frozen_encoder_records_checked':True,'metrics':values,'training':False,'limitation':'Saved-statistics and prediction checks; not a new performance validation or clinical endorsement.'}
 with out.open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
