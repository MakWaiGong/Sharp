"""Independent saved-OOF verification. Reads authorized hospital-development outputs only."""
import csv,json,math,hashlib
from pathlib import Path
P=Path('/data/yat/BC/output/hospital_c_morphology_pilot_20261216')
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def score(y,p):
 assert len(y)==len(p) and all(v in (0,1) for v in y) and all(math.isfinite(v) and 0<=v<=1 for v in p)
 pos=sum(y);neg=len(y)-pos;pred=[int(v>=.5) for v in p];tp=sum(a==b==1 for a,b in zip(y,pred));tn=sum(a==b==0 for a,b in zip(y,pred));eps=1e-15
 return {'logloss':sum(-a*math.log(max(eps,min(1-eps,b)))-(1-a)*math.log(max(eps,min(1-eps,1-b))) for a,b in zip(y,p))/len(y),'Brier':sum((a-b)**2 for a,b in zip(y,p))/len(y),'AUROC':sum((a>b)+.5*(a==b) for a,ya in zip(p,y) if ya for b,yb in zip(p,y) if not yb)/(pos*neg),'sensitivity':tp/pos,'specificity':tn/neg,'balanced_acc':(tp/pos+tn/neg)/2,'TN':tn,'FP':neg-tn,'FN':pos-tp,'TP':tp,'n':len(y)}
def main():
 target=P/'independent_metrics_verification.json'
 if target.exists():raise FileExistsError(target)
 rows=read(P/'private/oof_predictions.csv');saved=read(P/'oof_metrics.csv');plan=json.loads((P/'frozen_plan.json').read_text());result=json.loads((P/'result.json').read_text())
 assert result['status']=='completed' and len(rows)==17 and len({r['patient_id'] for r in rows})==17
 y=[int(r['y']) for r in rows];assert sum(y)==8 and len(y)-sum(y)==9
 checked={}
 for method in plan['models']:
  got=score(y,[float(r[method]) for r in rows]);old=next(r for r in saved if r['model']==method)
  assert all(abs(float(old[k])-v)<1e-8 for k,v in got.items()),method
  checked[method]=got
 for fold in range(3):
  sc=json.loads((P/'scalers'/f'fold{fold}.json').read_text());tr=set(sc['train_patients']);te=set(sc['heldout_patients']);expected={r['patient_id'] for r in rows if int(r['fold'])==fold}
  assert not tr&te and te==expected and tr|te=={r['patient_id'] for r in rows}
 evidence=json.loads((P/'parameter_update_evidence.json').read_text());assert len(evidence)==6
 for fold in range(3):
  es=[r for r in evidence if r['fold']==fold];assert len(es)==2 and len({r['initial_parameters_sha256'] for r in es})==1
  assert all(r['optimizer_steps']==25 and r['gradient_finite_all_steps'] and r['changed_tensors']>0 for r in es)
 out={'status':'passed','unique_patients':17,'pcr':8,'non_pcr':9,'metric_tolerance':1e-8,'metrics':checked,'patient_fold_isolation':True,'paired_initialization_identical':True,'gradient_and_update_records_verified':True,'training_performed_by_this_verifier':False,'raw_image_gain_tested':False,'notice':'Hospital development OOF only. This checks saved declarations/metrics, not clinical adjudication or independent external validity.'}
 with target.open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
