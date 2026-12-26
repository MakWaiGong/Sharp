"""Read the explicitly exported development bags and verify untrained patient forward; no fit."""
from pathlib import Path
import argparse, collections, hashlib, json
import numpy as np
import torch
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.joint_model import JointBCModel

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def weights(m):
 h=hashlib.sha256()
 for n,p in m.named_parameters(): h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);args=ap.parse_args();root=args.input.resolve();out=root/'forward_acceptance.json'
 if out.exists():raise FileExistsError(out)
 manifest=json.loads((root/'manifest.json').read_text()); reg=FeatureRegistry.load(root/manifest['registry'])
 assert reg.sha256==manifest['registry_sha256']
 torch.set_num_threads(1);torch.manual_seed(0)
 cfg=ModelConfig(n_features=reg.n_features,feature_registry_sha256=reg.sha256,d_model=16,n_regions=4,n_layers_base=1,n_layers_transition=1,n_conditions=1,n_response_endpoints=1,use_pi_branch=False,dropout=0.,k_neighbors=4)
 model=JointBCModel(cfg,reg,condition_names=['__no_trained_condition__'],response_endpoint_names=['GSE246613_source_R_NR']).eval();before=weights(model)
 groups=collections.defaultdict(list); roles={};global_ids=set();artifact_hash={};ncells=0
 for row in manifest['bags']:
  assert row['partition'] in ('train','validation') and row['input_phase']=='baseline'
  patient=row['patient_key'];assert roles.setdefault(patient,row['partition'])==row['partition']
  p=(root/row['path']).resolve();assert p.is_relative_to(root) and p.suffix=='.npz';assert sha(p)==row['sha256'];artifact_hash[row['path']]=row['sha256']
  with np.load(p,allow_pickle=False) as z:
   x=torch.tensor(z['x'].copy());mask=torch.tensor(z['feature_mask'].copy(),dtype=torch.bool);keys=z['feature_keys'].tolist();ids=z['feature_ids'].tolist();units=z['unit_ids'].tolist()
  assert len(units)==x.shape[0] and x.shape[1]==54 and keys==[reg.keys[i] for i in ids];assert np.array_equal(np.array(reg.encode(keys)),ids)
  assert not global_ids.intersection(units) and len(units)==len(set(units));global_ids.update(units);ncells+=len(units)
  b=ObservationBlock(x=x,feature_ids=torch.tensor(ids,dtype=torch.long),feature_mask=mask,sample_id=row['sample_id'],patient_id=patient,modality='rna',metadata={'input_phase':'baseline','spatial_unit':'cell','feature_index_scope':'frozen_train_registry','registry_sha256':reg.sha256,'registry_n_features':reg.n_features,'selected_canonical_keys':keys,'condition_names':['__no_trained_condition__'],'response_endpoint_names':['GSE246613_source_R_NR']})
  b.validate(cfg);groups[patient].append(b)
 rows=[]
 with torch.no_grad():
  for patient,bags in sorted(groups.items()):
   o=model.forward_context(bags,transition_mode='disabled');logit=o['response_logit'];assert logit.ndim==0 and torch.isfinite(logit) and not logit.requires_grad
   assert len(o['blocks'])==len(bags) and all(torch.isfinite(v['baseline'].z).all() and v['conditional'] is None and v['baseline'].spatial_enabled is False for v in o['blocks'])
   rows.append({'patient_key':patient,'partition':roles[patient],'bags':len(bags),'cells':sum(b.n_obs for b in bags),'finite_patient_logit':True,'spatial_enabled':False,'conditional_enabled':False})
 assert len(rows)==22 and collections.Counter(roles.values())=={'train':18,'validation':4} and ncells==9314 and weights(model)==before
 report={'status':'passed','patients':22,'bags':len(manifest['bags']),'cells':ncells,'rows':rows,'training':False,'optimizer_created':False,'checkpoint_loaded':False,'scaler_fit':False,'parameter_hash_before':before,'parameter_hash_after':weights(model),'parameters_unchanged':True,'manifest_sha256':sha(root/'manifest.json'),'script_sha256':sha(Path(__file__)),'bag_hashes':artifact_hash,'interpretation':'Random initialized eval/no_grad: input/readback and finite patient forward only, no valid response probabilities or clinical performance. All 22 are authorized development inputs; no protected raw data is read.'}
 with out.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
 print(json.dumps({k:report[k] for k in ('status','patients','bags','cells','training','parameters_unchanged')}))
if __name__=='__main__':main()
