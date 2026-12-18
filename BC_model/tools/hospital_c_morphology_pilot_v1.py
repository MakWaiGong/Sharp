#!/usr/bin/env python3
"""Archived hospital pilot; only the synthetic self-test remains available."""
from __future__ import annotations
import sys
if __name__ == '__main__' and sys.argv[1:] != ['selftest']:
    raise SystemExit('Archived: hospital data are sealed; only selftest is available. See docs/TASK_PROTOCOL.md.')
import csv, gzip, hashlib, io, json, random
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bc_model.feature_registry import FeatureRegistry
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.patient_input_v2 import PatientBlockInput, build_patient_bags
from bc_model.joint_model import JointBCModel
ENDPOINT = 'synthetic_only'

def require(ok,msg):
    if not ok: raise ValueError(msg)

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

def make_bags(row,dat,x,reg,split,*,synthetic=False):
    if not synthetic or row.get('path') != 'synthetic':
        raise PermissionError('Hospital data are sealed; synthetic self-test only')
    pid=row['patient_id'];sid=row['sample_id'];ids=tuple(dat['unit_ids'].tolist());n=len(ids)
    b=ObservationBlock(x=torch.tensor(x,dtype=torch.float32),feature_ids=torch.arange(54),feature_mask=torch.tensor(dat['mask'],dtype=torch.bool),sample_id=sid,patient_id=pid,metadata={'input_phase':'baseline','spatial_unit':'cell'})
    item=PatientBlockInput(b,'synthetic','memory','synthetic',pid,'baseline','baseline',split,pid,'cell',ids,(pid,)*n,('baseline',)*n,('synthetic',)*n)
    result=build_patient_bags([item],reg,bag_size=128,n_bags=4,seed=0,task='remodeling_assisted_response')
    require(sum(b.n_obs for b in result.bags)==n,'patient bag coverage loss')
    require(all(b.pos is None and not b.targets for b in result.bags),'unsafe bag payload')
    ready=tuple(replace(b,metadata={**b.metadata,'condition_names':['__no_trained_condition__'],'response_endpoint_names':[ENDPOINT]}) for b in result.bags)
    return item,ready

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel();sens=tp/(tp+fn);spec=tn/(tn+fp)
    return {'logloss':float(log_loss(y,p,labels=[0,1])),'Brier':float(brier_score_loss(y,p)),'AUROC':float(roc_auc_score(y,p)),'sensitivity':float(sens),'specificity':float(spec),'balanced_acc':float((sens+spec)/2),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'n':len(y)}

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
            row={'patient_id':'synthetic_p','sample_id':'synthetic_s','path':'synthetic'};d={'unit_ids':np.array(['u'+str(i) for i in range(8)]),'mask':np.ones((8,54),bool)};item,bags=make_bags(row,d,np.ones((8,54),np.float32),reg,'train',synthetic=True)
            before=parameter_hash(a);opt=torch.optim.Adam(a.parameters(),lr=.001);loss=nn.functional.binary_cross_entropy_with_logits(a(bags,torch.zeros(5)),torch.tensor(1.));loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in a.parameters() if p.grad is not None));opt.step();self.assertNotEqual(before,parameter_hash(a));self.assertTrue(torch.isfinite(b(bags,torch.ones(5))))
        def test_missing_mask(self):
            x=np.array([[np.nan,0.,2.]],np.float32);mask=np.isfinite(x);transport=np.where(mask,x,0);self.assertFalse(mask[0,0]);self.assertTrue(mask[0,1]);self.assertEqual(transport[0,0],0)
    res=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Safety));require(res.wasSuccessful(),'synthetic tests failed')

if __name__=='__main__':
    selftest()
