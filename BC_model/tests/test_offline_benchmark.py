"""Synthetic tests only. No real submission, training or patient files."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from bc_model import offline_benchmark as api
from bc_model.benchmark_cli import main
from bc_model.benchmark_replay import _archive
from bc_model.task_protocol import ECOLOGY, REMODELING, RESPONSE

ROOT=Path(__file__).resolve().parents[1]


def sample(task=REMODELING):
    spec=dict(task=task,source='synthetic',window='future',endpoint='mock',unit='test',budget='baseline',
              methods=['baseline','ours'],reference='baseline')
    def records(values,column):
        return [dict(patient=f'private-{i}',fold=str(i%3),reason='not measured' if v is None else None,
                     **{column:v}) for i,v in enumerate(values)]
    return spec,records([0,1,1,0,None],'target'),{'baseline':records([.5]*4,'value'),
                                               'ours':records([.1,.8,.8,.1],'value')[::-1]}


def put(path,obj):
    path.write_text(json.dumps(obj),encoding='utf8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace(rows,lock='f'*64,method='ours'):
    return dict(design_sha256=lock,method=method,code_sha256='a'*64,config_sha256='b'*64,
                folds=[dict(fold=k,train_patients=[r['patient'] for r in rows if r['fold']!=k],state_sha256='c'*64)
                       for k in sorted({r['fold'] for r in rows})])


@pytest.mark.parametrize('task',[REMODELING,RESPONSE])
def test_one_command_both_sources(tmp_path,task):
    spec,truth,pred=sample(task)
    def run(*args):return main(list(map(str,args)))
    plan=tmp_path/'design.json';roster=tmp_path/'truth';s=tmp_path/'spec';out=tmp_path/'report'
    put(s,spec);put(roster,truth)
    assert run('freeze','--spec',s,'--roster',roster,'--out',plan)==0
    lock=hashlib.sha256(plan.read_bytes()).hexdigest()
    common=['--plan',plan,'--lock',lock];cmd=['score',*common,'--roster',roster,'--out',out]
    for name in ['ours','baseline']:
        inp=tmp_path/(name+'.raw');submission=tmp_path/name;put(inp,pred[name])
        receipt=tmp_path/(name+'.trace');put(receipt,trace(pred[name],lock,name))
        assert run('submit',*common,'--method',name,'--rows',inp,'--trace',receipt,'--out',submission)==0
        assert 'target' not in submission.read_text()
        cmd+=['--pred',submission,'--pred-sha256',hashlib.sha256(submission.read_bytes()).hexdigest()]
    assert run(*cmd)==0
    text=out.read_text(encoding='utf8');result=json.loads(text)
    assert 'private-' not in text and 'fold_scores' not in text and 'not measured' not in text
    assert result['predictions_pinned'] and result['n_excluded']==1 and result['n_eligible']==4
    assert result['rows'][1]['improvement']>0
    if task==REMODELING:
        assert result['rows'][1]['aux']['rmse']==pytest.approx(np.sqrt(.025))
    else:assert result['rows'][1]['aux']['auroc']==1
    assert run(*cmd)==2 and out.read_text(encoding='utf8')==text
    with (tmp_path/'ours').open('a') as f:f.write(' ')
    cmd[8]=tmp_path/'reject'
    assert run(*cmd)==2 and not (tmp_path/'reject').exists()


@pytest.mark.parametrize('mistake',['leak','omission','state','repeat','absent','unregistered','budget','method'])
def test_fail_closed_training_receipts(mistake):
    spec,_,pred=sample();rows=pred['ours'];rec=trace(rows)
    spec.update(roster_sha256='c'*64,fit_policy=dict.fromkeys(spec['methods'],'outer_train'))
    first=rec['folds'][0]
    if mistake=='leak':first['train_patients'].append('private-0')
    if mistake=='omission':first['train_patients'].pop()
    if mistake=='state':first['state_sha256']=None
    if mistake=='repeat':rec['folds'].append(first)
    if mistake=='absent':rec['folds'].pop()
    if mistake=='unregistered':spec['fit_policy']['ours']='no_fit'
    if mistake=='budget':rec['design_sha256']='d'*64
    if mistake=='method':rec['method']='baseline'
    with pytest.raises(ValueError):api.make_submission(spec,'f'*64,'ours',rows,rec)


def test_no_torch_or_training_imports():
    script="""import sys
sys.path.insert(0, 'src')
from bc_model.benchmark_cli import main
from bc_model import benchmark_spatial,benchmark_replay
assert not set(sys.modules).intersection({'torch','bc_model.model','bc_model.training','catboost','sklearn','bc_model.virtual_pipeline'})
"""
    subprocess.run([sys.executable,'-I','-B','-c',script],cwd=ROOT,check=True)


@pytest.mark.parametrize('source',['Zenodo:17065908','ＴＯＮＩＣ','T-O-N-I-C','NCT02499367',
                                   'zenodo.7990870','Neo_TRIP','hospital_tnbc_40'])
def test_restricted_early_rejection(tmp_path,source):
    spec,_,_=sample();spec['source']=source;path=tmp_path/'spec';put(path,spec)
    with pytest.raises(PermissionError):api.freeze(path,tmp_path/'never-read')


def test_joint_and_weak_output_adapter():
    args=dict(patient='p',fold='2',source='test',endpoint='R')
    doc=dict(format='bc-joint-inference-v1',status='completed',patient_key='p',baseline_domains=[dict(source_id='test')],
             context=dict(transition_mode='disabled',condition_name=None,endpoint_name='R',endpoint_id=1),
             response=dict(status='available',endpoint_name='R',endpoint_id=1,stage='baseline',probability=.7))
    assert api.response_row(doc,**args)==dict(patient='p',fold='2',value=.7,reason=None)
    with pytest.raises(ValueError):api.response_row(dict(doc,patient_key='other'),**args)
    with pytest.raises(ValueError):api.response_row(doc,**args,mode='drug',condition='unexpected')
    doc['response'].update(status='unavailable')
    assert api.response_row(doc,**args)['value'] is None
    weak=dict(source_id='test',endpoint_name='R',status='unavailable')
    assert api.response_row(weak,**args)['patient']=='p'
    with pytest.raises(ValueError):api.response_row(dict(weak,status='available',probability=.2),**args)


@pytest.mark.parametrize('metric', ['patient_macro_f1','field_patient_jsd'])
def test_spatial_route_no_scalar_coercion(metric):
    spec,truth,pred=sample(ECOLOGY);spec.update(roster_sha256='0'*64,n_classes=2,metric=metric)
    field=dict(cells=list('abcdefghi'),labels=[0]*9,field='f')
    graph=[[j for j in range(9) if j!=i] for i in range(9)]
    for r in truth[:-1]:r['target']=[dict(field,neighbors=graph) if metric=='field_patient_jsd' else field]
    for r in pred['baseline']:r['value']=[dict(field,labels=[1]*9)]
    for r in pred['ours']:r['value']=[field]
    assert api.evaluate(spec,truth,pred)['rows'][1]['improvement']==pytest.approx(1)
    pred['ours'][1]['value']=.1
    with pytest.raises(ValueError):api.evaluate(spec,truth,pred)


def test_archive_order_and_drift():
    slots=np.array([2,10,11]);folds=np.array([0,1,0]);y=np.arange(3,dtype=float)
    def raw(**change):
        buffer=io.BytesIO();data=dict(slots=slots,folds=folds,y=y,baseline=y+.5);data.update(change)
        np.savez(buffer,**data);return buffer.getvalue()
    assert set(_archive(raw(),['baseline'],slots,folds,y))=={'baseline'}
    for change in [dict(y=y+1),dict(slots=slots[::-1]),dict(folds=folds+1),dict(ours=y),dict(baseline=y[:1]),dict(baseline=y*np.nan)]:
        with pytest.raises(ValueError):_archive(raw(**change),['baseline'],slots,folds,y)


def test_incomplete_predictions_not_relabelled():
    spec,truth,pred=sample();spec['roster_sha256']='0'*64
    pred['ours'][0].update(value=None,reason='failed')
    r=api.evaluate(spec,truth,pred)
    assert len(r['rows'])==1 and r['failures']['ours']==1
    pred['baseline'][0]['value']=-1
    assert api.evaluate(spec,truth,pred)['rows'][0]['aux']['negative_predictions']==1
    pred['baseline'][0].update(value=None,reason='failed')
    assert api.evaluate(spec,truth,pred)['rows']==[]
