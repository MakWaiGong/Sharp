"""Synthetic CLI round trip. No cohort or model files. Never use this to fabricate training traces."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path,data):
    with path.open('x',encoding='utf8') as stream:
        json.dump(data,stream,allow_nan=False)
    return path


def run(entry, out):
    out.mkdir(exist_ok=False,parents=True)
    def command(*args):
        result=subprocess.check_output([sys.executable,'-I','-B',str(entry),*map(str,args)])
        return json.loads(result)['sha256']

    spec=dict(task='treatment_remodeling',source='synthetic_only',window='baseline_to_next',
              endpoint='synthetic_density',unit='mock_density',budget='one_baseline_scalar',
              methods=['identity','train_mean'],reference='identity',
              fit_policy={'identity':'no_fit','train_mean':'outer_train'})
    roster=[dict(patient=f'sim{i}',fold=str(i%3),target=y,reason=None)
            for i,y in enumerate([0.,1.,2.,1.,2.,3.])]
    truth=dump(out/'roster.json',roster)
    plan=out/'plan.json'
    lock=command('freeze','--spec',dump(out/'spec.json',spec),'--roster',truth,'--out',plan)
    bindings=['--plan',plan,'--lock',lock];pairs=[]
    for method in spec['methods']:
        rows=[];trace=dict(method=method,design_sha256=lock,code_sha256=digest(Path(__file__).read_bytes()),
                           config_sha256=digest(method.encode()),folds=[])
        for k in ('0','1','2'):
            train=[v for v in roster if v['fold']!=k] if method=='train_mean' else []
            mean=sum(v['target'] for v in train)/len(train) if train else None
            trace['folds'].append(dict(fold=k,train_patients=[v['patient'] for v in train],
                                       state_sha256=digest(json.dumps(mean).encode()) if train else None))
            for i,v in enumerate(roster):
                if v['fold']==k:
                    rows.append(dict(patient=v['patient'],fold=k,value=mean if train else float(i%3),reason=None))
        submitted=out/(method+'.json')
        h=command('submit',*bindings,'--method',method,'--rows',dump(out/(method+'.rows.json'),rows),
                  '--trace',dump(out/(method+'.trace.json'),trace),'--out',submitted)
        pairs.extend(['--pred',submitted,'--pred-sha256',h])
    report=out/'report.json'
    command('score',*bindings,'--roster',truth,*pairs,'--out',report)
    result=json.loads(report.read_bytes())
    if result['rows'][0]['score']!=.5 or not result['declared_folds_checked']:
        raise ValueError('synthetic score drift')
    print('synthetic only:',[(r['method'],r['score']) for r in result['rows']])


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
