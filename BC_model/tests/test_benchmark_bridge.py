"""Producer-side inference contract. Synthetic forward passes only, not fitted OOF results."""
from dataclasses import replace

from test_joint_inference import context, ledger, model, obs, predict
from bc_model.offline_benchmark import response_row, evaluate


def test_joint_model_and_baseline_share_scoring(model):
    spec=dict(task='remodeling_assisted_response',source='synthetic-only',window='baseline',
              endpoint='pCR',unit='probability',budget='synthetic',roster_sha256='0'*64,
              methods=['static','joint'],reference='static')
    roster=[];pred={'static':[],'joint':[]}
    for i in range(4):
        person,fold=f'private-{i}',str(i%2)
        observation=obs(model)
        observation.update(patient_key=person, isolation_key='patient:'+person, split='validation',
                           block=replace(observation['block'],patient_id=person))
        observations=[observation]
        coverage=ledger(model,observations,c=[context(model,'disabled',None)])
        out=predict(model,observations,coverage,endpoint_name='pCR')
        pred['joint'].append(response_row(out,patient=person,fold=fold,source=spec['source'],endpoint=spec['endpoint']))
        pred['static'].append(dict(patient=person,fold=fold,value=.5,reason=None))
        roster.append(dict(patient=person,fold=fold,target=i//2,reason=None))
    report=evaluate(spec,roster,pred)
    assert [r['method'] for r in report['rows']]==spec['methods']
    assert report['failures']=={'static':0,'joint':0} and 'private-' not in str(report)
