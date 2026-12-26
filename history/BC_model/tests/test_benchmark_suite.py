"""Only in-memory synthetic controls. Never read the real cohort or labels."""
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

from bc_model import benchmark_suite as s
from bc_model.metrics import composition_jsd
from bc_model.task_protocol import REMODELING


def config():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/benchmark_public_v1.json').read_bytes())


def test_split_integrity_and_order_invariance():
    ids = list(map(str, range(142)))
    a = s.hash_folds(ids,5,3)
    assert np.bincount(a).tolist() == [29,29,28,28,28]
    assert np.array_equal(a,s.hash_folds(ids[::-1],5,3)[::-1])
    for bad in [ [([1,2],[2]),([2],[1])], [([1],[2]),([1],[2])], [([1],[2]),([], [1,2])]]:
        with pytest.raises(ValueError): s.split_folds([1,2],bad)


def test_field_graph_and_kernel():
    _aggregate_neighbors=pytest.importorskip('cc_public_kernel')._aggregate_neighbors
    x=np.arange(24,dtype=float).reshape(8,3)
    near, adj=s.field_graph(np.column_stack([np.arange(8)**2,np.zeros(8)]),2)
    assert not (near==np.arange(8)[:,None]).any()
    assert (adj!=adj.T).nnz==0
    actual=_aggregate_neighbors(adj,x,[1,2],['mean'])
    for i in range(len(x)):
        first=set(adj[i].indices)
        second=set().union(*(set(adj[j].indices) for j in first))-first-{i}
        for j, neighborhood in enumerate((first,second)):
            assert np.allclose(actual[i,3*j:3*(j+1)], x[list(neighborhood)].mean(0) if neighborhood else 0)
    with pytest.raises(ValueError):s.field_graph(np.zeros((2,2)),2)


def test_macro_and_jsd_match_independent_scorers():
    truth=np.array([1,1,2,3,3]);pred=np.array([1,2,2,3,4])
    f,cm=s.classification_scores(truth,pred,7)
    assert f==pytest.approx(f1_score(truth,pred,average='macro')) and cm.sum()==len(truth)
    a,b=np.eye(3),np.ones((3,3))
    assert np.mean(s.composition_errors(a,b))==pytest.approx(composition_jsd(a,b))
    with pytest.raises(ValueError):s.composition_errors(a,np.zeros_like(a))
    with pytest.raises(ValueError):s.classification_scores(truth,-pred,7)


def test_patient_summary_signs_missing_and_repeatability():
    cfg=config();folds=np.array([0,1,1]);spec=cfg['tracks']['stanford_annotation']
    scores={k:np.array([.4,.5,.6]) for k in spec['methods']}
    scores['field_mean_linear']=np.array([.6,.5,.7])
    got=s.summarize('stanford_annotation',folds,scores,cfg)
    assert got[1]['improvement']==pytest.approx(.1) and got[1]['wins']==2
    assert got==s.summarize('stanford_annotation',folds,scores,cfg)
    scores['field_mean_linear'][0]=np.nan
    with pytest.raises(ValueError):s.summarize('stanford_annotation',folds,scores,cfg)
    del scores['field_mean_linear']
    with pytest.raises(ValueError):s.summarize('stanford_annotation',folds,scores,cfg)


def test_crossfit_never_uses_held_targets_or_requires_a_pair_at_inference():
    x=np.arange(12).reshape(12,1); y=np.arange(12,dtype=float);y[4]=np.nan
    outer=np.arange(12)%3; inner=np.arange(12)%2
    predict=lambda data,target,test:np.full(len(test),np.mean(target))
    val,trace=s.crossfit_feature(x,y,outer,0,inner,predict)
    for row in trace:
        assert not set(row['fit']) & set(row['query'])
        assert 4 not in row['fit'] and (outer[row['fit']]!=0).all()
    y[outer==0]=10000
    other,_=s.crossfit_feature(x,y,outer,0,inner,predict)
    assert np.array_equal(val,other) and np.isfinite(other[4])
    with pytest.raises(ValueError):s.crossfit_feature(x,y,outer,0,np.ones(12),predict)


def test_regression_controls_dont_see_outer_target_or_border_in_core():
    pytest.importorskip('catboost')
    x=np.random.default_rng(7).random((18,4));y=np.arange(18,dtype=float);folds=np.arange(18)%3
    cfg=config(); a=s.regional_controls(x,y,folds,cfg)
    assert len(a)==10
    report=s.scalar_report(REMODELING,folds,y,a,'core_ridge')
    assert report['n_eligible']==18 and report['methods']['border_ridge']['score'] is not None
    x[folds==0,2]+=10;y[folds==0]+=100
    b=s.regional_controls(x,y,folds,cfg)
    for name in a:
        if not name.startswith('border'): assert np.array_equal(a[name][folds==0],b[name][folds==0])


def test_response_training_excludes_held_labels():
    pytest.importorskip('catboost');x=np.random.default_rng(8).random((18,5))
    y=np.arange(18)%2;folds=np.arange(18)%3;cfg=config()
    a=s.response_predictions(x,x,y,folds,cfg);y[folds==0]=0
    b=s.response_predictions(x,x,y,folds,cfg)
    for key in a:assert np.array_equal(a[key][folds==0],b[key][folds==0])
