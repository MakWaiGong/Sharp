"""Synthetic independence and coverage checks. Never open real patient files."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def ext(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    import stanford_extension
    return stanford_extension


def test_double_exclusion_and_frozen_held_predictions(ext):
    fold = np.repeat(np.arange(5), 14)
    x = np.arange(len(fold))[:,None]
    selected = (x[:,0] % 14 < 7)
    y = x[:,0] % 7
    frozen = np.full(len(fold),6)
    calls = []
    def probe(train, target, query, strength):
        train,query = train[:,0],query[:,0]
        held = set(fold[query])
        assert not held.intersection(fold[train]) and len(held) == 2
        assert selected[train].all() and np.array_equal(target,y[train])
        calls.append(held)
        return np.eye(7)[np.full(len(query),sum(held)%7)]
    result,trace = ext.nested_predictions(x,y,selected,fold,frozen,.1,probe)
    assert len(calls) == len(trace) == 10
    for k in range(5):
        for j in range(5):
            assert (result[k,fold == j] == (6 if k == j else (j+k)%7)).all()
    with pytest.raises(ValueError,match='class support'):
        ext.nested_predictions(x,y,selected & (y!=1),fold,frozen,.1,probe)


def test_inductive_dictionary_does_not_fit_held_centers(ext):
    rng = np.random.default_rng(78)
    x = rng.normal(size=(600,4))
    train = np.arange(600) < 500
    a,b,_ = ext.dictionary_features(x,None,train,~train,20)
    x[~train] += 20
    c,d,_ = ext.dictionary_features(x,None,train,~train,20)
    assert np.array_equal(a,c) and not np.allclose(b,d)
    assert a.shape == (500,12) and np.allclose(a.sum(1),1)


def test_trace_checks_all_patient_partitions(ext):
    from verify_stanford_extension import verify_trace
    folds = np.arange(10)%5
    patient = np.arange(10)
    selected = np.ones(10,dtype=bool)
    trace = dict(inner=[dict(held=list(pair),fit=6,query=4) for pair in combinations(range(5),2)],
                 outer=[dict(fold=k,train=np.flatnonzero(folds!=k).tolist(),test=[k,k+5],
                             em=dict.fromkeys(ext.MIX,5)) for k in range(5)])
    verify_trace(trace,folds,patient,selected)
    trace['outer'][1]['train'].append(1)
    with pytest.raises(ValueError,match='fold drift'):
        verify_trace(trace,folds,patient,selected)
    trace['inner'].pop()
    with pytest.raises(ValueError,match='cross-fitting'):
        verify_trace(trace,folds,patient,selected)
