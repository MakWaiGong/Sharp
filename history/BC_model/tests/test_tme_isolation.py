"""Synthetic counterfactuals of the static runner's train/test boundary."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import pytest

with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'tools'),*sys.path]):
    import tme_fit as fit
    from tme_check import internal_report, effective_rank
    from tme_run import partitions


def test_report_view_is_reversible_and_nonmutating():
    report={'rows':[{'aux':{'n_cells':50,'n_fields':2,'confusion':[[5,2],[4,39]]}}]}
    internal=internal_report(report)
    assert internal['rows'][0]['aux']==dict(cells=50,fields=2,confusion=[[5,2],[4,39]])
    assert report['rows'][0]['aux']['n_cells']==50
    assert effective_rank(np.zeros((10,3)))==0
    assert abs(effective_rank(np.eye(5))-4)<1e-10


def test_gse_never_reads_held_labels_or_fits_held_features():
    rng=np.random.default_rng(3)
    d=SimpleNamespace(x=rng.normal(size=(240,12)).astype('f'),patients=np.repeat([str(i) for i in range(8)],30),
                      folds={str(i):str(i//4) for i in range(8)},outcomes={str(i):i%2 for i in range(4,8)})
    cfg=dict(fit.RECIPES['gse'],projections=8,warmup=1,batch=32)
    k,train,test,ids=next(partitions(d,False))
    assert ids==sorted(d.outcomes)
    def states():
        return {m:s for m,_,s in fit.gse_fold(d,train,test,k,cfg,'cpu')}
    a=states()
    d.x[test]+=100
    b=states()
    for m in a:
        for key in a[m]:
            np.testing.assert_array_equal(a[m][key],b[m][key])


def test_stanford_fold_never_reads_held_labels_and_rejects_cross_graph():
    rng=np.random.default_rng(27)
    n=84
    x=rng.normal(size=(n,12)).astype('f')
    graph=np.array([[(i+j)%42+42*(i//42) for j in range(1,9)] for i in range(n)])
    # No y for the last 42 rows: a held label read would raise immediately.
    d=SimpleNamespace(x=x,patients=np.repeat(['a','b'],42),fields=np.repeat(['f','g'],42),neighbors=graph,
                      permuted=graph[:,::-1],labels=np.arange(42)%7,seed=1,linear_C=.1)
    cfg=dict(fit.RECIPES['stanford'],projections=8,warmup=1,joint=1,batch=14)
    def run():
        with patch.object(fit,'dictionary',return_value=(np.zeros(42,dtype=int),{})):
            return {m:v for m,v,_ in fit.stanford_fold(d,np.arange(42),np.arange(42,n),'1',cfg,'cpu')}
    assert set(run())==set(cfg['methods'])
    graph[2,0]=43
    with pytest.raises(ValueError,match='graph boundary'):
        run()
