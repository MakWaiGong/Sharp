import itertools
import numpy as np
import pytest
import torch

from bc_model.tme_jepa import TMEJEPA, SIGReg, State


def test_sigreg_and_target_gradients():
    torch.manual_seed(15)
    reg = SIGReg(64)
    z = torch.randn(600,16,requires_grad=True)
    loss = reg(z)
    assert loss < reg(z*0)
    loss.backward()
    assert z.grad.norm()>0
    with pytest.raises(ValueError):
        reg(z[:1])
    net = TMEJEPA({'protein':8}, d=12,projections=8)
    x = torch.randn(11,8)
    total,tgt,_,stats=net.masked_objective('protein',x,torch.ones_like(x,dtype=torch.bool),sig_weight=0.)
    tgt.shared.retain_grad()
    total.backward()
    assert tgt.shared.grad.norm()>0 and stats[1]>0


def test_visible_subsets_and_condition_contract():
    net = TMEJEPA({'rna':6,'protein':5},image_channels=2,condition_dim=3,d=8,projections=8)
    b = 8
    x = torch.randn(b,2,5,5)
    state = {'image':net.image(x,x==x,torch.ones_like(x[:,:1],dtype=torch.bool))}
    for k,n in [('rna',6),('protein',5)]:
        v = torch.randn(b,n)
        state[k]=net.panels[k](v,v==v)
    present = {k:torch.ones(b,dtype=torch.bool) for k in state}
    for i in range(1,4):
        for keys in itertools.combinations(state,i):
            result=net.fuse({k:state[k] for k in keys},{k:present[k] for k in keys})
            masked=net.fuse(state,{k:present[k] & (k in keys) for k in state})
            torch.testing.assert_close(result,masked)
    with pytest.raises(ValueError):
        net.fuse(state,{k:~v for k,v in present.items()})
    with pytest.raises(ValueError):
        net.paired_objective(state,present,target_name='protein',target=state['protein'],paired=present['rna'],kind='cross')
    cross=net.subset_objective(state,present,target_name='protein',target=state['protein'],paired=present['protein'])
    future=net.paired_objective(state,present,target_name='rna',target=state['rna'],paired=present['rna'],
                                kind='future',condition=torch.randn(b,3))
    (future+cross).backward()
    assert net.predictor.condition.weight.grad.norm()>0 and net.panels['protein'].semantic.weight.grad.norm()>0
    with pytest.raises(ValueError):
        net.predictor(result,'future','rna')
    with pytest.raises(ValueError):
        net.predictor(result,'masked','rna',torch.ones(b,3))


def test_neighborhood_and_mask_invariants():
    net=TMEJEPA({'protein':8},d=12,projections=8)
    v,n=torch.randn(17,8),torch.randn(17,8,8)
    mask=torch.rand_like(v)>.1
    mask[:,0]=True
    v2=v.masked_fill(~mask,float('nan'))
    def logits(x,graph=None,flag=None):
        return net.classify(*net.local('protein',x,mask,graph,context_present=flag))
    torch.testing.assert_close(logits(v),logits(v2,(n,n==n),torch.zeros(17,dtype=torch.bool)))
    torch.testing.assert_close(logits(v,(n,n==n)),logits(v2,(n.flip(1),n==n)))
    assert not torch.allclose(logits(v),logits(v,(n,n==n)))


def test_real_optimizer_both_tracks_and_ema():
    from tools.tme_fit import RECIPES,train_encoder,encode
    rng=np.random.default_rng(1)
    x=rng.normal(size=(35,9)).astype('f')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.use_deterministic_algorithms(True)
    for name,mode in [('stanford','protein'),('gse','rna')]:
        y=np.arange(35)%7 if name=='stanford' else None
        g=rng.integers(0,len(x),(35,8)) if y is not None else None
        cfg=dict(RECIPES[name],warmup=1,joint=int(y is not None),batch=17,projections=8)
        for ema in (False,True):
            net,sc,state=train_encoder(x,y,None if g is None else x[g],cfg,'0',device,ema=ema)
            np.testing.assert_allclose(sc.mean_,x.mean(0,dtype=float))
            assert (state['loss_history'][:,2]==0).all()==ema
            assert all(not np.asarray(a).dtype.hasobject for a in state.values())
            pred=encode(net,sc,mode,x,np.arange(35),g,device)
            assert np.isfinite(pred).all() and pred.shape==((35,) if y is not None else (35,32))
