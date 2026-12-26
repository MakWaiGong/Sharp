import torch
import pytest
from bc_model.tme_hierarchy import RadialContext, summarize_specimen, future_loss
from bc_model.tme_jepa import TMEJEPA


def test_rigid_transform_and_row_rekeying():
    z,xy=torch.randn(17,8),torch.randn(17,2)
    edges=torch.cdist(xy,xy).argsort(1)[:,1:9]
    m=RadialContext(8)
    expected=m(z,xy,edges)
    perm=torch.randperm(len(z)); inverse=perm.argsort()
    rotated=xy[perm]@torch.tensor([[0.,1.],[-1.,0.]])+2
    torch.testing.assert_close(m(z[perm],rotated,inverse[edges[perm]])[inverse],expected)
    with pytest.raises(ValueError):
        m(z,xy,edges[:,:1].expand(-1,8))


def test_empty_and_overlapping_regions():
    net=TMEJEPA({'rna':8},d=8)
    fields=[torch.randn(3,8),torch.randn(7,8)]
    mask=[torch.ones(len(x),dtype=torch.bool) for x in fields]
    h=summarize_specimen(net,fields,dict(core=mask,all=mask,empty=[~m for m in mask]))
    assert set(h.regions)=={'core','all'}
    torch.testing.assert_close(h.regions['core'],h.fields.mean(0))
    torch.testing.assert_close(h.specimen,summarize_specimen(net,fields[::-1],{}).specimen)


def test_future_pairing_and_exclusion():
    net=TMEJEPA({'rna':6,'protein':9},d=8,condition_dim=2,projections=8)
    base={'a':{'rna':torch.randn(8)},'b':{'protein':torch.randn(8)},'c':{'rna':torch.randn(8)}}
    plans={k:torch.randn(2) for k in base}
    later={k:torch.randn(8,requires_grad=True) for k in ['b','a']}
    def loss(targets):
        return future_loss(net,base,targets,plans,target_name='protein',train_keys=set(base),
                           generator=torch.Generator().manual_seed(12))
    a=loss(later)
    torch.testing.assert_close(a,loss(dict(reversed(list(later.items())))))
    a.backward()
    assert later['a'].grad.norm()>0
    with pytest.raises(ValueError,match='nontraining'):
        loss(dict(later,held=torch.ones(8)))
    with pytest.raises(ValueError,match='insufficient'):
        loss({'b':later['b']})
