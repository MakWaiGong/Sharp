import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from bc_model.basic_input import load_basic, masked_view, train_basic, predict_basic, build_edges
from bc_model.basic_cli import main

class TestBasicInput(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.x = np.array([[1, 2, 99], [4, 5, 6], [7, 0, 9]], dtype=np.float32)
        self.mask = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=bool)
        self.path = self.save('a', unit='cell')

    def tearDown(self): self.tmp.cleanup()

    def save(self, name, unit='roi', **overrides):
        path = self.root / (name + '.npz')
        values = dict(x=self.x, feature_keys=np.array(['RNA:A', 'RNA:B', 'RNA:C']),
                      feature_mask=self.mask, metadata=np.array('{"unit":"%s"}' % unit))
        values.update(overrides); np.savez(path, **values)
        return path

    def test_shared_registry_mixed_units_and_masks(self):
        a = load_basic(self.path)
        b = load_basic(self.save('b', unit='spot', feature_keys=np.array(['RNA:C', 'RNA:D', 'RNA:A'])))
        c = load_basic(self.save('c', unit='roi'))
        torch.manual_seed(0)
        model, losses = train_basic([a,b,c], epochs=3, seed=0)
        self.assertEqual(model.registry.keys, ('RNA:A', 'RNA:B', 'RNA:C', 'RNA:D'))
        self.assertEqual(len(losses), 3)
        self.assertEqual(predict_basic(model, a).shape, (3,3))
        self.assertEqual(predict_basic(model, b).shape, (3,3))
        self.assertEqual(predict_basic(model, c).shape, (3,3))
        from bc_model.basic_input import BasicReconstructor
        torch.manual_seed(0); original = BasicReconstructor(model.registry)
        self.assertTrue(any(not torch.equal(x,y) for x,y in zip(model.parameters(),original.parameters())))
        unknown = load_basic(self.save('unknown', feature_keys=np.array(['RNA:A','RNA:B','RNA:Z'])))
        with self.assertRaises(ValueError): predict_basic(model, unknown)
        x=torch.tensor(self.x); measured=torch.tensor(self.mask)
        inputs,visible,target=masked_view(x,measured)
        self.assertTrue(torch.all(target <= measured)); self.assertTrue(torch.all(visible.sum(1)>=1))
        self.assertTrue(torch.all(inputs[~visible]==0))
        altered=x.clone(); altered[~visible]=1000000
        model.eval(); torch.testing.assert_close(model(x,visible,a),model(altered,visible,a))
        # Measured zero has a presence embedding and is not an unmeasured zero.
        x0=torch.tensor([[0.,2.,3.]]); m1=torch.tensor([[True,True,True]]); m2=torch.tensor([[False,True,True]])
        d=load_basic(self.save('one', x=x0.numpy(), feature_mask=m1.numpy()))
        self.assertFalse(torch.allclose(model(x0,m1,d),model(x0,m2,d)))

    def test_spatial_actual_effect_isolation_and_hidden_neighbors(self):
        x=np.array([[i, i+2, i+3] for i in range(12)],dtype=np.float32)
        pos=np.array([[i,0] for i in range(6)] + [[i,1] for i in range(6)],dtype=np.float32)
        groups=np.array(['a']*6+['b']*6)
        path=self.save('sp', unit='roi', x=x, feature_mask=np.ones_like(x,dtype=bool), pos=pos, group_ids=groups)
        d=load_basic(path); edges=build_edges(d).numpy()
        self.assertTrue(np.all(groups[edges[0]]==groups[edges[1]]))
        model,_=train_basic([d],epochs=1); model.eval()
        visible=torch.ones_like(torch.tensor(x),dtype=torch.bool); visible[1,1]=False
        xt=torch.tensor(x); out=model(xt,visible,d).detach()
        altered=xt.clone(); altered[1,1]=100000
        torch.testing.assert_close(out,model(altered,visible,d))
        changed=xt.clone(); changed[6:]+=999
        torch.testing.assert_close(out[:6],model(changed,visible,d)[:6])
        p2=pos.copy(); p2[5,0]=0.1
        d2=load_basic(self.save('sp2',unit='roi',x=x,feature_mask=np.ones_like(x,dtype=bool),pos=p2,group_ids=groups))
        self.assertFalse(torch.allclose(out,model(xt,visible,d2)))
        no_pos=load_basic(self.save('np',unit='roi',x=x,feature_mask=np.ones_like(x,dtype=bool),group_ids=groups))
        self.assertEqual(build_edges(no_pos).numel(),0)
        no_group=load_basic(self.save('ng',unit='roi',x=x,feature_mask=np.ones_like(x,dtype=bool),pos=pos))
        self.assertEqual(build_edges(no_group).numel(),0)
        self.assertFalse(torch.allclose(out,model(xt,visible,no_pos)))

    def test_invalid_inputs(self):
        d=load_basic(self.save('single',feature_mask=np.array([[1,0,0]]*3,dtype=bool)))
        with self.assertRaises(ValueError): train_basic(d)
        path=self.root/'bad.npz'; np.savez(path,x=self.x,feature_keys=np.array(['RNA:A','RNA:B','RNA:C']),metadata=np.array('{"unit":"cell"}'))
        with self.assertRaises(ValueError): load_basic(path)
        with self.assertRaises(ValueError): load_basic(self.save('group',group_ids=np.array(['p1','p2','unknown'])))

    def test_cli_trust_and_no_overwrite(self):
        ckpt=self.root/'m.pt'; out=self.root/'out.npz'
        extra=self.save('extra',unit='spot',feature_keys=np.array(['RNA:A','RNA:B','RNA:D']))
        main(['train',str(self.path),str(ckpt),'--extra-input',str(extra),'--epochs','1'])
        before=ckpt.read_bytes()
        with self.assertRaises(FileExistsError): main(['train',str(self.path),str(ckpt),'--epochs','1'])
        self.assertEqual(before,ckpt.read_bytes())
        with self.assertRaises(ValueError): main(['predict',str(self.path),str(ckpt),str(out)])
        legacy=self.root/'legacy.pt'; legacy.write_bytes(b'not a zip checkpoint')
        with self.assertRaises(ValueError): main(['predict',str(self.path),str(legacy),str(out),'--trust-checkpoint'])
        main(['predict',str(self.path),str(ckpt),str(out),'--trust-checkpoint'])
        with np.load(out,allow_pickle=False) as f: self.assertEqual(f['reconstruction'].shape,(3,3))


    def test_transfer_encoder_to_real_bc_model(self):
        from bc_model.basic_input import transfer_encoder_to_bc_model
        from bc_model.model import BCModel
        from bc_model.schemas import ModelConfig
        from bc_model.feature_registry import FeatureRegistry
        data = load_basic(self.path)
        source, _ = train_basic(data, epochs=1)
        reg = source.registry
        target = BCModel(ModelConfig(n_features=reg.n_features, feature_registry_sha256=reg.sha256), reg)
        original_heads = {k: v.clone() for k,v in target.heads.state_dict().items()}
        original_hierarchy = target.backbone.type_embedding.detach().clone()
        result = transfer_encoder_to_bc_model(source, target)
        self.assertEqual(result['transferred'], 'backbone.encoder')
        for k, v in source.encoder.state_dict().items():
            torch.testing.assert_close(v, target.backbone.encoder.state_dict()[k])
        for k, v in original_heads.items():
            torch.testing.assert_close(v, target.heads.state_dict()[k])
        torch.testing.assert_close(original_hierarchy, target.backbone.type_embedding)
        wrong = FeatureRegistry.from_training_keys(reg.keys, reference_version='other-reference')
        other = BCModel(ModelConfig(n_features=wrong.n_features, feature_registry_sha256=wrong.sha256), wrong)
        before = {k:v.clone() for k,v in other.backbone.encoder.state_dict().items()}
        with self.assertRaises(ValueError): transfer_encoder_to_bc_model(source, other)
        for k,v in before.items(): torch.testing.assert_close(v,other.backbone.encoder.state_dict()[k])
        different = BCModel(ModelConfig(n_features=reg.n_features, feature_registry_sha256=reg.sha256,
                                        dropout=0.2), reg)
        before = {k:v.clone() for k,v in different.backbone.encoder.state_dict().items()}
        with self.assertRaises(ValueError): transfer_encoder_to_bc_model(source, different)
        for k,v in before.items(): torch.testing.assert_close(v,different.backbone.encoder.state_dict()[k])


    def test_coverage_masks_untrained_features_and_excludes_singletons(self):
        from bc_model.basic_input import predict_with_mask
        x=np.array([[1.,2.,0.],[4.,5.,7.]],dtype=np.float32)
        mask=np.array([[1,1,0],[1,1,0]],dtype=bool)
        d=load_basic(self.save('cover', unit='cell', x=x, feature_mask=mask))
        single=load_basic(self.save('single_extra',unit='spot',x=np.array([[3.,0.]],dtype=np.float32),feature_mask=np.array([[1,0]],dtype=bool),feature_keys=np.array(['RNA:Z','RNA:Q'])))
        model,_=train_basic([d,single],epochs=5,seed=0)
        self.assertNotIn('RNA:Z',model.registry.keys)
        values,coverage=predict_with_mask(model,d)
        self.assertFalse(coverage[2]); self.assertTrue(np.isnan(values[:,2]).all())
        self.assertEqual(model.target_counts[0,model.registry.encode(['RNA:C'])[0]].item(),0)
        d_spot=load_basic(self.save('otherunit',unit='spot',x=x,feature_mask=mask))
        values,coverage=predict_with_mask(model,d_spot)
        self.assertFalse(coverage.any()); self.assertTrue(np.isnan(values).all())
        self.assertGreater(model.visible_counts[0].sum().item(),0)

    def test_mask_sampling_is_not_column_biased(self):
        n=12000
        x=torch.ones((n,3)); measured=torch.ones_like(x,dtype=torch.bool)
        _,_,target=masked_view(x,measured,probability=0.01,generator=torch.Generator().manual_seed(19))
        freq=target.float().mean(0)
        self.assertLess((freq.max()-freq.min()).item(),0.025)
        perm=torch.tensor([2,0,1])
        _,_,target2=masked_view(x[:,perm],measured[:,perm],probability=0.99,generator=torch.Generator().manual_seed(20))
        freq2=target2.float().mean(0)
        self.assertLess((freq2.max()-freq2.min()).item(),0.025)

    def test_cli_bounds_before_loading(self):
        from unittest.mock import patch
        import bc_model.basic_cli as cli
        out=self.root/'never.pt'
        with patch.object(cli,'load_basic', wraps=cli.load_basic) as loader:
            with self.assertRaises(ValueError):
                cli.main(['train',str(self.path),str(out)]+sum((['--extra-input',str(self.path)] for _ in range(32)),[]))
            self.assertEqual(loader.call_count,0)
        with patch.object(cli,'inspect_basic_size',side_effect=[1,cli.MAX_CELLS]), patch.object(cli,'load_basic',wraps=cli.load_basic) as loader:
            with self.assertRaises(ValueError): cli.main(['train',str(self.path),str(out),'--extra-input',str(self.path)])
            self.assertEqual(loader.call_count,1)

    def test_many_groups_no_edges(self):
        x=np.ones((3000,2),dtype=np.float32)
        data=load_basic(self.save('groups', x=x, feature_mask=np.ones_like(x,dtype=bool), feature_keys=np.array(['RNA:A','RNA:B']),pos=np.zeros((3000,2),dtype=np.float32),group_ids=np.array([f'g{i}' for i in range(3000)])))
        self.assertEqual(build_edges(data).numel(),0)


    def test_malicious_npy_shapes_rejected_before_numpy_load(self):
        import io
        import zipfile
        from unittest.mock import patch
        with zipfile.ZipFile(self.path) as z:
            members = {name: z.read(name) for name in z.namelist()}
        for name, dtype in [('feature_keys.npy', '<U4'), ('feature_mask.npy', '|b1'),
                            ('metadata.npy', '<U4'), ('pos.npy', '<f4'), ('group_ids.npy', '<U4'),
                            ('x.npy', '<f4')]:
            buf = io.BytesIO()
            np.lib.format.write_array_header_1_0(buf, {'descr':dtype,'fortran_order':False,'shape':(10**12,)})
            bad = self.root / (name + '.zip')
            with zipfile.ZipFile(bad, 'w') as z:
                for key, value in {**members, name: buf.getvalue()}.items(): z.writestr(key, value)
            with patch('bc_model.basic_input.np.load') as loader:
                with self.assertRaises(ValueError): load_basic(bad)
                loader.assert_not_called()
        obj = self.root / 'object.npz'
        np.savez(obj, x=self.x, feature_keys=np.array(['RNA:A','RNA:B','RNA:C']),
                 feature_mask=np.array([True, True, True],dtype=object), metadata=np.array('{"unit":"cell"}'))
        with patch('bc_model.basic_input.np.load') as loader:
            with self.assertRaises(ValueError): load_basic(obj)
            loader.assert_not_called()
        # Unknown extra member is not interpreted, but still contributes to zip size.
        extra = self.root / 'extra.zip'
        with zipfile.ZipFile(extra, 'w') as z:
            for key, value in members.items(): z.writestr(key,value)
            z.writestr('arbitrary-control', b'not an npy')
        self.assertEqual(load_basic(extra).unit,'cell')


    def test_large_panel_load_and_chunked_encoder(self):
        from bc_model.basic_input import BasicReconstructor
        from bc_model.feature_registry import FeatureRegistry
        n=37082
        keys=np.array([f'RNA:G{i:05d}' for i in range(n)])
        x=np.zeros((1,n),dtype=np.float32)
        path=self.save('large_panel',unit='spot',x=x,feature_keys=keys,
                       feature_mask=np.ones((1,n),dtype=bool))
        data=load_basic(path)
        reg=FeatureRegistry.from_training_keys(data.feature_keys,reference_version='basic-input-v1')
        model=BasicReconstructor(reg).eval()
        self.assertLess(model.encoder.config.feature_chunk_size,n)
        with torch.no_grad():
            output=model(torch.from_numpy(data.x),torch.from_numpy(data.feature_mask),data)
        self.assertEqual(tuple(output.shape),(1,n))
        self.assertTrue(torch.isfinite(output).all())
        self.assertLessEqual(sum(p.numel() for p in model.parameters()), 3*50000*32 + 200000)
        with self.assertRaises(ValueError): BasicReconstructor(reg,d_model=33)
        duplicate=keys.copy(); duplicate[-1]=duplicate[0]
        bad=self.save('duplicate_panel',unit='spot',x=x,feature_keys=duplicate,
                      feature_mask=np.ones((1,n),dtype=bool))
        with self.assertRaises(ValueError): load_basic(bad)

if __name__ == '__main__': unittest.main()
