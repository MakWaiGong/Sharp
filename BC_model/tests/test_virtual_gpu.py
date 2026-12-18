"""Synthetic device integration; no real patient data."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from test_virtual_training import _make_sources
from bc_model import virtual_training as training, virtual_validation as validation
from bc_model.data.synthetic import make_synthetic
from bc_model.schemas import ModelConfig


class GPUFitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='bc-device-synthetic-', dir='/tmp'))
        post = {'path':'post.npz','input_phase':'post','unit':'spot','sample_id':'post'}
        rows = [{'patient_id':'train','sample_id':'tr','response':1},
                {'patient_id':'valid','sample_id':'val','split':'validation',
                 'post':post,'transition_mode':'cohort'}]
        self.manifest, self.registry, self.config, _ = _make_sources(self.root, rows)
        np.savez(self.root/'post.npz', x=np.array([[5.,6.,7.]], dtype=np.float32),
                 feature_keys=np.array(['RNA:A','RNA:B','RNA:C']),
                 feature_mask=np.array([True,True,True]), pos=np.array([[0.,0.]], dtype=np.float32))
        self.val = self.root/'validation.json'
        self.val.write_text(json.dumps({'groups':[{'dataset':'__legacy__','task':'expression_mean','weight':1}],
            'min_patients':1,'baseline_min':0.01,'patience':1,'min_delta':0.0}))

    def fit(self, output, **kwargs):
        return training.run_fit(self.manifest, self.registry, self.config, output,
                                epochs=1, validation_config_path=self.val, **kwargs)

    def test_explicit_cpu_validation_and_checkpoint(self):
        out = self.root/'cpu'
        self.fit(out, device='cpu')
        self.assertEqual(json.loads((out/'provenance.json').read_text())['device'], 'cpu')
        history=json.loads((out/'history.json').read_text())['rounds'][0]
        self.assertGreater(history['max_gradient_norm'],0)
        self.assertEqual(history['optimizer_steps'],1)
        self.assertEqual(history['validation']['groups'][0]['patients'],1)
        self.assertTrue(torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)['optimizer_state']['state'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_fit_validation_backward_and_optimizer(self):
        events=[]
        original_step=torch.optim.Adam.step
        original_evaluate=validation.evaluate
        def step(opt, *args, **kwargs):
            params=[p for g in opt.param_groups for p in g['params'] if p.grad is not None]
            self.assertTrue(params)
            self.assertTrue(all(p.device.type=='cuda' and p.grad.device==p.device for p in params))
            before=[p.detach().clone() for p in params]
            result=original_step(opt,*args,**kwargs)
            self.assertTrue(any(not torch.equal(a,p) for a,p in zip(before,params)))
            self.assertTrue(all(v.device==p.device for p in params for k,v in opt.state[p].items()
                                if isinstance(v,torch.Tensor) and k!='step'))
            events.append(('optimizer',str(params[0].device),float(params[0].grad.norm())))
            return result
        def evaluate(model, groups, config, predict_patient, **kwargs):
            self.assertEqual(str(next(model.parameters()).device),'cuda:0')
            self.assertEqual(str(groups[0][0].baseline.x.device),'cuda:0')
            self.assertEqual(str(groups[0][0].followup['x'].device),'cuda:0')
            result=original_evaluate(model,groups,config,predict_patient,**kwargs)
            events.append(('validation','cuda:0',result['score']))
            return result
        out=self.root/'gpu'
        with mock.patch.object(torch.optim.Adam,'step',step), mock.patch.object(validation,'evaluate',evaluate):
            self.fit(out)
        self.assertEqual([e[0] for e in events],['optimizer','validation'])
        self.assertEqual(json.loads((out/'provenance.json').read_text())['device'],'cuda:0')
        self.assertTrue(torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)['optimizer_state']['state'])
        print('SYNTHETIC CUDA EVIDENCE',torch.__version__,torch.cuda.get_device_name(0),events,flush=True)

    def test_invalid_devices_fail_before_output(self):
        for i, device in enumerate(('cuda:99999','cuda','cpu:0','meta','bad')):
            out=self.root/('bad'+str(i))
            with self.assertRaises((ValueError,RuntimeError)):
                self.fit(out,device=device)
            self.assertFalse(out.exists())
        with mock.patch.object(torch.cuda,'is_available',return_value=False):
            with self.assertRaisesRegex(ValueError,'unavailable'):
                self.fit(self.root/'unavailable')
        self.assertFalse((self.root/'unavailable').exists())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_inconsistent_observation_device_rejected(self):
        from dataclasses import replace
        cfg=ModelConfig(n_features=12,n_cell_types=3,n_phenotypes=3,d_model=12,
                        n_regions=2,n_layers_base=1,n_layers_transition=1,n_conditions=2,
                        n_programs=3,n_spatial_stats=2,n_distribution_points=4,u_dim=4,
                        k_neighbors=2,dropout=0.0).validate()
        block=make_synthetic(cfg,seed=7,n_units=8,n_post=8,patient_id='p').to('cuda:0')
        with self.assertRaisesRegex(ValueError,'device'):
            replace(block, feature_ids=block.feature_ids.cpu()).validate(cfg)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cli_cuda_validation(self):
        out=self.root/'cli'
        command=[sys.executable,'-m','bc_model.virtual_cli','fit','--manifest',str(self.manifest),
                 '--registry',str(self.registry),'--config',str(self.config),'--output',str(out),
                 '--validation-config',str(self.val),'--no-publication-figures']
        result=subprocess.run(command,text=True,capture_output=True,env=os.environ.copy(),timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertEqual(json.loads((out/'provenance.json').read_text())['device'],'cuda:0')
        self.assertEqual(json.loads((out/'history.json').read_text())['rounds'][0]['optimizer_steps'],1)

    def test_cli_cpu_and_unavailable_default(self):
        def run(out, extra):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = ''
            command = [sys.executable, '-m', 'bc_model.virtual_cli', 'fit',
                       '--manifest', str(self.manifest), '--registry', str(self.registry),
                       '--config', str(self.config), '--output', str(out),
                       '--validation-config', str(self.val), '--no-publication-figures', *extra]
            return subprocess.run(command, text=True, capture_output=True, env=env, timeout=120)
        out = self.root/'cli-unavailable'
        result = run(out, [])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('unavailable', result.stderr)
        self.assertFalse(out.exists())
        out = self.root/'cli-cpu'
        result = run(out, ['--device', 'cpu'])
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertEqual(json.loads((out/'provenance.json').read_text())['device'], 'cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_survival_cpu_reference_extremes_events_and_gradients(self):
        from bc_model.survival import _survival_log_prefix, discrete_time_survival_nll
        import torch.nn.functional as F
        old = torch.are_deterministic_algorithms_enabled()
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            for dtype in (torch.float32, torch.float64):
                for values in ([[-90., -10., 0., 10., 90.], [90., 10., 0., -10., -90.]],
                               [[0.1, -0.2, 0.3, -0.4, 0.5], [0.1, -0.2, 0.3, -0.4, 0.5]]):
                    cpu=torch.tensor(values,dtype=dtype,requires_grad=True)
                    gpu=cpu.detach().to('cuda:0').requires_grad_()
                    ref=torch.exp(F.logsigmoid(-cpu).cumsum(-1))
                    got=torch.exp(_survival_log_prefix(F.logsigmoid(-gpu)))
                    torch.testing.assert_close(got.cpu(),ref,rtol=2e-6,atol=1e-7)
                    ref.sum().backward(); got.sum().backward()
                    torch.testing.assert_close(gpu.grad.cpu(),cpu.grad,rtol=3e-6,atol=1e-7)
                    self.assertTrue(torch.isfinite(gpu.grad).all())
                cpu=torch.tensor([[0.1,-0.2,0.3,-0.4,0.5],[-90.,-10.,0.,10.,90.],
                                  [0.1,-0.2,0.3,-0.4,0.5]],dtype=dtype,requires_grad=True)
                gpu=cpu.detach().to('cuda:0').requires_grad_()
                times=[2.,2.,2.]; events=[1,0,1]; edges=[0,1,2,3,4,5]
                ref=discrete_time_survival_nll(cpu,times,events,edges,reduction='none')
                got=discrete_time_survival_nll(gpu,times,events,edges,reduction='none')
                torch.testing.assert_close(got.cpu(),ref,rtol=2e-6,atol=1e-7)
                ref.sum().backward();got.sum().backward()
                torch.testing.assert_close(gpu.grad.cpu(),cpu.grad,rtol=3e-6,atol=1e-7)
                self.assertTrue(torch.isfinite(gpu.grad).all())
            print('SYNTHETIC SURVIVAL: strict determinism, events/censor repeated time, extremes, gradients match CPU',flush=True)
        finally:
            torch.use_deterministic_algorithms(old,warn_only=old_warn)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_multistage_survival_fit_with_validation(self):
        rows=[{'patient_id':'train1','sample_id':'a','condition_id':0,'transition_mode':'drug',
               'survival':[{'endpoint':'PFS','time':1.5,'event':True},
                           {'endpoint':'OS','time':1.5,'event':False}]},
              {'patient_id':'train2','sample_id':'b','survival':{'endpoint':'OS','time':1.5,'event':True}},
              {'patient_id':'valid','sample_id':'v','split':'validation','transition_mode':'cohort',
               'post':{'path':'post.npz','input_phase':'post','unit':'spot','sample_id':'post'}}]
        source=self.root/'survival-input'
        source.mkdir()
        import shutil
        shutil.copyfile(self.root/'post.npz', source/'post.npz')
        manifest,reg,config,_=_make_sources(source,rows)
        out=self.root/'survival'
        result=training.run_fit(manifest,reg,config,out,epochs=1,validation_config_path=self.val,
                                survival_edges=[0,1,2],device='cuda:0')
        self.assertIn('patient:survival',result['active_tasks'])
        audit=json.loads((out/'provenance.json').read_text())
        self.assertEqual(audit['device'],'cuda:0')
        self.assertEqual(len(audit['trained_survival_endpoints_by_stage']['baseline']),1)
        self.assertEqual(len(audit['trained_survival_endpoints_by_stage']['conditional']),2)
        row=json.loads((out/'history.json').read_text())['rounds'][0]
        self.assertEqual(row['optimizer_steps'],2)
        self.assertGreater(row['max_gradient_norm'],0)
        self.assertEqual(row['validation']['groups'][0]['patients'],1)
        self.assertTrue(torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)['optimizer_state']['state'])
        print('SYNTHETIC SURVIVAL FIT',row['optimizer_steps'],row['max_gradient_norm'],audit['trained_survival_endpoints_by_stage'],flush=True)

if __name__=='__main__':
    unittest.main()
