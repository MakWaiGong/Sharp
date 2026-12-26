import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from bc_model.virtual_validation import read_validation_config, evaluate

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = {'groups':[{'dataset':'A','task':'expression_mean','weight':3}, {'dataset':'B','task':'expression_mean','weight':1}], 'min_patients':1, 'baseline_min':0.01, 'patience':2, 'min_delta':0.0}
    def record(self, dataset, x, target):
        block=SimpleNamespace(x=torch.tensor([[x]],dtype=torch.float32),feature_mask=torch.tensor([True]), feature_ids=torch.tensor([0]),group_ids=None)
        follow={'x':torch.tensor([[target]],dtype=torch.float32),'feature_mask':torch.tensor([True]),'feature_ids':torch.tensor([0])}
        return SimpleNamespace(dataset_id=dataset,baseline=block,followup=follow)
    def test_weighted_patients_and_blocks(self):
        a,b,c=self.record('A',0,2),self.record('A',0,4),self.record('B',0,2)
        groups=[[a,b],[c]]
        def predict(model, group):
            return {'blocks':[{'virtual_tissue':{'expression':r.baseline.x+1,'expression_mask':torch.tensor([[True]])}} for r in group]},None
        model=torch.nn.Linear(1,1)
        before=model.weight.detach().clone()
        result=evaluate(model,groups,self.config,predict)
        self.assertAlmostEqual(result['score'], (3*0.5+0.25)/4)
        self.assertTrue(torch.equal(before,model.weight))
        self.assertFalse(model.training)
    def test_missing_and_small_baseline(self):
        self.config['groups']=self.config['groups'][:1]
        record=self.record('A',0,0)
        def predict(model, group): return {'blocks':[{'virtual_tissue':{'expression':torch.zeros((1,1)),'expression_mask':torch.tensor([[True]])}}]},None
        with self.assertRaisesRegex(ValueError,'baseline below'):
            evaluate(torch.nn.Linear(1,1),[[record]],self.config,predict)
        record.followup=None
        with self.assertRaisesRegex(ValueError,'insufficient validation'):
            evaluate(torch.nn.Linear(1,1),[[record]],self.config,predict)
    def test_config_unsupported(self):
        self.config['groups'][0]['task']='response'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'c.json';path.write_text(json.dumps(self.config))
            with self.assertRaisesRegex(ValueError,'unsupported'):
                read_validation_config(path)

class IntegrationTests(unittest.TestCase):
    def test_best_checkpoint_and_holdout(self):
        from unittest import mock
        from test_virtual_training import _make_sources
        from bc_model import virtual_training as training
        from bc_model import virtual_validation as validation
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'patient_id':'train','sample_id':'tr','response':1},
                  {'patient_id':'valid','sample_id':'val','response':1,'split':'validation'}]
            manifest, registry, config, _ = _make_sources(root, rows)
            settings={'groups':[{'dataset':'__legacy__','task':'expression_mean','weight':1}], 'min_patients':1, 'baseline_min':0.01, 'patience':1, 'min_delta':0.0}
            cfg=root/'validation.json'; cfg.write_text(json.dumps(settings))
            snapshots=[]
            def fake_evaluate(model, groups, conf, predict, progress, eligibility):
                self.assertEqual([g[0].patient_id for g in groups], ['valid'])
                snapshots.append({k:v.detach().clone() for k,v in model.state_dict().items() if isinstance(v, torch.Tensor)})
                return {'score':[1.,2.][len(snapshots)-1], 'groups':[]}
            with mock.patch.object(validation,'prepare_validation',return_value={}), mock.patch.object(validation,'evaluate',side_effect=fake_evaluate):
                result=training.run_fit(manifest,registry,config,root/'out',epochs=3,validation_config_path=cfg, device='cpu')
            self.assertEqual(result['best_round'],1)
            self.assertEqual(result['completed_rounds'],2)
            checkpoint=torch.load(root/'out'/'checkpoint.pt',map_location='cpu',weights_only=True)
            for key in snapshots[0]:
                self.assertTrue(torch.equal(checkpoint['model_state'][key],snapshots[0][key]),key)
            self.assertTrue(all(int(state['step']) == 1 for state in checkpoint['optimizer_state']['state'].values()))

    def test_real_validation_load_and_isolation(self):
        from test_virtual_training import _make_sources
        from bc_model import virtual_training as training
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            post={'path':'post.npz','input_phase':'post','unit':'spot','sample_id':'post'}
            rows=[{'patient_id':'train','sample_id':'tr','response':1}, {'patient_id':'valid','sample_id':'val','split':'validation','post':post,'transition_mode':'cohort'}]
            manifest, registry, config, _ = _make_sources(root, rows)
            np.savez(root/'post.npz', x=np.array([[5.,6.,7.]],dtype=np.float32), feature_keys=np.array(['RNA:A','RNA:B','RNA:C']), feature_mask=np.array([True,True,True]), pos=np.array([[0.,0.]],dtype=np.float32))
            cfg=root/'val.json';cfg.write_text(json.dumps({'groups':[{'dataset':'__legacy__','task':'expression_mean','weight':1}], 'min_patients':1,'baseline_min':0.01,'patience':1,'min_delta':0.0}))
            result=training.run_fit(manifest,registry,config,root/'output',epochs=1,validation_config_path=cfg, device='cpu')
            self.assertEqual(result['best_round'],1)
            history=json.loads((root/'output'/'history.json').read_text())['rounds']
            self.assertEqual(history[0]['validation']['groups'][0]['patients'],1)
            self.assertGreater(history[0]['validation']['groups'][0]['baseline_error'],0.01)

    def test_small_improvement_is_still_best(self):
        from unittest import mock
        from test_virtual_training import _make_sources
        from bc_model import virtual_training as training, virtual_validation as validation
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest, registry, config, _ = _make_sources(root,[{'patient_id':'train','sample_id':'tr','response':1}, {'patient_id':'valid','sample_id':'val','split':'validation','response':1}])
            cfg=root/'cfg.json';cfg.write_text(json.dumps({'groups':[{'dataset':'__legacy__','task':'expression_mean','weight':1}], 'min_patients':1,'baseline_min':0.01,'patience':1,'min_delta':0.1}))
            with mock.patch.object(validation,'prepare_validation',return_value={}), mock.patch.object(validation,'evaluate',side_effect=[{'score':1.,'groups':[]},{'score':.95,'groups':[]}]):
                result=training.run_fit(manifest,registry,config,root/'out',epochs=3,validation_config_path=cfg, device='cpu')
            self.assertEqual(result['best_round'],2)
            self.assertEqual(result['completed_rounds'],2)
            self.assertEqual(result['best_validation_score'],.95)

    def test_nonfinite_observed_label_fails(self):
        record=ValidationTests().record('A',0,float('nan'))
        cfg={'groups':[{'dataset':'A','task':'expression_mean','weight':1}], 'min_patients':1, 'baseline_min':0.01, 'patience':1, 'min_delta':0.0}
        def predict(model, group): return {'blocks':[{'virtual_tissue':{'expression':torch.zeros((1,1)),'expression_mask':torch.tensor([[True]])}}]},None
        with self.assertRaisesRegex(ValueError,'finite'):
            evaluate(torch.nn.Linear(1,1),[[record]],cfg,predict)

class ResponseValidationTests(unittest.TestCase):
    def setUp(self):
        self.cfg={'groups':[{'dataset':'A','task':'response_log_loss','endpoint_id':0,'weight':1}], 'min_patients':1,'baseline_min':0.00001,'patience':1,'min_delta':0.0}
    def rec(self, patient, label, dataset='A', endpoint=0):
        return SimpleNamespace(patient_id=patient, sample_id=patient, dataset_id=dataset, response=label,
                               baseline=SimpleNamespace(endpoint_id=endpoint))
    def prediction(self, model, group):
        return {'response_logit':torch.tensor(0.), 'endpoint_id':group[0].baseline.endpoint_id}, None
    def test_train_only_patient_prevalence_and_logloss(self):
        import math
        from bc_model.virtual_validation import fit_response_baselines
        a,b,c=self.rec('a',1),self.rec('b',0),self.rec('c',0)
        refs=fit_response_baselines([[a,a],[b],[c]],self.cfg)
        self.assertEqual(refs[('A',0)]['training_patients'],3)
        self.assertEqual(refs[('A',0)]['probability'],1/3)
        valid=[[self.rec('v',1)],[self.rec('w',0)]]
        result=evaluate(torch.nn.Linear(1,1),valid,self.cfg,self.prediction,response_baselines=refs)
        row=result['groups'][0]
        expected=(-math.log(1/3)-math.log(2/3))/2
        self.assertAlmostEqual(row['baseline_error'],expected)
        self.assertAlmostEqual(row['model_error'],math.log(2))
        self.assertAlmostEqual(result['score'],math.log(2)/expected)
        self.assertEqual(row['patients'],2)
    def test_single_class_missing_label_and_mixed_dataset_fail(self):
        from bc_model.virtual_validation import fit_response_baselines
        with self.assertRaisesRegex(ValueError,'both classes'):
            fit_response_baselines([[self.rec('a',1)],[self.rec('b',1)]],self.cfg)
        with self.assertRaisesRegex(ValueError,'insufficient training'):
            fit_response_baselines([[self.rec('a',None)]],self.cfg)
        with self.assertRaisesRegex(ValueError,'multiple datasets'):
            fit_response_baselines([[self.rec('a',1),self.rec('a',1,'B')]],self.cfg)
        refs=fit_response_baselines([[self.rec('a',1)],[self.rec('b',0)]],self.cfg)
        with self.assertRaisesRegex(ValueError,'insufficient validation'):
            evaluate(torch.nn.Linear(1,1),[[self.rec('v',None)]],self.cfg,self.prediction,response_baselines=refs)
        with self.assertRaisesRegex(ValueError,'insufficient validation'):
            evaluate(torch.nn.Linear(1,1),[[self.rec('v',1,endpoint=1)]],self.cfg,self.prediction,response_baselines=refs)
    def test_schema_and_invalid_logit(self):
        from bc_model.virtual_validation import fit_response_baselines
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'c'; p.write_text(json.dumps(self.cfg))
            self.assertEqual(read_validation_config(p),self.cfg)
            invalid=dict(self.cfg);invalid['groups']=[{'dataset':'A','task':'response_log_loss','weight':1}]
            p.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError,'endpoint_id'): read_validation_config(p)
        refs=fit_response_baselines([[self.rec('a',1)],[self.rec('b',0)]],self.cfg)
        def bad(model,group): return {'response_logit':torch.tensor(float('nan')),'endpoint_id':0},None
        with self.assertRaisesRegex(ValueError,'finite'):
            evaluate(torch.nn.Linear(1,1),[[self.rec('v',1)]],self.cfg,bad,response_baselines=refs)
    def test_fit_response_real_manifest_reproducible(self):
        from test_virtual_training import _make_sources
        from bc_model import virtual_training as training
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'patient_id':'a','sample_id':'a','response':1,'dataset_id':'A'},
                  {'patient_id':'b','sample_id':'b','response':0,'dataset_id':'A'},
                  {'patient_id':'v','sample_id':'v','split':'validation','response':1,'dataset_id':'A'},
                  {'patient_id':'c','sample_id':'c','dataset_id':'A'}, {'patient_id':'v2','sample_id':'v2','split':'validation','dataset_id':'A'}]
            manifest, registry, config, _ = _make_sources(root,rows)
            cfg=root/'v.json'; cfg.write_text(json.dumps(self.cfg))
            first=training.run_fit(manifest,registry,config,root/'out1',epochs=2,validation_config_path=cfg, device='cpu')
            second=training.run_fit(manifest,registry,config,root/'out2',epochs=2,validation_config_path=cfg, device='cpu')
            self.assertEqual(first['best_validation_score'],second['best_validation_score'])
            self.assertEqual(first['best_round'],second['best_round'])
            hist=json.loads((root/'out1'/'history.json').read_text())['rounds']
            baseline=hist[0]['validation']['groups'][0]['training_baseline']
            self.assertEqual(baseline,{'probability':0.5,'training_patients':2,'training_positives':1,'training_total_patients':3,'training_excluded_patients':1})
            self.assertEqual(hist[0]['validation']['groups'][0]['patients'],1)
            self.assertEqual(hist[0]['validation']['groups'][0]['excluded_patients'],1)
            coverage=json.loads((root/'out1'/'provenance.json').read_text())['training_eligibility'][0]
            self.assertEqual((coverage['total_patients'],coverage['evaluable_patients'],coverage['excluded_patients']),(3,2,1))

    def test_cross_dataset_patient_in_unopened_test_rejected(self):
        from test_virtual_training import _make_sources
        from bc_model import virtual_training as training
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest, registry, config, _ = _make_sources(root,[{'patient_id':'a','sample_id':'a','response':1}])
            doc=json.loads(manifest.read_text())
            held=doc['records'][-1]
            held['dataset_id']='A'
            second=dict(held);second['sample_id']='other-test';second['dataset_id']='B';second['baseline']=dict(held['baseline']);second['post']=dict(held['post']);second['post']['sample_id']='other-post'
            doc['records'].append(second)
            manifest.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'multiple dataset_id'):
                training.run_fit(manifest,registry,config,root/'output',epochs=1, device='cpu')
            self.assertFalse((root/'output').exists())
    def test_single_class_refuses_before_output(self):
        from test_virtual_training import _make_sources
        from bc_model import virtual_training as training
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'patient_id':'a','sample_id':'a','response':1,'dataset_id':'A'}, {'patient_id':'v','sample_id':'v','split':'validation','response':0,'dataset_id':'A'}]
            manifest,registry,config,_=_make_sources(root,rows)
            cfg=root/'val.json';cfg.write_text(json.dumps(self.cfg))
            with self.assertRaisesRegex(ValueError,'both classes'):
                training.run_fit(manifest,registry,config,root/'out',epochs=1,validation_config_path=cfg, device='cpu')
            self.assertFalse((root/'out').exists())

    def test_response_cli_stdout_and_test_payload_isolation(self):
        import os, subprocess, sys
        from test_virtual_training import _make_sources
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'patient_id':'a','sample_id':'a','response':1,'dataset_id':'A'}, {'patient_id':'b','sample_id':'b','response':0,'dataset_id':'A'}, {'patient_id':'v','sample_id':'v','split':'validation','response':1,'dataset_id':'A'}]
            manifest,registry,config,_=_make_sources(root,rows)
            cfg=root/'val.json';cfg.write_text(json.dumps(self.cfg))
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run([sys.executable,'-m','bc_model.virtual_cli','fit','--manifest',str(manifest),'--registry',str(registry),'--config',str(config),'--output',str(root/'out'),'--validation-config',str(cfg),'--device','cpu'],env=env,text=True,capture_output=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stderr)
            parsed=json.loads(result.stdout.split(': ',1)[1])
            self.assertEqual(parsed['best_round'],1)
            self.assertNotIn('Validate',result.stdout)

    def test_mixed_tasks_weighted(self):
        import math
        from bc_model.virtual_validation import fit_response_baselines
        cfg={'groups':[{'dataset':'A','task':'response_log_loss','endpoint_id':0,'weight':3},{'dataset':'A','task':'expression_mean','weight':1}], 'min_patients':1,'baseline_min':.01,'patience':1,'min_delta':0.0}
        refs=fit_response_baselines([[self.rec('a',1)],[self.rec('b',0)]],cfg)
        record=ValidationTests().record('A',0,2)
        record.response=1; record.baseline.endpoint_id=0
        def predict(model,group): return {'response_logit':torch.tensor(0.),'endpoint_id':0,'blocks':[{'virtual_tissue':{'expression':torch.ones((1,1)),'expression_mask':torch.tensor([[True]])}}]},None
        result=evaluate(torch.nn.Linear(1,1),[[record]],cfg,predict,response_baselines=refs)
        self.assertAlmostEqual(result['score'], (3+0.25)/4)

    def test_partial_labels_counts_and_frozen_membership(self):
        from bc_model.virtual_validation import fit_response_baselines, prepare_validation
        refs=fit_response_baselines([[self.rec('a',1)],[self.rec('b',0)],[self.rec('missing',None)]],self.cfg)
        self.assertEqual(refs[('A',0)]['training_total_patients'],3)
        self.assertEqual(refs[('A',0)]['training_excluded_patients'],1)
        yes=self.rec('v',1); no=self.rec('w',None)
        groups=[[yes],[no]]
        frozen=prepare_validation(groups,self.cfg)
        row=evaluate(torch.nn.Linear(1,1),groups,self.cfg,self.prediction,response_baselines=refs,eligibility=frozen)['groups'][0]
        self.assertEqual((row['total_patients'],row['evaluable_patients'],row['excluded_patients']),(2,1,1))
        yes.response=None; no.response=1
        with self.assertRaisesRegex(ValueError,'eligibility changed'):
            evaluate(torch.nn.Linear(1,1),groups,self.cfg,self.prediction,response_baselines=refs,eligibility=frozen)
    def test_expression_partial_blocks_and_disappearance(self):
        from bc_model.virtual_validation import prepare_validation
        cfg={'groups':[{'dataset':'A','task':'expression_mean','weight':1}], 'min_patients':1,'baseline_min':.01,'patience':1,'min_delta':0.0}
        good=ValidationTests().record('A',0,2)
        missing=ValidationTests().record('A',0,2);missing.followup=None
        excluded=ValidationTests().record('A',0,2);excluded.followup=None
        groups=[[good,missing],[excluded]]
        frozen=prepare_validation(groups,cfg)
        def predict(model,group): return {'blocks':[{'virtual_tissue':{'expression':torch.ones((1,1)),'expression_mask':torch.tensor([[True]])}} for _ in group]},None
        result=evaluate(torch.nn.Linear(1,1),groups,cfg,predict,eligibility=frozen)['groups'][0]
        self.assertEqual((result['total_patients'],result['evaluable_patients'],result['excluded_patients']),(2,1,1))
        missing.followup=good.followup
        with self.assertRaisesRegex(ValueError,'eligibility changed'):
            evaluate(torch.nn.Linear(1,1),groups,cfg,predict,eligibility=frozen)
    def test_invalid_present_response_is_not_excluded(self):
        from bc_model.virtual_validation import fit_response_baselines, prepare_validation
        with self.assertRaisesRegex(ValueError,'observed binary'):
            fit_response_baselines([[self.rec('a',1)],[self.rec('b',0)],[self.rec('bad',2)]],self.cfg)
        with self.assertRaisesRegex(ValueError,'observed binary'):
            prepare_validation([[self.rec('bad',float('nan'))]],self.cfg)

    def test_label_disappearance_with_other_eligible_patient(self):
        from bc_model.virtual_validation import fit_response_baselines, prepare_validation
        refs=fit_response_baselines([[self.rec('a',1)],[self.rec('b',0)]],self.cfg)
        a=self.rec('v',1); b=self.rec('w',0); groups=[[a],[b]]
        frozen=prepare_validation(groups,self.cfg)
        a.response=None
        with self.assertRaisesRegex(ValueError,'eligibility changed'):
            evaluate(torch.nn.Linear(1,1),groups,self.cfg,self.prediction,response_baselines=refs,eligibility=frozen)
        cfg={'groups':[{'dataset':'A','task':'expression_mean','weight':1}], 'min_patients':1,'baseline_min':.01,'patience':1,'min_delta':0.0}
        a=ValidationTests().record('A',0,2); b=ValidationTests().record('A',0,2); groups=[[a],[b]]
        frozen=prepare_validation(groups,cfg)
        a.followup=None
        def predict(model, group): return {'blocks':[{'virtual_tissue':{'expression':torch.ones((1,1)),'expression_mask':torch.tensor([[True]])}}]},None
        with self.assertRaisesRegex(ValueError,'eligibility changed'):
            evaluate(torch.nn.Linear(1,1),groups,cfg,predict,eligibility=frozen)
