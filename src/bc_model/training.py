"""Reproducible CPU engineering smokes, not a clinical training pipeline."""
from __future__ import annotations
from dataclasses import asdict
import json, random, zipfile
from pathlib import Path
import numpy as np
import torch
from .schemas import ModelConfig, SCHEMA_VERSION
from .model import BCModel
from .losses import compute_losses
from .data.synthetic import make_synthetic
from .data.h5ad import load_h5ad_block


def _seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def _block_for_spec(spec,config=None):
    if spec['mode']=='synthetic':
        cfg=config or ModelConfig(n_features=48,n_cell_types=5,n_phenotypes=4,d_model=24,
            n_regions=4,n_layers_base=2,n_layers_transition=2,n_programs=4,
            n_spatial_stats=3,n_distribution_points=12,u_dim=8,dropout=0.0)
        block=make_synthetic(cfg,seed=spec['seed'],n_units=32,n_post=24,with_pi=True,
                             patient_id='synthetic_patient')
        return cfg,block,dict(block.metadata)
    if spec['mode']=='real_h5ad_smoke':
        block,meta=load_h5ad_block(spec['input_path'],sample_id=spec['sample_id'],
             max_units=spec['max_units'],max_genes=spec['max_genes'],seed=spec['seed'],
             layer=spec['layer'],use_pi=spec['use_pi'])
        cfg=config or ModelConfig(n_features=block.n_features,n_cell_types=(block.pi_prior.shape[1]
             if block.pi_prior is not None else 5),d_model=24,n_regions=4,n_layers_base=2,
             n_layers_transition=2,n_programs=4,n_spatial_stats=3,n_distribution_points=12,
             u_dim=8,dropout=0.0)
        return cfg,block,meta
    raise ValueError('Unknown smoke mode')


def _finite_state(model):
    for name,p in model.named_parameters():
        if not torch.isfinite(p).all():raise FloatingPointError(f'Non-finite parameter: {name}')
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'Non-finite gradient: {name}')


def _eval(model,block,mode,aux_block=None):
    model.eval()
    with torch.no_grad():
        outputs=model(block); losses=compute_losses(outputs,block)
        all_losses=[losses]
        if aux_block is not None:
            # Independent no-pi synthetic sample exercises the auxiliary head
            # without supervising it from the same pi prior fed to the model.
            aux_outputs=model(aux_block);all_losses.append(compute_losses(aux_outputs,aux_block))
    scalar=float(torch.stack([x['total'] for x in all_losses]).mean().cpu())
    if not np.isfinite(scalar):raise FloatingPointError('Non-finite evaluation loss')
    shapes={}
    for k,v in outputs.items():
        if k in ('baseline','conditional'):continue
        shapes[k]=list(v.shape) if isinstance(v,torch.Tensor) else None
    components={}
    active=[]
    for loss in all_losses:
        for key,value in loss['components'].items():
            components.setdefault(key,[]).append(float(value.cpu()))
        for key in loss['active_tasks']:
            if key not in active:active.append(key)
    # A real-data technical smoke with no verified clinical target must not
    # present a random untrained response logit as a medical probability.
    response=(float(torch.sigmoid(outputs['response_logit']).item())
              if mode=='synthetic' else None)
    result={'mode':mode,'loss':scalar,
            'components':{k:sum(v)/len(v) for k,v in components.items()},
            'active_tasks':active,'response_probability':response,
            'output_shapes':shapes,'scientific_claims':False,
            'scope':'engineering test only; not biological or clinical validation'}
    return outputs,result


def _tensor_diff(a,b):
    maximum=0.0
    for key in a:
        if key in ('baseline','conditional'):continue
        if isinstance(a[key],torch.Tensor) and isinstance(b.get(key),torch.Tensor):
            if a[key].numel():maximum=max(maximum,float((a[key]-b[key]).abs().max().item()))
        elif (a[key] is None)!=(b.get(key) is None):raise AssertionError(f'reload changed availability: {key}')
    return maximum


def run_smoke(output,steps=5,seed=7,input_path=None,sample_id=None,max_units=64,
              max_genes=128,use_pi=False,device='cpu',layer='counts'):
    if device!='cpu':raise ValueError('Only reproducible CPU smoke is validated in v0.1')
    if steps<1:raise ValueError('steps must be at least 1')
    if layer not in ('counts','X'):raise ValueError('layer must be counts or X')
    root=Path(output).expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    for name in ('checkpoint.pt','metrics.json','config_resolved.json','data_provenance.json'):
        if (root/name).exists():raise FileExistsError(f'Refusing to overwrite existing artifact: {root/name}')
    spec={'mode':'real_h5ad_smoke' if input_path else 'synthetic','seed':int(seed),
          'input_path':str(Path(input_path).resolve()) if input_path else None,
          'sample_id':sample_id,'max_units':int(max_units),'max_genes':int(max_genes),
          'layer':None if layer=='X' else 'counts','use_pi':bool(use_pi),'device':'cpu'}
    _seed_all(seed)
    cfg,block,provenance=_block_for_spec(spec)
    aux_block=(make_synthetic(cfg,seed=seed+1,n_units=24,n_post=16,with_pi=False,
                              patient_id='synthetic_auxiliary').to('cpu')
               if spec['mode']=='synthetic' else None)
    if aux_block is not None:provenance['no_pi_auxiliary_seed']=int(seed+1)
    model=BCModel(cfg).cpu();block=block.to('cpu')
    optimizer=torch.optim.Adam(model.parameters(),lr=0.003)
    _,initial=_eval(model,block,spec['mode'],aux_block)
    history=[initial['loss']]
    for step in range(1,steps+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        prediction=model(block);losses=compute_losses(prediction,block)
        all_losses=[losses]
        if aux_block is not None:all_losses.append(compute_losses(model(aux_block),aux_block))
        if not any(x['active_tasks'] for x in all_losses):
            raise RuntimeError('No active supervision or spatial regularizers; refusing an empty training smoke')
        total=torch.stack([x['total'] for x in all_losses]).mean()
        if not torch.isfinite(total):raise FloatingPointError('Non-finite training loss')
        total.backward();_finite_state(model)
        optimizer.step();_finite_state(model)
        _,after=_eval(model,block,spec['mode'],aux_block);history.append(after['loss'])
    prediction,final=_eval(model,block,spec['mode'],aux_block)
    checkpoint={'schema_version':SCHEMA_VERSION,'config':cfg.to_dict(),'model_state':model.state_dict(),
        'optimizer_state':optimizer.state_dict(),'rng_state':{'torch_cpu':torch.get_rng_state(),'seed':int(seed)},
        'smoke_spec':spec,'step':int(steps),'data_provenance':provenance}
    checkpoint_path=root/'checkpoint.pt';torch.save(checkpoint,checkpoint_path)
    # Verify a real serialized strict reload, not just in-memory copy.
    loaded=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    restored=BCModel(ModelConfig(**loaded['config'])).cpu()
    restored.load_state_dict(loaded['model_state'],strict=True)
    restored_out,_=_eval(restored,block,spec['mode'],aux_block)
    diff=_tensor_diff(prediction,restored_out)
    metrics={'mode':spec['mode'],'initial_loss':initial['loss'],'final_loss':final['loss'],
        'active_tasks':final['active_tasks'],'steps':int(steps),'checkpoint_path':str(checkpoint_path),
        'reload_max_abs_diff':diff,'model_config':cfg.to_dict(),'smoke_spec':spec,
        'data_provenance':provenance,'loss_history':history,
        'scientific_claims':False,'scope':final['scope']}
    for name,value in [('config_resolved.json',cfg.to_dict()),('data_provenance.json',provenance),('metrics.json',metrics)]:
        with open(root/name,'x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return metrics


def evaluate_checkpoint(checkpoint_path,output,*,trusted=False):
    checkpoint_path=Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():raise FileNotFoundError(checkpoint_path)
    result_path=Path(output).expanduser().resolve()
    if result_path.exists():raise FileExistsError(f'Refusing to overwrite existing result: {result_path}')
    # PyTorch <2.6 is affected by CVE-2025-32434 even with weights_only=True.
    # Explicit trust is required on every version; ZIP validation rejects the
    # legacy tar format but is NOT proof that a checkpoint is safe or authentic.
    if trusted is not True:
        raise PermissionError('Refusing checkpoint load without explicit trust; only load checkpoints you generated or verified')
    if not zipfile.is_zipfile(checkpoint_path):
        raise ValueError('Unsupported checkpoint container; legacy tar/non-zip checkpoints are refused')
    ckpt=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    if ckpt.get('schema_version')!=SCHEMA_VERSION:raise ValueError('Checkpoint schema version does not match this model')
    spec=ckpt['smoke_spec'];_seed_all(int(spec['seed']))
    cfg=ModelConfig(**ckpt['config']).validate();_,block,provenance=_block_for_spec(spec,cfg)
    if spec['mode']=='real_h5ad_smoke':
        old=ckpt['data_provenance']
        for key in ('input_path','source_size_bytes','source_mtime_ns','sample_id','selected_obs_names','selected_gene_ids'):
            if provenance.get(key)!=old.get(key):raise ValueError(f'Source data changed since smoke: {key}')
    aux_block=(make_synthetic(cfg,seed=int(spec['seed'])+1,n_units=24,n_post=16,with_pi=False,
                              patient_id='synthetic_auxiliary') if spec['mode']=='synthetic' else None)
    model=BCModel(cfg);model.load_state_dict(ckpt['model_state'],strict=True)
    _,result=_eval(model,block,spec['mode'],aux_block)
    result_path.parent.mkdir(parents=True,exist_ok=True)
    with open(result_path,'x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return result
