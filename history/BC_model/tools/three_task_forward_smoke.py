"""Forward-only diagnostics on three previously inspected development blocks.

No optimizer, loss, backward, checkpoint load/save, or held-out evaluation.
Outputs are RANDOM-INITIALIZED ENGINEERING OUTPUTS, not biological predictions.
Run from BC_model with PYTHONPATH=src, CPU-only, and a fresh output directory.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bc_model.model import BCModel
from bc_model.schemas import ModelConfig, ObservationBlock
from bc_model.virtual_pipeline import VirtualBCModel

ROOT = Path('/data/yat/BC')
A_PATH = ROOT / 'output_base/visium_basic_gsm9114808_trial_20261208/spot_block.npz'
B_PATH = ROOT / 'output_base/geo_gse249568_adapter_20261208/roi.npz'
B_EVIDENCE = ROOT / 'lung_cancer_GSE249568/GSE249568_series_matrix.txt.gz'
C_ROOT = ROOT / 'output/real_20261205_v1/hcc_experiment'
C_PATH = C_ROOT / 'baseline_blocks.npz'
C_PROTOCOL = C_ROOT / 'protocol.json'
C_FOLD = C_ROOT / 'folds/patient_70/fold_info.json'
NOTICE = 'UNTRAINED RANDOM-INITIALIZED FORWARD-ONLY DIAGNOSTIC; NOT BIOLOGICAL OR CLINICAL PREDICTIONS'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _metadata(value):
    result = json.loads(str(value.item()))
    if not isinstance(result, dict):
        raise ValueError('metadata must be an object')
    return result


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def _write_npz(path, values):
    with Path(path).open('xb') as handle:
        np.savez_compressed(handle, notice=np.array(NOTICE), **values)


def parse_b_phases(titles):
    titles = np.asarray(titles)
    pre = np.flatnonzero(np.char.startswith(titles, 'Pre-treatment,'))
    post = np.flatnonzero(np.char.startswith(titles, 'Tepotinib-treated,'))
    if not len(pre) or not len(post) or len(pre) + len(post) != len(titles):
        raise ValueError('every ROI must have a recognized, source-declared phase')
    return pre, post


def make_config(n_features):
    # These are isolated smoke dimensions, not changes to any saved model config.
    return ModelConfig(n_features=n_features, d_model=16, n_regions=4,
                       n_layers_base=1, n_layers_transition=1, n_conditions=1,
                       n_response_endpoints=1, n_programs=4, n_distribution_points=8,
                       k_neighbors=4, dropout=0.0, use_pi_branch=False,
                       feature_chunk_size=64).validate()


def make_block(x, keys, mask, *, sample, patient, phase, unit, pos=None,
               groups=None, condition_name=None):
    x = np.asarray(x)
    keys = np.asarray(keys).astype(str)
    if x.ndim != 2 or keys.shape != (x.shape[1],) or len(set(keys)) != len(keys):
        raise ValueError('nonempty unique feature identities must match columns')
    if min(x.shape) < 1 or x.size > 65536:
        raise ValueError('diagnostic block must be nonempty and bounded')
    mask = np.asarray(mask, dtype=bool)
    if mask.shape not in ((x.shape[1],), x.shape):
        raise ValueError('measurement mask must match the selected source values')
    observed = np.broadcast_to(mask, x.shape)
    if not observed.any(axis=1).all() or not np.isfinite(x[observed]).all():
        raise ValueError('each unit needs finite observed features')
    metadata = {'input_phase': phase, 'spatial_unit': unit,
                'feature_index_scope': 'local_smoke_only',
                'selected_source_feature_keys': keys.tolist(),
                'feature_identity_scope': 'source-local; not cross-study harmonized',
                'notice': NOTICE}
    if condition_name is not None:
        metadata['condition_names'] = [condition_name]
    block = ObservationBlock(
        x=torch.as_tensor(np.array(x, dtype=np.float32, copy=True)),
        feature_ids=torch.arange(len(keys), dtype=torch.long),
        feature_mask=torch.as_tensor(mask.copy(), dtype=torch.bool),
        pos=None if pos is None else torch.as_tensor(np.array(pos, dtype=np.float32, copy=True)),
        group_ids=None if groups is None else torch.as_tensor(np.array(groups, copy=True), dtype=torch.long),
        sample_id=sample, patient_id=patient, modality='rna',
        condition_id=-1 if condition_name is None else 0,
        transition_mode='disabled' if condition_name is None else 'drug',
        horizon_known=False, density_enabled=False, metadata=metadata,
        pi_prior=None, pi_valid=None, pi_confidence=None, lr_prior=None,
        lr_valid=None, u=None, targets={}, target_masks={})
    block.validate(make_config(len(keys)))
    return block


def state_digest(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode('utf-8'))
        if isinstance(value, torch.Tensor):
            h.update(str((tuple(value.shape), value.dtype)).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
    return h.hexdigest()


def _check_tensors(value):
    if isinstance(value, torch.Tensor):
        if value.requires_grad or value.grad_fn is not None:
            raise AssertionError('forward diagnostics may not create an autograd graph')
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise AssertionError('nonfinite model output')
    elif isinstance(value, dict):
        for item in value.values():
            _check_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_tensors(item)
    elif is_dataclass(value):
        for field in fields(value):
            _check_tensors(getattr(value, field.name))


def guarded_forward(model, call):
    devices = {str(value.device) for value in list(model.parameters()) + list(model.buffers())}
    if devices != {'cpu'}:
        raise AssertionError('forward diagnostic requires actual CPU parameters and buffers')
    model.eval()
    model.requires_grad_(False)
    before = state_digest(model)
    rng_before = torch.random.get_rng_state().clone()
    with torch.inference_mode():
        result = call()
        _check_tensors(result)
    after = state_digest(model)
    if before != after:
        raise AssertionError('forward changed a parameter, buffer, or model contract')
    if any(p.grad is not None for p in model.parameters()):
        raise AssertionError('a parameter acquired gradients')
    if any(module.training for module in model.modules()):
        raise AssertionError('a module was left in training mode')
    return result, {'model_state_sha256_before': before, 'model_state_sha256_after': after,
                    'state_unchanged': True, 'gradients_created': False,
                    'optimizer_steps': 0, 'checkpoint_loaded': False,
                    'checkpoint_saved': False, 'device': 'cpu',
                    'rng_unchanged_in_forward': torch.equal(rng_before, torch.random.get_rng_state())}


def tensor_summary(tensor):
    return {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
            'finite': bool(torch.isfinite(tensor).all())}


def run_a(output):
    with np.load(A_PATH, allow_pickle=False) as data:
        meta = _metadata(data['metadata'])
        x = data['x'][:64, :64]
        mask = data['feature_mask'][:64, :64]
        keys = data['feature_keys'][:64]
        pos = data['pos'][:64]
        _, groups = np.unique(data['group_ids'][:64], return_inverse=True)
        barcodes = data['barcodes'][:64]
    # Preserve unknown phase/patient. A here is descriptive, not a baseline claim.
    block = make_block(x, keys, mask, sample=meta['sample'], patient=meta['patient'],
                       phase=meta['phase'], unit='spot', pos=pos, groups=groups)
    model = BCModel(make_config(len(keys)))
    result, protection = guarded_forward(model, lambda: model(block))
    probs, stage = result['region_probs'], result['baseline']
    if probs is None or not stage.spatial_enabled or stage.edge_index.shape[1] == 0:
        raise AssertionError('A did not exercise the spatial branch')
    if not torch.allclose(probs.sum(-1), torch.ones(block.n_obs), atol=1e-5):
        raise AssertionError('region assignment rows must sum to one')
    if not torch.equal(block.effective_group_ids[stage.edge_index[0]],
                       block.effective_group_ids[stage.edge_index[1]]):
        raise AssertionError('graph connected different physical groups')
    if stage.h is not None or result['conditional'] is not None:
        raise AssertionError('disabled prior/condition branch was unexpectedly enabled')
    _write_npz(output / 'A_untrained_outputs.npz',
               {'region_probs': probs.cpu().numpy(), 'region_argmax': probs.argmax(-1).cpu().numpy(),
                'barcodes': barcodes, 'positions': block.pos.numpy()})
    return {'status': 'passed', 'entrypoint': 'BCModel.forward', 'source': str(A_PATH),
            'input_shape': list(x.shape), 'phase': meta['phase'], 'patient': meta['patient'],
            'selection': 'first 64 source-ordered units and features; no label-based selection',
            'value_processing': 'existing counts cast/preserved as float32; no fitted transform',
            'position_units': meta['pos_unit'], 'edges': int(stage.edge_index.shape[1]),
            'outputs': {'region_probs': tensor_summary(probs)}, 'protection': protection,
            'limits': ['descriptive development smoke, not held-out baseline evaluation',
                       'four exchangeable latent region slots are not validated biological domains']}


def run_b(output):
    with gzip.open(B_EVIDENCE, 'rt', encoding='utf-8') as handle:
        context = []
        for line in handle:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith(('!Series_title', '!Series_overall_design')):
                context.append(line.rstrip())
    evidence = '\n'.join(context)
    if 'tepotinib' not in evidence.lower() or 'same patient' not in evidence.lower():
        raise ValueError('source no longer supports treatment and single-patient linkage')
    with np.load(B_PATH, allow_pickle=False) as data:
        meta = _metadata(data['metadata'])
        pre_rows, post_rows = parse_b_phases(data['sample_titles'])
        if (len(pre_rows), len(post_rows)) != (15, 79) or 'pos' in data:
            raise ValueError('review source changes before reusing this smoke fixture')
        # This existing member is small (~1.4 MB); np.load decompresses the member.
        values = data['x']
        source_keys = data['feature_keys'].astype(str)
        if len(set(source_keys)) != len(source_keys):
            raise ValueError('source feature keys must be unique')
        keys = source_keys[:32]
        key_to_col = {key: i for i, key in enumerate(source_keys)}
        columns = np.array([key_to_col[key] for key in keys])
        pre_rows, post_rows = pre_rows[:8], post_rows[:8]
        pre = values[np.ix_(pre_rows, columns)]
        post = values[np.ix_(post_rows, columns)]
        mask = data['feature_mask'][columns]
        pre_ids, post_ids = data['sample_ids'][pre_rows], data['sample_ids'][post_rows]
    if not np.isfinite(post).all():
        raise ValueError('nonfinite observed followup block')
    block = make_block(pre, keys, mask, sample='GSE249568:pre_biopsy_ROI_subset',
                       patient='GSE249568:reported_single_case', phase='baseline', unit='roi',
                       condition_name='tepotinib')
    config = make_config(len(keys))
    model = VirtualBCModel(config, condition_names=['tepotinib'], n_ecm_features=0,
                           survival_time_edges=None, allow_cell_geometry=False)
    result, protection = guarded_forward(model, lambda: model(block))
    vt = result['virtual_tissue']
    if vt is None or result['post_distribution'] is None or result['conditional'] is None:
        raise AssertionError('B conditional/virtual expression path was not exercised')
    if any(result[key] is not None for key in ('region_probs', 'post_spatial', 'communication_delta', 'ecm', 'survival')):
        raise AssertionError('B invented unavailable spatial/prior outputs')
    if vt['predicted_position'] is not None:
        raise AssertionError('ROI geometry must remain disabled')
    # Observed post never enters model(), targets, masks, or conditioning.
    _write_npz(output / 'B_untrained_outputs.npz',
               {'expression': vt['expression'].cpu().numpy(),
                'expression_std': vt['expression_std'].cpu().numpy(),
                'post_distribution': result['post_distribution'].cpu().numpy(),
                'feature_keys': keys, 'baseline_roi_ids': pre_ids})
    return {'status': 'passed', 'entrypoint': 'VirtualBCModel.forward', 'source': str(B_PATH),
            'input_shape': list(pre.shape), 'observed_followup_shape': list(post.shape),
            'baseline_roi_ids': pre_ids.tolist(), 'followup_roi_ids': post_ids.tolist(),
            'feature_alignment': 'same unique assay-scoped keys, explicitly ordered by key',
            'source_evidence': str(B_EVIDENCE), 'source_context': context,
            'condition': 'tepotinib; local smoke vocabulary id 0, not a pretrained drug embedding',
            'patient_key_scope': 'study-reported single case; not a clinical patient identifier',
            'value_processing': 'original adapter finite values cast float64 to float32; rounding possible; no normalization',
            'scale': meta['scale'], 'followup_used_in_forward': False, 'targets_passed': False,
            'outputs': {'expression': tensor_summary(vt['expression']),
                        'expression_std': tensor_summary(vt['expression_std']),
                        'post_distribution': tensor_summary(result['post_distribution'])},
            'protection': protection,
            'limits': ['unpaired ROI sets from one patient, not matched ROI targets',
                       'post_distribution is latent program-descriptor space, not genes',
                       'expression scale/QC and treatment supervision still require review before training']}


def run_c(output):
    protocol = json.loads(C_PROTOCOL.read_text(encoding='utf-8'))
    fold = json.loads(C_FOLD.read_text(encoding='utf-8'))
    public_id = '85'
    if public_id not in fold['train_patients'] or fold['test_patient'] == public_id:
        raise ValueError('C patient is not in the reviewed historical development fold')
    sample = fold['train_samples'][public_id]
    if sample != 'cytassist_85_pre' or 'baseline diagnosis=Pre' not in protocol['model_input']:
        raise ValueError('baseline evidence changed')
    keys = np.array(['RNA:HCC_SOURCE_PANEL:' + key for key in protocol['feature_panel']])
    with np.load(C_PATH, allow_pickle=False) as data:
        x = data['x_85'][:64]
        pos = data['pos_85'][:64]
        rows = data['h5row_85'][:64]
    block = make_block(x, keys, np.ones(len(keys), dtype=bool), sample=sample,
                       patient='HCC:' + fold['train_patient_ids_internal'][public_id],
                       phase='baseline', unit='spot', pos=pos)
    block.metadata['response_endpoint_definition'] = protocol['endpoint']['response_definition']
    config = make_config(len(keys))
    config.max_distance = 2.1  # Existing adapter grid units; not physical micrometers.
    model = BCModel(config)
    result, protection = guarded_forward(model, lambda: model.forward_patient([block]))
    if result['response_logit'].shape != torch.Size([]) or len(result['blocks']) != 1:
        raise AssertionError('C must return one patient-level scalar, not one per spot')
    if result['blocks'][0]['conditional'] is not None:
        raise AssertionError('C baseline-only check must not invent a treatment')
    _write_npz(output / 'C_untrained_outputs.npz',
               {'response_logit': result['response_logit'].cpu().numpy(),
                'feature_keys': keys, 'source_h5_row_indices': rows})
    return {'status': 'passed', 'entrypoint': 'BCModel.forward_patient', 'source': str(C_PATH),
            'protocol_source': str(C_PROTOCOL), 'historical_fold_source': str(C_FOLD),
            'historical_fold_role': 'train in patient_70 fold; not a claim of never being tested in other old folds',
            'patient_key': block.patient_id, 'sample_id': sample, 'input_shape': list(x.shape),
            'phase': 'baseline', 'selection': 'first 64 cached rows; patient selected for small block size, not response',
            'value_processing': 'existing log1p cache unchanged; not raw counts; no repeated log or fitted transform',
            'response_labels_passed_to_forward': False, 'endpoint_definition': protocol['endpoint']['response_definition'],
            'outputs': {'response_logit': tensor_summary(result['response_logit'])},
            'protection': protection,
            'limits': ['random response scalar is not clinical evidence and is not thresholded',
                       'reuse of a historical fixed 32-feature panel is for diagnostics only, not a new training registry']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('--output', required=True, help='new directory under an existing parent; never overwritten')
    parser.add_argument('--legacy-replay', action='store_true', help='historical engineering diagnostic, not a scientific evaluation')
    args = parser.parse_args(argv)
    output = Path(args.output).absolute()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        parser.error('output must be a new directory under an existing parent')
    if not args.legacy_replay:
        parser.error('Archived diagnostic; explicit --legacy-replay required. No input files opened.')
    source_paths = (A_PATH, B_PATH, B_EVIDENCE, C_PATH, C_PROTOCOL, C_FOLD)
    source_before = {str(path): sha256(path) for path in source_paths}
    output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(20261208)
    report = {'notice': NOTICE, 'training_performed': False, 'optimizer_steps': 0,
              'checkpoints_loaded': 0, 'checkpoints_written': 0,
              'formal_split_created': False, 'hospital_accessed': False,
              'prior_policy': 'pi/LR/U absent, use_pi_branch=False; no invented biological priors',
              'tasks': {}, 'source_sha256_before': source_before}
    for name, run in (('A', run_a), ('B', run_b), ('C', run_c)):
        try:
            report['tasks'][name] = run(output)
        except Exception as exc:
            report['tasks'][name] = {'status': 'failed', 'error_type': type(exc).__name__, 'message': str(exc)}
    source_after = {str(path): sha256(path) for path in source_paths}
    report['source_sha256_after'] = source_after
    report['sources_unchanged'] = source_before == source_after
    report['all_passed'] = report['sources_unchanged'] and all(t['status'] == 'passed' for t in report['tasks'].values())
    _write_json(output / 'report.json', report)
    print(json.dumps({'output': str(output), 'all_passed': report['all_passed'],
                      'tasks': {k: v['status'] for k, v in report['tasks'].items()},
                      'optimizer_steps': 0, 'sources_unchanged': report['sources_unchanged']}))
    return 0 if report['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
