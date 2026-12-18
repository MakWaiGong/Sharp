#!/usr/bin/env python3
"""One fixed paired hospital C head-only ablation; never reads raw hospital/public data."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, confusion_matrix
from bc_model.patient_latent_standardization import PatientLatentStandardization

ROOT = Path('/home/yat/BC_model')
SRC = Path('/data/yat/BC/output/hospital_c_morphology_pilot_20261216')
OUT = Path('/data/yat/BC/output/hospital_c_latent_scale_ablation_20261216')
DIAG = Path('/data/yat/BC/output/hospital_c_diagnosis_20261216/diagnosis.json')
PILOT = ROOT / 'tools/hospital_c_morphology_pilot_v1.py'
BRANCHES = ('frozen_z_raw', 'frozen_z_train_standardized')
PLAN = {
    'version': 1, 'n_patients': 17, 'folds': 3, 'reuse_exact_original_patient_folds': True,
    'endpoint': 'hospital_reported_pCR', 'role': 'repeated development, not external clinical validation',
    'input': 'existing verified baseline pilot NPZ, train RNA scalers, three own SHA-verified BC_RNA_only checkpoints only',
    'encoder': 'per-fold existing trained RNA-only encoder, frozen eval/no_grad; extract all 17 patientmean_z once',
    'latent_dim': 16, 'append_exact_zeros': 5, 'branches': list(BRANCHES),
    'only_difference': 'raw patientmean_z versus train-fold fit population standardization, floor 1e-6',
    'scaler_refit_during_training': False, 'head': 'new Linear(21,8)-ReLU-Linear(8,1)',
    'initialization': 'torch.manual_seed(0) immediately before each standalone head construction; paired hashes equal',
    'seed': 0, 'optimizer': 'Adam', 'lr': 0.001, 'weight_decay': 0., 'steps_per_fit': 25,
    'head_fits': 6, 'total_steps': 150, 'batch': 'all training patients, unweighted mean BCEWithLogitsLoss',
    'dropout': 0., 'class_weight': None, 'threshold': 0.5, 'device': 'cpu', 'threads': 1,
    'selection': 'none; no search, tuning, early stopping or best selection; report final step25 and full history',
    'reference': 'original end-to-end RNA BC reference only; not the paired raw branch baseline',
    'privacy': 'all ID, label, prediction, latent, fit_ids, scaler and checkpoint artifacts private 0700/0600; stdout aggregate only',
    'no_raw_post_or_public_protected_reads': True,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def put(path, obj):
    with Path(path).open('x') as f: json.dump(obj, f, indent=2, allow_nan=False)


def state_hash(module):
    h = hashlib.sha256()
    def add(value):
        if isinstance(value, torch.Tensor):
            a = value.detach().cpu().contiguous().numpy()
            h.update(b'tensor:'); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        elif isinstance(value, dict):
            h.update(b'dict:')
            for key in sorted(value): add(key); add(value[key])
            h.update(b'enddict')
        elif isinstance(value, (list, tuple)):
            h.update(type(value).__name__.encode())
            for item in value: add(item)
            h.update(b'endsequence')
        else:
            h.update(json.dumps(value, sort_keys=True, allow_nan=False).encode()); h.update(b';')
    add(module.state_dict())
    return h.hexdigest()


def metrics(y, logits):
    logits = np.asarray(logits, dtype=np.float64)
    p = 1 / (1 + np.exp(-logits))
    tn, fp, fn, tp = confusion_matrix(y, p >= .5, labels=[0, 1]).ravel()
    return {'n': len(y), 'logloss': float(np.mean(np.logaddexp(0, logits) - y * logits)),
            'AUROC': float(roc_auc_score(y, p)), 'Brier': float(np.mean((p-y)**2)),
            'logit_std': float(logits.std()), 'logit_min': float(logits.min()), 'logit_max': float(logits.max()),
            'probability_std': float(p.std()), 'probability_min': float(p.min()), 'probability_max': float(p.max()),
            'sensitivity': float(tp/(tp+fn)), 'specificity': float(tn/(tn+fp)),
            'balanced_acc': float((tp/(tp+fn)+tn/(tn+fp))/2),
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)}


def main():
    os.umask(0o077)
    if OUT.exists(): raise RuntimeError('exclusive output exists; refusing any rerun or selection')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # Synthetic-only tests must pass BEFORE creating the plan or any model fit.
    test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT/'tests'),
                           '-p', 'test_patient_latent_standardization.py', '-v'],
                          cwd=ROOT, capture_output=True, text=True)
    if test.returncode: raise RuntimeError('synthetic tests failed; no experimental fit started: '+test.stderr)
    OUT.mkdir(mode=0o700)
    private = OUT/'private'; private.mkdir(mode=0o700)
    (OUT/'synthetic_tests.txt').write_text(test.stdout+test.stderr)
    plan = {**PLAN, 'created_unix': time.time(), 'script_sha256': sha(__file__),
            'module_sha256': sha(ROOT/'src/bc_model/patient_latent_standardization.py'),
            'tests_sha256': sha(ROOT/'tests/test_patient_latent_standardization.py'),
            'synthetic_tests_passed': True}
    put(OUT/'preregistered_plan.json', plan)
    plan_sha = sha(OUT/'preregistered_plan.json')
    old_sources = {str(p): sha(p) for base in (ROOT/'src', ROOT/'tools') for p in base.rglob('*.py')}
    spec = importlib.util.spec_from_file_location('pilot_scale_import', PILOT)
    pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)
    man = read(SRC/'manifest.json'); diag = read(DIAG)
    assert sha(PILOT) == man['source_hashes'][str(PILOT)]
    inputs = {str(SRC/'manifest.json'): sha(SRC/'manifest.json'), str(DIAG): sha(DIAG), str(PILOT): sha(PILOT)}
    def verified(path, expected=None):
        path = Path(path); actual = sha(path)
        if expected is not None: assert actual == expected, 'input hash mismatch'
        if str(path) in diag['input_hashes']: assert actual == diag['input_hashes'][str(path)]
        inputs[str(path)] = actual
        return path
    verified(SRC/'frozen_plan.json', man['plan_sha256'])
    verified(SRC/'folds.csv', man['folds_sha256'])
    reg = pilot.FeatureRegistry.load(verified(SRC/'feature_registry.json'))
    assert reg.sha256 == man['registry_sha256']
    targets = read(verified(SRC/'private/patient_targets.json'))
    evidence = read(verified(SRC/'parameter_update_evidence.json'))
    original = pd.read_csv(verified(SRC/'private/oof_predictions.csv')).set_index('patient_id')
    ids = [t['patient_id'] for t in targets]
    y = np.array([t['y'] for t in targets], dtype=np.int64)
    fold = np.array([t['fold'] for t in targets], dtype=np.int64)
    assert len(ids) == 17 and len(set(ids)) == 17 and set(fold) == {0, 1, 2}
    assert set(y) == {0, 1} and set(original.index) == set(ids) and len(original) == 17
    original = original.loc[ids]
    recorded_folds = pd.read_csv(SRC/'folds.csv').set_index('patient_id')
    assert np.array_equal(recorded_folds.loc[ids, 'fold'].to_numpy(), fold)
    rows = {r['patient_id']: r for r in man['patients_manifest']}
    assert set(rows) == set(ids)
    ds = []
    for pid in ids:
        r = rows[pid]; p = SRC/r['path']
        assert p.resolve().parent == SRC/'patients' and r['phase'] == 'baseline'
        with np.load(verified(p, r['sha256']), allow_pickle=False) as f: ds.append({k: f[k].copy() for k in f.files})
    available = ds[0]['mask'][0]
    assert all(np.array_equal(d['mask'], np.broadcast_to(available, d['mask'].shape)) for d in ds)
    assert all(np.isfinite(d['x'][d['mask']]).all() and np.isnan(d['x'][~d['mask']]).all() for d in ds)
    logx = [np.log1p(d['x'][:, available]) for d in ds]
    assert all(np.isfinite(x).all() for x in logx)
    saved_scalers = []; checkpoints = []
    # Verify every checkpoint's SHA before any deserialization or head fitting.
    for k in range(3):
        tr = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k)
        saved = read(verified(SRC/'scalers'/f'fold{k}.json'))
        assert saved['train_patients'] == [ids[i] for i in tr]
        assert saved['heldout_patients'] == [ids[i] for i in te] and saved['fitted_train_only']
        assert saved['present_registry_indices'] == np.flatnonzero(available).tolist()
        saved_scalers.append(saved)
        e = next(r for r in evidence if r['fold'] == k and r['model'] == 'BC_RNA_only')
        checkpoints.append((verified(SRC/'models'/f'fold{k}_BC_RNA_only.pt', e['model_sha256']), e))
    put(private/'verified_inputs.json', inputs)
    oof = {b: np.full(17, np.nan) for b in BRANCHES}
    seen = {b: np.zeros(17, dtype=int) for b in BRANCHES}
    reference = np.full(17, np.nan); fold_results = []; history = []; total_steps = 0
    put(OUT/'fit_started.json', {'plan_sha256': plan_sha, 'unix': time.time(), 'head_fits': 6, 'steps': 150})
    for k in range(3):
        tr = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k)
        d = private/f'fold{k}'; d.mkdir(mode=0o700)
        fit_ids = [ids[i] for i in tr]; heldout_ids = [ids[i] for i in te]
        put(d/'fit_ids.json', {'train': fit_ids, 'heldout': heldout_ids, 'all_order': ids})
        rs = saved_scalers[k]['RNA_cell_scaler']
        train_cells = np.concatenate([logx[i] for i in tr]).astype(np.float64)
        assert rs['n_samples_seen'] == len(train_cells)
        assert np.max(np.abs(train_cells.mean(0)-rs['mean'])) < 1e-10
        assert np.max(np.abs(train_cells.var(0)-rs['var'])) < 1e-10
        rmean = np.asarray(rs['mean']); rscale = np.asarray(rs['scale'])
        assert np.isfinite(rscale).all() and (rscale > 0).all()
        bags = []
        for i, pid in enumerate(ids):
            x = np.zeros(ds[i]['x'].shape, dtype=np.float32)
            x[:, available] = (logx[i]-rmean)/rscale
            _, b = pilot.make_bags(rows[pid], ds[i], x, reg, 'train' if i in tr else 'validation')
            bags.append(b)
        path, e = checkpoints[k]
        assert sha(path) == e['model_sha256']
        ck = torch.load(path, map_location='cpu', weights_only=False)  # own checkpoint, exact trusted provenance verified first
        assert ck['steps'] == 25 and ck['registry_sha256'] == reg.sha256 and ck['fusion'] is False and ck['plan_sha256'] == man['plan_sha256']
        pilot.seed_all(); model = pilot.PilotModel(reg, False); model.load_state_dict(ck['model_state_dict'])
        assert pilot.parameter_hash(model) == e['final_parameters_sha256']
        model.eval(); model.requires_grad_(False)
        encoder_before = state_hash(model.joint); full_before = state_hash(model)
        with torch.no_grad():
            latent = []
            for b in bags:
                context = model.joint.forward_context(b, transition_mode='disabled')
                latent.append(torch.cat([block['baseline'].z for block in context['blocks']], dim=0).mean(0))
            z = torch.stack(latent).detach()
            assert z.shape == (17, 16) and torch.isfinite(z).all() and not z.requires_grad
            reference_logits = model.c_head(torch.cat([z, torch.zeros(17, 5)], dim=1)).squeeze(-1).numpy()
        error = float(np.max(np.abs(1/(1+np.exp(-reference_logits[te]))-original['BC_RNA_only'].to_numpy()[te])))
        assert error < 1e-6
        reference[te] = reference_logits[te]
        scaler = PatientLatentStandardization(16).fit(z[tr])
        scaler.eval(); scaler_before = state_hash(scaler)
        zs = scaler(z).detach()
        torch.save({'state_dict': scaler.state_dict(), 'fit_ids': fit_ids, 'heldout_ids': heldout_ids,
                    'floor': 1e-6, 'population_std': True, 'plan_sha256': plan_sha}, d/'latent_scaler.pt')
        put(d/'latent_scaler.json', {'fit_ids': fit_ids, 'heldout_ids': heldout_ids, 'mean': scaler.mean.tolist(),
                                   'scale': scaler.scale.tolist(), 'population_std': True, 'floor': 1e-6, 'state_sha256': scaler_before})
        np.savez_compressed(d/'frozen_patientmean_z.npz', patient_ids=np.asarray(ids), z=z.numpy(), fold=fold)
        paired_hash = None; branch_results = {}
        for branch in BRANCHES:
            # The SAME frozen tensor and SAME fresh seed0 head; preprocessing is the only difference.
            torch.manual_seed(0)
            head = torch.nn.Sequential(torch.nn.Linear(21, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
            initial_hash = state_hash(head)
            if paired_hash is None: paired_hash = initial_hash
            assert initial_hash == paired_hash
            torch.save(head.state_dict(), d/f'{branch}_head_initial.pt')
            hx = torch.cat([z if branch == BRANCHES[0] else zs, torch.zeros(17, 5)], dim=1)
            target = torch.tensor(y[tr], dtype=torch.float32)
            optimizer = torch.optim.Adam(head.parameters(), lr=.001, weight_decay=0.)
            with torch.no_grad(): initial_logits = head(hx).squeeze(-1).numpy()
            head.train()
            for step in range(1, 26):
                optimizer.zero_grad(set_to_none=True)
                logits = head(hx[tr]).squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
                assert torch.isfinite(loss)
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
                grad_norm = float(torch.sqrt(sum((p.grad*p.grad).sum() for p in head.parameters())))
                optimizer.step(); total_steps += 1
                with torch.no_grad(): post_logits = head(hx[tr]).squeeze(-1).numpy()
                history.append({'fold': k, 'branch': branch, 'step': step, 'pre_update_loss': float(loss.detach()),
                                'post_update_loss': metrics(y[tr], post_logits)['logloss'], 'gradient_norm': grad_norm,
                                'gradient_finite': True})
            head.eval()
            with torch.no_grad(): final_logits = head(hx).squeeze(-1).numpy()
            assert np.isfinite(final_logits).all()
            oof[branch][te] = final_logits[te]; seen[branch][te] += 1
            final_hash = state_hash(head)
            assert final_hash != initial_hash
            torch.save({'head_state_dict': head.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                        'branch': branch, 'fold': k, 'steps': 25, 'seed': 0, 'fit_ids': fit_ids,
                        'heldout_ids': heldout_ids, 'initial_state_sha256': initial_hash, 'final_state_sha256': final_hash,
                        'encoder_state_sha256': encoder_before, 'scaler_state_sha256': scaler_before,
                        'plan_sha256': plan_sha}, d/f'{branch}_head_final.pt')
            pd.DataFrame({'patient_id': ids, 'fold': fold, 'heldout': fold == k, 'y': y,
                          'initial_logit': initial_logits, 'logit': final_logits,
                          'probability': 1/(1+np.exp(-final_logits)), 'prediction': (final_logits >= 0).astype(int)}).to_csv(d/f'{branch}_predictions.csv', index=False)
            pd.DataFrame([r for r in history if r['fold'] == k and r['branch'] == branch]).to_csv(d/f'{branch}_loss.csv', index=False)
            branch_results[branch] = {'initial_state_sha256': initial_hash, 'final_state_sha256': final_hash,
                                     'initial_train': metrics(y[tr], initial_logits[tr]), 'initial_OOF': metrics(y[te], initial_logits[te]),
                                     'train': metrics(y[tr], final_logits[tr]), 'OOF': metrics(y[te], final_logits[te])}
        assert state_hash(scaler) == scaler_before
        assert state_hash(model.joint) == encoder_before and state_hash(model) == full_before
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        result = {'fold': k, 'n_train': len(tr), 'n_heldout': len(te), 'head_initial_hashes_equal': True,
                  'encoder_state_sha256_before': encoder_before, 'encoder_state_sha256_after': state_hash(model.joint),
                  'entire_source_model_state_unchanged': True, 'scaler_unchanged_during_fits': True,
                  'source_RNA_scaler_train_statistics_verified': True, 'reference_max_abs_probability_error': error,
                  'reference_only_original_end_to_end_RNA_BC': {'train': metrics(y[tr], reference_logits[tr]), 'OOF': metrics(y[te], reference_logits[te])},
                  'branches': branch_results}
        fold_results.append(result); put(OUT/f'fold{k}_summary.json', result)
        print(json.dumps({'fold': k, 'head_fits_completed': 2, 'cumulative_steps': total_steps,
                          'train': {b: branch_results[b]['train'] for b in BRANCHES},
                          'OOF': {b: branch_results[b]['OOF'] for b in BRANCHES}}), flush=True)
    assert total_steps == 150 and len(history) == 150
    assert all(np.all(seen[b] == 1) and np.isfinite(oof[b]).all() for b in BRANCHES)
    assert np.isfinite(reference).all()
    assert all(sha(p) == h for p, h in inputs.items())
    assert all(sha(p) == h for p, h in old_sources.items())
    assert sha(OUT/'preregistered_plan.json') == plan_sha
    combined = {b: metrics(y, oof[b]) for b in BRANCHES}
    ref = metrics(y, reference)
    delta = {key: combined[BRANCHES[1]][key]-combined[BRANCHES[0]][key] for key in ('logloss', 'AUROC', 'Brier', 'balanced_acc', 'logit_std')}
    summary = {'status': 'complete', 'plan_sha256': plan_sha, 'n': 17, 'folds': 3, 'head_fits': 6, 'total_steps': total_steps,
               'synthetic_tests_passed_before_fit': True, 'each_patient_has_exactly_one_OOF_prediction_per_branch': True,
               'all_source_inputs_unchanged': True, 'existing_python_sources_unchanged': True,
               'combined_OOF': combined, 'standardized_minus_raw': delta,
               'reference_only_original_end_to_end_RNA_BC': ref, 'fold_results': fold_results,
               'interpretation': 'Paired frozen-encoder head-only scale intervention. Improved OOF discrimination/calibration is metric-specific; no model selection. n=17 and repeated development limit inference. Not evidence of a unique cause or clinical effectiveness.'}
    put(OUT/'summary.json', summary)
    pd.DataFrame(history).to_csv(OUT/'training_loss.csv', index=False)
    predictions = pd.DataFrame({'patient_id': ids, 'fold': fold, 'y': y})
    for b in BRANCHES:
        predictions[b+'_logit'] = oof[b]; predictions[b+'_probability'] = 1/(1+np.exp(-oof[b])); predictions[b+'_prediction'] = (oof[b] >= 0).astype(int)
    predictions['reference_only_original_end_to_end_RNA_BC_probability'] = 1/(1+np.exp(-reference))
    predictions.to_csv(private/'oof_predictions.csv', index=False)
    put(private/'source_code_hashes.json', old_sources)
    put(private/'artifact_hashes.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    for p in OUT.rglob('*'): p.chmod(0o700 if p.is_dir() else 0o600)
    OUT.chmod(0o700)
    report = ['# Fixed patient-latent scale ablation', '',
              '6 head fits, 150 steps, 17 unique heldout patients per branch. No selection or tuning.', '',
              '| Method | OOF loss | AUROC | Brier | Logit std | Balanced acc |', '|---|---:|---:|---:|---:|---:|']
    for name, m in [*combined.items(), ('REFERENCE ONLY: original end-to-end RNA BC', ref)]:
        report.append(f"| {name} | {m['logloss']:.6f} | {m['AUROC']:.6f} | {m['Brier']:.6f} | {m['logit_std']:.6f} | {m['balanced_acc']:.6f} |")
    report += ['', 'Standardized minus raw: '+json.dumps(delta), '',
               'All paired initial head hashes match; frozen encoder/full source state unchanged; train-only population scalers unchanged throughout head training. Original reference OOF probabilities reproduced within 1e-6.',
               '', 'Only the raw frozen-z fresh-head branch is the intervention baseline. The historical end-to-end RNA BC is a separate reference.',
               '', 'Small sample (n=17), repeated development and fold-varying encoders limit conclusions. Metric-specific improvements are not proof of a unique failure cause, generalization or clinical effectiveness.',
               '', 'Private artifacts include fit_ids, scaler statistics/checkpoints, frozen z, initial/final heads, optimizer states, full per-fold predictions and losses; do not publish patient-level artifacts.']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({'status': 'complete', 'head_fits': 6, 'steps': total_steps, 'combined_OOF': combined,
                      'reference_only_original_end_to_end_RNA_BC': ref, 'standardized_minus_raw': delta}), flush=True)


if __name__ == '__main__': main()
