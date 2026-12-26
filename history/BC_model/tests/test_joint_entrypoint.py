"""End-to-end development CLI tests on synthetic, nonclinical observations."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def fixture_manifest(root):
    root.mkdir()
    observations, distributions, endpoints = [], [], []
    keys = np.array(['RNA:FIXTURE:G1', 'RNA:FIXTURE:G2', 'RNA:FIXTURE:G3', 'RNA:FIXTURE:G4'])
    for patient in range(5):
        pid = 'synthetic-patient-' + str(patient)
        ids = {}
        for phase, count in [('baseline', 4), ('post', 5)]:
            rid = pid + '-' + phase
            ids[phase] = rid
            x = np.arange(count * 4, dtype=np.float32).reshape(count, 4) / 10 + patient + (0.2 if phase == 'post' else 0)
            path = root / (rid + '.npz')
            np.savez(path, x=x, feature_keys=keys, feature_mask=np.ones(4, dtype=bool),
                     pos=np.column_stack([np.arange(count), np.zeros(count)]).astype(np.float32),
                     group_ids=np.zeros(count, dtype=np.int64), unit_ids=np.array([rid + ':' + str(i) for i in range(count)]))
            observations.append({'record_id': rid, 'source_id': 'synthetic_source', 'patient_key': pid,
                'identity_evidence': 'explicit synthetic fixture', 'isolation_key': pid, 'source_role': 'public',
                'sample_id': rid, 'phase': phase, 'modality': 'rna', 'unit': 'spot', 'path': path.name,
                'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'value_transform': 'synthetic values',
                'coordinate_unit': 'synthetic grid', 'coordinate_evidence': 'synthetic coordinates',
                'provenance': {'kind': 'synthetic fixture', 'source': 'generated in test'},
                'stratum': 'positive' if patient % 2 else 'negative'})
        distributions.append({'distribution_id': pid + '-pair', 'source_id': 'synthetic_source',
            'patient_key': pid, 'baseline_record_ids': [ids['baseline']], 'post_record_ids': [ids['post']],
            'condition_name': 'synthetic_context', 'transition_mode': 'cohort',
            'pair_evidence': 'synthetic paired patient', 'same_organ_evidence': 'synthetic same organ',
            'aggregation': 'pooled_units'})
        endpoints.append({'endpoint_key': pid + '-endpoint', 'source_id': 'synthetic_source',
            'patient_key': pid, 'endpoint_name': 'synthetic_endpoint', 'response': patient % 2,
            'baseline_record_ids': [ids['baseline']], 'condition_name': None, 'transition_mode': 'disabled',
            'label_evidence': 'synthetic labels only'})
    result = {'version': 'bc_joint_manifest_v1', 'data_root': str(root), 'observations': observations,
              'distribution_groups': distributions, 'clinical_endpoints': endpoints,
              'source_coverage': [{'source_id': 'synthetic_source'}]}
    path = root / 'manifest.json'
    path.write_text(json.dumps(result))
    return path


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return subprocess.run([sys.executable, '-B', '-m', 'bc_model.joint_cli', *map(str, args)],
                          cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)


@pytest.mark.parametrize('mode', ['joint', 'direct_response', 'expression_moments', 'masked_reconstruction'])
def test_planning_training_reporting_and_checkpoint_roundtrip(tmp_path, mode):
    manifest = fixture_manifest(tmp_path / 'source')
    plan = tmp_path / 'plan.json'
    planned = run('plan', '--manifest', manifest, '--output', plan)
    assert planned.returncode == 0, planned.stderr
    out = tmp_path / 'run'
    trained = run('fit', '--manifest', manifest, '--split-plan', plan, '--output', out,
                  '--max-steps', 3, '--objective', mode, '--weight-expression-moments', '0.5')
    assert trained.returncode == 0, trained.stdout + trained.stderr
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['task_mode'] == mode
    objectives = {'masked_reconstruction', 'expression_moments', 'direct_response'}
    assert set(summary['task_source_exposures']) == (objectives if mode == 'joint' else {mode})
    assert set(summary['figure_counts']['by_task']) == objectives
    config = json.loads((out / 'training/config.json').read_text())
    assert config['plan']['task_weights']['B'] == 0.5  # internal checkpoint key remains stable
    assert summary['actual_optimizer_steps'] > 0
    assert summary['checkpoint_validation_reproduced'] is True
    assert summary['withheld_records_not_opened_by_loader'] > 0
    ledger = json.loads((out / 'data_access_ledger.json').read_text())
    assert {row['split'] for row in ledger} <= {'train', 'validation'}
    if mode == 'direct_response':
        assert all(row['record_id'].endswith('-baseline') for row in ledger)
    validation = json.loads((out / 'validation_report/validation.json').read_text())
    assert validation['scope'] == 'validation'
    assert all(row['task'] in objectives for row in validation['per_record'])
    assert (out / 'training/checkpoint.pt').is_file()
    refused = run('fit', '--manifest', manifest, '--split-plan', plan, '--output', out)
    assert refused.returncode == 2
    assert 'new directory' in refused.stderr


def test_unknown_run_is_rejected_before_creating_output(tmp_path):
    manifest = fixture_manifest(tmp_path / 'source')
    plan = tmp_path / 'plan.json'
    assert run('plan', '--manifest', manifest, '--output', plan).returncode == 0
    out = tmp_path / 'should-not-exist'
    result = run('fit', '--manifest', manifest, '--split-plan', plan, '--run', 'nonexistent', '--output', out)
    assert result.returncode == 2
    assert not out.exists()


def test_fit_help_separates_engineering_objectives_from_research():
    help_text = run('fit', '--help').stdout
    assert '--weak-response' in help_text and '--objective' in help_text
    for old in ('--weak-c', '--weight-a', '--weight-b', '--weight-c', '--task-mode'):
        assert old not in help_text
