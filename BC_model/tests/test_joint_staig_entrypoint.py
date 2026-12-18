"""Native STAIG CLI integration on synthetic data, never clinical evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from test_joint_entrypoint import fixture_manifest

ROOT = Path(__file__).resolve().parents[1]
STAIG = Path('/home/yat/cross_platform/STAIG-main')


def call(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src') + os.pathsep + str(STAIG),
               PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return subprocess.run([sys.executable, '-B', '-m', 'bc_model.joint_cli', *map(str, args)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)


def test_native_cli_pair_uses_same_inputs_and_shared_bc_initialization(tmp_path):
    manifest_path = fixture_manifest(tmp_path / 'source')
    manifest = json.loads(manifest_path.read_text())
    for row in manifest['observations']:
        path = Path(manifest['data_root']) / row['path']
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays['source_feature_keys'] = np.array(['RNA:synthetic_source:G' + str(i) for i in range(4)])
        np.savez(path, **arrays)
        row['file_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    plan_path = tmp_path / 'plan.json'
    planned = call('plan', '--manifest', manifest_path, '--output', plan_path)
    assert planned.returncode == 0, planned.stderr
    panel_path = tmp_path / 'panel.json'
    panel_path.write_text(json.dumps({'feature_keys': ['RNA:FIXTURE:G' + str(i) for i in range(1, 5)],
                                      'notice': 'synthetic panel; not real biological data'}))
    common = ['fit', '--manifest', manifest_path, '--split-plan', plan_path,
              '--max-steps', '2', '--epochs', '1', '--seed', '20261208']
    plain = call(*common, '--output', tmp_path / 'plain')
    assert plain.returncode == 0, plain.stdout + plain.stderr
    fusion = call(*common, '--output', tmp_path / 'fusion', '--staig-panel', panel_path,
                  '--staig-pretrain-steps', '2', '--staig-hidden-dim', '8', '--staig-neighbors', '2')
    assert fusion.returncode == 0, fusion.stdout + fusion.stderr
    plain_summary = json.loads((tmp_path / 'plain/summary.json').read_text())
    fusion_summary = json.loads((tmp_path / 'fusion/summary.json').read_text())
    assert plain_summary['staig_enabled'] is False
    assert fusion_summary['staig_enabled'] is True
    assert plain_summary['shared_bc_initial_state_sha256'] == fusion_summary['shared_bc_initial_state_sha256']
    assert fusion_summary['staig_pretrain_successful_steps'] == 2
    assert fusion_summary['staig_projection_consumed_steps'] > 0
    assert fusion_summary['staig_validation_eligibility_counts']['fused'] > 0
    assert fusion_summary['checkpoint_validation_reproduced'] is True
    assert json.loads((tmp_path / 'plain/data_access_ledger.json').read_text()) == json.loads((tmp_path / 'fusion/data_access_ledger.json').read_text())
    assert json.loads((tmp_path / 'plain/label_access_ledger.json').read_text()) == json.loads((tmp_path / 'fusion/label_access_ledger.json').read_text())
    pretrain = json.loads((tmp_path / 'fusion/staig_pretraining.json').read_text())
    development = json.loads((tmp_path / 'fusion/development_manifest.json').read_text())
    train_ids = {row['record_id'] for row in development['observations'] if row['split'] == 'train'}
    assert set(pretrain['pretraining']['record_ids']) <= train_ids
    assert pretrain['net_parameters_sha256'] != pretrain['pretraining']['initial_net_parameters_sha256']
