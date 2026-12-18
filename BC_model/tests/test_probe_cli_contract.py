"""Synthetic opt-in probe CLI test; no real records or patient data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from test_joint_entrypoint import fixture_manifest, run


@pytest.mark.parametrize('unit', ['roi', 'aoi', 'fov'])
def test_probe_cli_is_explicit_and_synthetic_checkpoint_roundtrips(tmp_path, unit):
    path = fixture_manifest(tmp_path / 'source')
    manifest = json.loads(path.read_text())
    for row in manifest['observations']:
        payload = Path(manifest['data_root']) / row['path']
        with np.load(payload, allow_pickle=False) as z:
            values = {k: z[k] for k in z.files}
        values['feature_keys'] = np.array(['PROBE:synthetic:G1', 'PROBE:synthetic:G2',
                                           'PROBE:synthetic:G3', 'PROBE:synthetic:G4'])
        np.savez(payload, **values)
        row['modality'] = 'probe'
        row['unit'] = unit
        row['file_sha256'] = hashlib.sha256(payload.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    plan = tmp_path / 'plan.json'
    planned = run('plan', '--manifest', path, '--output', plan)
    assert planned.returncode == 0, planned.stderr
    refused_dir = tmp_path / 'no-opt-in'
    refused = run('fit', '--manifest', path, '--split-plan', plan, '--output', refused_dir,
                  '--max-steps', 1, '--task-mode', 'A')
    assert refused.returncode == 2 and '--probe-encoder' in refused.stderr
    assert not refused_dir.exists()
    out = tmp_path / 'opt-in'
    fitted = run('fit', '--manifest', path, '--split-plan', plan, '--output', out,
                 '--max-steps', 1, '--task-mode', 'A', '--probe-encoder')
    assert fitted.returncode == 0, fitted.stdout + fitted.stderr
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['actual_optimizer_steps'] == 1
    assert summary['checkpoint_validation_reproduced'] is True


def test_weak_c_with_probe_and_aoi_uses_both_opt_ins(tmp_path):
    path = fixture_manifest(tmp_path / 'source')
    manifest = json.loads(path.read_text())
    for row in manifest['observations']:
        payload = Path(manifest['data_root']) / row['path']
        with np.load(payload, allow_pickle=False) as z:
            values = {k: z[k] for k in z.files}
        values['feature_keys'] = np.array(['PROBE:synthetic:G1', 'PROBE:synthetic:G2',
                                           'PROBE:synthetic:G3', 'PROBE:synthetic:G4'])
        np.savez(payload, **values)
        row['modality'] = 'probe'; row['unit'] = 'aoi'
        row['file_sha256'] = hashlib.sha256(payload.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    plan = tmp_path / 'plan.json'
    planned = run('plan', '--manifest', path, '--output', plan)
    assert planned.returncode == 0, planned.stderr
    out = tmp_path / 'weak-probe'
    result = run('fit', '--manifest', path, '--split-plan', plan, '--output', out,
                 '--max-steps', 2, '--task-mode', 'C', '--weak-c', '--probe-encoder')
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['actual_optimizer_steps'] == 2
    assert summary['checkpoint_validation_reproduced'] is True
    config = json.loads((out / 'training/config.json').read_text())
    assert config['plan']['model_contract']['weak_joint']['probe_encoder'] is True
