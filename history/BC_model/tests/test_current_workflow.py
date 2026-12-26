"""Only synthetic data and command refusals; no live cohort files."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def call(*args):
    return subprocess.run([sys.executable, '-B', *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)


def test_default_root_entry_is_read_only():
    listing = call('model.py')
    assert listing.returncode == 0, listing.stderr
    assert [r['role'] for r in json.loads(listing.stdout)] == ['auxiliary','primary','downstream_increment']
    status = call('model.py', 'tasks', 'status')
    assert status.returncode == 0 and not json.loads(status.stdout)['training_authorized']
    assert call('model.py','tasks','describe','--task','A').returncode == 2


@pytest.mark.parametrize('name', [
    'diagnose_hospital_c_v1.py', 'verify_hospital_c_pilot_metrics_v1.py',
    'verify_hospital_latent_scale_v1.py', 'run_hospital_c_latent_scale_ablation_v1.py',
    'hospital_c_morphology_pilot_v1.py', 'prepare_three_cohorts.py'])
def test_archived_commands_stop_before_optional_imports(name):
    # -S: refusal must not need scientific packages, model loading or any patient file.
    result = call('-S', 'tools/'+name, 'fit', '--approval', 'does_not_exist')
    assert result.returncode != 0 and 'Archived' in result.stderr and 'Traceback' not in result.stderr


def test_historical_preparation_is_not_the_default(tmp_path):
    out = tmp_path/'must-not-exist'
    for name, extra in [('prepare_joint_public.py', []), ('prepare_joint_public.py',['--legacy-replay','--include-tonic']),
                        ('prepare_joint_fusion_panel.py', []), ('three_task_forward_smoke.py', [])]:
        result = call('tools/'+name, '--output', out, *extra)
        assert result.returncode==2 and 'Archived' in result.stderr, result.stderr
        assert not out.exists()
    result = subprocess.run(['bash', 'tools/run_three_cohorts.sh'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==2 and 'Archived' in result.stderr


def test_input_smoke_default_creates_only_synthetic_outputs(tmp_path):
    out = tmp_path/'synthetic'
    result = call('tools/smoke_patient_input_v2.py','--output',out)
    assert result.returncode==0, result.stderr
    report = json.loads((out/'report.json').read_bytes())
    assert report['scope']=='synthetic_only' and report['payload_read_set']==[]
    assert not report['training'] and report['formal_score'] is None
    assert report['synthetic']['parameter_hash_unchanged'] and all(t['passed'] for t in report['tests'])
