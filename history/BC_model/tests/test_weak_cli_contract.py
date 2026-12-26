"""Synthetic weak-C command-line integration; no real patient records."""
import json
import pytest
from test_joint_entrypoint import fixture_manifest, run


def test_weak_c_cli_roundtrip_is_explicit_and_baseline_only(tmp_path):
    manifest = fixture_manifest(tmp_path / 'source')
    plan = tmp_path / 'plan.json'
    planned = run('plan', '--manifest', manifest, '--output', plan)
    assert planned.returncode == 0, planned.stderr
    out = tmp_path / 'weak-run'
    result = run('fit', '--manifest', manifest, '--split-plan', plan, '--output', out,
                 '--max-steps', 1, '--objective', 'direct_response', '--weak-response', '--weak-max-blocks', 2)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['actual_optimizer_steps'] == 1
    assert summary['checkpoint_validation_reproduced'] is True
    config = json.loads((out / 'training/config.json').read_text())
    assert config['plan']['model_contract']['weak_joint']['max_blocks'] == 2
    assert config['plan']['model_contract']['weak_joint']['aggregation'] == 'equal_block_mean'
    rows = json.loads((out / 'data_access_ledger.json').read_text())
    assert {r['split'] for r in rows} <= {'train', 'validation'}
    assert all(r['record_id'].endswith('-baseline') for r in rows)


def test_weak_c_rejects_staig_combination_before_creating_output(tmp_path):
    manifest = fixture_manifest(tmp_path / 'source')
    plan = tmp_path / 'plan.json'
    assert run('plan', '--manifest', manifest, '--output', plan).returncode == 0
    out = tmp_path / 'reject'
    result = run('fit', '--manifest', manifest, '--split-plan', plan, '--output', out,
                 '--weak-c', '--staig-panel', 'synthetic-panel-does-not-exist.json')
    assert result.returncode == 2 and 'does not yet support STAIG' in result.stderr
    assert not out.exists()
