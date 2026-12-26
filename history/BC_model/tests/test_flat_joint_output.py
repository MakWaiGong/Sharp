"""Synthetic-only flat output safety and backward compatibility tests."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
import torch
import bc_model.joint_training as jt
from test_joint_training import model, bundle
from test_weak_joint_integration import weak, data, combine

NAMES = ("loss_history.json", "config.json", "bindings.json", "coverage.json", "validation.json", "checkpoint.pt")

@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def run(m, out, prefix="A_run", **kw):
    return jt.train_joint(m, bundle(m), output_dir=out, artifact_prefix=prefix,
                          max_optimizer_steps=1, **kw)


@pytest.mark.parametrize("mode", ["A", "B", "C", "joint"])
def test_flat_roundtrip_and_existing_preserved(tmp_path, mode):
    sentinel = tmp_path / "existing.bin"
    sentinel.write_bytes(b"keep unchanged")
    m = model()
    val = bundle(m, split="validation", patient="validation_patient")
    result = run(m, tmp_path, mode, task_mode=mode, validation_data=val)
    assert result["checkpoint"] == str(tmp_path / (mode + "__checkpoint.pt"))
    assert result["output_mode"] == "flat_prefixed" and result["artifact_prefix"] == mode
    assert {p.name for p in tmp_path.iterdir()} == {"existing.bin", mode + "__reservation.json", *[mode + "__" + n for n in NAMES]}
    assert all(p.is_file() for p in tmp_path.iterdir())
    assert sentinel.read_bytes() == b"keep unchanged"
    loaded, meta = jt.load_joint_checkpoint(result["checkpoint"], True)
    assert jt.evaluate_joint(loaded, val, coverage=meta["coverage"], task_mode=mode) == result["validation"]
    assert json.loads((tmp_path / (mode + "__validation.json")).read_text()) == result["validation"]
    layout = meta["plan"]["bindings"]["output_layout"]
    assert layout["mode"] == "flat_prefixed" and layout["artifact_prefix"] == mode
    assert layout["artifacts"]["checkpoint.pt"] == result["checkpoint"]
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(FileExistsError):
        run(model(), tmp_path, mode)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("name", [*NAMES, "reservation.json"])
def test_partial_existing_rejected_without_touching_model(tmp_path, name):
    p = tmp_path / ("A_run__" + name)
    p.write_bytes(b"existing")
    m = model()
    before = copy.deepcopy(m.state_dict())
    with pytest.raises(FileExistsError):
        run(m, tmp_path)
    assert list(tmp_path.iterdir()) == [p]
    assert p.read_bytes() == b"existing"
    for key, value in m.state_dict().items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, before[key])


@pytest.mark.parametrize("prefix", ["", "../bad", "/abs", "a/b", "a\\b", ".hidden", " leading", "x\n", "é", "a" * 81, 1, False])
def test_unsafe_prefix_creates_nothing(tmp_path, prefix):
    with pytest.raises(ValueError, match="artifact_prefix"):
        run(model(), tmp_path, prefix)
    assert list(tmp_path.iterdir()) == []


def test_missing_or_file_directory_not_created(tmp_path):
    with pytest.raises(NotADirectoryError):
        run(model(), tmp_path / "missing" / "child")
    assert list(tmp_path.iterdir()) == []
    p = tmp_path / "file"
    p.write_bytes(b"keep")
    with pytest.raises(NotADirectoryError):
        run(model(), p)
    assert p.read_bytes() == b"keep"


def test_symlink_paths_and_dangling_artifact_rejected(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    nested = real / "nested"
    nested.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    for directory in (alias, alias / "nested"):
        with pytest.raises(ValueError, match="symlink"):
            run(model(), directory)
    dangling = real / "A_run__validation.json"
    dangling.symlink_to(real / "absent")
    with pytest.raises(FileExistsError):
        run(model(), real)
    assert dangling.is_symlink() and not dangling.exists()
    assert sorted(p.name for p in real.iterdir()) == ["A_run__validation.json", "nested"]


def test_failure_marker_is_not_success_and_cannot_retry(tmp_path, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic injected failure")
    monkeypatch.setattr(jt, "_a_forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        run(model(), tmp_path)
    files = list(tmp_path.iterdir())
    assert [p.name for p in files] == ["A_run__reservation.json"]
    record = json.loads(files[0].read_text())
    assert record["status"] == "reserved"
    assert "not evidence of successful completion" in record["notice"]
    assert "success" not in capsys.readouterr().out.lower()
    before = files[0].read_bytes()
    with pytest.raises(FileExistsError):
        run(model(), tmp_path)
    assert files[0].read_bytes() == before


def test_concurrent_same_prefix_rejected_before_training(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    original = jt._a_forward
    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        return original(*args, **kwargs)
    monkeypatch.setattr(jt, "_a_forward", paused)
    first, second = model(), model()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run, first, tmp_path)
        try:
            assert entered.wait(20)
            with pytest.raises(FileExistsError):
                run(second, tmp_path)
        finally:
            release.set()
        result = future.result(timeout=30)
    assert Path(result["checkpoint"]).is_file()


def test_write_race_never_overwrites_existing_file(tmp_path, monkeypatch):
    original = jt._write
    def racing(path, payload):
        if path.name.endswith("validation.json"):
            path.write_bytes(b"concurrent-existing")
        return original(path, payload)
    monkeypatch.setattr(jt, "_write", racing)
    with pytest.raises(FileExistsError):
        run(model(), tmp_path)
    assert (tmp_path / "A_run__validation.json").read_bytes() == b"concurrent-existing"
    assert (tmp_path / "A_run__reservation.json").is_file()
    assert not (tmp_path / "A_run__checkpoint.pt").exists()


def test_reservation_exclusive_race(tmp_path, monkeypatch):
    original = jt._write
    def racing(path, payload):
        if path.name.endswith("reservation.json"):
            path.write_bytes(b"competing-reservation")
        return original(path, payload)
    monkeypatch.setattr(jt, "_write", racing)
    with pytest.raises(FileExistsError):
        run(model(), tmp_path)
    assert (tmp_path / "A_run__reservation.json").read_bytes() == b"competing-reservation"
    assert len(list(tmp_path.iterdir())) == 1


def test_checkpoint_exclusive_race(tmp_path, monkeypatch):
    original = jt._write
    def racing(path, payload):
        original(path, payload)
        if path.name.endswith("validation.json"):
            (tmp_path / "A_run__checkpoint.pt").write_bytes(b"existing-checkpoint")
    monkeypatch.setattr(jt, "_write", racing)
    with pytest.raises(FileExistsError):
        run(model(), tmp_path)
    assert (tmp_path / "A_run__checkpoint.pt").read_bytes() == b"existing-checkpoint"
    assert json.loads((tmp_path / "A_run__reservation.json").read_text())["status"] == "reserved"


def test_validation_failure_retains_only_reservation(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic validation failure")
    monkeypatch.setattr(jt, "evaluate_joint", fail)
    m = model()
    with pytest.raises(RuntimeError, match="validation failure"):
        run(m, tmp_path, validation_data=bundle(m, split="validation", patient="val"))
    assert [p.name for p in tmp_path.iterdir()] == ["A_run__reservation.json"]


def test_prefix_length_boundary_and_binding_ownership(tmp_path):
    m = model()
    original = {"caller": "unchanged"}
    r = run(m, tmp_path, "a" * 80, bindings=original)
    assert original == {"caller": "unchanged"}
    assert Path(r["checkpoint"]).name == "a" * 80 + "__checkpoint.pt"
    with pytest.raises(ValueError, match="output_layout"):
        run(model(), tmp_path, "unused", bindings={"output_layout": {"mode": "wrong"}})
    assert not (tmp_path / "unused__reservation.json").exists()


def test_default_unchanged_and_two_distinct_prefixes(tmp_path):
    legacy = run(model(), tmp_path / "legacy", None, task_mode="C")
    assert {p.name for p in (tmp_path / "legacy").iterdir()} == set(NAMES)
    assert legacy["output_mode"] == "new_directory" and legacy["artifact_prefix"] is None
    assert "output_layout" not in legacy["metadata"]["plan"]["bindings"]
    with pytest.raises(FileExistsError):
        run(model(), tmp_path / "legacy", None)
    first = run(model(), tmp_path, "A_unique", task_mode="C")
    before = Path(first["checkpoint"]).read_bytes()
    second = run(model(), tmp_path, "B_unique", task_mode="C")
    assert Path(first["checkpoint"]).read_bytes() == before
    assert first["loss_history"] == second["loss_history"] == legacy["loss_history"]
    expected = copy.deepcopy(first["metadata"]["plan"])
    del expected["bindings"]["output_layout"]
    assert expected == legacy["metadata"]["plan"]
    old, _ = jt.load_joint_checkpoint(legacy["checkpoint"], True)
    flat, _ = jt.load_joint_checkpoint(first["checkpoint"], True)
    for key, value in old.state_dict().items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, flat.state_dict()[key])


@pytest.mark.parametrize("probe", [False, True])
def test_weak_flat_roundtrip(tmp_path, probe):
    m = weak(probe=probe)
    training = combine(data(m, "p1", 0), data(m, "p2", 1))
    val = data(m, "v1", 1, "validation")
    r = jt.train_joint(m, training, validation_data=val, output_dir=tmp_path,
        artifact_prefix="weak_probe" if probe else "weak", task_mode="C", max_optimizer_steps=1)
    loaded, meta = jt.load_joint_checkpoint(r["checkpoint"], True)
    assert loaded.probe_encoder == probe
    assert jt.evaluate_joint(loaded, val, coverage=meta["coverage"], task_mode="C") == r["validation"]


def test_probe_flat_roundtrip(tmp_path):
    from test_probe_model import setup_models, probe_block
    from bc_model.probe_model import ProbeJointBCModel
    legacy, reg = setup_models()
    m = ProbeJointBCModel(copy.deepcopy(legacy.config), reg, condition_names=("c",), response_endpoint_names=("source_R_NR",))
    block = probe_block(reg, second=1.)
    block.metadata.update(condition_names=["c"], response_endpoint_names=["source_R_NR"])
    obs = dict(record_id="synthetic_obs", source_id="synthetic_source", patient_key="p1", isolation_key="p1",
        sample_id="s1", phase="baseline", split="train", modality="probe", unit="roi", block=block,
        metric_scale="train_feature_standardized_v1", source_sha256="a" * 64)
    training = dict(observations=[obs], distributions=[], endpoints=[], unavailable=[])
    r = jt.train_joint(m, training, output_dir=tmp_path, artifact_prefix="Probe", max_optimizer_steps=1)
    loaded, _ = jt.load_joint_checkpoint(r["checkpoint"], True)
    assert isinstance(loaded, ProbeJointBCModel)
    torch.testing.assert_close(loaded.core.backbone.encoder.probe_modality_embedding,
                               m.core.backbone.encoder.probe_modality_embedding)
