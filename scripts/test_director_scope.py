import json
from pathlib import Path

import lab_tools
import pytest


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "repo"
    current = repo / "runs/lab/director/example/round-0002"
    for folder in ("work", "plan/evidence", "audit/evidence", "experiment/evidence"):
        (current / folder).mkdir(parents=True)
    (repo / "binaries").mkdir()
    for name in ("sm64.us.strict", "manifest.json"):
        (repo / "binaries" / name).touch()
    (tmp_path / "scratch").mkdir()

    def scope(role, mode="read", work=None):
        return lab_tools.policy(repo, work or current / "work", current / role / "evidence", mode, tmp_path / "scratch")

    return repo, current, scope


@pytest.mark.parametrize("role", ["plan", "audit"])
def test_read_only_archive(job, role):
    repo, current, scope = job
    prev = current.parent / "round-0001"
    for folder in ("work", "experiment/evidence", "plan/evidence"):
        (prev / folder).mkdir(parents=True)
    future = current.parent / "round-0003/work"
    future.mkdir(parents=True)
    clean = repo / "runs/lab/independent/20261220/probe0"
    clean.mkdir(parents=True)
    (clean / "rgb.npy").touch()
    (clean / "inputs.npy").symlink_to(repo / "binaries/manifest.json")
    paths, env = scope(role)
    allowed = {Path(p) for p, _ in paths if Path(p).is_relative_to(repo)}
    assert allowed == {
        current / "work",
        current / role / "evidence",
        current / "experiment/evidence",
        prev / "work",
        prev / "experiment/evidence",
        clean / "rgb.npy",
    }
    assert not any(mask & 2 for p, mask in paths if Path(p) in allowed)
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["SELF_PLAY"] == clean.parent
    assert env["DIRECTOR_ROUND"] == current
    assert not any(mask & 32768 for _, mask in paths)


@pytest.mark.parametrize(("resource", "card"), [("cpu", None), ("gpu", 1), ("game", 2)])
def test_experiment_grants(job, resource, card, monkeypatch):
    repo, current, scope = job
    monkeypatch.setattr(Path, "is_char_device", lambda p: True)
    (current / "contract.json").write_text(json.dumps(dict(resource=resource, card=card)))
    paths, env = scope("experiment", "write")
    assert {p for p, mask in paths if mask & 2 and Path(p).is_relative_to(repo)} == {
        current / "work",
        current / "experiment/evidence",
    }
    assert env["CUDA_VISIBLE_DEVICES"] == ("" if card is None else str(card))
    devices = {str(p) for p, mask in paths if mask & 32768}
    expected = (
        set() if card is None else {f"/dev/nvidia{card}", "/dev/nvidiactl", "/dev/nvidia-modeset", "/dev/nvidia-uvm"}
    )
    assert devices == expected
    files = {(p, mask) for p, mask in paths if Path(p).is_relative_to(repo / "binaries")}
    assert files == (
        {(repo / "binaries/sm64.us.strict", 5), (repo / "binaries/manifest.json", 4)} if resource == "game" else set()
    )


def test_fail_closed(job):
    repo, current, scope = job
    for role, mode in [("audit", "write"), ("experiment", "director"), ("experiment", "write"), ("../odd", "read")]:
        with pytest.raises(ValueError):
            scope(role, mode)
    for resource, card in [("invalid", None), ("cpu", 2), ("gpu", True), ("game", None), ("gpu", 3)]:
        (current / "contract.json").write_text(json.dumps(dict(resource=resource, card=card)))
        with pytest.raises(ValueError):
            scope("experiment", "write")
    with pytest.raises(ValueError):
        scope("plan", work=repo)
    fake_work = current.parent / "round-0001/work"
    fake_work.parent.mkdir()
    fake_work.symlink_to(repo)
    assert (fake_work, 13) not in scope("plan")[0]
    (current / "work").rename(current / "old")
    (current / "work").symlink_to(repo)
    with pytest.raises(ValueError):
        scope("plan")
