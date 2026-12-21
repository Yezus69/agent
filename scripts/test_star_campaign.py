import json
from pathlib import Path

import pytest
import star_campaign as lab


@pytest.fixture()
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "BASE", tmp_path)
    monkeypatch.setattr(lab.cycle, "LAB", tmp_path)
    monkeypatch.setattr(lab, "active", lambda x: True)
    monkeypatch.setattr(lab.dash, "briefing", lambda: [])
    (tmp_path / "enabled").touch()
    (tmp_path / "plan.md").write_text("Explore the first opportunity")
    return tmp_path


def test_dashboard_tracks_new_experiment_separately(campaign):
    d = lab.folder(1, "field")
    (d / "evidence").mkdir(parents=True)
    (d / "experiment.prompt").write_text("never show the prompt")
    (d / "experiment.jsonl").write_text(
        json.dumps(
            dict(type="item.completed", item=dict(type="agent_message", phase="commentary", text="checking transfer"))
        )
        + "\n"
    )
    lab.record("Check", "token=private review")
    view = lab.snapshot()
    assert view["status"] == "running" and view["round"] == 1
    assert view["teams"][0]["update"] == "checking transfer"
    assert not view["starts"] and view["candidateStars"] is None and view["verifiedStars"] == 0
    assert "private" not in str(view) and "never show" not in str(view)
    (campaign / "STOP").touch()
    assert lab.snapshot()["status"] == "paused" and lab.snapshot()["next"] is None


def test_isolated_training_inputs(tmp_path, monkeypatch):
    import lab_tools

    repo = tmp_path / "repo"
    clean = repo / "runs/lab/independent/20261220"
    out = repo / "runs/lab/stars/blank01/round-0001/motor/evidence"
    work = tmp_path / "work"
    temp = tmp_path / "temp"
    for d in (out, work, clean / "probe0", temp):
        d.mkdir(parents=True)
    (clean / "probe0/inputs.npy").touch()
    monkeypatch.chdir(tmp_path)
    paths, env = lab_tools.policy(repo, work, out, "write", str(temp))
    grants = {Path(p) for p, _ in paths}
    assert env["SELF_PLAY"] == clean and env["STAR_LAB"] == out.parents[2]
    assert clean / "probe0/inputs.npy" in grants and clean / "brain.pt" in grants
    assert not any((clean / "paced").is_relative_to(p) for p in grants)
    assert not any((repo / "runs/lab/situated").is_relative_to(p) for p in grants)


def test_current_observations_precede_the_assignment_and_ignore_links(campaign):
    lead = lab.folder(1, "field").parent / "lead"
    lead.mkdir(parents=True)
    report = lead / "debrief.md"
    report.write_text("Access was unchanged.")
    text = lab.snapshot()["decision"]
    assert text.startswith("Access was unchanged.") and "Explore the first opportunity" in text
    report.rename(campaign / "elsewhere.md")
    report.symlink_to(campaign / "elsewhere.md")
    assert lab.snapshot()["decision"] == "Explore the first opportunity"
