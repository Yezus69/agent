import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import bodyread
import landings


def test_body_counts_keep_exposure_and_missing_grades_separate(tmp_path, monkeypatch):
    T = 90
    D = {"level": np.full((T, 2), 16), "pos": np.ones((T, 2, 3)), "health": np.full((T, 2), 0x880), "action": np.full((T, 2), 0x04000040)}
    D["action"][10:30, 0] = 0x300024D0
    D["action"][10:50, 1] = 0x300024D0
    monkeypatch.setattr(landings, "telemetry", lambda _: D)
    (tmp_path / "body").mkdir()
    st = [{"body": 0, "end": 40, "target": "own target", "grade": {"worked": "yes"}},
          {"body": 0, "end": 50, "target": "own target", "grade": None},
          {"body": 1, "end": 60, "target": "own target", "grade": {"worked": "no"}},
          {"body": 1, "end": 70, "target": "", "grade": {"worked": "yes"}}]
    (tmp_path / "body" / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in st))
    b = bodyread.body_counts(tmp_path)
    assert [(x["moat_ticks"], x["moat_exits"]) for x in b] == [(20, 1), (40, 1)]
    assert [(x["target_steps"], x["target_graded"], x["target_yes"], x["target_ungraded"]) for x in b] == [(2, 1, 1, 1), (1, 1, 0, 0)]
    r = bodyread.clustered({"learn": {"bodies": b}})["rates"]["learn"]
    assert r["moat_exits_per_moat_body_hour"]["rate"] == 1200
    assert r["done_target"]["rate"] == .5
    assert r["target_yes_per_all_steps"]["rate"] == 1 / 3


def records(yes, graded):
    return [{"ticks": 90, "target_yes": y, "target_graded": d, "target_steps": d, "moat_ticks": 0, "moat_exits": 0, "room_passes": 0, "room_visits": 0} for y, d in zip(yes, graded)]


def test_bootstrap_uses_bodies_and_ratios_of_counts():
    r = bodyread.clustered({"learn": {"bodies": records([100, 0], [100, 1])}})["rates"]["learn"]["done_target"]
    assert r["rate"] == 100 / 101
    assert r["ci95"] == [0, 1]
    collapsed = bodyread.clustered({"learn": {"bodies": records([100], [101])}})["rates"]["learn"]["done_target"]
    assert collapsed["ci95"][1] - collapsed["ci95"][0] < r["ci95"][1] - r["ci95"][0]


def test_four_arm_cli_emits_every_arm_and_contrast(tmp_path, monkeypatch):
    names = ["parent", "middle", "learn", "twin"]
    for name in names:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(bodyread, "arm", lambda run, log: {"totals": {}, "windows": [], "point": []})
    monkeypatch.setattr(bodyread, "body_counts", lambda run: records([names.index(run.name)], [4]))
    monkeypatch.setattr(bodyread, "plot", lambda *args: None)
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", ["bodyread", str(tmp_path), "--out", str(out), "--arms", *names, "--clustered"])
    bodyread.main()
    assert set(json.loads(out.read_text())) == set(names)
    r = json.loads((tmp_path / "comparison_contrasts.json").read_text())
    assert set(r["rates"]) == set(names)
    assert set(r["learn_contrasts"]) == {"parent", "middle", "twin"}
    assert r["learn_contrasts"]["parent"]["done_target"]["learn_minus_reference"] == .5
    assert r["rates"]["parent"]["room_passes_per_visit"]["rate"] is None
    assert r["rates"]["parent"]["room_passes_per_visit"]["ci95"] is None


def test_missing_requested_arm_stops_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bodyread", str(tmp_path), "--out", str(tmp_path / "out.json"), "--arms", "parent", "learn"])
    with pytest.raises(SystemExit, match="2"):
        bodyread.main()


def test_existing_empty_arm_cannot_disappear_from_contrasts(tmp_path, monkeypatch):
    (tmp_path / "parent").mkdir()
    monkeypatch.setattr(bodyread, "arm", lambda *args: {"totals": {}, "windows": [], "point": []})
    monkeypatch.setattr(sys, "argv", ["bodyread", str(tmp_path), "--out", str(tmp_path / "out.json"), "--arms", "parent", "--clustered"])
    with pytest.raises(SystemExit, match="2"):
        bodyread.main()
    assert not (tmp_path / "out_contrasts.json").exists()


def test_completed_read_keeps_the_final_partial_log_interval(tmp_path, monkeypatch):
    (tmp_path / "body").mkdir()
    (tmp_path / "meta.json").write_text(json.dumps({"ticks": 6000, "start_tick": 0}))
    log = tmp_path / "arm.log"
    log.write_text(json.dumps({"minutes": 9.0, "tick": 5404}) + "\n")
    monkeypatch.setattr(bodyread, "room", lambda *args: {"error": "fixture has no telemetry"})
    r = bodyread.arm(tmp_path, log)
    assert r["totals"]["ticks"] == 6000
    assert r["windows"][-1]["minutes"][1] == 10
    assert r["point"][-1]["minutes"][1] == 10
