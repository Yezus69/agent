import json

import pytest
from lab_metrics import read_metrics


def put(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_absent_and_unfinished(tmp_path):
    assert read_metrics(tmp_path / "missing")["body_hours"] is None
    put(tmp_path / "screen/starts.json", seeds=list(range(24)), ticks=3600)
    (tmp_path / "screen/costs.json").write_text('{"starts":24,')
    (tmp_path / "report.md").write_text("24 starts, 8 calls, 2.4 body-hours")
    m = read_metrics(tmp_path)
    assert m["screen"]["planned"] == 24
    assert m["screen"]["launched"] is m["omission"]["completed"] is m["local_calls"] is None
    assert m["body_hours"] is None and m["warnings"]


def test_sums_confirmed_runs_only(tmp_path):
    for stage, n, done in (("screen", 24, 3600), ("omission", 8, 1800)):
        put(tmp_path / stage / "starts.json", seeds=list(range(n)), ticks=3600)
        put(tmp_path / stage / "costs.json", starts=n, completed=done, hours=n * done / 36000)
    for stage, n in (("exam", 12), ("retention", 3)):
        for arm in ("trained", "control"):
            folder = tmp_path / stage / arm
            put(folder / "config.json", envs=n, ticks=3600, rt=True, frozen=True)
            put(folder / "meta.json", ticks=3600, rt=dict(tick_hz=10, decisions=n * 3600))
    put(tmp_path / "costs.json", hours=10)
    m = read_metrics(tmp_path)
    assert m["screen"]["completed"] == m["frozen"]["completed"] == 24
    assert m["omission"]["launched"] == 8 and m["omission"]["completed"] == 0
    assert m["retention"]["completed"] == 6
    assert m["body_hours"] == pytest.approx(2.4 + 0.4 + 2.4 + 0.6)
    assert "screen/costs.json" in m["screen"]["sources"]
    assert m["warnings"]


def test_disagreement_and_bad_metadata(tmp_path):
    put(tmp_path / "omission/starts.json", seeds=[1, 2], ticks=3600)
    put(tmp_path / "omission/costs.json", starts=2, completed=3600, hours=0.1)
    put(tmp_path / "real/x/config.json", envs=True, ticks=3600, rt=True, frozen=True)
    (tmp_path / "real/x/meta.json").write_bytes(b"1" * 70000)
    m = read_metrics(tmp_path)
    assert m["body_hours"] is None and m["warnings"]


def test_local_records_ignore_links(tmp_path):
    reviewer = tmp_path / "reviewer"
    put(reviewer / "load.json", model="local")
    put(reviewer / "one.request.json", prompt="private")
    put(reviewer / "one.answer.json", text="private")
    put(reviewer / "two.request.json", prompt="private")
    (reviewer / "two.answer.json").symlink_to(reviewer / "one.answer.json")
    (tmp_path / "alias").symlink_to(reviewer)
    m = read_metrics(tmp_path)
    assert m["local_calls"] == 2 and m["local_answers"] == 1
    assert "private" not in json.dumps(m)
    assert read_metrics(tmp_path / "alias")["local_calls"] is None


def test_recorded_zero_is_distinct_from_unknown(tmp_path):
    assert read_metrics(tmp_path)["body_hours"] is None
    put(tmp_path / "verified.json", starts=0, simulated_body_hours=0, paced_body_hours=0, archived=20)
    metrics = read_metrics(tmp_path)
    assert metrics["body_hours"] == 0 and metrics["archive_only"] == 20
