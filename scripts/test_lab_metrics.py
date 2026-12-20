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


def practice(path, n=6):
    put(path / "config.json", stage=path.name, paced=False, seeds=list(range(n)), ticks=3600)
    put(path / "costs.json", stage=path.name, paced=False, starts=n, launched=n, booted=n, completed=3600, hours=n / 10)


def paired(path, n=6, done=3600, requests=3600):
    put(path / "config.json", seeds=list(range(n)), ticks=3600, live_history=False)
    put(path / "fleet.json", tick_hz=10, decisions=n * requests, late_decisions=int(done < requests))
    put(
        path / "costs.json",
        starts=n,
        completed=done,
        hours=n * done / 36000,
        reply_ticks=done,
        reply_frames=n * done,
        requested_ticks=requests,
        requested_pads=n * requests,
        sent_ticks=requests,
        sent_pads=n * requests,
    )


def test_activity_replay_and_trial_integrity_are_separate(tmp_path):
    for i in range(12):
        path = tmp_path / f"practice_b{i + 1:02}"
        practice(path)
        put(
            path / "verified.json",
            stage=path.name,
            replay_mismatches=0,
            wire_mismatches=0,
            checked_sends=21600,
            checked_replies=21600,
        )
    for stage in ("exam_target", "exam_ret"):
        for i in range(4):
            path = tmp_path / f"{stage}_{i}"
            paired(path)
            put(path / "verified.json", stage=path.name, replay_mismatches=0, ticks=3600, slots=6)
    for name in ("rehearsals/attempt_001", "fixture_run", "source", "archive"):
        paired(tmp_path / name / "exam_target_0")
        practice(tmp_path / name / "practice_b01")
    put(tmp_path / "score/results.json", clauses={"integrity_clean": False})
    m = read_metrics(tmp_path)
    for stage, n in (("screen", 72), ("frozen", 24), ("retention", 24)):
        r = m[stage]
        assert r["planned"] == r["launched"] == r["completed"] == r["verified"] == n
    assert m["body_hours"] == 12
    assert any("integrity" in s for s in m["warnings"])
    assert sum(s.endswith("costs.json") for s in m["sources"]) == 20


def test_interrupted_paired_exam_and_unlaunched_locked_blocks(tmp_path):
    import hashlib

    stages = {"round_1_W": 4, "exam_target_0": 7, "exam_target_1": 7, "exam_ret_blank": 9}
    put(
        tmp_path / "blocks.json",
        blocks={name: [dict(stage=name, seed_id=i) for i in range(n)] for name, n in stages.items()},
    )
    fingerprint = hashlib.sha256((tmp_path / "blocks.json").read_bytes()).hexdigest()
    put(tmp_path / "inputs.sha256", **{"blocks.json": {"sha256": fingerprint}})
    practice(tmp_path / "round_1_W", n=4)
    paired(tmp_path / "exam_target_0", n=7, done=278, requests=279)
    put(tmp_path / "exam_target_1/config.json", seeds=list(range(7)), ticks=3600, live_history=False)
    m = read_metrics(tmp_path)
    assert m["body_hours"] == pytest.approx(0.4 + 7 * 278 / 36000)
    assert m["screen"]["verified"] is None
    assert m["frozen"]["planned"] == 14 and m["frozen"]["launched"] == 7
    assert m["frozen"]["completed"] == 0
    assert m["retention"]["planned"] == 9 and m["retention"]["launched"] is None
    assert any("Incomplete" in w for w in m["warnings"])
    put(tmp_path / "inputs.sha256", **{"blocks.json": {"sha256": "bad"}})
    assert read_metrics(tmp_path)["retention"]["planned"] is None


def test_no_double_count_or_synthetic_activity(tmp_path):
    practice(tmp_path / "calib", n=4)
    put(tmp_path / "calib/costs.json", starts=4, completed=0, hours=0, launch=1797599933.2)
    paired(tmp_path / "exam_0")
    put(tmp_path / "exam_0/fleet.json", decisions=100, tick_hz=10)
    practice(tmp_path / "practice_b02")
    put(tmp_path / "practice_b02/verified.json", replay_mismatches=1, slots=6, ticks=3600)
    m = read_metrics(tmp_path)
    assert m["screen"]["launched"] == 10 and m["screen"]["completed"] == 6
    assert m["screen"]["verified"] is None
    assert m["frozen"]["launched"] is None
    assert m["body_hours"] == 0.6 and m["warnings"]


def test_local_vlm_logs_and_symlinked_ancestors(tmp_path):
    root = tmp_path / "run/evidence"
    for path in (root / "learner_state/vlm_logs/practice_b01", root / "rehearsals/vlm_logs/practice_b01"):
        put(path / "call.request.json", call_name="call", model="local", snapshot="private", device="cpu")
        put(path / "call.answer.json", call_name="call", model="local", text="private")
    practice(root / "practice_b01")
    (root / "practice_b02").symlink_to(root / "practice_b01")
    (root / "practice_b01/verified.json").symlink_to(root / "practice_b01/costs.json")
    (tmp_path / "alias").symlink_to(tmp_path / "run")
    m = read_metrics(root)
    assert m["local_calls"] == m["local_answers"] == 1
    assert m["body_hours"] == 0.6
    assert "private" not in json.dumps(m)
    assert read_metrics(tmp_path / "alias/evidence")["body_hours"] is None


def phase_run(p):
    p.mkdir(parents=True)
    (p / "actions.npz").touch()
    put(p / "run.json", streaming_start=True, starts=24, ticks=600, seconds=30, body_hours=0.4)


def spend(path, stage, n=24, ticks=600):
    entry = dict(stage=stage, starts=n, ticks=ticks, realtime=stage.startswith("exam_"), body_hours=n * ticks / 36000)
    with (path / "spend.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


def test_phased_practice_and_spend_are_counted_once(tmp_path):
    for folder, stage in (
        ("phase1/explore_b0", "phase1a_explore_b0"),
        ("phase1/counterfactual_rank1", "phase1b_cf_rank1"),
        ("phase2/r1_branch_c1", "phase2_r1_branch_c1"),
        ("phase2/val_dist_live", "phase2_val_dist_live"),
    ):
        phase_run(tmp_path / folder)
        spend(tmp_path, stage)
    phase_run(tmp_path / "rehearsal_archived_v2/phase1/explore_b0")
    put(tmp_path / "phase2/topup/run.json", starts=24, ticks=600)
    spend(tmp_path, "phase2_topup")
    m = read_metrics(tmp_path)
    assert m["screen"]["completed"] == m["screen"]["launched"] == 96
    assert m["screen"]["verified"] is None
    assert m["body_hours"] == 1.6
    assert any("lack matching" in w for w in m["warnings"])


def test_early_stop_does_not_claim_completion(tmp_path):
    path = tmp_path / "phase1/explore_b0"
    phase_run(path)
    put(path / "run.json", streaming_start=True, starts=24, ticks=30, seconds=5, body_hours=0.02)
    m = read_metrics(tmp_path)
    assert m["screen"]["completed"] is None
    assert m["screen"]["launched"] == 24 and m["body_hours"] == 0.02
    assert any("without matching spend" in w for w in m["warnings"])
    spend(tmp_path, "phase1a_explore_b0", ticks=30)
    spend(tmp_path, "phase1a_explore_b0", ticks=30)
    assert read_metrics(tmp_path)["screen"]["completed"] is None


def test_paired_native_check_is_not_replay(tmp_path):
    path = tmp_path / "exam/retention"
    paired(path)
    spend(tmp_path, "exam_retention", n=6, ticks=3600)
    put(
        path / "verify_summary.json",
        qualified=True,
        starts=6,
        ticks=3600,
        late_decisions=0,
        held_intervals=0,
        rows=[dict(slot=k, seed=k, native_verified=True) for k in range(6)],
    )
    m = read_metrics(tmp_path)
    assert not m["warnings"]
    assert m["retention"]["native_verified"] == 6 and m["body_hours"] == 0.6
    assert m["retention"]["verified"] is None
