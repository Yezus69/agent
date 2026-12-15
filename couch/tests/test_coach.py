from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from couch.brain.coach import (
    REPO_ROOT,
    VALID_KINDS,
    FrontierCoach,
    build_motor_effect_sheet,
    extract_json,
    format_milestone_brief,
    make_contact_sheet,
    sample_episode_indices,
    sanitize_directive,
    sanitize_judgment,
    sanitize_milestone,
)


def _solid_frame(rgb: tuple[int, int, int], h: int = 240, w: int = 320) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return arr


def _shifted_box_frame(cx: int, cy: int, h: int = 240, w: int = 320) -> np.ndarray:
    arr = np.full((h, w, 3), 40, dtype=np.uint8)
    y0, y1 = max(0, cy - 20), min(h, cy + 20)
    x0, x1 = max(0, cx - 20), min(w, cx + 20)
    arr[y0:y1, x0:x1] = (230, 80, 40)
    arr[40:80, 240:280] = (50, 220, 90)
    return arr


def _fake_cli_proc(
    result_text: str,
    *,
    session_id: str = "sess-1",
    total_cost_usd: float = 0.002,
    input_tokens: int = 10,
    cache_read: int = 500,
    cache_create: int = 1000,
    output_tokens: int = 60,
    returncode: int = 0,
    is_error: bool = False,
    permission_denials: list | None = None,
) -> subprocess.CompletedProcess[str]:
    payload = {
        "session_id": session_id,
        "total_cost_usd": total_cost_usd,
        "usage": {
            "input_tokens": input_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_create,
            "output_tokens": output_tokens,
        },
        "result": result_text,
        "is_error": is_error,
        "permission_denials": permission_denials or [],
    }
    return subprocess.CompletedProcess(
        args=["claude"],
        returncode=returncode,
        stdout=json.dumps(payload),
        stderr="",
    )


def test_contact_sheet_layout_and_headers(tmp_path: Path) -> None:
    frames = [_solid_frame((40 * i, 60, 180)) for i in range(4)]
    labels = ["#1 t=0.0s", "#2 t=0.3s", "#3 t=0.6s", "#4 CURRENT (t=0.9s)"]
    out = make_contact_sheet(frames, labels, tmp_path / "strip.png", cols=2, scale=1)
    assert out.is_file()
    with Image.open(out) as img:
        w, h = img.size
        assert w > 640 and h > 480
        arr = np.asarray(img)
        # Yellow highlight outline exists on the CURRENT panel
        yellow = (arr[..., 0] > 240) & (arr[..., 1] > 210) & (arr[..., 2] < 90)
        assert int(yellow.sum()) > 100

    out_half = make_contact_sheet(frames[:2], labels[:2], tmp_path / "half.png", cols=4, scale=0.5)
    with Image.open(out_half) as img:
        # cols clamped to len(frames)=2 rather than leaving 2 empty columns
        assert img.size[0] < 400

    with pytest.raises(ValueError):
        make_contact_sheet([], [], tmp_path / "empty.png")
    with pytest.raises(ValueError):
        make_contact_sheet(frames[:2], labels[:1], tmp_path / "mismatch.png")


def test_motor_effect_sheet_before_after_diff(tmp_path: Path) -> None:
    base = _shifted_box_frame(100, 120)
    moved = _shifted_box_frame(160, 120)
    pairs_small = [
        ("axis_0 +1", base, moved),
        ("btn_0", base, base.copy()),
    ]
    out_small = build_motor_effect_sheet(pairs_small, tmp_path / "motor_small.png")
    assert out_small.is_file()
    with Image.open(out_small) as img:
        w, h = img.size
        assert 950 <= w <= 1020
        assert h < 600
        arr = np.asarray(img)
        # Top row diff panel (right third) has bright orange/red diff pixels; bottom row (static) does not
        top_diff = arr[: h // 2, (2 * w) // 3 :]
        bot_diff = arr[h // 2 :, (2 * w) // 3 :]
        top_hot = ((top_diff[..., 0] > 200) & (top_diff[..., 2] < 50)).sum()
        bot_hot = ((bot_diff[..., 0] > 200) & (bot_diff[..., 2] < 50)).sum()
        assert int(top_hot) > 500
        assert int(bot_hot) == 0

    pairs_many = [(f"probe_{i}", base, moved) for i in range(8)]
    out_many = build_motor_effect_sheet(pairs_many, tmp_path / "motor_many.png")
    with Image.open(out_many) as img:
        # 2 triple-columns fits under Claude's 1568px native ceiling
        assert img.size[0] <= 1568 and img.size[1] <= 1568

    with pytest.raises(ValueError):
        build_motor_effect_sheet([], tmp_path / "empty.png")
    with pytest.raises(ValueError):
        build_motor_effect_sheet([("bad", base, base[:100, :100])], tmp_path / "bad.png")


def test_extract_json_variants() -> None:
    assert extract_json('{"a": 1, "b": "x"}') == {"a": 1, "b": "x"}
    fenced = 'Sure:\n```json\n{"obs": "clear", "ticks": 5}\n```\nDone.'
    assert extract_json(fenced) == {"obs": "clear", "ticks": 5}
    bare_fence = '```\n{"success": 1, "progress": 0.9}\n```'
    assert extract_json(bare_fence) == {"success": 1, "progress": 0.9}
    prose = 'Notes {not-json} then {"obs": "box {center}", "cont": [0.5, -0.5]} trailing.'
    assert extract_json(prose) == {"obs": "box {center}", "cont": [0.5, -0.5]}

    with pytest.raises(ValueError):
        extract_json("")
    with pytest.raises(ValueError):
        extract_json("plain text with no json object")


def test_sanitize_directive_and_judgment() -> None:
    d = sanitize_directive(
        {
            "obs": "  ahead  ",
            "plan": "  move  ",
            "cont": [-4.2, 0.5, float("nan"), 9.9],
            "btn": [True, 0.2, "1", 0.8],
            "ticks": 25,
            "done_claim": "true",
        },
        cont_dim=3,
        btn_dim=5,
    )
    assert d["obs"] == "ahead"
    assert d["plan"] == "move"
    assert d["cont"] == [-1.0, 0.5, 0.0]
    assert d["btn"] == [1, 0, 1, 1, 0]
    assert d["ticks"] == 12
    assert d["done_claim"] is True

    d_short = sanitize_directive({"cont": [2.0], "btn": [-1], "ticks": 0, "done_claim": "false"}, 2, 2)
    assert d_short["cont"] == [1.0, 0.0]
    assert d_short["btn"] == [0, 0]
    assert d_short["ticks"] == 1
    assert d_short["done_claim"] is False

    j_ok = sanitize_judgment({"success": 1, "success_frame": 99, "progress": 1.4, "milestone": "goal", "reason": "reached"}, 8)
    assert j_ok == {"success": 1, "success_frame": 8, "progress": 1.0, "milestone": "goal", "reason": "reached"}

    j_no = sanitize_judgment({"success": 0, "success_frame": 3, "progress": -0.2}, 8)
    assert j_no["success"] == 0
    assert j_no["success_frame"] is None
    assert j_no["progress"] == 0.0


def test_sample_episode_indices() -> None:
    for n in (1, 2, 3, 5, 8, 9, 10, 47, 180):
        for k in (3, 4, 8):
            idxs = sample_episode_indices(n, k)
            assert len(idxs) == min(n, k)
            assert idxs == sorted(set(idxs))
            assert idxs[0] == 0
            assert idxs[-1] == n - 1
            if n >= 3 and k >= 3:
                assert n - 2 in idxs


def test_plan_step_session_resume_and_cumulative_cost_accounting(tmp_path: Path) -> None:
    coach = FrontierCoach(work_dir=tmp_path / "run", model="sonnet", judge_model="haiku", domain="sim3d")
    base = _shifted_box_frame(100, 120)
    moved = _shifted_box_frame(140, 120)
    motor_sheet = build_motor_effect_sheet([("axis_x +1", base, moved)], coach.io_dir / "motor.png")

    calls_seen: list[list[str]] = []
    responses = [
        _fake_cli_proc(
            json.dumps({"obs": "start", "plan": "advance", "cont": [0.8, 0.0], "btn": [0], "ticks": 5, "done_claim": False}),
            session_id="ep-sess-42",
            total_cost_usd=0.0100,
            input_tokens=12,
            cache_create=3000,
            cache_read=0,
            output_tokens=80,
        ),
        # Real Claude CLI reports cumulative total_cost_usd across --resume
        _fake_cli_proc(
            json.dumps({"obs": "closer", "plan": "hold", "cont": [0.4, -0.1], "btn": [1], "ticks": 3, "done_claim": True}),
            session_id="ep-sess-42",
            total_cost_usd=0.0115,
            input_tokens=4,
            cache_create=120,
            cache_read=3100,
            output_tokens=55,
        ),
    ]

    def fake_run(cmd, **kwargs):
        calls_seen.append(cmd)
        return responses[len(calls_seen) - 1]

    with patch("couch.brain.coach.subprocess.run", side_effect=fake_run):
        d0, sid0 = coach.plan_step(
            frames_recent=[base, moved],
            prev_action_str="none",
            brief="Reach the green marker.",
            cont_dim=2,
            btn_dim=1,
            action_labels=("move_x", "move_y", "interact"),
            motor_sheet_path=motor_sheet,
            step_idx=0,
            max_ticks=120,
            tick=0,
            episode_id=7,
        )
        d1, sid1 = coach.plan_step(
            frames_recent=[base, moved, _shifted_box_frame(180, 120)],
            prev_action_str="cont=[0.8, 0.0] btn=[0]",
            brief="Reach the green marker.",
            cont_dim=2,
            btn_dim=1,
            action_labels=("move_x", "move_y", "interact"),
            motor_sheet_path=motor_sheet,
            step_idx=1,
            max_ticks=120,
            tick=5,
            session_id=sid0,
            episode_id=7,
        )

    assert sid0 == "ep-sess-42" and sid1 == "ep-sess-42"
    assert d0["cont"] == [0.8, 0.0] and d0["btn"] == [0] and d0["ticks"] == 5 and d0["done_claim"] is False
    assert d1["cont"] == [0.4, -0.1] and d1["btn"] == [1] and d1["ticks"] == 3 and d1["done_claim"] is True

    cmd0, cmd1 = calls_seen
    assert "--tools" in cmd0 and "Read" in cmd0
    assert "--allowedTools" in cmd0
    assert "--disable-slash-commands" in cmd0
    assert "--strict-mcp-config" in cmd0
    assert "--resume" not in cmd0
    assert "--no-session-persistence" not in cmd0
    assert str(motor_sheet.resolve()) in cmd0[-1]

    assert "--resume" in cmd1 and "ep-sess-42" in cmd1
    assert "--no-session-persistence" not in cmd1
    assert str(motor_sheet.resolve()) not in cmd1[-1]

    lines = [json.loads(line) for line in coach.ledger_path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["kind"] == "servo" and lines[0]["cost_usd"] == pytest.approx(0.0100)
    assert lines[1]["kind"] == "servo" and lines[1]["cost_usd"] == pytest.approx(0.0015)
    assert lines[0]["episode_id"] == 7 and lines[0]["step_id"] == 0 and lines[0]["domain"] == "sim3d"
    assert lines[1]["resumed"] is True and lines[1]["cache_read"] == 3100

    st = coach.stats()
    assert st["total_calls"] == 2
    assert st["total_usd"] == pytest.approx(0.0115)
    assert st["calls_by_kind"] == {"servo": 2}
    assert st["cache_read"] == 3100
    assert st["cache_create"] == 3120


def test_malformed_json_retries_once_and_logs_both(tmp_path: Path) -> None:
    coach = FrontierCoach(work_dir=tmp_path / "retry_run", model="haiku", max_retries=1)
    frame = _solid_frame((80, 90, 100))

    responses = [
        _fake_cli_proc("Oops I forgot JSON formatting!", session_id="s-retry", total_cost_usd=0.0010),
        _fake_cli_proc(
            '```json\n{"obs": "ok", "plan": "go", "cont": [0.2], "btn": [], "ticks": 4, "done_claim": false}\n```',
            session_id="s-retry",
            total_cost_usd=0.0014,
        ),
    ]
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return responses[len(calls) - 1]

    with patch("couch.brain.coach.subprocess.run", side_effect=fake_run):
        d, sid = coach.plan_step([frame], "none", "Brief.", 1, 0, ("axis0",), step_idx=0)

    assert sid == "s-retry"
    assert d["cont"] == [0.2] and d["ticks"] == 4
    assert "--resume" in calls[1] and "s-retry" in calls[1]

    lines = [json.loads(line) for line in coach.ledger_path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["ok"] is False and lines[1]["ok"] is True
    assert coach.stats()["total_usd"] == pytest.approx(0.0014)

    # Double failure raises ValueError
    bad_responses = [
        _fake_cli_proc("still not json", session_id="s-bad", total_cost_usd=0.001),
        _fake_cli_proc("still broken", session_id="s-bad", total_cost_usd=0.002),
    ]
    idx = 0

    def always_bad(cmd, **kwargs):
        nonlocal idx
        r = bad_responses[idx]
        idx += 1
        return r

    with patch("couch.brain.coach.subprocess.run", side_effect=always_bad):
        with pytest.raises(ValueError):
            coach.plan_step([frame], "none", "Brief.", 1, 0, ("axis0",), step_idx=0)


def test_judge_stateless_and_reversal_sanity_check(tmp_path: Path) -> None:
    coach = FrontierCoach(work_dir=tmp_path / "judge_run", model="sonnet", judge_model="haiku")
    frames = [_shifted_box_frame(60 + 20 * i, 120) for i in range(10)]
    ticks = [i * 10 for i in range(10)]

    cmds: list[list[str]] = []

    def make_runner(outputs: list[dict]):
        it = iter(outputs)

        def _run(cmd, **kwargs):
            cmds.append(cmd)
            return _fake_cli_proc(json.dumps(next(it)), session_id=f"j-{len(cmds)}", total_cost_usd=0.0008)

        return _run

    # Clean passing check: forward succeeds, reversed does not
    with patch(
        "couch.brain.coach.subprocess.run",
        side_effect=make_runner([
            {"success": 1, "success_frame": 7, "progress": 1.0, "milestone": "reached", "reason": "contact visible"},
            {"success": 0, "success_frame": None, "progress": 0.1, "milestone": "retreat", "reason": "moved away"},
        ]),
    ):
        res_pass = coach.reversal_sanity_check(frames, "Touch the green box.", ticks=ticks)

    assert res_pass["passed"] is True
    assert res_pass["issues"] == []
    assert res_pass["progress_margin"] == pytest.approx(0.9)
    assert len(cmds) == 2
    for c in cmds:
        assert "--no-session-persistence" in c
        assert "--resume" not in c
        assert c[c.index("--model") + 1] == "haiku"

    # R1091 failure: reversed clip marked success
    with patch(
        "couch.brain.coach.subprocess.run",
        side_effect=make_runner([
            {"success": 1, "success_frame": 8, "progress": 1.0, "milestone": "ok", "reason": "fwd"},
            {"success": 1, "success_frame": 8, "progress": 0.9, "milestone": "ok", "reason": "rev"},
        ]),
    ):
        res_fail = coach.reversal_sanity_check(frames, "Touch the green box.")
    assert res_fail["passed"] is False
    assert "both_forward_and_reversed_marked_success" in res_fail["issues"]
    assert "reversed_clip_marked_success" in res_fail["issues"]

    # Symmetric high progress contradiction even without success=1
    with patch(
        "couch.brain.coach.subprocess.run",
        side_effect=make_runner([
            {"success": 0, "success_frame": None, "progress": 0.75, "milestone": "near", "reason": "fwd"},
            {"success": 0, "success_frame": None, "progress": 0.70, "milestone": "near", "reason": "rev"},
        ]),
    ):
        res_sym = coach.reversal_sanity_check(frames, "Touch the green box.")
    assert res_sym["passed"] is False
    assert "symmetric_high_progress_contradiction" in res_sym["issues"]


def test_diagnose_attempts_and_calibrate_motor(tmp_path: Path) -> None:
    coach = FrontierCoach(work_dir=tmp_path / "diag_run", model="sonnet", judge_model="haiku")
    f0 = _shifted_box_frame(80, 120)
    f1 = _shifted_box_frame(120, 120)
    s1 = make_contact_sheet([f0, f1], ["#1", "#2"], coach.io_dir / "ep1.png", cols=2)
    s2 = make_contact_sheet([f0, f0], ["#1", "#2"], coach.io_dir / "ep2.png", cols=2)
    motor = build_motor_effect_sheet([("axis_0 +1", f0, f1)], coach.io_dir / "motor.png")

    cmds: list[list[str]] = []
    replies = [
        _fake_cli_proc(
            json.dumps({"diagnosis": "stalled right of gap", "strategy": "Steer slightly left before advancing."}),
            total_cost_usd=0.005,
        ),
        _fake_cli_proc(
            json.dumps({"actuators": {"axis_0 +1": "shifts foreground right"}, "notes": "clean lateral shift"}),
            total_cost_usd=0.003,
        ),
    ]

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        return replies[len(cmds) - 1]

    with patch("couch.brain.coach.subprocess.run", side_effect=fake_run):
        strat = coach.diagnose_attempts(
            [
                {"summary": "ep1 stalled", "sheet_path": s1},
                ("ep2 no motion", s2),
            ],
            brief="Pass through the opening.",
            prev_strategy="Hold forward.",
        )
        cal = coach.calibrate_motor(motor, ("axis_0 +1",), brief="Pass through the opening.")

    assert strat == "Steer slightly left before advancing."
    assert cal["actuators"]["axis_0 +1"] == "shifts foreground right"
    assert "--no-session-persistence" in cmds[0] and "--no-session-persistence" in cmds[1]
    assert coach.stats()["calls_by_kind"] == {"diagnose": 1, "calibrate": 1}


def test_sanitize_milestone_and_format_milestone_brief() -> None:
    assert "milestone" in VALID_KINDS

    m = sanitize_milestone(
        {
            "name": "  Climb Upper-Platform!! (Stage 2) ",
            "objective": "  Reach the upper ledge ahead.  ",
            "success_criteria": "  Agent stands stably atop the upper ledge in the final frames. ",
            "is_final_goal": "false",
            "reason": "  Ultimate goal lies beyond the ledge. ",
        },
        fallback_brief="Reach the distant beacon.",
    )
    assert m == {
        "name": "climb_upper_platform_stage_2",
        "objective": "Reach the upper ledge ahead.",
        "success_criteria": "Agent stands stably atop the upper ledge in the final frames.",
        "is_final_goal": False,
        "reason": "Ultimate goal lies beyond the ledge.",
    }

    m_fallback = sanitize_milestone({"name": "___", "objective": None, "success_criteria": ""}, fallback_brief="Reach beacon.")
    assert m_fallback["name"] == "milestone"
    assert m_fallback["objective"] == "Reach beacon."
    assert m_fallback["success_criteria"] and "Reach beacon." in m_fallback["success_criteria"]
    assert m_fallback["is_final_goal"] is False
    assert m_fallback["reason"] == ""

    m_final = sanitize_milestone({"name": "", "is_final_goal": True, "reason": None})
    assert m_final["name"] == "final_goal"
    assert m_final["is_final_goal"] is True
    assert m_final["objective"]
    assert m_final["success_criteria"]

    m_long = sanitize_milestone({"name": "stage_" * 20, "objective": "Go", "success_criteria": "Arrived"})
    assert len(m_long["name"]) <= 64
    assert not m_long["name"].startswith("_") and not m_long["name"].endswith("_")

    base_brief = "Ultimate Goal: Reach the beacon.\nControls: move_x, move_y, jump."
    combined = format_milestone_brief(base_brief, m)
    assert "ACTIVE MILESTONE (climb_upper_platform_stage_2):" in combined
    assert combined.index(m["objective"]) < combined.index(m["success_criteria"]) < combined.index(base_brief)

    combined_final = format_milestone_brief(base_brief, {**m, "is_final_goal": True})
    assert "FINAL GOAL (climb_upper_platform_stage_2):" in combined_final
    assert base_brief in combined_final


def test_propose_milestone_stateless_ledger_and_stats(tmp_path: Path) -> None:
    coach = FrontierCoach(work_dir=tmp_path / "ms_run", model="sonnet", judge_model="haiku", domain="sim3d")
    f0 = _shifted_box_frame(80, 120)
    f1 = _shifted_box_frame(140, 120)
    s1 = make_contact_sheet([f0, f1], ["#1", "#2"], coach.io_dir / "frontier_1.png", cols=2)
    s2 = make_contact_sheet([f1, _shifted_box_frame(180, 100)], ["#1", "#2"], coach.io_dir / "frontier_2.png", cols=2)

    cmds: list[list[str]] = []
    replies = [
        _fake_cli_proc(
            json.dumps({
                "name": "Cross Narrow Bridge!",
                "objective": "Move across the narrow span to the far landing.",
                "success_criteria": "Agent stands on the far landing past the span in the ending frames.",
                "is_final_goal": False,
                "reason": "The beacon is still two platforms further.",
            }),
            session_id="ms-1",
            total_cost_usd=0.0042,
        ),
        _fake_cli_proc(
            json.dumps({
                "name": "touch_beacon",
                "objective": "Approach and touch the glowing beacon straight ahead.",
                "success_criteria": "Beacon contact flash or overlap clearly visible in final frames.",
                "is_final_goal": True,
                "reason": "Beacon is directly reachable from this landing.",
            }),
            session_id="ms-2",
            total_cost_usd=0.0013,
        ),
    ]

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        return replies[len(cmds) - 1]

    with patch("couch.brain.coach.subprocess.run", side_effect=fake_run):
        m1 = coach.propose_milestone(
            brief="Reach the glowing beacon at the summit.",
            frontier_sheets=[s1, s2],
            completed_milestones=[{"name": "leave_start", "objective": "Exit the starting alcove."}],
            episode_id=12,
        )
        m2 = coach.propose_milestone(
            brief="Reach the glowing beacon at the summit.",
            frontier_sheets=[s2],
            completed_milestones=[m1],
            episode_id=19,
            model="haiku",
        )

    assert m1["name"] == "cross_narrow_bridge"
    assert m1["is_final_goal"] is False
    assert m1["objective"] == "Move across the narrow span to the far landing."
    assert m1["success_criteria"] == "Agent stands on the far landing past the span in the ending frames."
    assert m2["name"] == "touch_beacon"
    assert m2["is_final_goal"] is True

    assert len(cmds) == 2
    for cmd in cmds:
        assert "--no-session-persistence" in cmd
        assert "--resume" not in cmd
    assert cmds[0][cmds[0].index("--model") + 1] == "sonnet"
    assert cmds[1][cmds[1].index("--model") + 1] == "haiku"
    assert str(s1.resolve()) in cmds[0][-1] and str(s2.resolve()) in cmds[0][-1]
    assert "leave_start: Exit the starting alcove." in cmds[0][-1]
    assert "cross_narrow_bridge" in cmds[1][-1]

    lines = [json.loads(line) for line in coach.ledger_path.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["kind"] == "milestone" and lines[0]["resumed"] is False
    assert lines[0]["episode_id"] == 12 and lines[0]["domain"] == "sim3d" and lines[0]["ok"] is True
    assert lines[1]["kind"] == "milestone" and lines[1]["model"] == "haiku"

    st = coach.stats()
    assert st["calls_by_kind"] == {"milestone": 2}
    assert st["usd_by_kind"]["milestone"] == pytest.approx(0.0055)
    assert st["total_usd"] == pytest.approx(0.0055)

    with pytest.raises(ValueError):
        coach.propose_milestone("Brief.", [])
    with pytest.raises(FileNotFoundError):
        coach.propose_milestone("Brief.", [tmp_path / "missing_sheet.png"])


def test_judge_episode_with_success_criteria(tmp_path: Path) -> None:
    coach = FrontierCoach(work_dir=tmp_path / "judge_sc", model="sonnet", judge_model="haiku")
    frames = [_shifted_box_frame(80 + 25 * i, 120) for i in range(4)]
    ticks = [0, 5, 10, 15]
    criteria = "Agent rests squarely atop the target pad with no drop-off in the final two panels."

    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        return _fake_cli_proc(
            json.dumps({"success": 0, "success_frame": None, "progress": 0.6, "milestone": "edge", "reason": "slipped off rim"}),
            session_id=f"jsc-{len(cmds)}",
            total_cost_usd=0.0007,
        )

    with patch("couch.brain.coach.subprocess.run", side_effect=fake_run):
        j_plain = coach.judge_episode(frames, ticks, "Land on the target pad.", num_frames=4, episode_id=1)
        j_strict = coach.judge_episode(
            frames,
            ticks,
            "Land on the target pad.",
            num_frames=4,
            success_criteria=criteria,
            episode_id=2,
        )
        coach.reversal_sanity_check(frames, "Land on the target pad.", ticks=ticks, num_frames=4, success_criteria=criteria)

    assert j_plain["success"] == 0 and j_strict["success"] == 0
    assert "STRICT BINARY SUCCESS CRITERIA" not in cmds[0][-1]
    assert "goal in the brief was achieved" in cmds[0][-1]

    strict_prompt = cmds[1][-1]
    assert "STRICT BINARY SUCCESS CRITERIA" in strict_prompt
    assert criteria in strict_prompt
    assert strict_prompt.index(criteria) < strict_prompt.index("using Read:")
    assert "strict success criteria above were achieved" in strict_prompt
    assert "--no-session-persistence" in cmds[1]
    assert cmds[1][cmds[1].index("--model") + 1] == "haiku"

    assert criteria in cmds[2][-1] and criteria in cmds[3][-1]


def test_validation_and_permission_denial(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        FrontierCoach(work_dir=tmp_path, model="opus")
    with pytest.raises(ValueError):
        FrontierCoach(work_dir=tmp_path, model="sonnet", judge_model="invalid")

    coach = FrontierCoach(work_dir=tmp_path / "deny", model="haiku")
    frame = _solid_frame((10, 20, 30))
    denied = _fake_cli_proc(
        "denied",
        total_cost_usd=0.0005,
        permission_denials=[{"tool_name": "Read", "file_path": "/tmp/nope.png"}],
    )
    with patch("couch.brain.coach.subprocess.run", return_value=denied):
        with pytest.raises(RuntimeError, match="permission_denials"):
            coach.judge_episode([frame], [0], "Brief.")
    assert coach.stats()["total_calls"] == 1


def test_domain_agnostic_source_purity_h6() -> None:
    src = (REPO_ROOT / "couch" / "brain" / "coach.py").read_text(encoding="utf-8").lower()
    forbidden = (
        "sm64", "mario", "castle", "goomba", "bowser", "bob-omb",
        "elden", "mujoco", "franka", "miniworld", "doom", "gta", "/tmp",
    )
    for token in forbidden:
        assert token not in src, f"forbidden domain-specific or /tmp token found in coach.py: {token!r}"


@pytest.mark.skipif(
    os.environ.get("RUN_COACH_LIVE_SMOKE") != "1",
    reason="set RUN_COACH_LIVE_SMOKE=1 to run live Claude CLI haiku smoke test",
)
def test_live_claude_haiku_smoke() -> None:
    smoke_dir = REPO_ROOT / "runs" / "lab" / "U2-universal" / "20261214" / "coach_smoke"
    coach = FrontierCoach(
        work_dir=smoke_dir,
        model="haiku",
        judge_model="haiku",
        domain="synthetic_smoke",
    )
    f0 = _shifted_box_frame(80, 120)
    f1 = _shifted_box_frame(160, 120)
    f2 = _shifted_box_frame(250, 65)
    motor_sheet = build_motor_effect_sheet(
        [("move_x +1", f0, f1), ("move_y -1", f1, f2)],
        coach.io_dir / "smoke_motor.png",
    )
    brief = (
        "Goal: move the red square onto the green square in the upper-right. "
        "Controls: move_x (-1 left, +1 right), move_y (-1 up, +1 down), btn_0 (confirm)."
    )

    d0, sid0 = coach.plan_step(
        frames_recent=[f0, f1],
        prev_action_str="none",
        brief=brief,
        cont_dim=2,
        btn_dim=1,
        action_labels=("move_x", "move_y", "confirm"),
        motor_sheet_path=motor_sheet,
        step_idx=0,
        max_ticks=30,
        tick=0,
        episode_id="smoke1",
    )
    assert sid0
    assert len(d0["cont"]) == 2 and all(-1.0 <= v <= 1.0 for v in d0["cont"])
    assert len(d0["btn"]) == 1 and d0["btn"][0] in (0, 1)
    assert 1 <= d0["ticks"] <= 12

    d1, sid1 = coach.plan_step(
        frames_recent=[f1, f2],
        prev_action_str=f"cont={d0['cont']} btn={d0['btn']}",
        brief=brief,
        cont_dim=2,
        btn_dim=1,
        action_labels=("move_x", "move_y", "confirm"),
        step_idx=1,
        max_ticks=30,
        tick=d0["ticks"],
        session_id=sid0,
        episode_id="smoke1",
    )
    assert sid1 == sid0
    assert len(d1["cont"]) == 2 and len(d1["btn"]) == 1

    j = coach.judge_episode([f0, f1, f2], [0, 5, 10], brief, num_frames=3, episode_id="smoke1")
    assert j["success"] in (0, 1)
    assert 0.0 <= j["progress"] <= 1.0
    assert j["reason"]

    st = coach.stats()
    assert st["total_calls"] == 3
    assert st["total_usd"] > 0.0
    assert st["calls_by_kind"] == {"servo": 2, "judge": 1}

    ledger_lines = [json.loads(line) for line in coach.ledger_path.read_text().splitlines() if line.strip()]
    recent = ledger_lines[-3:]
    assert recent[0]["resumed"] is False and recent[1]["resumed"] is True
    assert recent[1]["session_id"] == recent[0]["session_id"]
    assert recent[1]["cache_read"] > 0
    assert recent[2]["kind"] == "judge" and recent[2]["resumed"] is False
    assert sum(r["cost_usd"] for r in recent) == pytest.approx(st["total_usd"], rel=1e-4)
