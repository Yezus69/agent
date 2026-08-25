"""Test bounded VLM teaching with scripted sessions and no server."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                                        # noqa: E402

from mind.config import MindConfig                        # noqa: E402
from mind.teacher import (Teacher, drive_view, go_stick,  # noqa: E402
                          parse_drive)

PROMPTS = REPO / "scripts" / "core" / "mind" / "prompts" / "sm64-agent.json"


class FakeSession:
    """Scripted replies; records every send."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.messages = ["seeded"]
        self.approx_tokens = 100
        self.budget = 6500
        self.resets = 0

    def reset(self, lessons=""):
        self.resets += 1

    def over_budget(self):
        return self.approx_tokens >= self.budget

    def send(self, image, text, max_tokens=48):
        self.sent.append((np.asarray(image).shape, text))
        return self.replies.pop(0) if self.replies else ""


def make_teacher(replies_per_env, n_envs=1):
    tmp = Path(tempfile.mkdtemp())
    sessions = [FakeSession(replies_per_env[i]) for i in range(n_envs)]
    teacher = Teacher(MindConfig(), n_envs, str(PROMPTS), tmp,
                      log=lambda m: None,
                      session_factory=lambda slot, pre: sessions[slot],
                      planner=lambda: "1. Enter the castle. CURRENT: 1")
    return teacher, sessions, tmp


def test_parse_drive() -> None:
    cmd = parse_drive("GO: forward JUMP: YES GRAB: NO "
                      "TARGET: the castle door REACHED: NO")
    assert cmd == {"go": "forward", "jump": True, "grab": False,
                   "target": "the castle door", "reached": False,
                   "step": 0}
    stepped = parse_drive("GO: forward JUMP: NO GRAB: NO TARGET: door "
                          "REACHED: NO STEP: 3")
    assert stepped["step"] == 3
    assert parse_drive("GO: forwards JUMP: NO GRAB: NO")["go"] == "forward"
    assert parse_drive("GO: stop JUMP: NO GRAB: NO")["go"] == "stop"
    assert parse_drive("I think we should go left") is None
    # Reject ambiguous prefixes such as back, back-left, and back-right.
    assert parse_drive("GO: backwards JUMP: NO GRAB: NO") is None
    assert parse_drive("GO: back JUMP: NO GRAB: NO")["go"] == "back"
    reached = parse_drive("GO: right JUMP: NO GRAB: YES TARGET: tree "
                          "REACHED: YES")
    assert reached["reached"] and reached["grab"]
    assert go_stick("forward") == 1 + 2 * 3 + 2
    print("PASS parse_drive")


def test_directive_ttl_and_epoch() -> None:
    reply = "GO: forward JUMP: YES GRAB: NO TARGET: door REACHED: NO"
    teacher, sessions, _ = make_teacher([[reply]])
    teacher.stop()                       # drive manually, no thread races
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    teacher.submit_frame(0, frame, now=time.monotonic())
    assert teacher._drive_once(0)
    controls = teacher.controls(0, now=time.monotonic())
    assert controls["stick"] == go_stick("forward")
    # jump: press-release-press over five decisions
    presses = [controls["A"]] + [teacher.controls(0)["A"] for _ in range(4)]
    assert presses == [1, 0, 1, 0, 1], presses
    # countdown consumed; while the directive is fresh the teacher
    # drives EVERY head — no stray presses over the demonstration
    after = teacher.controls(0)
    assert after["A"] == 0 and after["B"] == 0
    assert after["stick"] == go_stick("forward")
    # TTL: a stale directive stops steering entirely
    stale = teacher.controls(0, now=time.monotonic() + 60.0)
    assert stale["stick"] is None and stale["A"] is None
    # epoch: a new leg kills the directive outright
    teacher._envs[0].stick_at = time.monotonic()
    teacher._envs[0].stick = go_stick("left")
    teacher.begin_leg(0, "PRACTICE RESTART")
    assert teacher.controls(0)["stick"] is None
    print("PASS directive_ttl_and_epoch")


def test_freshness_runs_from_the_frame_not_the_reply() -> None:
    """A direction inferred from an old camera pose must not steer a
    full TTL after the reply lands: freshness dates from the FRAME."""

    reply = "GO: forward JUMP: NO GRAB: NO TARGET: door REACHED: NO"
    teacher, sessions, _ = make_teacher([[reply]])
    teacher.stop()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    t0 = time.monotonic()
    teacher.submit_frame(0, frame, now=t0 - 10.0)   # ancient frame
    assert teacher._drive_once(0)
    assert teacher.controls(0, now=t0)["stick"] is None
    print("PASS freshness runs from the frame")


def test_epoch_guards_stale_reply() -> None:
    reply = "GO: right JUMP: NO GRAB: NO TARGET: tree REACHED: NO"
    teacher, sessions, _ = make_teacher([[reply]])
    teacher.stop()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    teacher.submit_frame(0, frame, now=0.0)
    # the leg dies while the call is notionally in flight: bump epoch
    # between snapshot and reply by monkey-patching send
    real_send = sessions[0].send

    def send_with_leg_death(image, text, max_tokens=48):
        teacher._envs[0].epoch += 1
        return real_send(image, text, max_tokens)

    sessions[0].send = send_with_leg_death
    assert teacher._drive_once(0)
    assert teacher.controls(0)["stick"] is None   # stale reply refused
    print("PASS epoch_guards_stale_reply")


def test_moved_and_blocked_status() -> None:
    replies = ["GO: forward JUMP: NO GRAB: NO TARGET: wall REACHED: NO"] * 3
    teacher, sessions, _ = make_teacher([replies])
    teacher.stop()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # first command
    teacher.submit_frame(0, frame, now=0.0)
    assert teacher._drive_once(0)
    # identical frames => MOVED: none; after two such commands in the
    # same direction, BLOCKED escalates
    for i in range(6):
        teacher.submit_frame(0, frame, now=1.0 + i)
    assert teacher._drive_once(0)
    assert "[MOVED: none" in sessions[0].sent[-1][1]
    for i in range(6):
        teacher.submit_frame(0, frame, now=10.0 + i)
    assert teacher._drive_once(0)
    assert sessions[0].sent[-1][1].startswith("STATUS: BLOCKED")
    print("PASS moved_and_blocked_status")


def test_drive_view_and_strip() -> None:
    teacher, sessions, _ = make_teacher(
        [["GO: forward JUMP: NO GRAB: NO TARGET: x REACHED: NO"]])
    teacher.stop()
    frame = np.full((240, 320, 3), 60, dtype=np.uint8)
    for i in range(4):
        teacher.submit_frame(0, frame, now=i * 3.0)   # > 2.5 s stride
    assert len(teacher._envs[0].strip) == 3
    view = drive_view(frame, list(teacher._envs[0].strip))
    assert view.shape == (302, 320, 3)
    assert teacher._drive_once(0)
    assert sessions[0].sent[0][0] == (302, 320, 3)
    print("PASS drive_view_and_strip")


def test_follow_through() -> None:
    """Arrival follow-through lasts 25 decisions unless superseded."""

    replies = ["GO: forward JUMP: NO GRAB: NO TARGET: door REACHED: NO",
               "GO: stop JUMP: NO GRAB: NO TARGET: door REACHED: YES",
               "GO: left JUMP: NO GRAB: NO TARGET: tree REACHED: NO"]
    teacher, sessions, _ = make_teacher([replies])
    teacher.stop()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    teacher.submit_frame(0, frame, now=0.0)
    assert teacher._drive_once(0)                 # heading: forward
    teacher.submit_frame(0, frame, now=1.0)
    assert teacher._drive_once(0)                 # REACHED on the door
    # the stop command would normally halt; follow-through keeps the
    # ARRIVING azimuth pushing, even at a stale wall-clock
    late = time.monotonic() + 60.0
    for _ in range(25):
        controls = teacher.controls(0, now=late)
        assert controls["stick"] == go_stick("forward"), controls
    assert teacher.controls(0, now=late)["stick"] is None   # spent
    # a newer command owns the wheel immediately
    teacher.submit_frame(0, frame, now=time.monotonic())
    assert teacher._drive_once(0)
    assert teacher.controls(0)["stick"] == go_stick("left")
    print("PASS follow_through")


def test_grounding_and_mirror() -> None:
    """Repeated named arrivals produce a corrective status note."""

    reach = "GO: forward JUMP: NO GRAB: NO TARGET: the castle door " \
            "REACHED: YES"
    teacher, sessions, _ = make_teacher([[reach, reach, reach]])
    teacher.stop()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(3):
        teacher.submit_frame(0, frame, now=float(i))
        assert teacher._drive_once(0)
    names = []
    while True:
        name = teacher.consume_arrival(0)
        if name is None:
            break
        names.append(name)
    assert names == ["the castle door"] * 3, names
    assert teacher.consume_arrival(0) is None
    # the mirror fired once, into the next STATUS
    note = teacher._envs[0].note
    assert "REACHED on 'the castle door' 3 times" in note
    assert "KEEP PUSHING" in note
    assert teacher.current_target(0) == "the castle door"
    print("PASS grounding_and_mirror")


def test_dead_end_targets_become_lessons_but_plan_names_never() -> None:
    """Six no-entry arrivals at an OFF-PLAN target ban it via a lesson
    that survives session resets; plan-named targets are never banned,
    and a real scene entry clears the tallies."""

    reach = ("GO: forward JUMP: NO GRAB: NO TARGET: green pipe "
             "REACHED: YES")
    plan_reach = reach.replace("green pipe", "castle door")
    teacher, sessions, _ = make_teacher(
        [[reach] * 6 + [plan_reach] * 6 + [reach] * 6])
    teacher.stop()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(6):
        teacher.submit_frame(0, frame, now=time.monotonic())
        assert teacher._drive_once(0)
    assert any("green pipe" in les and "NEVER target" in les
               for les in teacher.lessons), teacher.lessons
    # 'castle door' overlaps the plan ('Enter the castle.'): no ban.
    for _ in range(6):
        teacher.submit_frame(0, frame, now=time.monotonic())
        assert teacher._drive_once(0)
    assert not any("castle door" in les for les in teacher.lessons)
    # A crossing resets the tallies: the route was working after all.
    teacher.scene_entered(0)
    assert teacher._envs[0].name_counts == {}
    print("PASS dead-end targets become lessons")


def test_notes_and_report() -> None:
    replies = ["GO: forward JUMP: NO GRAB: NO TARGET: door REACHED: YES"]
    teacher, sessions, _ = make_teacher([replies])
    teacher.stop()
    teacher.begin_leg(0, "PRACTICE RESTART from the start position")
    teacher.note(0, "Mario DIED.")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    teacher.submit_frame(0, frame, now=0.0)
    assert teacher._drive_once(0)
    status = sessions[0].sent[0][1]
    assert "PRACTICE RESTART" in status and "Mario DIED." in status
    report = teacher.report()
    assert report["commands"] == 1 and report["arrivals"] == 1
    assert report["parse_fails"] == 0
    print("PASS notes_and_report")


def test_the_teacher_has_no_unconditional_clone() -> None:
    """Imitation is outcome-gated only: the trainer must expose no
    teacher-specific cloning machinery. The teacher's data teaches
    through the world model, hindsight goals, and success windows —
    its unfiltered steering must imprint nothing directly."""

    import mind.trainer as trainer
    for symbol in ("TEACHER_HEADS", "BC_MIN_TEACHER_ENTROPY",
                   "_teacher_entropy"):
        assert not hasattr(trainer, symbol), (
            f"{symbol} exists: an unconditional teacher clone is back")
    from mind.config import MindConfig
    fields = set(MindConfig.__dataclass_fields__)
    assert "bc_weight" not in fields and "bc_half_life" not in fields
    assert "self_bc_weight" in fields
    print("PASS the only imitation channel is outcome-gated")


if __name__ == "__main__":
    test_parse_drive()
    test_directive_ttl_and_epoch()
    test_freshness_runs_from_the_frame_not_the_reply()
    test_epoch_guards_stale_reply()
    test_moved_and_blocked_status()
    test_drive_view_and_strip()
    test_follow_through()
    test_grounding_and_mirror()
    test_dead_end_targets_become_lessons_but_plan_names_never()
    test_notes_and_report()
    test_the_teacher_has_no_unconditional_clone()
    print("ALL PASS mind teacher")
