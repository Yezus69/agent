"""GOLDEN — mind.teacher: the drive channel's plumbing. CPU-only, no
emulator, no VLM server (fake sessions throughout).

Load-bearing claims: the one-line drive contract parses (with fuzzy
direction salvage), directives steer for exactly the TTL and die with
the leg's epoch (a reply computed from a dead leg's frame must not
steer the new leg), jump is press-release-press (5 decisions = three
spaced jumps), grab holds B for 3, one send in flight per env, and the
MOVED/BLOCKED status math matches the GE line's measured thresholds.
"""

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
    # ambiguous prefixes are DISCARDED, exactly as the GE parser does
    # ('backw' could be back, back-left, or back-right)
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
    teacher.submit_frame(0, frame, now=0.0)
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
    """L-37: after REACHED, the arriving heading keeps pushing ~2.5 s
    (25 decisions), even past the TTL; a newer command cancels it."""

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
    teacher.submit_frame(0, frame, now=2.0)
    assert teacher._drive_once(0)
    assert teacher.controls(0)["stick"] == go_stick("left")
    print("PASS follow_through")


def test_grounding_and_mirror() -> None:
    """Named arrivals are consumable knowledge; the third arrival at one
    name with no entry holds up the mirror (L-48)."""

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


def test_a_head_the_teacher_never_varies_is_not_cloned() -> None:
    """L-78: DRIVEN is not the same as INFORMATIVE.

    L-60 masked the clone to the heads the teacher DRIVES, by
    assumption. run8 measured what that assumption costs: B is
    nominally driven and the teacher presses it on ~0.01% of steered
    rows, so cloning it teaches "never press this" at a weight (bc 0.3)
    that buries the L-77 anchor (3e-4). Over an hour B sat at 0.060
    nats against a floor of 0.0315 WITH the anchor, while Z -- the same
    in every way except that it is not cloned -- recovered to 0.294. B
    is the GRAB the first star's boss requires.

    The rule is now measured per batch, so a head rejoins the clone the
    moment the teacher starts using it and nothing is hard-coded about
    which button matters.
    """

    import torch
    from mind.trainer import (BC_MIN_TEACHER_ENTROPY, TEACHER_HEADS,
                              _teacher_entropy)
    from mind.obs import POLICY_HEAD_SIZES

    rows = 4096
    never = torch.zeros(rows, dtype=torch.long)              # B, in the wild
    assert _teacher_entropy(never, 2) < 1e-6

    one_in_ten_thousand = never.clone()
    one_in_ten_thousand[0] = 1                               # B, measured
    assert _teacher_entropy(one_in_ten_thousand, 2) < BC_MIN_TEACHER_ENTROPY

    jumps = never.clone()
    jumps[:int(rows * 0.0447)] = 1                           # A, measured
    assert _teacher_entropy(jumps, 2) > BC_MIN_TEACHER_ENTROPY

    stick = torch.randint(0, 25, (rows,))                    # the stick
    assert _teacher_entropy(stick, 25) > BC_MIN_TEACHER_ENTROPY

    # the selection the learner makes, on those very columns
    actions = torch.zeros(rows, 5, dtype=torch.long)
    actions[:, 0] = stick
    actions[:, 1] = jumps
    actions[:, 2] = one_in_ten_thousand
    kept = tuple(h for h in TEACHER_HEADS
                 if _teacher_entropy(actions[:, h], POLICY_HEAD_SIZES[h])
                 >= BC_MIN_TEACHER_ENTROPY)
    assert kept == (0, 1), f"cloned a head the teacher never varies: {kept}"

    # ...and it comes BACK when the teacher starts grabbing
    actions[:int(rows * 0.05), 2] = 1
    kept = tuple(h for h in TEACHER_HEADS
                 if _teacher_entropy(actions[:, h], POLICY_HEAD_SIZES[h])
                 >= BC_MIN_TEACHER_ENTROPY)
    assert kept == (0, 1, 2), kept
    print("PASS a head the teacher never varies is not cloned (L-78)")


if __name__ == "__main__":
    test_parse_drive()
    test_directive_ttl_and_epoch()
    test_epoch_guards_stale_reply()
    test_moved_and_blocked_status()
    test_drive_view_and_strip()
    test_follow_through()
    test_grounding_and_mirror()
    test_notes_and_report()
    test_a_head_the_teacher_never_varies_is_not_cloned()
    print("ALL PASS mind teacher")
