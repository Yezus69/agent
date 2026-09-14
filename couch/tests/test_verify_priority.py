import copy

import pytest

from couch.configs import load
from couch.memory.replay import REQUEST_KIND, VERIFY_REASON
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.admission import Admission, rank


def setup(reason, enabled):
    cfg = copy.deepcopy(load("sm64")["teacher"])
    cfg["verify"]["transition_review_s"] = 20 if enabled else 0
    cfg["admission"]["interleave_bootstrap"] = True
    queue = Admission(cfg, lambda: 400)
    queue.root_done = True
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.tc, loop.push = cfg, queue.push
    loop.request(
        dict(
            kind=REQUEST_KIND.index("VERIFY"),
            reason=VERIFY_REASON.index(reason),
            instance=7,
            before_t=1000,
            after_t=1100,
            text=b"Reach visible ground",
            evidence=b"The character stands on the visible ground",
        )
    )
    return queue


@pytest.mark.parametrize("reason", ["necessary", "psi_cross"])
def test_blocking_review_precedes_repeated_eligible_live_and_preserves_followup_priority(reason):
    queue = setup(reason, True)
    for _ in range(12):
        queue.push(dict(kind="LIVE", forced=True))
        queue.push(dict(kind="LIVE"))
    queue.push(dict(kind="HUD_FOLLOWUP"))
    assert queue.pop()["kind"] == "HUD_FOLLOWUP"
    verify = queue.pop()
    assert verify["kind"] == "VERIFY" and verify["forced"]
    assert verify["payload"]["instance"] == 7
    assert (verify["payload"]["before_t"], verify["payload"]["after_t"]) == (1000, 1100)
    assert queue.pop()["kind"] == "LIVE"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("reason", VERIFY_REASON)
def test_only_enabled_blocking_reviews_gain_urgency(reason, enabled):
    queue = setup(reason, enabled)
    verify = queue.queue[0]
    expected = reason in ("achieved", "scene_change", "goal_switch") or (enabled and reason != "sample")
    assert verify["forced"] == expected
    assert (rank(verify) == 0.5) == expected
    queue.push(dict(kind="LIVE", forced=True))
    assert queue.pop()["kind"] == ("VERIFY" if expected else "LIVE")
