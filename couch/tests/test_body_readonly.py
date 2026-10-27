import copy

import pytest

from couch.tests.test_body import make


def outcome(a, kind):
    a.queue[0].append({"do": "move to the target", "done_when": "target reached", "within": 2, "c": 0,
                       "ask": 0, "plan": 1, "k": 0, "hint": None})
    a.begin(0, 0)
    s = a.step[0]
    a.end(0, 20, "time" if kind == "grade" else "faded")
    if kind == "grade":
        s["grade"] = {"worked": "yes", "ask": 20, "at_s": 0.0, "did": "moved to the target"}
    else:
        s["own"] = kind
    a.settle(s)
    assert s["final"]


@pytest.mark.parametrize("kind", ["grade", "arrival", "died"])
@pytest.mark.parametrize("read", [True, False])
def test_outcomes_change_shared_skills_only_during_training(tmp_path, kind, read):
    a, _ = make(tmp_path, n=2, learn=False)
    a.th.read = read
    try:
        before, prompt = copy.deepcopy(a.th.skills.rows), a.th.text(1, 20)
        outcome(a, kind)
        if read:
            assert a.th.skills.rows == before
            assert a.th.text(1, 20) == prompt
        else:
            assert a.th.skills.rows != before
            assert a.th.skills.rows[0]["steps"] == 1
            assert a.th.skills.rows[0]["no" if kind == "died" else "yes"] == 1
            assert a.th.text(1, 20) != prompt
    finally:
        a.stop()


def test_shared_memory_falsifier_detects_missing_read_guard(tmp_path):
    a, _ = make(tmp_path, n=2, learn=False)
    try:
        prompt = a.th.text(1, 20)
        a.th.read = False
        outcome(a, "grade")
        a.th.read = True
        with pytest.raises(AssertionError):
            assert a.th.text(1, 20) == prompt
    finally:
        a.stop()
