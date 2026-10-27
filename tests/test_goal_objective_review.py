import copy

import numpy as np
import pytest
import torch

from couch.agent import body, goals
from couch.tests.test_body import frame, make, plan


@pytest.fixture
def actor(tmp_path):
    a, _ = make(tmp_path, n=1, learn=True)
    a.goal_control = goals.Control(a, "learn", 173)
    a.t = 20
    a.tok3 = torch.zeros(1, 3, 15, 20, 64)
    a.frames = frame(20, 1)
    yield a
    a.stop()


def attempt(a, reason="time", identical=False, single=False):
    choices = [("inspect opening", 3, "opening"), ("inspect ledge", 3, "ledge")]
    parsed = body.parse(plan(*choices[:1 if single else 2], things=(("opening", 80, 90), ("ledge", 180, 90))), a.hw)
    for s in parsed["plan"]:
        s["c"] = a.words.ids([s["do"]])[0]
        s["tc"] = a.words.ids([s["target"]])[0]
    a.use(0, 20, 15, parsed | {"did": 1})
    a.begin(0, 20)
    s = a.step[0]
    for tick in (30, 40):
        a.frames = frame(20 if identical else tick, 1)
        a.goal_control.frame(tick)
    a.frames = frame(20 if identical else 45, 1)
    a.end(0, 45, reason)
    a.frames = frame(225, 1)
    return s


def grade(progress="unknown", event=True, evidence="A new completion display appears only in the final attempt frame."):
    return {"worked": "yes", "progress": progress, "objective_event": event,
            "evidence": evidence, "at_s": 0., "did": "completed the objective"}


@pytest.mark.parametrize("progress", ["unknown", "forward"])
def test_explicit_objective_reaches_value_once_and_survives_later_death_and_resume(actor, progress):
    s = attempt(actor)
    assert actor.goal_control.offered([s]) == [s]
    s["grade"] = grade(progress)
    actor.settle(s)
    rows = actor.goal_control.selector.rows
    assert len(rows) == 1 and rows[0]["outcome"] == 1.
    assert rows[0]["objective_event"] is True
    retained = copy.deepcopy(rows[0])
    assert actor.goal_control.selector.update()
    assert actor.goal_control.selector.seen == 1
    assert actor.goal_control.selector.pending == []
    assert np.any(actor.goal_control.selector.weights != 0)
    s["own"], s["grade"] = "died", grade("backward", False)
    actor.settle(s)
    resumed = goals.Selector(999, learn=True)
    resumed.restore(actor.goal_control.selector.state())
    assert len(resumed.rows) == 1 and resumed.rows[0]["outcome"] == 1.
    assert resumed.rows[0]["id"] == retained["id"] and resumed.rows[0]["objective_event"] is True
    np.testing.assert_array_equal(resumed.rows[0]["context"], retained["context"])
    assert resumed.pending == [] and resumed.seen == 1
    np.testing.assert_array_equal(resumed.weights, actor.goal_control.selector.weights)
    np.testing.assert_array_equal(resumed.a, actor.goal_control.selector.a)
    np.testing.assert_array_equal(resumed.b, actor.goal_control.selector.b)
    assert resumed.update() is False
    assert resumed.add(retained) is False


@pytest.mark.parametrize("progress,evidence,identical", [("unchanged", "Contradictory event claim.", False),
                                                        ("backward", "Contradictory event claim.", False),
                                                        ("unknown", "", False),
                                                        ("unknown", "The same display is visible.", True)])
def test_unconfirmed_objective_never_becomes_a_positive_or_negative_label(actor, progress, evidence, identical):
    s = attempt(actor, identical=identical)
    s["grade"] = grade(progress, True, evidence)
    actor.settle(s)
    assert not actor.goal_control.selector.rows
    assert actor.goal_control.attempts[s["id"]]["outcome"] is None


@pytest.mark.parametrize("event,progress,expected", [(True, "unknown", 1.), (True, "forward", 1.),
                                                   (False, "forward", None), (False, "unchanged", None),
                                                   (True, "unchanged", None), (True, "backward", None)])
def test_faded_attempt_waits_for_arrival_and_only_explicit_completion_can_pay(actor, event, progress, expected):
    s = attempt(actor, "faded")
    assert actor.goal_control.offered([s]) == []
    s["own"] = "arrival"
    assert actor.goal_control.offered([s]) == [s]
    images = actor.goal_control.images([s])
    assert [int(im[0, 0, 0]) for im in images] == [20, 30, 40]
    assert max(actor.goal_control.attempts[s["id"]]["frame_ticks"]) < s["end"]
    s["grade"] = grade(progress, event)
    actor.settle(s)
    actor.settle(s)
    rows = actor.goal_control.selector.rows
    assert len(rows) == int(expected is not None)
    if rows:
        assert rows[0]["outcome"] == expected
        assert rows[0]["frame_ticks"] == [20, 30, 40]


@pytest.mark.parametrize("reason,own", [("faded", None), ("faded", "unread"), ("faded", "died"),
                                      ("reset", "arrival"), ("died", "arrival")])
def test_reset_death_and_unresolved_boundaries_never_offer_or_pay(actor, reason, own):
    s = attempt(actor, reason)
    s["own"] = own
    assert actor.goal_control.offered([s]) == []
    s["grade"] = grade()
    actor.settle(s)
    assert not actor.goal_control.selector.rows


@pytest.mark.parametrize("goal_mode", [False, True])
def test_actual_body_ask_offers_resolved_arrival_only_to_goal_controller(actor, monkeypatch, goal_mode):
    s = attempt(actor, "faded")
    s["own"] = "arrival"
    actor.frames = frame(225, 1)
    actor.rf[0, 0] = actor.frames[0]
    actor.rt[0, 0] = 225
    captured = []
    monkeypatch.setattr(actor, "slot", lambda i, t: 0)
    monkeypatch.setattr(actor.th, "ask", lambda i, t, frames, running=None, grade=(): captured.append(list(grade)) or True)
    if not goal_mode:
        actor.goal_control = None
    actor.ask(225)
    assert captured == ([[s]] if goal_mode else [[]])
    if goal_mode:
        assert [int(im[0, 0, 0]) for im in actor.goal_control.images(captured[0])] == [20, 30, 40]


def test_objective_credit_falsifier_detects_ignored_event_field(actor, monkeypatch):
    original = actor.goal_control.settle

    def ignore_event(s):
        s["grade"] = s["grade"] | {"objective_event": False}
        return original(s)

    monkeypatch.setattr(actor.goal_control, "settle", ignore_event)
    s = attempt(actor)
    s["grade"] = grade()
    actor.settle(s)
    with pytest.raises(AssertionError):
        assert len(actor.goal_control.selector.rows) == 1


@pytest.mark.parametrize("event,progress,expected", [(True, "unknown", 1.), (False, "forward", None)])
def test_single_goal_keeps_objective_completion_but_not_ordinary_progress(actor, event, progress, expected):
    s = attempt(actor, single=True)
    s["grade"] = grade(progress, event)
    actor.settle(s)
    rows = actor.goal_control.selector.rows
    assert len(rows) == int(expected is not None)
    if rows:
        assert rows[0]["outcome"] == 1. and len(rows[0]["choices"]) == 1


@pytest.mark.parametrize("goal_mode", [False, True])
def test_actual_boundary_resolution_does_not_require_scene_novelty_in_goal_mode(actor, monkeypatch, goal_mode):
    s = attempt(actor, "faded")
    event = {"body": 0, "a": 45, "b": 50, "kind": "arrival", "paid": False, "gameover": False}
    monkeypatch.setattr(actor.sense, "step", lambda *args: [event])
    if not goal_mode:
        actor.goal_control = None
    actor.t = 110
    actor.observe(torch.zeros(1, 15, 20, 64, dtype=torch.int8), None,
                  torch.tensor([[1, 4, 0, 0]]), None, np.zeros(1, bool))
    assert s["own"] == ("arrival" if goal_mode else "unread")
    if goal_mode:
        assert actor.goal_control.offered([s]) == [s]
        assert not actor.goal_control.selector.rows


def test_frozen_selector_cannot_fit_even_a_pending_objective(actor):
    s = attempt(actor)
    s["grade"] = grade()
    actor.settle(s)
    state = actor.goal_control.selector.state()
    frozen = goals.Selector(999, learn=False)
    frozen.restore(state)
    assert frozen.update() is False
    assert frozen.update(force=True) is False
    assert frozen.seen == 0 and frozen.pending == [0]
    np.testing.assert_array_equal(frozen.weights, state["weights"])
    np.testing.assert_array_equal(frozen.a, state["a"])
    np.testing.assert_array_equal(frozen.b, state["b"])
