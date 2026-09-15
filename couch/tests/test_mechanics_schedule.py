import sys
from types import SimpleNamespace

import numpy as np
import pytest

from couch.memory.replay import LEDGER_KIND, TABLES
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.client import Reply


def fixture(monkeypatch):
    clock, called = [100.0], []
    events = np.zeros(0, TABLES["ledger"])
    source = SimpleNamespace(rows=lambda name: events)
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.tc = dict(motor=dict(mechanics=dict(observer_path="fixture", interval_s=30, margin=1.0)))
    loop.hz, loop.mechanics_at, loop.observer = 10, -np.inf, None
    loop.admission, loop.source = SimpleNamespace(now=lambda: clock[0]), source
    loop.motor_history = [dict(end=850, result="unknown"), dict(end=950, result="same")]
    loop.preempted, loop.client, loop.spec = False, object(), object()
    record = dict(source_t=1000, source_sha256="fixture")
    observer = SimpleNamespace(observe=lambda jpeg, t: record)
    reply = Reply("raw compact", dict(contract="converted"), True, "stop", 1, 1, 2.0, False)

    def query(client, observation, ctx, spec):
        called.append((client, observation, ctx, spec))
        return reply, dict(raw="raw compact")

    module = SimpleNamespace(Observer=lambda path, device: observer, eligible=lambda obs, margin: True, query=query)
    monkeypatch.setitem(sys.modules, "couch.teacher.observer", module)
    return loop, clock, called, module, record, reply


def test_failed_recent_experiments_select_source_bound_query_and_cooldown(monkeypatch):
    loop, clock, called, module, record, reply = fixture(monkeypatch)
    ctx, job = dict(current=b"exact jpeg"), dict(t_query=1000)
    assert loop.mechanics(ctx, job) is reply
    assert called == [(loop.client, record, dict(ctx, motor_history=loop.motor_history, tick_hz=10), loop.spec)]
    assert job["mechanics"]["observation"] == record
    assert job["mechanics"]["selected"] and job["mechanics"]["started"] > 0
    assert job["mechanics"]["query"] == dict(raw="raw compact")
    assert reply.text == "raw compact" and reply.seconds >= 2
    assert loop.mechanics(ctx, dict(t_query=1001)) is None
    clock[0] += 30
    assert loop.mechanics(ctx, dict(t_query=1001)) is reply


@pytest.mark.parametrize("case", ["disabled", "one", "positive", "stale", "reset", "unclear", "aborted"])
def test_mechanics_does_not_replace_normal_live_without_eligible_recent_failure(monkeypatch, case):
    loop, clock, called, module, record, reply = fixture(monkeypatch)
    if case == "disabled":
        loop.tc["motor"].clear()
    elif case == "one":
        loop.motor_history.pop()
    elif case == "positive":
        loop.motor_history[-1]["result"] = "closer"
    elif case == "stale":
        loop.motor_history[0]["end"] = 100
    elif case == "reset":
        events = np.zeros(1, TABLES["ledger"])
        events["kind"], events["t"] = LEDGER_KIND.index("reset"), 900
        loop.source.rows = lambda name: events
    elif case == "unclear":
        module.eligible = lambda obs, margin: False
    else:
        loop.preempted = True
    assert loop.mechanics(dict(current=b"jpeg"), dict(t_query=1000)) is None
    assert not called


@pytest.mark.parametrize("error_type", [ValueError, AssertionError])
def test_observer_failure_is_recorded_and_returns_to_normal_live(monkeypatch, error_type):
    loop, clock, called, module, record, reply = fixture(monkeypatch)

    def broken(path, device):
        raise error_type("model checksum mismatch")

    module.Observer = broken
    job = dict(t_query=1000)
    assert loop.mechanics(dict(current=b"jpeg"), job) is None
    assert job["mechanics"]["error"] == "model checksum mismatch"
    assert not called


@pytest.mark.parametrize("selected, expected", [(False, 1), (True, 0)])
def test_compact_command_does_not_invent_previous_goal_or_damage_labels(monkeypatch, selected, expected):
    from unittest.mock import Mock

    loop, clock, called, module, record, reply = fixture(monkeypatch)
    loop.tc.update(live=dict(clip_span_s=3), live_progress_label_weight=0.25, verify=dict(transition_review_s=20))
    loop.root = dict(verify_text=None)
    loop.source.active = lambda t: None
    loop.tables = dict(clip_labels=Mock())
    loop.ground_labels = lambda *args: None
    loop.narrative = Mock()
    loop.run_dir = __import__("pathlib").Path("unused")

    class GuardReached(Exception):
        pass

    def guard(job, t):
        raise GuardReached()

    loop.guard_ctx = guard
    job = dict(tag=dict(t=1000, instance=1), payload={}, mechanics=dict(selected=selected))
    js = dict(contract=dict(action="new", type="navigate"), progress="none", damage="none", situation="Hypothesis")
    with pytest.raises(GuardReached):
        loop.live(js, job, 1005)
    assert loop.tables["clip_labels"].append.call_count == expected
