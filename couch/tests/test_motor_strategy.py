import hashlib
import io
import json
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.replay import LEDGER_KIND, TABLES
from couch.runtime import teacher_loop as tl
from couch.teacher import prompts
from couch.teacher.admission import Admission
from couch.teacher.client import Client, Reply

PLAN = [
    dict(text=text, success_type="teacher_verify")
    for text in ("Inspect the visible passage", "Resolve the next visible obstacle", "Reassess the remaining objective")
]


def loop_fixture(tmp_path=None):
    loop = tl.TeacherLoop.__new__(tl.TeacherLoop)
    loop.cfg = load("sm64")
    loop.tc = loop.cfg["teacher"]
    loop.tc["motor"] = dict(enabled=True, strategy_interval_s=120, strategy_no_completion_s=90, strategy_service_s=30)
    loop.hz, loop.controls_t = 10, 1500
    loop.motor_strategy_at, loop.motor_strategy_done = -np.inf, -1
    tables = {name: np.zeros(0, TABLES[name]) for name in ("ledger", "attempts", "verify_labels")}
    clock = [200.0]
    loop.source = SimpleNamespace(t=2000, rows=lambda name: tables[name])
    loop.admission = Admission(loop.tc, lambda: clock[0])
    loop.in_flight, loop.preempted = None, False
    loop.queued, loop.pending = set(), []
    loop.lock = threading.Lock()
    loop.root = dict(slots=[2])
    loop.hud_schema_t = 0
    loop.narrative = tl.Narrative()
    loop.schemas = SimpleNamespace(text={})
    loop.shelved, loop.restart = {}, []
    loop.run_dir = tmp_path
    return loop, tables, clock


def test_plan_reservation_requires_confirmed_milestone_or_sustained_gap():
    loop, tables, clock = loop_fixture()
    assert loop.push(dict(kind="STRATEGY"))
    job = loop.admission.queue[0]
    loop.reserve_strategy(2000)
    assert not job["payload"].get("motor_plan")
    event = np.zeros(1, TABLES["ledger"])
    event["kind"], event["t"], event["confirmation"] = LEDGER_KIND.index("completion"), 1990, 0
    tables["ledger"] = event
    loop.reserve_strategy(2000)
    assert not job["payload"].get("motor_plan")
    event["confirmation"], event["soft"] = 1, 1
    loop.reserve_strategy(2000)
    assert not job["payload"].get("motor_plan")
    event["soft"] = 0
    loop.reserve_strategy(2000)
    assert job["payload"]["motor_plan"] and job["forced"]
    assert loop.motor_strategy_done == 1990
    assert loop.admission.pop() is job
    loop.queued.clear()
    assert loop.push(dict(kind="STRATEGY"))
    clock[0] += 119
    loop.reserve_strategy(3300)
    assert not loop.admission.queue[0]["payload"].get("motor_plan")
    clock[0] += 1
    loop.reserve_strategy(3300)
    assert loop.admission.queue[0]["payload"]["motor_plan"]


@pytest.mark.parametrize("case", ["default_off", "before_probe", "before_gap", "inflight"])
def test_plan_reservation_guards(case):
    loop, tables, clock = loop_fixture()
    loop.push(dict(kind="STRATEGY"))
    if case == "default_off":
        loop.tc["motor"].pop("strategy_interval_s")
    elif case == "inflight":
        loop.in_flight = dict(kind="STRATEGY")
    tick = 1499 if case == "before_probe" else 2399 if case == "before_gap" else 5000
    loop.reserve_strategy(tick)
    assert not loop.admission.queue[0]["payload"].get("motor_plan")


def test_no_confirmed_completion_reserves_after_gap_without_false_progress_claim():
    loop, tables, clock = loop_fixture()
    loop.push(dict(kind="STRATEGY"))
    loop.reserve_strategy(2400)
    assert loop.admission.queue[0]["payload"] == dict(motor_plan=True)
    assert loop.motor_strategy_done == -1


@pytest.mark.parametrize("now", [200, 605])
def test_reserved_strategy_priority_and_inflight_are_bounded(now):
    loop, tables, clock = loop_fixture()
    clock[0] = now
    assert loop.push(dict(kind="STRATEGY"))
    assert not loop.push(dict(kind="STRATEGY", forced=True))
    loop.queued.discard("STRATEGY")
    assert not loop.push(dict(kind="STRATEGY", forced=True))
    loop.reserve_strategy(2400)
    plan = loop.admission.queue[0]
    loop.push(dict(kind="LIVE", forced=True))
    loop.push(dict(kind="VERIFY", payload={}))
    loop.push(dict(kind="HUD_READ", payload=dict(slot=2)))
    assert loop.admission.pop()["kind"] == "VERIFY"
    assert loop.admission.pop()["kind"] == "HUD_READ"
    assert loop.admission.pop() is plan
    loop.queued.discard("STRATEGY")
    loop.in_flight = plan
    assert not loop.push(dict(kind="STRATEGY"))
    assert not loop.admission.preempts(dict(kind="LIVE", forced=True), plan)
    assert loop.admission.preempts(dict(kind="VERIFY"), plan)
    assert plan not in loop.admission.queue
    assert loop.admission.preempts(dict(kind="HUD_READ", root_hud=True), plan)
    assert not loop.admission.preempts(dict(kind="HUD_READ"), plan)


def test_motor_mode_does_not_add_unreserved_window_queries():
    loop, tables, clock = loop_fixture()
    clock[0] = 605
    loop.push(dict(kind="STRATEGY"))
    assert loop.admission.pop() is None
    loop.reserve_strategy(2400)
    assert loop.admission.pop()["payload"]["motor_plan"]


def test_generated_plan_has_exact_model_source_and_reaches_current_only_live(tmp_path, monkeypatch):
    loop, tables, clock = loop_fixture(tmp_path)
    jpeg = cv2.imencode(".jpg", np.zeros((24, 32, 3), np.uint8))[1].tobytes()
    loop.source.active = lambda t: None
    loop.source.stats = lambda: {}
    loop.source.node = lambda t: 0
    loop.source.snapshot = lambda: None
    loop.source.landmarks = lambda *args: []
    loop.source.thumbs = lambda ids: []
    loop.source.clip = lambda *args: []
    loop.source.jpeg = lambda t: jpeg
    loop.brief, loop.mode = "Complete the objective", "box"
    loop.spec, loop.macro_controls = SPEC, []
    loop.motor_reviewed_end, loop.motor_reviewed_source, loop.motor_review_next = -1, {}, "macro"
    loop.motor_history, loop.menu_history = [], []
    loop.controls_str = lambda: ""
    loop.hud_str = lambda t: ""
    loop.active_str = lambda *args: ""
    loop.stats_str = lambda t: ""
    loop.done = lambda cur: []
    loop.ledger_str = lambda: "Independent historical crossing at tick1900"
    from couch.teacher import motor

    monkeypatch.setattr(motor, "episode", lambda *args: None)
    original = dict(
        narrative={**loop.narrative.d, "beliefs": "old unverified panel hypothesis"},
        plan=PLAN,
        shelve=[],
        no_progress=False,
        restart=False,
    )
    job = dict(payload=dict(motor_plan=True), tag={}, t_query=1900)
    loop.handle("STRATEGY", original, job)
    saved = json.loads((tmp_path / "narrative.json").read_text())
    source = saved["plan_source"]
    assert source == dict(
        kind="STRATEGY",
        query_t=1900,
        result_t=2000,
        sha256=hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest(),
    )
    assert saved["plan"] == PLAN and original["plan"] == PLAN
    ctx = loop.ctx(dict(kind="LIVE", payload={}))
    ctx.update(current_only=True, motor=True, full_contract=True)
    parts = prompts.live(ctx)
    text = "\n".join(p["text"] for p in parts if p["type"] == "text")
    advisory = next(p["text"] for p in parts if p["type"] == "text" and p["text"].startswith("Advisory intentions"))
    assert "not current facts or confirmed achievements" in advisory
    assert source["sha256"] in advisory and PLAN[0]["text"] in advisory
    assert "old unverified panel hypothesis" not in text
    assert "Completed goals (ledger): none" in text
    assert text.index(advisory) < text.index("current frame")
    strategy = loop.ctx(dict(kind="STRATEGY", payload=dict(motor_plan=True)))
    rendered = prompts.strategy(strategy)
    strings = "\n".join(p["text"] for p in rendered if p["type"] == "text")
    assert "Historical model memory and hypotheses, not current facts" in strings
    assert "current frame; authoritative for current visible facts" in strings
    assert "Historical completions (ledger): none" in strings
    assert "No 30-minute lack of progress" in strings


def test_reserved_strategy_service_timeout_aborts_once_and_never_retries(monkeypatch):
    loop, tables, clock = loop_fixture()
    loop.source.t = 2400
    loop.push(dict(kind="STRATEGY"))
    loop.reserve_strategy(2400)
    aborts, sent = [], []
    stopped = threading.Event()

    def chat(messages, kind, schema, **kwargs):
        sent.append((kind, kwargs))
        assert stopped.wait(2)
        return Reply("", None, False, "aborted", 0, 0, 30, True)

    def abort():
        aborts.append(True)
        stopped.set()

    loop.client = SimpleNamespace(chat=chat, abort=abort)

    def context(job):
        job["t_query"] = loop.source.t
        return dict(narrative="", brief="", ledger_summary="", thumbs=[])

    loop.ctx = context
    loop.triggers = lambda: clock.__setitem__(0, clock[0] + 31)
    loop.counts, loop.log = {}, io.StringIO()
    monkeypatch.setattr(tl.time, "monotonic", lambda: clock[0])
    assert loop.step()
    assert len(aborts) == len(sent) == 1
    assert not loop.admission.queue and "STRATEGY" not in loop.queued
    row = json.loads(loop.log.getvalue())
    assert row["aborted"] and row["verdict"] == "motor strategy service budget exceeded"
    assert loop.motor_strategy_at == 200
    loop.push(dict(kind="STRATEGY"))
    loop.reserve_strategy(5000)
    assert not loop.admission.queue[0]["payload"].get("motor_plan")


def test_optional_thinking_applies_only_to_the_requested_chat(monkeypatch):
    bodies = []

    class Connection:
        def request(self, method, path, body, headers):
            bodies.append(json.loads(body))

        def getresponse(self):
            return SimpleNamespace(read=lambda: json.dumps(dict(error="test transport")).encode())

        def close(self):
            pass

    client = Client()
    client.conn = Connection()
    client.chat([], "STRATEGY", thinking=True)
    client.chat([], "LIVE")
    assert bodies[0]["chat_template_kwargs"]["enable_thinking"] is True
    assert bodies[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert bodies[0]["max_tokens"] == 1536
