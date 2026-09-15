import copy
import hashlib
import io
import json
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from couch.configs import load
from couch.memory import replay
from couch.memory.replay import TABLES, Table
from couch.perception.hud import HudSource
from couch.runtime.actor import Actor
from couch.runtime.teacher_loop import Source, TeacherLoop
from couch.teacher.admission import Admission
from couch.teacher.client import Reply
from couch.verifier.confirm import Verifier
from couch.verifier.root import Root

CFG = load("sm64")


class Ledger:
    def __init__(self):
        self.rows = []

    def life_lost(self, t, node, provisional):
        self.rows.append(dict(kind="life_lost", t=t, node=node, provisional=provisional))

    def root_event(self, t, slot, name, before, after, confirmation, node):
        self.rows.append(dict(kind="root_event", t=t, slot=slot, name=name, before=before, after=after))
        return len(self.rows) - 1


def reads(*pairs):
    return [dict(t=t, vals=[v] + [0] * 7, mask=[1] + [0] * 7, hud_changed=2) for t, v in pairs]


def counter():
    h = HudSource(CFG["perception"]["hud"]["source"], 10)
    h.schema([dict(name="remaining", type="counter", polarity="+", lives=True)])
    return h


@pytest.mark.parametrize("teacher_on", [True, False])
def test_declining_head_cannot_confirm_own_life_loss_with_teacher(teacher_on):
    h, ledger = counter(), Ledger()
    root = Root(CFG["ledger"]["root"], 10, h, ledger)
    root.register(100, 0, "remaining", 4, 0, 2, down=True, source=1)
    assert root.followups(reads((120, 0)), 120, 1, teacher_on) == []
    out = root.followups(reads((160, 0)), 160, 1, teacher_on)
    assert len(out) == (0 if teacher_on else 1)
    assert len(ledger.rows) == len(out)
    if teacher_on:
        assert root.followups(reads((170, 0), (180, 0)), 180, 0, True) == []
        root.register(200, 0, "remaining", 4, 3, 2, down=True, source=0)
        assert root.followups(reads((220, 3)), 220, 0, True) == []
        assert len(root.followups(reads((260, 3)), 260, 0, True)) == 1
        assert len(ledger.rows) == 1 and ledger.rows[0]["t"] == 200


def test_root_head_cannot_pay_its_own_increase_with_teacher():
    h, ledger = counter(), Ledger()
    root = Root(CFG["ledger"]["root"], 10, h, ledger)
    root.register(100, 0, "progress", 0, 1, 2, source=1)
    assert root.followups(reads((120, 1), (160, 1)), 160, 1, True) == []
    assert ledger.rows == []


class Frames:
    def __init__(self):
        self.m = {
            k: np.zeros((401, 8), dtype=dtype)
            for k, dtype in [("hud_vals", np.float32), ("hud_val_mask", np.uint8), ("hud_source", np.uint8)]
        }

    def __len__(self):
        return 401

    def jpeg(self, t):
        rgb = np.full((24, 32, 3), t % 256, np.uint8)
        return cv2.imencode(".jpg", rgb)[1].tobytes()


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "CHUNK", 4)
    clock = [10.0]
    source = Source.__new__(Source)
    source.replay, source.playback, source.t0, source.clock = Frames(), True, 0.0, lambda: clock[0]
    source.hz = 10
    source.active = lambda t: None
    source.rows = lambda name: np.zeros(0, dtype=TABLES[name])
    source.crops = lambda t, boxes: (np.zeros((8, 4, 4, 3), np.uint8), np.ones(8, np.uint8))
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.cfg = copy.deepcopy(CFG)
    loop.tc = loop.cfg["teacher"]
    loop.tc["motor"] = dict(enabled=True, strategy_interval_s=60)
    loop.hz, loop.source = 10, source
    loop.hud = counter()
    loop.hud.label(20, 0, 4)
    loop.elements, loop.boxes = list(loop.hud.elements), [[0, 0, 1000, 1000]]
    loop.hud_schema_t, loop.hud_t, loop.stale_read = 20, -1, {}
    loop.hud_change = lambda *args: np.zeros(8, bool)
    loop.root = dict(slots=[])
    loop.admission = Admission(loop.tc, lambda: clock[0])
    loop.pending, loop.queued, loop.in_flight = [], set(), None
    loop.lock = threading.Lock()
    loop.tables = dict(hud_labels=Table.open(tmp_path, "hud_labels", "w"))
    loop.followups, loop.hud_reads = [], 0
    loop.n, loop.log = dict(root_increments=0), io.StringIO()
    m = source.replay.m
    m["hud_vals"][100:, 0] = 0
    m["hud_val_mask"][100:, 0] = 1
    m["hud_source"][100:, 0] = 1
    return loop, clock


@pytest.mark.parametrize("after", [4, 3, None])
def test_frozen_comparison_not_head_suspicion_establishes_death(tmp_path, monkeypatch, after):
    loop, clock = fixture(tmp_path, monkeypatch)
    loop.hud_check(loop.source.t)
    job = loop.admission.pop()
    assert job["kind"] == "HUD_READ" and job["root_hud"]
    assert job["payload"] == dict(t=100, slot=0, before_t=20, schema_t=20)
    clock[0] = 10.8
    context = loop.ctx(job)
    assert job["t_query"] == 108 and job["tag"]["t"] == 100
    assert context["before"] == loop.source.jpeg(20) and context["current"] == loop.source.jpeg(100)
    assert job["hud_source"] == dict(
        slot=0,
        before_t=20,
        after_t=100,
        schema_t=20,
        before_sha256=hashlib.sha256(context["before"]).hexdigest(),
        after_sha256=hashlib.sha256(context["current"]).hexdigest(),
    )
    reply = dict(before=4 if after is not None else None, after=after, changed=after == 3)
    loop.hud_change = SimpleNamespace(rereference=lambda *args: None)
    clock[0] = 11.0
    loop.handle("HUD_READ", reply, job)
    assert job["hud_source"]["query_t"] == 110
    assert (loop.tables["hud_labels"].rows["query_t"] == 110).all()
    loop.write_log(job, Reply(json.dumps(reply), reply, True, "stop", 0, 0, 0.0, False))
    assert json.loads(loop.log.getvalue())["hud_source"] == job["hud_source"]
    ledger = Ledger()
    verifier = Verifier.__new__(Verifier)
    verifier.root_, verifier.teacher_on, verifier.t = Root(CFG["ledger"]["root"], 10, loop.hud, ledger), True, 108
    verifier.lives_drop(100, 0, "remaining", 4, 0, 2, source=1)
    assert verifier.root_followups(reads((120, 0), (160, 0)), source=1) == []
    actor = Actor.__new__(Actor)
    actor.label_last, actor.elements, actor.root_slots, actor.lives_slot = {}, loop.elements, [], 0
    actor.verifier = verifier
    for row in loop.tables["hud_labels"].rows:
        if row["mask"][0] and row["hud_changed"] != 2:
            Actor.change(actor, int(row["t"]), 0, float(row["vals"][0]), 2, 0)
    assert loop.followups == ([(120, 0, 100), (160, 0, 100)] if after == 3 else [])
    for t, slot, t_inc in loop.followups.copy():
        clock[0] = t / 10
        follow = dict(kind="HUD_FOLLOWUP", payload=dict(t=t, slot=slot, t_inc=t_inc, schema_t=20))
        ctx = loop.ctx(follow)
        assert ctx["before"] == loop.source.jpeg(80) and ctx["current"] == loop.source.jpeg(t)
        clock[0] = (t + 3) / 10
        loop.handle("HUD_FOLLOWUP", dict(before=4, after=3, changed=True), follow)
        assert follow["hud_source"]["query_t"] == t + 3 and follow["hud_source"]["slot"] == 0
        assert loop.tables["hud_labels"].rows[-1]["query_t"] == t + 3
        verifier.t = t
        out = verifier.root_followups(loop.tables["hud_labels"].rows, source=0)
        assert bool(out) == (t == 160)
    assert len(ledger.rows) == int(after == 3)
    if ledger.rows:
        assert ledger.rows == [dict(kind="life_lost", t=100, node=2, provisional=0)]


@pytest.mark.parametrize("condition", ["unmasked", "teacher_source", "old_schema", "unchanged", "noncritical"])
def test_suspicion_requires_current_valid_head_and_same_schema(tmp_path, monkeypatch, condition):
    loop, _ = fixture(tmp_path, monkeypatch)
    m = loop.source.replay.m
    if condition == "unmasked":
        m["hud_val_mask"][100, 0] = 0
    elif condition == "teacher_source":
        m["hud_source"][100, 0] = 0
    elif condition == "old_schema":
        loop.hud_schema_t = 21
    elif condition == "unchanged":
        m["hud_vals"][100, 0] = 4
    else:
        loop.elements[0]["lives"] = False
    loop.hud_check(100)
    assert not loop.admission.queue


def test_suspected_root_increase_uses_frozen_review_and_coalesces(tmp_path, monkeypatch):
    loop, _ = fixture(tmp_path, monkeypatch)
    loop.elements[0]["lives"] = False
    loop.root["slots"] = [0]
    loop.source.replay.m["hud_vals"][100:, 0] = 5
    for t in (100, 101, 120, 159, 160):
        loop.hud_check(t)
    assert len(loop.admission.queue) == 1
    assert loop.admission.queue[0]["payload"]["before_t"] == 20
