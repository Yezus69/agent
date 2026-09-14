import json
from types import SimpleNamespace

import numpy as np
import pytest

from couch.memory.replay import SCRIPTED_SOURCE, TABLES, Replay
from couch.runtime.actor import Actor, Rows
from couch.teacher.motor import episode
from couch.tests.test_sync_lag import setup


def ingestion(actor):
    actor.json_file, actor.v_dis, actor.forced = lambda _: None, 0, False
    actor.manager.autonomy, actor.manager.proposals = lambda *_: None, lambda *_: False
    actor.manager.kept = None
    actor.verifier.damage_labels, actor.verifier.claims = lambda _: [], lambda *_: None
    actor.verifier.root_verify = lambda *_: []
    actor.tracked_box = lambda: None
    actor.rd = {}
    for name in ("clip_labels", "verify_labels", "macros", "hud_labels", "contracts"):
        reader = Rows.__new__(Rows)
        reader.n, reader.tab = 0, SimpleNamespace(rows=np.zeros(0, TABLES[name]))
        actor.rd[name] = reader
    actor.ingest = Actor.ingest.__get__(actor)
    actor.rng = SimpleNamespace(random=lambda: 0.1)
    goal = actor.manager.active
    goal.targets, goal.hazards = [], []
    goal.stale, goal.source, goal.age_ticks, goal.ttl_s = False, 0, 0, 60
    actor.macro, actor.macro_mask, actor.macro_i = actor.macro[:0], actor.macro_mask[:0], 0
    actor.motor_wait_until = 0
    return actor


def feed(actor, path, issued=10, control="forward", stale=False):
    macro = [dict(control=control, value="hold", ms=200)]
    if path == "raw":
        row = np.zeros(1, TABLES["macros"])
        row["t"], row["instance"], row["macro"] = issued, 1, json.dumps(macro).encode()
        actor.rd["macros"].tab.rows = np.concatenate([actor.rd["macros"].rows, row])
    else:
        row = np.zeros(1, TABLES["contracts"])
        row["issued_t"], row["sent_frame_t"] = issued, issued - 1
        actor.rd["contracts"].tab.rows = row
        actor.manager.kept = SimpleNamespace(proposal_id=0, targets=[], macro=macro, stale=stale)
    return macro


@pytest.mark.parametrize("path", ["raw", "keep"])
def test_same_goal_macro_survives_active_trial_and_only_latest_dispatches_after_settling(tmp_path, monkeypatch, path):
    actor, _ = setup(tmp_path, monkeypatch)
    ingestion(actor)
    actor.cfg["teacher"]["motor"]["student_repeat_s"] = 2
    actor.policy_trial_until = 20
    feed(actor, path)
    actor.ingest(10, -1)
    assert actor.pending_macro is not None and len(actor.macro) == 0
    wanted = feed(actor, path, issued=20, control="right")
    actor.policy_trial_until, actor.motor_wait_until = 0, 30
    actor.ingest(20, -1)
    assert actor.pending_macro[2] == wanted and len(actor.macro) == 0
    actor.ingest(30, -1)
    assert actor.pending_macro is None and len(actor.macro) == 2 and (actor.macro[:, 0] == 14).all()


@pytest.mark.parametrize("boundary", ["changed", "stale", "forced", "pending", "expired", "source_stale", "ttl"])
def test_pending_macro_is_dropped_at_invalid_boundary(tmp_path, monkeypatch, boundary):
    actor, _ = setup(tmp_path, monkeypatch)
    ingestion(actor)
    actor.policy_trial_until = 20
    feed(actor, "keep")
    actor.ingest(10, -1)
    actor.policy_trial_until, actor.motor_wait_until = 0, 0
    if boundary == "changed":
        actor.manager.active.instance_id = 2
    elif boundary == "stale":
        actor.manager.active.stale = True
    elif boundary == "forced":
        actor.forced = True
    elif boundary == "pending":
        actor.verifier.waiting = lambda _: True
    elif boundary == "source_stale":
        feed(actor, "keep", issued=20, stale=True)
    elif boundary == "ttl":
        actor.manager.active.age_ticks = actor.manager.active.ttl_s * actor.hz
    actor.ingest(60 if boundary == "expired" else 20, -1)
    assert actor.pending_macro is None and len(actor.macro) == 0


def test_fresh_nonrecurring_macro_keeps_immediate_dispatch_during_legacy_hold(tmp_path, monkeypatch):
    actor, _ = setup(tmp_path, monkeypatch)
    ingestion(actor)
    actor.motor_wait_until = 200
    actor.cfg["teacher"]["motor"]["settle_wait_s"] = 20
    feed(actor, "raw")
    actor.ingest(10, -1)
    assert actor.pending_macro is None and len(actor.macro) == 2


@pytest.mark.parametrize("teacher_choice", [False, True])
def test_tick_defers_teacher_chance_and_keeps_distinct_episodes_mu_and_exposure(tmp_path, monkeypatch, teacher_choice):
    actor, game = setup(tmp_path, monkeypatch, costs=(0.02,) * 40)
    actor.replay = Replay(tmp_path / "loop", 1, 15, 67, 64)
    ingestion(actor)
    actor.cfg["teacher"]["motor"].update(student_practice=True, student_repeat_s=2, student_epoch_s=30, settle_wait_s=1)
    actor.eps_macro = lambda _: 0.5
    actor.rng = SimpleNamespace(random=lambda: 0.1 if teacher_choice else 0.9)
    actor.servo.act = lambda *_: (_ for _ in ()).throw(AssertionError("unexpected servo override"))
    actor.control_trial([dict(control="forward", value="hold", ms=1400)], 0, 1, False)
    actor.run(10, pace=False)
    feed(actor, "raw", issued=10)
    actor.run(25, pace=False)
    m = actor.replay.m
    assert m["motor_trial"][:14].all() and not m["motor_trial"][14:30].any()
    assert (m["a"][14:30] == actor.neutral).all() and m["override_mask"][14:30].all()
    assert m["motor_trial"][30:32].tolist() == [int(not teacher_choice)] * 2
    assert m["scripted_source"][30:32].tolist() == [SCRIPTED_SOURCE.index("macro" if teacher_choice else "none")] * 2
    assert (m["a"][30:32, 0] == (22 if teacher_choice else 14)).all()
    assert (m["mu_logprob"][30:32] == (0 if teacher_choice else -1)).all()
    assert bool(m["override_mask"][30:32].all()) is teacher_choice
    np.testing.assert_array_equal(m["a"][:34], m["a_exposure"][1:35])
    assert not m["lag"][:35].any() and not m["ambiguous"][:35].any() and game.proc.tick == 105
    attempts = np.zeros(1, TABLES["attempts"])
    attempts["instance"], attempts["text"] = 1, b"reach the visible doorway"
    source = SimpleNamespace(
        replay=actor.replay, rows=lambda name: attempts if name == "attempts" else np.zeros(0, TABLES["ledger"])
    )
    first, second = episode(source, 14, 10, -1), episode(source, 32, 10, -1)
    assert (first["start"], first["end"], second["start"], second["end"]) == (0, 14, 30, 32)
    assert actor.pending_macro is None


def test_reset_clears_pending_macro(tmp_path, monkeypatch):
    actor, _ = setup(tmp_path, monkeypatch)
    ingestion(actor)
    actor.pending_macro = (1, 300, [])
    actor.map.event = lambda *_: None
    actor.ledger = SimpleNamespace(reset=lambda *_: None)
    actor.manager.on_event, actor.tracker.clear_all = lambda *_: None, lambda: None
    actor.reset_event()
    assert actor.pending_macro is None and actor.practice_until == 0
