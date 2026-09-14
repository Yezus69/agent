import json
from types import SimpleNamespace

import numpy as np
import pytest

from couch.adapter.base import STICK
from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.replay import Table
from couch.runtime.actor import Actor, button_slots
from couch.teacher.guards import SOURCE
from couch.tests.test_teacher_loop import DOOR_JS, KEEP, STATS, build


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("table", ["contracts", "macros"])
def test_teacher_macro_guard_uses_observed_tracking_for_new_and_keep(tmp_path, tracked, table):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.client.mgr.att.append(instance=1, source=SOURCE.index("self"), t_start=100, t_end=-1)
    stats = dict(STATS, t=source.t, active_instance=1, target_tracked=tracked)
    (tmp_path / "actor_stats.json").write_text(json.dumps(stats))
    reply = DOOR_JS if table == "contracts" else KEEP | {k: DOOR_JS[k] for k in ("macro", "targets")}
    job = dict(kind="LIVE", payload={})
    loop.ctx(job)
    assert loop.guard_ctx(job, source.t)["tracked"] == tracked
    loop.live(reply, job, source.t)
    row = loop.tables[table].rows[-1]
    assert job["verdict"] == ("new" if table == "contracts" else "keep")
    assert row["tgt_valid"][0]
    assert json.loads(row["macro"].decode() or "[]") == ([] if tracked else DOOR_JS["macro"])


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("consumed", [0, 3])
def test_actor_rebox_presence_does_not_replace_observed_macro_tracking(tmp_path, tracked, consumed):
    actor, reboxed = Actor.__new__(Actor), []
    actor.cfg = load("sm64")
    actor.motor = False
    actor.forced, actor.v_dis, actor.result = False, 0, dict(tgt_mask=np.ones(6), tfeats=np.zeros((6, 8)))
    actor.result["tfeats"][0, 3] = not tracked
    active = SimpleNamespace(instance_id=1, stale=False, targets=[], hazards=[], age_ticks=0, ttl_s=60)
    actor.manager = SimpleNamespace(
        active=active, kept=None, proposals=lambda *args: False, autonomy=lambda *args: None
    )
    actor.verifier = SimpleNamespace(
        root_verify=lambda *args: [], damage_labels=lambda *args: [], claims=lambda *args: None, waiting=lambda t: False
    )
    actor.json_file = lambda name: None
    actor.rebox = lambda *args: reboxed.append(args)
    actor.adapter, actor.hz = SimpleNamespace(action_spec=SPEC), 10
    actor.buttons = button_slots(SPEC)
    actor.macro, actor.macro_i, actor.eps_macro = [], 0, lambda t: 1.0
    actor.policy_trial_until, actor.motor_wait_until = 0, 0
    actor.rng = np.random.default_rng(0)
    table = Table.open(tmp_path, "macros", "w")
    table.append(
        instance=1,
        t=30,
        sent_frame_t=20,
        macro=json.dumps(DOOR_JS["macro"]).encode(),
        boxes=[DOOR_JS["targets"][0]["box_2d"]] * 6,
        tgt_valid=[1, 0, 0, 0, 0, 0],
    )
    actor.rd = {
        name: SimpleNamespace(new=lambda: [], rows=[])
        for name in ("verify_labels", "hud_labels", "contracts", "clip_labels")
    }
    actor.rd["macros"] = SimpleNamespace(new=lambda: table.rows)
    actor.ingest(30, -1)
    assert len(reboxed) == 1 and active.targets[0]["valid"]
    assert len(actor.macro) == (0 if tracked else 10)
    if not tracked:
        assert (actor.macro[:, 0] == STICK["forward"]).all()
        assert actor.macro_mask[:, 0].all() and not actor.macro_mask[:, 1:].any()
        actor.macro_i = consumed
        assert actor.macro_active()
        actor.result["tfeats"][0, 3] = 0
        assert not actor.macro_active() and actor.macro_i == len(actor.macro)
        actor.result["tfeats"][0, 3] = 1
        assert not actor.macro_active()


@pytest.mark.parametrize("kind", ["stick", "mixed", "button"])
@pytest.mark.parametrize("consumed", [0, 3])
def test_new_contract_macro_uses_current_tracking_after_replay(kind, consumed):
    actor = Actor.__new__(Actor)
    actor.cfg = load("sm64")
    actor.motor = False
    actor.adapter, actor.hz, actor.buttons = SimpleNamespace(action_spec=SPEC), 10, button_slots(SPEC)
    actor.result = dict(tgt_mask=np.ones(6), tfeats=np.zeros((6, 8)))
    actor.result["tfeats"][0, 3] = 1
    actor.effects = SimpleNamespace(reset=lambda: None, rebase=lambda: None)
    actor.tracker = SimpleNamespace(
        clear_all=lambda: None,
        set=lambda *args: None,
        templates=[SimpleNamespace(numpy=lambda: np.zeros(128))],
    )
    actor.servo, actor.verifier = SimpleNamespace(reset=lambda t: None), SimpleNamespace(start=lambda *args: None)
    actor.f_window = lambda: None
    macro = [dict(control="stick_l", value="forward", ms=1000)] if kind != "button" else []
    if kind != "stick":
        macro += [dict(control="A", value="tap", ms=1000)]
    target = dict(valid=True, tgt_feat=np.ones(128), cx=0.5, cy=0.5)
    inst = SimpleNamespace(targets=[target], hazards=[], proposal_id=-1, kind="teacher", macro=macro, macro_run=True)
    actor.on_commit(inst, 30, 0)
    actor.macro_i = consumed
    original, mask = actor.macro.copy(), actor.macro_mask.copy()
    assert actor.macro_active()
    actor.result = dict(tgt_mask=np.ones(6), tfeats=np.zeros((6, 8)))
    assert actor.macro_active() == (kind != "stick")
    assert actor.macro_i == (consumed if kind != "stick" else len(actor.macro))
    assert np.array_equal(actor.macro, original) and np.array_equal(actor.macro_mask, mask)
