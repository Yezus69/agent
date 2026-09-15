import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from couch.configs import load
from couch.memory.replay import LEDGER_KIND, TABLES
from couch.runtime.teacher_loop import Narrative, TeacherLoop
from couch.teacher import prompts


def memory():
    narrative = Narrative()
    narrative.d["plan"] = [dict(text="Inspect the visible opening", success_type="teacher_verify")]
    narrative.d["plan_source"] = dict(
        kind="STRATEGY",
        query_t=100,
        result_t=150,
        sha256=hashlib.sha256(json.dumps(narrative.d["plan"], sort_keys=True).encode()).hexdigest(),
    )
    return narrative


@pytest.mark.parametrize(
    "case", ["valid", "expiry", "future", "hash", "kind", "reset", "life_lost", "earlier_reset", "future_reset"]
)
def test_advisory_plan_source_is_bound_to_output_age_and_episode(case):
    n = memory()
    events = np.zeros(0, TABLES["ledger"])
    t = 200
    if case == "expiry":
        t = 2550
    elif case == "future":
        n.d["plan_source"]["result_t"] = 201
    elif case == "hash":
        n.d["plan"][0]["text"] = "Changed plan"
    elif case == "kind":
        n.d["plan_source"]["kind"] = "LIVE"
    elif case in ("reset", "life_lost", "earlier_reset", "future_reset"):
        events = np.zeros(1, TABLES["ledger"])
        events["kind"] = LEDGER_KIND.index("life_lost" if case == "life_lost" else "reset")
        events["t"] = 99 if case == "earlier_reset" else 201 if case == "future_reset" else 180
    result = n.plan(t, 10, events)
    assert (result is not None) == (case in ("valid", "earlier_reset", "future_reset"))
    before = json.loads(json.dumps(n.d))
    rendered = json.loads(n.text(include_plan=False))
    assert "plan" not in rendered and "plan_source" not in rendered
    assert n.d == before


def test_clean_strategy_omits_beliefs_hazards_and_old_images():
    current = cv2.imencode(".jpg", np.zeros((24, 32, 3), np.uint8))[1].tobytes()
    plan = memory().plan(200, 10, np.zeros(0, TABLES["ledger"]))
    ctx = dict(
        clean_current=True,
        brief="Complete the objective",
        current=current,
        current_image_tokens=560,
        verified_done=["Historical criterion confirmed at t=90"],
        strategy_plan=plan,
        narrative="FANTASY_ENEMY_OLD",
        ledger_summary="UNCONFIRMED_COUNTERS",
        done=["UNCONFIRMED_GOAL"],
        thumbs=[(1, b"invalid old image")],
        failure_clips=[[b"invalid failure"]],
        avoid="OLD_AVOID",
    )
    parts = prompts.strategy(ctx)
    text = "\n".join(p["text"] for p in parts if p["type"] == "text")
    assert all(s not in text for s in ("FANTASY_ENEMY_OLD", "UNCONFIRMED_COUNTERS", "UNCONFIRMED_GOAL", "OLD_AVOID"))
    assert "Confirmed historical criteria, not the current scene" in text
    assert "Earlier model plan, advisory intentions only" in text and plan["source"]["sha256"] in text
    assert "use this image alone for present visible facts" in text
    assert sum(p["type"] == "image_url" for p in parts) == 1


def test_strategy_context_uses_only_exact_hard_confirmed_completion_records():
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.cfg = load("sm64")
    loop.tc, loop.hz, loop.brief = loop.cfg["teacher"], 10, "Complete objective"
    loop.tc["motor"] = dict(enabled=True, strategy_clean_current=True)
    loop.narrative = Narrative()
    events = np.zeros(3, TABLES["ledger"])
    events["kind"], events["instance"], events["schema_id"], events["t"] = (
        LEDGER_KIND.index("completion"),
        [1, 2, 3],
        1,
        900,
    )
    events["confirmation"], events["soft"] = [1, 1, 0], [0, 1, 0]
    tables = dict(ledger=events, attempts=np.zeros(0, TABLES["attempts"]))
    loop.source = SimpleNamespace(
        t=1000,
        active=lambda t: None,
        rows=lambda name: tables[name],
        node=lambda t: 1,
        landmarks=lambda *args: [],
        thumbs=lambda ids: [],
        jpeg=lambda t: b"current",
    )
    loop.done = lambda node: [dict(instance=i, schema_id=1, t=900, text="criterion" + str(i)) for i in (1, 2, 3)]
    loop.done_str = lambda rows: [r["text"] for r in rows]
    loop.ledger_str = lambda: "historical counters"
    ctx = loop.ctx(dict(kind="STRATEGY", payload=dict(motor_plan=True)))
    assert ctx["clean_current"] and ctx["verified_done"] == ["criterion1"]
    assert ctx["current"] == b"current" and ctx["strategy_plan"] is None
