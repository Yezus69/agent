import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from couch.configs import load
from couch.memory.replay import TABLES
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.client import Reply
from couch.teacher.grounding import absent_target

JPEG = cv2.imencode(".jpg", np.zeros((8, 12, 3), np.uint8))[1].tobytes()


def reply(obj=None, **kwargs):
    return Reply(
        **(
            dict(
                text=json.dumps(obj),
                obj=obj,
                ok=True,
                finish="stop",
                prompt_tokens=11,
                completion_tokens=7,
                seconds=0.01,
                aborted=False,
            )
            | kwargs
        )
    )


def loop_fixture():
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.cfg = load("sm64")
    loop.tc, loop.hz = loop.cfg["teacher"], 10
    loop.tc["motor"] = dict(enabled=False)
    loop.tc["grounding"] = dict(enabled=False)
    loop.source = SimpleNamespace(t=42)
    loop.push = Mock()
    return loop, dict(kind="LIVE", payload={}, tag=dict(t=42, instance=1), t_query=42)


def ground_record():
    return dict(
        kind="GROUND",
        label="painted doorway",
        source_sha256=hashlib.sha256(JPEG).hexdigest(),
        reply=asdict(reply(dict(visible=False, description="Not visible", box_2d=None))),
    )


@pytest.mark.parametrize("fault", ["none", "wrong_sha", "aborted", "invalid", "visible", "label", "failed"])
def test_absence_requires_valid_explicit_exact_source_named_target(fault):
    r = ground_record()
    if fault == "wrong_sha":
        r["source_sha256"] = "wrong"
    elif fault == "aborted":
        r["reply"]["aborted"] = True
    elif fault == "invalid":
        r["reply"]["obj"].pop("description")
    elif fault == "visible":
        r["reply"]["obj"]["visible"] = True
    elif fault == "label":
        r["label"] = "A1"
    elif fault == "failed":
        r["reply"]["ok"] = False
    assert absent_target([r], JPEG) == ("painted doorway" if fault == "none" else None)


@pytest.mark.parametrize("mode", ["interact", "keep_interact", "navigate", "keep_navigate", "wrong_source", "disabled"])
def test_interaction_rejected_before_goal_and_macro_but_search_can_continue(mode):
    loop, job = loop_fixture()
    loop.tc["motor"]["enabled"] = False
    loop.tc["grounding"]["enabled"] = mode != "disabled"
    loop.source.rows = lambda name: np.zeros(0, TABLES["ledger"])
    loop.source.jpeg = lambda tick: JPEG
    loop.n = dict(rejected=0, requeried=0)
    loop.verdicts = []
    loop.ground_labels = Mock()
    loop.root = dict(verify_text="", elems=[])
    loop.tc["live_progress_label_weight"] = 0
    loop.narrative = Mock()
    loop.tables = dict(clip_labels=Mock())
    loop.run_dir = Path(".")
    loop.source.active = lambda t: None
    loop.guard_ctx = Mock(side_effect=RuntimeError("reached normal guard"))
    job["grounding"] = [ground_record()]
    if mode == "wrong_source":
        job["grounding"][0]["source_sha256"] = "wrong"
    type = "navigate" if "navigate" in mode else "interact"
    contract = dict(action="new", type=type, success=dict(type="teacher_verify"))
    if mode.startswith("keep"):
        job["active_contract"] = copy.deepcopy(contract)
        contract = dict(action="keep")
    js = dict(progress="none", situation="A view", contract=contract, macro=[dict(control="A", value="tap", ms=200)])
    if mode in ("interact", "keep_interact"):
        loop.live(js, job, 45)
        assert job["verdict"] == "interaction target absent"
        assert loop.push.call_count == 1 and loop.ground_labels.call_count == 1
        assert not loop.guard_ctx.called and loop.n == dict(rejected=1, requeried=1)
        assert "inspect or search" in loop.push.call_args.args[0]["payload"]["reason"]
    else:
        with pytest.raises(RuntimeError, match="reached normal guard"):
            loop.live(js, job, 45)
        assert not loop.push.called


def test_aborted_menu_check_never_starts_follow_on_grounding():
    from couch.teacher.grounding import refine

    calls = []

    def chat(messages, kind):
        calls.append(kind)
        return reply(dict(visible=False, text=None), ok=False, aborted=True)

    js = dict(
        contract=dict(action="new", type="menu", success=dict(type="menu_cleared")),
        targets=[dict(label="doorway")],
        macro=[dict(control="A", value="tap", ms=200)],
    )
    result, records = refine(SimpleNamespace(chat=chat), js, JPEG, dict(menu_check=True))
    assert calls == ["MENU_VISIBLE"] and len(records) == 1
    assert records[0]["reply"]["aborted"] and result["macro"] is None
