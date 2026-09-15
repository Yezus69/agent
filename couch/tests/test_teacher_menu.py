import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.guards import SUCCESS, TYPE
from couch.tests.test_teacher_loop import build


class ContinueLive(Exception):
    pass


def loop_and_job(accepted=False, absent=True):
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.tc = dict(live={}, grounding=dict(enabled=True, menu_check=True))
    loop.source = SimpleNamespace(
        jpeg=lambda _: b"source", rows=lambda _: np.empty(0, dtype=[("kind", "u1"), ("t", "i8")])
    )
    loop.verdicts, loop.n = [], dict(rejected=0, requeried=0)
    loop.push, loop.narrative, loop.schemas = Mock(), Mock(), Mock()
    loop.ground_labels = Mock(side_effect=ContinueLive)
    record = dict(
        kind="MENU_VISIBLE",
        accepted=accepted,
        explicit_absence=absent,
        source_sha256=hashlib.sha256(b"source").hexdigest(),
    )
    job = dict(tag=dict(t=10, instance=2), payload={}, grounding=[record])
    js = dict(
        contract=dict(action="new", type="menu", success=dict(type="menu_cleared")),
        macro=[dict(control="A", value="tap", ms=100)],
        narrative_delta=dict(beliefs="The pause menu is open"),
    )
    return loop, job, js


@pytest.mark.parametrize("fault", ["absent", "unknown", "missing", "wrong_source"])
@pytest.mark.parametrize("keep", [False, True])
def test_menu_gate_blocks_all_live_mutations_without_verified_source_panel(fault, keep):
    loop, job, js = loop_and_job(absent=fault == "absent")
    if keep:
        job["active_contract"] = js["contract"].copy()
        js["contract"] = dict(action="keep")
    if fault == "missing":
        job["grounding"] = []
    elif fault == "wrong_source":
        job["grounding"][0]["source_sha256"] = "0" * 64
    loop.live(js, job, 20)
    assert job["verdict"] == ("menu absent" if fault == "absent" else "menu unverified")
    assert loop.n == dict(rejected=1, requeried=1)
    loop.ground_labels.assert_not_called()
    assert not loop.narrative.mock_calls and not loop.schemas.mock_calls
    retry = loop.push.call_args.args[0]
    assert retry["kind"] == "LIVE" and retry["forced"] and retry["payload"]["requery"]
    assert "current-frame" in retry["payload"]["reason"]
    loop.live(js, {**job, "payload": retry["payload"]}, 21)
    assert loop.n == dict(rejected=2, requeried=2)


@pytest.mark.parametrize("mode", ["verified", "disabled", "default", "world"])
def test_menu_gate_allows_verified_panel_and_preserves_default_path(mode):
    loop, job, js = loop_and_job(accepted=mode == "verified", absent=False)
    if mode == "disabled":
        loop.tc["grounding"]["menu_check"] = False
    elif mode == "default":
        loop.tc.pop("grounding")
    elif mode == "world":
        js["contract"] = dict(action="new", type="navigate", success=dict(type="place_transition"))
        job["grounding"] = []
    with pytest.raises(ContinueLive):
        loop.live(js, job, 20)
    loop.push.assert_not_called()
    assert loop.n == dict(rejected=0, requeried=0)


def test_menu_keep_uses_dispatch_active_contract_before_async_changes(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    attempts = loop.client.mgr.att
    attempts.append(
        instance=2,
        t_start=1800,
        t_end=-1,
        type=TYPE.index("menu"),
        success=SUCCESS.index("menu_cleared"),
    )
    job = dict(kind="LIVE", payload={})
    context = loop.ctx(job)
    attempts.rows["type"][0] = TYPE.index("navigate")
    attempts.rows["success"][0] = SUCCESS.index("place_transition")
    assert context["active_contract"] == job["active_contract"] == dict(type="menu", success=dict(type="menu_cleared"))
