import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from couch.adapter.base import STICK, ActionSpec
from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.replay import TABLES
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.guards import apply, decode_macro
from couch.tests.test_guards import ctx, js


@pytest.mark.parametrize(
    "control,value",
    [("C_RIGHT", "half_right"), ("A", "forward"), ("stick_l", "tap"), ("forward", "half_right"), ("Z", "unknown")],
)
@pytest.mark.parametrize("nested", [False, True])
def test_unsupported_control_value_rejected_before_new_or_keep(control, value, nested):
    command = dict(control=control, value=value)
    macro = [dict(control="B", value="hold", ms=200, **{"with": [command]})] if nested else [dict(command, ms=200)]
    with pytest.raises(ValueError, match="unsupported macro value"):
        decode_macro(macro, SPEC, 10, isolated=True)
    for action in ("new", "keep"):
        contract, reason = apply(js(action=action, macro=macro), ctx(active_instance=1))
        assert contract is None and reason.startswith("requery: unsupported macro value")
        assert control in reason and value in reason


@pytest.mark.parametrize(
    "value,expected",
    [("press", [1, 0]), ("tap", [1, 0]), ("pull", [2, 2]), ("half", [1, 1]), ("hold", [2, 2]), ("release", [0, 0])],
)
def test_documented_button_and_trigger_aliases_preserve_values(value, expected):
    spec = ActionSpec([("keys", "tap_hold", 1), ("triggers", "tri", 1)], dict(keys=["Fire"], triggers=["Squeeze"]))
    for control, slot in [("Fire", 0), ("Squeeze", 1)]:
        actions, mask = decode_macro([dict(control=control, value=value, ms=200)], spec, 10)
        assert actions[:, slot].tolist() == expected
        assert mask[:, slot].all() and not mask[:, 1 - slot].any()


def test_adapter_factor_mapping_precedes_direction_alias():
    spec = ActionSpec([("movement", "grid", 25), ("keys", "tap_hold", 1)], dict(keys=["left"]))
    actions, mask = decode_macro([dict(control="left", value="hold", ms=200)], spec, 10)
    assert actions.tolist() == [[12, 2], [12, 2]]
    assert not mask[:, 0].any() and mask[:, 1].all()
    with pytest.raises(ValueError, match="unsupported macro value"):
        decode_macro([dict(control="left", value="half_right", ms=200)], spec, 10)


def test_grid_hold_and_direction_names_preserve_intended_actions():
    for control, value, cell in [
        ("stick_l", "hold", 12),
        ("stick_l", "half_right", STICK["half_right"]),
        ("half_right", "hold", STICK["half_right"]),
        ("half_right", "release", 12),
    ]:
        actions, mask = decode_macro([dict(control=control, value=value, ms=200)], SPEC, 10)
        assert actions[:, 0].tolist() == [cell, cell]
        assert mask[:, 0].all()


@pytest.mark.parametrize("motor", [False, True])
@pytest.mark.parametrize("action", ["new", "keep"])
def test_live_requeries_bad_pair_without_publishing_neutral_macro(monkeypatch, motor, action):
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.cfg = load("sm64")
    loop.tc = copy.deepcopy(loop.cfg["teacher"])
    loop.tc["motor"] = dict(enabled=motor)
    loop.tc["grounding"] = dict(enabled=False)
    loop.hz, loop.spec, loop.run_dir = 10, SPEC, Path(".")
    loop.source = SimpleNamespace(rows=lambda name: np.zeros(0, TABLES["ledger"]), active=lambda t: None)
    loop.root, loop.n = dict(verify_text="", elems=[]), dict(rejected=0, requeried=0)
    loop.verdicts, loop.queued = [], set()
    loop.self_status = {}
    monkeypatch.setattr("couch.runtime.teacher_loop.write_json", Mock())
    loop.narrative, loop.ground_labels, loop.push, loop.propose = Mock(), Mock(), Mock(), Mock()
    loop.tables = dict(clip_labels=Mock(), macros=Mock())
    loop.guard_ctx = lambda job, t: ctx(active_instance=1, tracked=False, motor=motor, tag=dict(instance=1, t=980))
    proposal = js(action=action, macro=[dict(control="C_RIGHT", value="half_right", ms=200)])
    proposal.update(progress="none", situation="Looking at the scene")
    original = copy.deepcopy(proposal)
    job = dict(tag=dict(t=980, instance=1), payload={})
    loop.live(proposal, job, 1000)
    assert proposal == original
    assert job["verdict"].startswith("requery: unsupported macro value")
    assert loop.n == dict(rejected=1, requeried=1)
    assert not loop.tables["macros"].append.called and not loop.propose.called
    request = loop.push.call_args.args[0]
    assert request["kind"] == "LIVE" and request["forced"] and request["payload"]["requery"]
    assert "half_right" in request["payload"]["reason"]
