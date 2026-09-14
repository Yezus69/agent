from types import SimpleNamespace

import numpy as np
import pytest

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.replay import SCRIPTED_SOURCE, TABLES, Replay
from couch.runtime.actor import Actor
from couch.runtime.probe import neutral
from couch.teacher import motor
from couch.tests.test_bc_segments import bc_gradients


def actor():
    a = Actor.__new__(Actor)
    a.cfg, a.hz, a.motor, a.policy = load("sm64"), 10, True, "student"
    a.cfg["teacher"]["motor"] = dict(student_practice=True, settle_wait_s=2)
    a.cfg["teacher"]["eps_macro"].update(start=0.5, end=0.5)
    a.adapter, a.rng = SimpleNamespace(action_spec=SPEC), np.random.default_rng(0)
    a.macro, a.macro_mask, a.macro_i = np.zeros((0, 15), np.int16), np.zeros((0, 15), bool), 0
    a.motor_wait_until = 999
    return a


def test_student_trial_uses_proposed_duration_and_stops_at_goal_boundary():
    a = actor()
    macro = [dict(control="stick_l", value="forward", ms=200)]
    a.control_trial(macro, 10, 4, False)
    assert a.macro_i == len(a.macro) == 0
    assert a.policy_trial_start == 10 and a.policy_trial_until == 12 and a.motor_wait_until == 0
    goal = SimpleNamespace(instance_id=4)
    assert a.policy_trial(10, goal) and a.policy_trial(11, goal)
    assert not a.policy_trial(12, goal) and a.motor_wait_until == 32
    a.control_trial(macro, 20, 4, False)
    assert not a.policy_trial(20, SimpleNamespace(instance_id=5))


def test_teacher_and_frozen_choices_do_not_start_student_trials():
    a = actor()
    macro = [dict(control="stick_l", value="forward", ms=200)]
    a.control_trial(macro, 10, 4, True)
    assert len(a.macro) == 2 and a.policy_trial_until == 0
    a.cfg["teacher"]["eps_macro"].update(start=0, end=0)
    a.control_trial(macro, 20, 4, False)
    assert a.policy_trial_until == 0 and len(a.macro) == 0
    a.cfg["teacher"]["eps_macro"].update(start=0.5, end=0.5)
    a.control_trial(macro, 30, 4, False)
    assert not a.policy_trial(30, SimpleNamespace(instance_id=4, stale=True))


def source(length=2):
    n = 30
    actions = np.tile(neutral(SPEC), (n, 1))
    m = {
        k: np.zeros(n, np.uint8) for k in ("scripted_source", "motor_trial", "ambiguous", "lag", "nocontrol", "pre_pca")
    }
    m.update(
        a=actions,
        a_exposure=actions.copy(),
        goal_instance_id=np.ones(n, int),
        override_mask=np.zeros_like(actions, bool),
    )
    m["motor_trial"][5 : 5 + length] = 1
    m["scripted_source"][5 + length] = SCRIPTED_SOURCE.index("injected")
    attempts = np.zeros(1, np.dtype(TABLES["attempts"]))
    attempts["instance"], attempts["text"] = 1, b"activate the visible control"
    tables = dict(attempts=attempts, ledger=np.zeros(0, np.dtype(TABLES["ledger"])))
    return SimpleNamespace(replay=SimpleNamespace(m=m), rows=lambda key: tables[key])


@pytest.mark.parametrize("length", [1, 2, 10])
def test_student_episode_requires_explicit_marked_unoverridden_trial(length):
    s = source(length)
    sample = motor.episode(s, 20, 10, -1)
    assert (sample["start"], sample["end"]) == (5, 5 + length)
    s.replay.m["motor_trial"][:] = 0
    assert motor.episode(s, 20, 10, -1) is None
    s.replay.m["motor_trial"][5 : 5 + length] = 1
    s.replay.m["override_mask"][5, 0] = True
    assert motor.episode(s, 20, 10, -1) is None or motor.episode(s, 20, 10, -1)["start"] > 5


def test_student_positive_bc_owns_unpaused_factors_only():
    args = dict(instance=[1] * 8, phi=[0.1] * 8, override=[0] * 8, sources=[0] * 8)
    assert bc_gradients(**args, motor=(2, 3, 4)) == [2, 3, 4]
    assert bc_gradients(**args, motor=()) == []
    assert bc_gradients(**args, motor=(2, 3, 4), motor_held=(2, 3, 4)) == []
    assert bc_gradients(**args, motor=(2, 3, 4), pause=[0, 0, 0, 1, 0, 0, 0, 0]) == [2, 4]


def test_old_replay_has_no_implicit_student_trial(tmp_path):
    replay = Replay(tmp_path, 12, 15, 67, 64)
    assert "motor_trial" in replay.m
    replay.m["motor_trial"]._mmap.close()
    del replay.m["motor_trial"]
    (tmp_path / "motor_trial.bin").unlink()
    prior = Replay.open(tmp_path)
    assert "motor_trial" not in prior.m


def test_goal_commit_starts_two_tick_policy_trial_on_next_tick():
    a = actor()
    a.tracker = SimpleNamespace(clear_all=lambda: None)
    a.servo = SimpleNamespace(reset=lambda _: None)
    a.verifier, a.f_window = SimpleNamespace(start=lambda *args: None), lambda: None
    inst = SimpleNamespace(
        targets=[],
        hazards=[],
        proposal_id=-1,
        kind="teacher",
        instance_id=4,
        macro=[dict(control="forward", value="hold", ms=200)],
        macro_run=False,
        stale=False,
    )
    a.on_commit(inst, 10, 0)
    assert a.policy_trial_start == 11 and a.policy_trial_until == 13
    assert not a.policy_trial(10, inst)
    assert a.policy_trial(11, inst) and a.policy_trial(12, inst)
    assert not a.policy_trial(13, inst)
    inst.stale = True
    a.on_commit(inst, 20, 0)
    assert a.policy_trial_until == 0 and len(a.macro) == 0
