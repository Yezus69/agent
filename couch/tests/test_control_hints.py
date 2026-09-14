from collections import deque
from types import SimpleNamespace

import numpy as np
import torch

from couch.adapter.base import ActionSpec, ControlHints
from couch.configs import load
from couch.learn.trainer import Trainer
from couch.memory.replay import Replay, fields
from couch.memory.topomap import TopoMap
from couch.runtime.actor import Actor, button_slots
from couch.runtime.probe import neutral
from couch.student.heads import IDM
from couch.student.model import entropy, logprob, sample


def test_camera_control_hints_and_measured_extensions():
    spec = ActionSpec([("stick_l", "grid", 25), ("stick_r", "grid", 25), ("btn", "tap_hold", 2)], {"btn": ["A", "CAM"]})
    state = SimpleNamespace(
        adapter=SimpleNamespace(action_spec=spec),
        neutral=neutral(spec),
        camera_names={"stick_r", "CAM"},
        measured_camera=set(),
    )
    cases = [
        ([12, 12, 0, 0], (False, False, False)),
        ([22, 12, 0, 0], (True, False, False)),
        ([12, 22, 0, 0], (False, True, True)),
        ([12, 12, 0, 1], (False, True, True)),
        ([22, 12, 0, 1], (True, True, False)),
        ([12, 12, 1, 1], (False, True, False)),
    ]
    for action, expected in cases:
        assert Actor.control_class(state, np.array(action)) == expected
    state.measured_camera.add((0, 14))
    assert Actor.control_class(state, np.array([14, 12, 0, 0])) == (False, True, True)
    assert Actor.control_class(state, np.array([22, 12, 0, 0])) == (True, False, False)
    state.camera_names.add("half_back")
    assert Actor.control_class(state, np.array([7, 12, 0, 0])) == (False, True, True)


def test_nocontrol_requires_feature_ratio():
    cfg = load("sm64")
    state = Actor.__new__(Actor)
    state.cfg, state.ctl, state.f_star = cfg, cfg["runtime"]["controllability"], 0
    state.pca, state.armed, state.sizes, state.neutral = True, True, np.array([3]), np.array([0])
    state.ctrl, state.n_low, state.nocontrol = 0.0, 0, 0
    state.motion = deque(maxlen=cfg["perception"]["nocontrol"]["window_ticks"])
    state.map = TopoMap(cfg["map"], 10)
    state.result = dict(motion=np.array([1.0]), idm=np.array([[20.0, -20.0, -20.0]]))
    for _ in range(100):
        state.result["motion"][0] = 1
        state.controllability(np.array([0]), False)
        state.result["motion"][0] = 3
        state.controllability(np.array([1]), False)
    assert state.feature_ratio == 3 and not state.nocontrol and state.n_low == 0 and state.map.events == 0
    for _ in range(100):
        state.result["motion"][0] = 1
        state.controllability(np.array([0]), False)
        state.controllability(np.array([1]), False)
    assert state.nocontrol and state.feature_ratio == 1 and state.map.events == 2
    before = state.ctrl, state.n_low, list(state.motion)
    state.result["motion"][0] = 100
    state.controllability(np.array([1]), True)
    assert (state.ctrl, state.n_low, list(state.motion)) == before
    state.armed = False
    state.controllability(np.array([1]), False)
    assert not state.nocontrol and state.n_low == 0


def test_idm_heldout_count_and_arm_disarm_hysteresis(tmp_path):
    torch.set_num_threads(1)
    cfg, spec = load("sm64"), ActionSpec([("btn", "tap_hold", 1)], {"btn": ["ACT"]})
    replay = Replay(tmp_path, 4, 1, 3, 1024)
    row = {k: np.zeros(s, dt) for k, (dt, s) in fields(4, 1, 3).items()}
    for t in range(1001):
        replay.append(**(row | dict(t=t, a=[2], a_exposure=[1])))
    idm = IDM(spec.factors, 2, 2, 16)
    with torch.no_grad():
        for p in idm.parameters():
            p.zero_()
        idm.net[-1].bias[1] = 1
    trainer = Trainer.__new__(Trainer)
    trainer.cfg, trainer.replay, trainer.device = cfg, replay, torch.device("cpu")
    trainer.student = SimpleNamespace(sizes=[3], neutral=[0], idm=idm)
    trainer.rng, trainer.idm_eval_t = np.random.default_rng(0), -1
    trainer.f_star, trainer.f_star_t, trainer.idm_armed, trainer.idm_chance = -1, 0, False, np.array([1 / 3])
    replay.n = 501
    trainer.evaluate_idm(force=True)
    assert trainer.idm_count.tolist() == [100] and trainer.f_star == -1 and not trainer.idm_armed
    replay.n = 1001
    trainer.evaluate_idm(force=True)
    assert trainer.idm_count.tolist() == [200] and trainer.f_star == 0 and trainer.idm_armed
    held = np.arange(5, 1001, 5)
    replay.m["a_exposure"][held[:80]] = 2
    trainer.evaluate_idm(force=True)
    assert np.isclose(trainer.idm_acc[0], 0.6) and trainer.idm_armed
    trainer.idm_armed = False
    trainer.evaluate_idm(force=True)
    assert not trainer.idm_armed
    replay.m["a_exposure"][held] = 1
    trainer.evaluate_idm(force=True)
    assert trainer.idm_armed
    replay.m["a_exposure"][held[:120]] = 2
    trainer.evaluate_idm(force=True)
    assert np.isclose(trainer.idm_acc[0], 0.4) and not trainer.idm_armed


def test_pause_controls_masked():
    spec = ActionSpec([("stick_l", "grid", 25), ("btn", "tap_hold", 2)], {"btn": ["JUMP", "MENU"]})
    hints = ControlHints(pause_controls=["MENU"])
    pause = torch.zeros(64, 3, dtype=torch.bool)
    pause[:, [button_slots(spec)[name] for name in hints.pause_controls]] = True
    logits = [torch.zeros(64, n, requires_grad=True) for n in (25, 3)]
    logits.append(torch.tensor([[-20.0, 20.0, -20.0]]).repeat(64, 1).requires_grad_())
    generator = torch.Generator().manual_seed(0)
    assert sample(logits, generator=generator)[:, 2].count_nonzero() > 60
    action = sample(logits, generator=generator, pause_mask=pause)
    lp, ent = logprob(logits, action, pause_mask=pause), entropy(logits, pause_mask=pause)
    assert not action[:, 2].any() and not lp[:, 2].any() and not ent[:, 2].any()
    assert (lp[:, :2] < 0).all() and (ent[:, :2] > 0).all()
    (lp.sum() + ent.sum()).backward()
    assert not logits[2].grad.any() and logits[0].grad.abs().sum() > 0
