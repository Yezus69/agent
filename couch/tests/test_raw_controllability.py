from collections import deque

import numpy as np

from couch.configs import load
from couch.memory.topomap import TopoMap
from couch.runtime.actor import Actor


def test_raw_ctrl_updates_before_arming_without_nocontrol():
    cfg = load("sm64")
    state = Actor.__new__(Actor)
    state.cfg, state.ctl = cfg, cfg["runtime"]["controllability"]
    state.pca, state.armed, state.sizes, state.neutral = True, False, np.array([3]), np.array([0])
    state.ctrl, state.n_low, state.nocontrol = 1.0, 0, 0
    state.motion = deque(maxlen=cfg["perception"]["nocontrol"]["window_ticks"])
    state.map = TopoMap(cfg["map"], 10)
    state.result = dict(motion=np.array([1.0]), idm=np.array([[20.0, -20.0, -20.0]]))
    for factor, action, ambiguous in [(-1, 1, False), (1, 1, False), (0, 0, False), (0, 1, True)]:
        state.f_star = factor
        state.controllability(np.array([action]), ambiguous)
        assert state.ctrl == 1 and not state.nocontrol and state.n_low == 0
    for _ in range(100):
        state.controllability(np.array([0]), False)
        state.controllability(np.array([1]), False)
    assert np.isclose(state.ctrl, 0.9**100) and not state.nocontrol and state.n_low == 0 and state.map.events == 0
    state.armed = True
    for _ in range(cfg["perception"]["nocontrol"]["ticks"] - 1):
        state.controllability(np.array([0]), False)
        state.controllability(np.array([1]), False)
        assert not state.nocontrol
    state.controllability(np.array([1]), False)
    assert state.nocontrol and state.map.events == 2
    state.armed = False
    state.result["idm"][0, 1] = 60
    before = state.ctrl
    state.controllability(np.array([1]), False)
    assert np.isclose(state.ctrl, 0.9 * before + 0.1) and not state.nocontrol and state.n_low == 0
