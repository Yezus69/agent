from __future__ import annotations

import time
import numpy as np

from couch.adapter.env_proto import DomainFleet, make_env
from couch.adapter.panda_dyn import PandaDynRealtimeEnv


def test_panda_dyn_env_and_fleet_shapes_and_determinism():
    with make_env("panda_dyn", max_ticks=20) as env:
        assert env.spec.cont_dim == 8
        assert env.spec.btn_dim == 0
        f0 = env.reset(42)
        assert f0.shape == (240, 320, 3) and f0.dtype == np.uint8
        f1, done, info = env.step(np.zeros(8, dtype=np.float32), np.zeros(0, dtype=np.uint8))
        assert f1.shape == (240, 320, 3) and not done
        assert "red_in_bin" in info and "blue_in_bin" in info

        # Deterministic reset
        f0_b = env.reset(42)
        assert np.array_equal(f0, f0_b)

    with DomainFleet("panda_dyn", 2, max_ticks=15) as fleet:
        obs = fleet.reset([10, 11])
        assert obs.shape == (2, 240, 320, 3)
        nxt, dones, infos = fleet.step(np.zeros((2, 8), dtype=np.float32), np.zeros((2, 0), dtype=np.uint8))
        assert nxt.shape == (2, 240, 320, 3) and len(infos) == 2 and not dones.any()


def test_panda_dyn_realtime_never_pauses_physics():
    with PandaDynRealtimeEnv(max_ticks=40, hz=10.0) as rt:
        f0 = rt.reset(7)
        assert f0.shape == (240, 320, 3)
        time.sleep(0.55)
        with rt._lock:
            advanced = rt._sim_ticks
        assert advanced >= 4, f"Expected real-time physics to advance during sleep, got {advanced}"
