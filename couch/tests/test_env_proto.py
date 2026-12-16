from __future__ import annotations

import numpy as np
import pytest

from couch.adapter.env_proto import DomainEnv, EnvSpec, make_env, run_realtime_episode


class _DummyEnv(DomainEnv):
    def __init__(self, max_ticks: int = 8) -> None:
        self.spec = EnvSpec(
            name="dummy",
            cont_dim=2,
            btn_dim=3,
            action_labels=("sx", "sy", "A", "B", "Z"),
            brief="dummy brief",
            max_ticks=max_ticks,
            hz=20.0,
        )
        self._t = 0

    def reset(self, seed: int) -> np.ndarray:
        self._t = 0
        return np.full((16, 16, 3), seed % 255, dtype=np.uint8)

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        self._t += 1
        frame = np.full((16, 16, 3), (self._t * 17) % 255, dtype=np.uint8)
        return frame, self._t >= self.spec.max_ticks, {"t": self._t}

    def close(self) -> None:
        pass


def test_make_env_rejects_retired_toy_domains():
    for toy in ("arm3d", "panda_dyn", "unknown"):
        with pytest.raises(ValueError):
            make_env(toy)


def test_run_realtime_episode_contract():
    env = _DummyEnv(max_ticks=6)
    res = run_realtime_episode(
        env,
        lambda frame: (np.array([0.25, -0.5], dtype=np.float32), np.array([1, 0, 1], dtype=np.uint8)),
        seed=7,
        max_ticks=6,
        hz=50.0,
    )
    assert res["total_ticks"] == 6
    assert res["frames"].shape == (7, 16, 16, 3)
    assert len(res["actions"]) == 6
    assert len(res["eval_info"]) == 6
    assert res["frame_to_action_ms"]["median"] >= 0.0
