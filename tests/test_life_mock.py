"""End to end on the mock gym, pixels only: a life that babbles, maps, navigates, finds the door and the star.

The agent in this test never reads the mock's coordinates, level id or star count; the scoreboard does,
as ground truth for the assertions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.arbiter import Intent  # noqa: E402
from agent.life import Life, LifeConfig  # noqa: E402
from agent.mock_env import MockFleet  # noqa: E402


def _device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):
        if "4090" in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


DEV = _device()


class PixelEyes:
    """A cheap stand-in for the frozen eyes on the mock: a colour thumbnail, unit norm."""
    GH, GW = 18, 32

    def __init__(self) -> None:
        self.dim = self.GH * self.GW * 3

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        N, H, W, _ = frames.shape
        fh, fw = H // self.GH, W // self.GW
        g = frames[:, :self.GH * fh, :self.GW * fw].astype(np.float32).reshape(N, self.GH, fh, self.GW, fw, 3).mean(axis=(2, 4)).reshape(N, -1)
        g = g - g.mean(axis=1, keepdims=True)
        return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def test_life_on_mock_maps_navigates_and_finds_events(tmp_path):
    N = 4
    fleet = MockFleet(N, seed=0)
    cfg = LifeConfig(ring_steps=6000, window_len=32, reservoir_windows=200, valued_windows=50,
                     learner_warmup_steps=600, status_every_s=20.0, checkpoint_every_s=1e9,
                     arbiter={"discovery_steps": 800, "explore_steps": (30, 60)},
                     gcsl={"batch": 24, "T": 8, "k_min": 4, "k_max": 24, "updates_per_s": 30.0})
    logs = []
    life = Life(fleet, PixelEyes(), tmp_path / "life", DEV, cfg=cfg, log=lambda m: logs.append(m), seed=0)
    life.atlas.threshold = 0.93          # near-identical mock frames need a tighter place size
    rep = life.run(max_minutes=30.0, max_steps=4000)
    print(json.dumps(rep, indent=1, default=str)[:2500])
    print("\n".join(logs[-12:]))
    a = rep["atlas"]
    assert 15 < a["nodes"] < 1500, a
    assert a["edges"] >= a["nodes"]
    arb = rep["arbiter"]
    assert arb["legs"]["started"] >= 5, arb
    assert arb["pilot"] > 0 and arb["babble"] > 0
    assert rep["learner"].get("updates", 0) > 20, rep["learner"]
    # the scoreboard (privileged, test-only) saw the door crossed by babble or the pilot; a cut event was recorded
    sb = rep["scoreboard"]
    assert any(v["name"] == "castle_inside" for v in sb["levels"].values()), sb
    assert rep["events"]["cuts"] >= 1
    # entering the inside is a new-scene event: it became an objective and a valued window
    assert rep["replay"]["valued_windows"] >= 1, rep["replay"]
    assert len(arb["objectives"]) >= 1
    assert life.replay.summary()["reservoir_nodes"] >= 5
    # the atlas and pilot persist
    assert (tmp_path / "life" / "atlas" / "atlas.npz").exists()
    assert (tmp_path / "life" / "pilot.pt").exists()
