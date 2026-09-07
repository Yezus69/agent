"""End to end on the mock gym, pixels only: a life that looks, walks, judges its crossings, enters the room, finds the
star and trains the pilot from what it did.

The agent never reads the mock's coordinates, level id or star count; the scoreboard does, as ground truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.life import Life, LifeConfig  # noqa: E402
from agent.mock_env import MockFleet, MockMind  # noqa: E402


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


def test_life_on_mock_enters_the_room_finds_the_star_and_learns(tmp_path):
    N = 2
    fleet = MockFleet(N, seed=0)
    cfg = LifeConfig(ring_steps=4000, window_len=32, reservoir_windows=100, valued_windows=20,
                     learner_warmup_steps=300, status_every_s=10.0, checkpoint_every_s=1e9,
                     hindsight={"batch": 16, "T": 8, "updates_per_s": 40.0}, critic={"updates_per_s": 10.0},
                     events={"warmup": 60})           # the interface is known after a minute of a short life
    logs = []
    mind = MockMind(log=lambda m: logs.append(m))
    life = Life(fleet, PixelEyes(), tmp_path / "life", DEV, mind=mind, cfg=cfg, log=lambda m: logs.append(m), seed=0)
    rep = life.run(max_minutes=20.0, max_steps=1500)
    print(json.dumps(rep, indent=1, default=str)[:2500])
    print("\n".join(logs[-12:]))
    nav = rep["navigator"]
    assert nav["looks"] >= 20 and nav["goals"] >= 10 and nav["arrived"] >= 2, nav
    assert nav["servo"]["ready"]
    assert rep["learner"].get("updates", 0) > 20, rep["learner"]
    assert rep["learner"]["goal_rows"] > 0.5                                   # most rows had a usable hindsight goal
    sb = rep["scoreboard"]                                                     # privileged, test-only
    assert any(v["name"] == "castle_inside" for v in sb["levels"].values()), sb
    assert sb["stars"] >= 1, sb
    # the crossing was judged and became valued training data; deaths were judged setbacks; the star's mark on the
    # interface was judged once it lasted, credited as a gain (never pinned) and written where it happened
    assert rep["events"]["progress"] >= 1 and rep["replay"]["valued_windows"] >= 1, rep["events"]
    assert rep["events"]["setbacks"] >= 1
    assert rep["events"]["hud"] >= 1 and rep["events"]["gains"] >= 1, rep["events"]
    assert any(k.startswith("hud:") for k in mind.judgements) and not any("counter" in k for k in rep["replay"]["valued_keys"])
    gains = life.replay.event[(life.replay.event > 0) & (life.replay.event < 1.0)]
    assert len(gains) >= 1 and gains.max() <= 0.25 and life.replay.event.max() == 1.0   # a gain, and the crossing
    assert rep["critic"].get("updates", 0) > 20, rep["critic"]
    assert mind.plans >= 1 and mind.notebook.brief()["goal"]
    out = tmp_path / "life"
    assert (out / "pilot.pt").exists() and (out / "visible" / "navigator.json").exists()
    assert (out / "visible" / "goals.jsonl").exists() and (out / "visible" / "experience" / "episodes.json").exists()
    assert (out / "run_provenance.json").exists()
