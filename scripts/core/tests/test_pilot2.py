"""Golden test — pilot2.py screen-goal plumbing (the consumer-first
rule: this passes BEFORE any live data run generates real pursuits).

Synthetic world: the correct chunk at each decision is a deterministic
function of the goal's screen COLUMN (L->3, C->2, R->1 — the servo
mapping), features are irrelevant noise. The trainer must reach high
held accuracy with TRUE goals and stay near chance with SHUFFLED goals
(capacity control). Run:
.venv/Scripts/python.exe scripts/core/tests/test_pilot2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot2 import train_pilot2  # noqa: E402

COL_CHUNK = {0: 3, 1: 2, 2: 1}
DEVICE = "cuda:0" if torch.cuda.is_available() and \
    "4090" in torch.cuda.get_device_name(0) else "cpu"


def make_pursuit(rng, T=120) -> dict:
    cell = int(rng.integers(0, 9))
    cells = np.full(T, cell, np.int64)
    # target drifts columns occasionally (re-detection changes)
    for t in range(0, T, 30):
        if rng.random() < 0.4:
            cell = int(rng.integers(0, 9))
        cells[t:t + 30] = cell
    chunk = np.full(T, -1, np.int64)
    step = np.ones(T, np.int64)
    for t in range(0, T, 8):
        c = cells[t] % 3
        lab = COL_CHUNK[c]
        if rng.random() < 0.1:               # execution noise
            lab = int(rng.integers(0, 40))
        chunk[t:t + 8] = lab
        step[t] = 0
    feat = rng.normal(size=(T, 384)).astype(np.float32)
    return {"feat": feat, "cell": cells, "chunk": chunk, "step": step,
            "weight": 1.0}


def test_screen_goal_plumbing() -> None:
    rng = np.random.default_rng(3)
    pursuits = [make_pursuit(rng) for _ in range(120)]
    model, report = train_pilot2(pursuits, DEVICE, steps=1200,
                                 log=lambda *a: None)
    print(report)
    assert report["held_acc_true"] >= 0.80, report
    assert report["held_acc_shuffled"] <= 0.55, report
    assert report["goal_gain"] >= 0.30, report


if __name__ == "__main__":
    test_screen_goal_plumbing()
    print("ok test_screen_goal_plumbing")
