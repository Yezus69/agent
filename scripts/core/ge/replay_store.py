"""Persistent experience: replay rows that survive the process.

Before this module, every replay buffer was a Python list that died
with the process: star_replay's own docstring promised "the star is
forever" while its rows evaporated at exit, and every run re-learned
from an empty buffer -- 20 hours of drilling left nothing durable but
weights under active interference. Experience is the data of learning;
an agent that discards it re-buys it with compute.

Row schemas (both stored as one compressed npz per buffer, atomically):
  action rows: (obs uint8 [96,96,5], cmd float32 [11], act ints [6], w)
  driver rows: (obs uint8 [96,96,5], cmd float32 [11], lab ints [3], w)
The act/lab column width is whatever the caller passed; load returns
rows in the exact tuple shape the training engine already consumes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def save_rows(path: Path, rows: list[tuple]) -> int:
    """Serialize (obs, cmd, act, w) tuples; atomic replace on Windows."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return 0
    obs = np.stack([np.asarray(r[0], dtype=np.uint8) for r in rows])
    cmd = np.stack([np.asarray(r[1], dtype=np.float32) for r in rows])
    act = np.asarray([list(r[2]) for r in rows], dtype=np.int16)
    w = np.asarray([float(r[3]) for r in rows], dtype=np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, obs=obs, cmd=cmd, act=act, w=w)
    os.replace(tmp, path)
    return len(rows)


def load_rows(path: Path) -> list[tuple]:
    """Inverse of save_rows; a missing or corrupt file is an empty
    buffer, never a crash -- persistence must not be able to kill a
    run that could otherwise learn."""

    if not path.exists():
        return []
    try:
        blob = np.load(path)
        obs, cmd = blob["obs"], blob["cmd"]
        act, w = blob["act"], blob["w"]
        return [(obs[k], cmd[k], [int(v) for v in act[k]], float(w[k]))
                for k in range(len(w))]
    except Exception:
        return []


def widen_rows(rows: list[tuple], channels: int = 8) -> list[tuple]:
    """Migrate 5-channel-era rows to the widened observation: the
    three past-view channels are filled with the row's own gray (a
    standing-still assumption -- the honest default when history was
    never recorded). New-format rows pass through untouched."""

    out = []
    for (o, c, a, w) in rows:
        if o.shape[2] < channels:
            g = o[:, :, :3].mean(axis=2, keepdims=True).astype(o.dtype)
            o = np.concatenate([o] + [g] * (channels - o.shape[2]),
                               axis=2)
        out.append((o, c, a, w))
    return out


def cream(rows: list[tuple], keep: int) -> list[tuple]:
    """The rows worth carrying across runs: highest advantage first,
    recency breaking ties -- the frontier's best trails, not the
    average wander."""

    if len(rows) <= keep:
        return list(rows)
    order = sorted(range(len(rows)),
                   key=lambda k: (float(rows[k][3]), k), reverse=True)
    return [rows[k] for k in sorted(order[:keep])]
