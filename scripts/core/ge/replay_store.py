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


# -- v2: TRAILS -------------------------------------------------------
# A trail is an ORDERED slice of one leg's decisions -- the unit a
# recurrent student trains on (burn-in + BPTT window), which flat
# shuffled rows cannot provide (owner's audit, 2026-08-18). Tuple:
#   (obs  uint8 [T,96,96,8],   cmd  f32 [T,11],   act int16 [T,6],
#    lab  int16 [T,3] (-1 = no label),   lab_src int8 [T] (-1 none,
#    0 teacher, 1 dagger, 2 self),
#    w_act f32,   w_cmd f32 (teacher/dagger labels),
#    w_self f32 (own-command labels),   src uint8 (leg mode))
# Ragged persistence: arrays concatenated over trails + a ptr index.

SRC_TEACHER, SRC_DAGGER, SRC_SELF = 0, 1, 2


def save_trails(path: Path, trails: list[tuple]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not trails:
        return 0
    ptr = np.zeros(len(trails) + 1, dtype=np.int64)
    for k, t in enumerate(trails):
        ptr[k + 1] = ptr[k] + t[0].shape[0]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, ptr=ptr,
        obs=np.concatenate([t[0] for t in trails]),
        cmd=np.concatenate([t[1] for t in trails]),
        act=np.concatenate([t[2] for t in trails]),
        lab=np.concatenate([t[3] for t in trails]),
        lab_src=np.concatenate([t[4] for t in trails]),
        w_act=np.asarray([t[5] for t in trails], dtype=np.float32),
        w_cmd=np.asarray([t[6] for t in trails], dtype=np.float32),
        w_self=np.asarray([t[7] for t in trails], dtype=np.float32),
        src=np.asarray([t[8] for t in trails], dtype=np.uint8))
    os.replace(tmp, path)
    return len(trails)


def load_trails(path: Path) -> list[tuple]:
    """Missing/corrupt/old-format file -> empty, never a crash."""

    if not path.exists():
        return []
    try:
        z = np.load(path)
        ptr = z["ptr"]
        out = []
        for k in range(len(ptr) - 1):
            a, b = int(ptr[k]), int(ptr[k + 1])
            out.append((z["obs"][a:b], z["cmd"][a:b], z["act"][a:b],
                        z["lab"][a:b], z["lab_src"][a:b],
                        float(z["w_act"][k]), float(z["w_cmd"][k]),
                        float(z["w_self"][k]), int(z["src"][k])))
        return out
    except Exception:
        return []


def trail_rows(trails: list[tuple]) -> int:
    return sum(t[0].shape[0] for t in trails)


def cream_trails(trails: list[tuple], keep_rows: int,
                 quota: dict | None = None) -> list[tuple]:
    """Keep the highest-worth trails within a row budget, stratified
    by source so teacher imitation cannot crowd out the (lower-
    weighted by design) own-outcome and DAgger trails across runs
    (owner's audit: cross-run top-weight persistence systematically
    favored the teacher)."""

    if trail_rows(trails) <= keep_rows:
        return list(trails)
    quota = quota or {SRC_TEACHER: 0.6, SRC_DAGGER: 0.2, SRC_SELF: 0.2}

    def worth(t):
        return max(float(t[5]), float(t[6]), float(t[7]))
    by_src: dict = {}
    for t in trails:
        by_src.setdefault(int(t[8]), []).append(t)
    for rows in by_src.values():
        rows.sort(key=worth, reverse=True)
    # quota-weighted round-robin, best-first within each source: a
    # source is never starved just because its proportional budget is
    # smaller than one trail (the failure mode of budget arithmetic)
    # minorities go FIRST within each round, or the majority fills
    # the budget before their turn ever comes
    cycle: list[int] = []
    for s in sorted(by_src, key=lambda s: quota.get(s, 0.2)):
        cycle.extend([s] * max(1, round(quota.get(s, 0.2) * 5)))
    iters = {s: iter(rows) for s, rows in by_src.items()}
    active = set(by_src)
    kept: list[tuple] = []
    used = 0
    while active and used < keep_rows:
        progressed = False
        for s in cycle:
            if s not in active:
                continue
            t = next(iters[s], None)
            if t is None:
                active.discard(s)
                continue
            n = t[0].shape[0]
            if used + n > keep_rows:
                active.discard(s)
                continue
            kept.append(t)
            used += n
            progressed = True
        if not progressed:
            break
    return kept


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
