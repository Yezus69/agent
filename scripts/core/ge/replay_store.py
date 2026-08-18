"""Persistent experience: replay trails that survive the process.

Before this module, every replay buffer was a Python list that died
with the process: star_replay's own docstring promised "the star is
forever" while its rows evaporated at exit, and every run re-learned
from an empty buffer -- 20 hours of drilling left nothing durable but
weights under active interference. Experience is the data of learning;
an agent that discards it re-buys it with compute.

A TRAIL (v3) is an ORDERED slice of one leg's decisions -- the unit a
recurrent student trains on (burn-in + BPTT over real sequences),
which flat shuffled rows cannot provide (owner's audit, 2026-08-18).
Tuple, positional:
  0 obs    uint8 [T,96,96,8]
  1 cmd    f32   [T,11]
  2 act    int16 [T,6]
  3 lab    int16 [T,3]   (-1 = no driver label at this step)
  4 lab_src int8 [T]     (-1 none, 0 teacher, 1 dagger, 2 self)
  5 amask  int8  [T]     (1 = the action is a training target; 0 =
                          scaffold stand-and-look, kept ONLY for
                          temporal continuity -- the recurrent student
                          must see time unbroken, but must not learn
                          to stand; audit 2026-08-18)
  6 w_act  f32           (attempt-advantage weight on actions)
  7 w_cmd  f32           (teacher/DAgger label weight)
  8 w_self f32           (own-command label weight, pure advantage)
  9 src    uint8         (leg mode: teacher / dagger / self)
  10 t0    bool          (row 0 IS the leg's first decision: h=0 is
                          TRUE there and a lie everywhere else -- the
                          sequence engine burns in longer when t0 is
                          False; audit 2026-08-18)
Ragged persistence: arrays concatenated over trails + a ptr index.
v2 files (no amask/t0) load with amask=1, t0=False. v1 flat-row files
fail the key check and load as empty -- their driver labels carried
the pre-cure 1.7 s skew and cream destroyed their ordering.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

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
        amask=np.concatenate([t[5] for t in trails]),
        w_act=np.asarray([t[6] for t in trails], dtype=np.float32),
        w_cmd=np.asarray([t[7] for t in trails], dtype=np.float32),
        w_self=np.asarray([t[8] for t in trails], dtype=np.float32),
        src=np.asarray([t[9] for t in trails], dtype=np.uint8),
        t0=np.asarray([t[10] for t in trails], dtype=np.uint8))
    os.replace(tmp, path)
    return len(trails)


def load_trails(path: Path) -> list[tuple]:
    """Missing/corrupt/old-format file -> empty, never a crash. v2
    files (no amask/t0) load with amask=1, t0=False."""

    if not path.exists():
        return []
    try:
        z = np.load(path)
        ptr = z["ptr"]
        n_rows = int(ptr[-1])
        amask = (z["amask"] if "amask" in z.files
                 else np.ones(n_rows, dtype=np.int8))
        t0 = (z["t0"] if "t0" in z.files
              else np.zeros(len(ptr) - 1, dtype=np.uint8))
        out = []
        for k in range(len(ptr) - 1):
            a, b = int(ptr[k]), int(ptr[k + 1])
            out.append((z["obs"][a:b], z["cmd"][a:b], z["act"][a:b],
                        z["lab"][a:b], z["lab_src"][a:b], amask[a:b],
                        float(z["w_act"][k]), float(z["w_cmd"][k]),
                        float(z["w_self"][k]), int(z["src"][k]),
                        bool(t0[k])))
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
        return max(float(t[6]), float(t[7]), float(t[8]))
    by_src: dict = {}
    for t in trails:
        by_src.setdefault(int(t[9]), []).append(t)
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
