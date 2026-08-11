"""CONTRACT — episode data layer (pure functions, no learner code).

Inputs:  ep-*.npz / eval-*.npz files (the pre-2026-08-06 corpus and any
         future recordings that keep the same keys).
Outputs: list[Episode] segments, SPLIT at every restart/death boundary.
Invariants touched: I2 (segments never span a cut — a pair crossing a
         restart teaches teleportation), I11 (callers must respect
         provenance when computing claim metrics).
Offline test: python -c "from episodes import load_episodes; ..." over
         runs/core/c1/ep-*.npz — segment count > 0, no segment contains
         a death rising edge.

npz schema (single source of truth for the OLD corpus):
  feat   fp16 [T, 384]     pooled DINOv2-S per tick
  featg  fp16 [T, 9, 384]  3x3 patch grid (optional; later files only)
  chunk  int16 [T]         -1 boot, -2 unstick, -3 legacy filler, else
                           chunk id (chunk_actions.py vocabulary)
  step   int16 [T]         0 = chunk boundary
  control int32 [T, 3]     raw controller state (stick x/y, buttons)
  level  int16 [T]         level id per tick (ring-2 label)
  mario  f32 [T, 3]        world position per tick (ring-2 label —
                           NEVER a live input; audits/labels only)
  stars  int16 [T]         HUD star count per tick (ring-2 label)
  events [(tick, value)]   sparse game events (ring-2 labels, disclosed)
  breaks int[]             recorded restart boundaries (later files)
  death  bool [T]          telemetry death flag (ring-2 label); rising
                           edge = cut (later files; earlier boots need
                           the telemetry-b*.jsonl join instead)

This module deliberately has NO torch dependency and NO training code.
The old v1/v2 learners that lived beside this loader are retired per
docs/architecture-distilled-2026-08-06.md §12 — do not resurrect them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIM = 384
GRID = 9
MIN_SEGMENT = 64


@dataclass
class Episode:
    feat: np.ndarray    # fp16 [T, 384]
    chunk: np.ndarray   # int16 [T]  (-1 boot, -2 unstick, else chunk id)
    step: np.ndarray    # int16 [T]  (0 = chunk boundary)
    events: list[tuple[int, float]]  # (tick, value) sparse game events
    featg: np.ndarray | None = None  # fp16 [T, 9, 384] patch-grid
    terminated: bool = False         # ended at a death cut
    level: np.ndarray | None = None  # int16 [T] ring-2 label (pair
                                     # samplers must also cut on changes)
    control: np.ndarray | None = None  # int32 [T,3] stick x/y, buttons
                                       # — the agent's OWN inputs
    mario: np.ndarray | None = None  # f32 [T, 3] ring-2 label, audit only
    stars: np.ndarray | None = None  # int16 [T] ring-2 label
    source: str = ""                 # originating npz filename


def load_episodes(paths: list[Path]) -> list[Episode]:
    """Load episodes, SPLIT at every restart/death boundary.

    A native restart is a fresh power-on: any (state, future-state) pair
    crossing it teaches teleportation, and any graph edge crossing it is
    fiction. Boundaries come from the recorded `breaks` array, legacy
    chunk==-3 filler rows, and death rising edges.
    """

    episodes: list[Episode] = []
    for path in paths:
        data = np.load(path)
        feat, chunk, step = data["feat"], data["chunk"], data["step"]
        events = [(int(t), float(v)) for t, v in data["events"]] \
            if "events" in data and len(data["events"]) else []
        cuts = set(int(b) for b in data["breaks"]) if "breaks" in data else set()
        cuts.update(int(i) for i in np.flatnonzero(chunk == -3))
        death_cuts: set[int] = set()
        if "death" in data:
            death = data["death"].astype(np.int8)
            death_cuts = set(int(i) + 1
                             for i in np.flatnonzero(np.diff(death) == 1))
            cuts.update(death_cuts)
        featg = data["featg"] if "featg" in data else None
        level = data["level"] if "level" in data else None
        mario = data["mario"] if "mario" in data else None
        stars = data["stars"] if "stars" in data else None
        bounds = sorted(cuts) + [len(chunk)]
        prev = 0
        for cut in bounds:
            if cut - prev >= MIN_SEGMENT:
                seg_events = [(t - prev, v) for t, v in events
                              if prev <= t < cut]
                episodes.append(Episode(
                    feat[prev:cut], chunk[prev:cut], step[prev:cut],
                    seg_events,
                    featg[prev:cut] if featg is not None else None,
                    cut in death_cuts,
                    level[prev:cut] if level is not None else None,
                    data["control"][prev:cut]
                    if "control" in data else None,
                    mario[prev:cut] if mario is not None else None,
                    stars[prev:cut] if stars is not None else None,
                    Path(path).name))
            prev = max(prev, cut + 1)
    return episodes
