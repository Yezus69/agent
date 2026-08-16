"""Film instruments: measure the diseases from the frames themselves.

UNCHANGED-VIEW STRETCHES (disease: no spatial memory). A stretch is a
run of film time in which every sampled frame stays within tau of a
sliding anchor frame (the archive's pooled-gray metric, L-1: tau 1.35
sits between the 0.000 noise floor and ~1.9 for 0.66 s of movement).
Standing deliberation is intended behavior for a few seconds; a stretch
past the report threshold is Mario facing a wall while the clock runs.
Wall time comes from the film jpgs' mtimes; a writing gap breaks the
stretch (film pauses are not stuck time).

Usage:
  python scripts/core/ge/filmstats.py --film runs/ge/<run>/film \
      [--tau 1.35] [--stride 3] [--min-stretch 15] [--out stretches.jsonl]

Prints per-env and overall: film minutes, stuck minutes (stretches >=
threshold), stuck fraction, max stretch, count of long stretches.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from ge.cells import CellParams, _pool

_NAME = re.compile(r"^e(\d+)-f(\d+)\.jpg$")


def scan_film(film_dir: Path) -> dict[int, list[tuple[int, float, str]]]:
    """env -> [(frame_index, mtime, path)] sorted by frame index."""

    envs: dict[int, list[tuple[int, float, str]]] = {}
    with os.scandir(film_dir) as it:
        for entry in it:
            m = _NAME.match(entry.name)
            if not m:
                continue
            e, f = int(m.group(1)), int(m.group(2))
            envs.setdefault(e, []).append(
                (f, entry.stat().st_mtime, entry.path))
    for rows in envs.values():
        rows.sort()
    return envs


def vec_of(path: str, params: CellParams) -> np.ndarray:
    frame = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return _pool(frame, params.height, params.width).ravel() / 255.0


def stretches_for_env(rows, params: CellParams, tau: float, stride: int,
                      gap_break: float = 3.0):
    """Yield (start_idx, end_idx, start_t, dur_s) for every stretch."""

    anchor_vec = None
    start_idx = start_t = None
    prev_idx = prev_t = None
    for f, t, path in rows[::stride]:
        vec = vec_of(path, params)
        broke = (anchor_vec is None
                 or (prev_t is not None and t - prev_t > gap_break)
                 or float(np.linalg.norm(vec - anchor_vec)) > tau)
        if broke:
            if start_idx is not None and prev_t is not None:
                yield (start_idx, prev_idx, start_t, prev_t - start_t)
            anchor_vec = vec
            start_idx, start_t = f, t
        prev_idx, prev_t = f, t
    if start_idx is not None and prev_t is not None:
        yield (start_idx, prev_idx, start_t, prev_t - start_t)


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    film_dir = Path(arg("--film"))
    tau = float(arg("--tau", 1.35))
    stride = int(arg("--stride", 3))
    min_stretch = float(arg("--min-stretch", 15))
    out_path = arg("--out")
    params = CellParams(16, 12, 8)

    envs = scan_film(film_dir)
    out = open(out_path, "w", encoding="ascii") if out_path else None
    total_film = total_stuck = 0.0
    all_long = 0
    all_max = 0.0
    for e in sorted(envs):
        rows = envs[e]
        film_s = rows[-1][1] - rows[0][1] if len(rows) > 1 else 0.0
        stuck_s = 0.0
        n_long = 0
        max_s = 0.0
        for s_idx, e_idx, s_t, dur in stretches_for_env(
                rows, params, tau, stride):
            max_s = max(max_s, dur)
            if dur >= min_stretch:
                n_long += 1
                stuck_s += dur
                if out:
                    out.write(json.dumps({
                        "env": e, "start_frame": s_idx, "end_frame": e_idx,
                        "start_t": round(s_t, 2), "dur_s": round(dur, 1),
                    }) + "\n")
        total_film += film_s
        total_stuck += stuck_s
        all_long += n_long
        all_max = max(all_max, max_s)
        print(f"env {e}: film {film_s/60:7.1f} min | "
              f"stuck(>={min_stretch:.0f}s) {stuck_s/60:6.1f} min "
              f"({100*stuck_s/max(film_s,1e-9):4.1f}%) | "
              f"stretches>={min_stretch:.0f}s: {n_long:4d} | "
              f"max {max_s:5.1f}s", flush=True)
    print(f"ALL  : film {total_film/60:7.1f} min | "
          f"stuck {total_stuck/60:6.1f} min "
          f"({100*total_stuck/max(total_film,1e-9):4.1f}%) | "
          f"stretches: {all_long} | max {all_max:.1f}s")
    if out:
        out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
