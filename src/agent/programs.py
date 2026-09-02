"""Reward and success programs: small Python the coach writes per practice.

A program module defines up to three functions over measures:

    def reward(prev, cur, ctx) -> float
    def success(prev, cur, ctx) -> bool
    def failure(prev, cur, ctx) -> bool      # optional; default: death

``prev``/``cur`` are measure dicts (see agent.measure). ``ctx`` carries
``step`` (decisions since start), ``start`` (measure at episode start),
``goal`` (measure of the goal cell, if any), ``chain`` (list of measures
root->goal, the reverse-curriculum ladder), ``state`` (a per-episode
scratch dict), ``rich`` (the rich OBS dict when requested) and
``frame_change`` (mean absolute pixel change, 0..1).

Programs run with a small builtins whitelist and math/numpy helpers.
This is fault containment for locally written code, not a security
boundary: the coach runs on the owner's own machine.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from agent.measure import dist, dist_xz, level_name

_SAFE_BUILTINS = {
    k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
    for k in ("abs", "min", "max", "float", "int", "len", "range", "sum", "enumerate", "zip",
              "sorted", "any", "all", "round", "bool", "dict", "list", "tuple", "set", "str",
              "isinstance", "print", "reversed")
}


def progress_along(chain_positions: list[tuple[float, float, float]], pos: tuple[float, float, float],
                   last_index: float = 0.0, lookahead: int = 4) -> float:
    """Fractional index of the nearest ladder point, searched monotonically
    forward from ``last_index`` (never goes backward more than one rung).
    Returns a float in [0, len-1]. A dense, route-agnostic progress signal
    along the agent's OWN discovered path."""
    n = len(chain_positions)
    if n == 0:
        return 0.0
    lo = max(0, int(last_index) - 1)
    hi = min(n - 1, int(last_index) + lookahead)
    best_i, best_d = lo, float("inf")
    px, py, pz = pos
    for i in range(lo, hi + 1):
        x, y, z = chain_positions[i]
        d = math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
        if d < best_d:
            best_i, best_d = i, d
    # fractional refinement toward the next rung
    if best_i < n - 1:
        x0, y0, z0 = chain_positions[best_i]
        x1, y1, z1 = chain_positions[best_i + 1]
        seg = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) + 1e-6
        t = ((px - x0) * (x1 - x0) + (py - y0) * (y1 - y0) + (pz - z0) * (z1 - z0)) / (seg * seg)
        return best_i + max(0.0, min(1.0, t))
    return float(best_i)


def _namespace() -> dict[str, Any]:
    return {
        "__builtins__": dict(_SAFE_BUILTINS),
        "math": math, "np": np,
        "dist": dist, "dist_xz": dist_xz, "level_name": level_name,
        "progress_along": progress_along,
    }


class ProgramError(RuntimeError):
    pass


class Programs:
    """Compiled reward/success/failure for one practice."""

    def __init__(self, source: str) -> None:
        self.source = str(source)
        ns = _namespace()
        try:
            exec(compile(self.source, "<program>", "exec"), ns)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            raise ProgramError(f"program failed to compile: {type(e).__name__}: {e}") from e
        self.reward: Callable = ns.get("reward") or (lambda p, c, ctx: 0.0)
        self.success: Callable = ns.get("success") or (lambda p, c, ctx: False)
        self.failure: Callable = ns.get("failure") or (lambda p, c, ctx: bool(c.get("dead")))
        for name in ("reward", "success", "failure"):
            fn = getattr(self, name)
            if not callable(fn):
                raise ProgramError(f"{name} is not callable")

    def dry_run(self, measures: list[dict], ctx: dict) -> None:
        """Run over a short measure sequence; raise on exceptions or non-finite."""
        if len(measures) < 2:
            measures = list(measures) * 2
        ctx = dict(ctx)
        ctx.setdefault("state", {})
        ctx.setdefault("start", measures[0])
        for t in range(1, len(measures)):
            ctx["step"] = t
            try:
                r = float(self.reward(measures[t - 1], measures[t], ctx))
                s = bool(self.success(measures[t - 1], measures[t], ctx))
                f = bool(self.failure(measures[t - 1], measures[t], ctx))
            except Exception as e:  # noqa: BLE001
                raise ProgramError(f"program raised at step {t}: {type(e).__name__}: {e}") from e
            if not math.isfinite(r):
                raise ProgramError(f"reward is not finite at step {t}: {r}")
            del s, f


# The first template: progress along same-scene chain points only. Kept so
# stored practices that used it can be refreshed to the current template.
TEMPLATE_PROGRESS_V1 = '''
def reward(prev, cur, ctx):
    st = ctx["state"]
    pts = [(m["x"], m["y"], m["z"]) for m in ctx["chain"] if m["level"] == cur["level"]]
    if not pts:
        return 0.0
    p = progress_along(pts, (cur["x"], cur["y"], cur["z"]), st.get("prog", 0.0))
    r = (p - st.get("prog", 0.0)) * 1.0
    st["prog"] = max(st.get("prog", 0.0), p)
    return r - 0.002

def success(prev, cur, ctx):
    g = ctx["goal"]
    return cur["level"] == g["level"] and cur["area"] == g["area"] and dist(cur, g) < 250.0

def failure(prev, cur, ctx):
    return bool(cur["dead"])
'''

# Second template: through-the-door progress, but with a ratchet that
# charged every step spent below the best progress so far (timeout returns
# of -100..-320 that dwarfed the +10 success). Kept for refresh detection.
TEMPLATE_PROGRESS_V2 = '''
def scene_points(ctx, level):
    pts = [(m["x"], m["y"], m["z"]) for m in ctx["chain"] if m["level"] == level]
    g = ctx["goal"]
    has_entry = any(m.get("entry_point") for m in ctx["chain"] if m["level"] == level)
    if pts and g and g["level"] != level and len(pts) >= 2 and not has_entry:
        (x0, y0, z0), (x1, y1, z1) = pts[-2], pts[-1]
        d = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) + 1e-6
        k = 400.0 / d
        pts.append((x1 + (x1 - x0) * k, y1 + (y1 - y0) * k, z1 + (z1 - z0) * k))
    return pts

def reward(prev, cur, ctx):
    st = ctx["state"]
    pts = scene_points(ctx, cur["level"])
    if not pts:
        return 0.0
    key = "prog_%d" % cur["level"]
    if key not in st:
        # first step in this scene: locate the start on the ladder (search the
        # whole chain), pay nothing for where the episode began
        st[key] = progress_along(pts, (prev["x"], prev["y"], prev["z"]), 0.0, lookahead=len(pts))
    p = progress_along(pts, (cur["x"], cur["y"], cur["z"]), st[key])
    r = (p - st[key]) * 1.0
    st[key] = max(st[key], p)
    if prev["level"] != cur["level"] and cur["level"] == ctx["goal"]["level"]:
        r += 2.0   # crossed into the goal scene
    return r - 0.002

def success(prev, cur, ctx):
    g = ctx["goal"]
    return cur["level"] == g["level"] and cur["area"] == g["area"] and dist(cur, g) < 250.0

def failure(prev, cur, ctx):
    return bool(cur["dead"])
'''

# A template the coach can start from: dense progress along the ladder of
# its own discovered states, success on reaching the goal scene/cell. The
# chain carries the exact point where a scene transition was triggered
# (entry points recorded at discovery), so progress keeps its gradient all
# the way through a door instead of stopping at the last cell before it.
# When no entry point is known, the last segment is extrapolated. Shaping
# is a plain potential difference (progress now minus progress last step):
# retreat costs exactly what advance paid, nothing accumulates, and an
# episode's total shaping is bounded by the ladder length.
TEMPLATE_PROGRESS = '''
def scene_points(ctx, level):
    pts = [(m["x"], m["y"], m["z"]) for m in ctx["chain"] if m["level"] == level]
    g = ctx["goal"]
    has_entry = any(m.get("entry_point") for m in ctx["chain"] if m["level"] == level)
    if pts and g and g["level"] != level and len(pts) >= 2 and not has_entry:
        (x0, y0, z0), (x1, y1, z1) = pts[-2], pts[-1]
        d = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) + 1e-6
        k = 400.0 / d
        pts.append((x1 + (x1 - x0) * k, y1 + (y1 - y0) * k, z1 + (z1 - z0) * k))
    return pts

def reward(prev, cur, ctx):
    st = ctx["state"]
    pts = scene_points(ctx, cur["level"])
    if not pts:
        return 0.0
    key = "prog_%d" % cur["level"]
    if key not in st:
        # first step in this scene: locate the start on the ladder (search the
        # whole chain), pay nothing for where the episode began
        st[key] = progress_along(pts, (prev["x"], prev["y"], prev["z"]), 0.0, lookahead=len(pts))
    p = progress_along(pts, (cur["x"], cur["y"], cur["z"]), st[key])
    r = (p - st[key]) * 1.0
    st[key] = p
    if prev["level"] != cur["level"] and cur["level"] == ctx["goal"]["level"]:
        r += 2.0   # crossed into the goal scene
    return r - 0.002

def success(prev, cur, ctx):
    g = ctx["goal"]
    return cur["level"] == g["level"] and cur["area"] == g["area"] and dist(cur, g) < 250.0

def failure(prev, cur, ctx):
    return bool(cur["dead"])
'''

# Every earlier reference program, so stored practices can be refreshed.
TEMPLATE_HISTORY = (TEMPLATE_PROGRESS_V1, TEMPLATE_PROGRESS_V2)

__all__ = ["Programs", "ProgramError", "progress_along", "TEMPLATE_PROGRESS", "TEMPLATE_PROGRESS_V1",
           "TEMPLATE_PROGRESS_V2", "TEMPLATE_HISTORY"]
