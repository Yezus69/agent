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

from agent.gamespec import MeasureSchema
from agent.measure import SM64_MEASURE, dist_xz
from agent.place import code_progress

_SAFE_BUILTINS = {
    k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
    for k in ("abs", "min", "max", "float", "int", "len", "range", "sum", "enumerate", "zip",
              "sorted", "any", "all", "round", "bool", "dict", "list", "tuple", "set", "str",
              "isinstance", "print", "reversed")
}

_IMPORT_OK = ("numpy", "math", "cv2", "warnings", "collections", "functools", "itertools", "operator",
              "statistics", "random", "json", "re", "string")


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Restricted importer for coach-written code. Needed even for programs
    that never write `import`: numpy forwards array methods (`.mean()`,
    `.sum()`) through the C import API, which looks `__import__` up in the
    *calling* frame's builtins and raises KeyError when it is missing."""
    top = str(name).split(".")[0]
    if level == 0 and top in _IMPORT_OK:
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"import of {name!r} is not allowed in a coach program")


_SAFE_BUILTINS["__import__"] = _safe_import


def progress_along(chain_positions, pos, last_index: float = 0.0, lookahead: int = 4) -> float:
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
    p = tuple(float(v) for v in pos)
    for i in range(lo, hi + 1):
        q = chain_positions[i]
        d = math.sqrt(sum((float(q[k]) - p[k]) ** 2 for k in range(len(p))))
        if d < best_d:
            best_i, best_d = i, d
    # fractional refinement toward the next rung
    if best_i < n - 1:
        a = chain_positions[best_i]
        b = chain_positions[best_i + 1]
        seg = math.sqrt(sum((float(b[k]) - float(a[k])) ** 2 for k in range(len(p)))) + 1e-6
        t = sum((p[k] - float(a[k])) * (float(b[k]) - float(a[k])) for k in range(len(p))) / (seg * seg)
        return best_i + max(0.0, min(1.0, t))
    return float(best_i)


def _namespace(schema: MeasureSchema) -> dict[str, Any]:
    """Helpers a program may use. ``pos(m)`` and ``dist(a,b)`` follow the
    game's schema, so the same program text works with telemetry
    coordinates or with a learned place code."""
    return {
        "__builtins__": dict(_SAFE_BUILTINS),
        "math": math, "np": np,
        "dist": schema.dist, "dist_xz": dist_xz, "level_name": schema.scene_name, "scene_name": schema.scene_name,
        "PROGRESS": tuple(schema.progress_fields),
        "pos": schema.pos if schema.place_fields else (lambda m: (float(m.get(schema.place_code_field, -1)),)),
        # at the goal: within a radius when place is a coordinate; the same label (and scene) when it is a code
        "at_goal": (lambda m, g, radius=250.0: schema.dist(m, g) < radius) if schema.place_fields else
                   (lambda m, g, radius=250.0: m.get(schema.scene_field) == g.get(schema.scene_field)
                    and m.get(schema.place_code_field) is not None
                    and m.get(schema.place_code_field) == g.get(schema.place_code_field)),
        "SCENE": schema.scene_field, "HEIGHT": schema.height_field,
        "progress_along": progress_along, "code_progress": code_progress,
    }


class ProgramError(RuntimeError):
    pass


class Programs:
    """Compiled reward/success/failure for one practice."""

    def __init__(self, source: str, schema: MeasureSchema | None = None) -> None:
        self.source = str(source)
        self.schema = schema or SM64_MEASURE
        ns = _namespace(self.schema)
        try:
            exec(compile(self.source, "<program>", "exec"), ns)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            raise ProgramError(f"program failed to compile: {type(e).__name__}: {e}") from e
        self.reward: Callable = ns.get("reward") or (lambda p, c, ctx: 0.0)
        self.success: Callable = ns.get("success") or (lambda p, c, ctx: False)
        death = self.schema.death_field
        self.failure: Callable = ns.get("failure") or (lambda p, c, ctx: bool(death and c.get(death)))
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

# Third template (telemetry x/y/z only). Kept for refresh detection.
# Originally: dense progress along the ladder of
# its own discovered states, success on reaching the goal scene/cell. The
# chain carries the exact point where a scene transition was triggered
# (entry points recorded at discovery), so progress keeps its gradient all
# the way through a door instead of stopping at the last cell before it.
# When no entry point is known, the last segment is extrapolated. Shaping
# is a plain potential difference (progress now minus progress last step):
# retreat costs exactly what advance paid, nothing accumulates, and an
# episode's total shaping is bounded by the ladder length.
TEMPLATE_PROGRESS_V3 = '''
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

# The reference program: dense progress along the ladder of the agent's own
# discovered states, success on reaching the goal scene/cell. Written against
# the schema helpers (pos, dist, SCENE) so the same text works for telemetry
# coordinates or a learned place code. Shaping is a plain potential
# difference; the chain carries scene-transition points so progress keeps
# its gradient through a door.
TEMPLATE_PROGRESS = '''
def scene_points(ctx, scene):
    pts = [pos(m) for m in ctx["chain"] if m[SCENE] == scene]
    g = ctx["goal"]
    has_entry = any(m.get("entry_point") for m in ctx["chain"] if m[SCENE] == scene)
    if pts and g and g[SCENE] != scene and len(pts) >= 2 and not has_entry and len(pts[0]) >= 2:
        a, b = pts[-2], pts[-1]
        d = math.sqrt(sum((b[k] - a[k]) ** 2 for k in range(len(a)))) + 1e-6
        k = 400.0 / d
        pts.append(tuple(b[i] + (b[i] - a[i]) * k for i in range(len(a))))
    return pts

def reward(prev, cur, ctx):
    st = ctx["state"]
    scene = cur[SCENE]
    pts = scene_points(ctx, scene)
    if not pts:
        return 0.0
    key = "prog_%d" % scene
    if len(pts[0]) == 1:
        # place codes are labels, not coordinates: progress is the chain index
        codes = [int(q[0]) for q in pts]
        if key not in st:
            st[key] = code_progress(codes, int(pos(prev)[0]), 0.0, lookahead=len(codes))
        p = code_progress(codes, int(pos(cur)[0]), st[key])
    else:
        if key not in st:
            st[key] = progress_along(pts, pos(prev), 0.0, lookahead=len(pts))
        p = progress_along(pts, pos(cur), st[key])
    r = (p - st[key]) * 1.0
    st[key] = p
    if prev[SCENE] != scene and scene == ctx["goal"][SCENE]:
        r += 2.0   # crossed into the goal scene
    g = ctx["goal"]
    if cur[SCENE] == g[SCENE]:
        # close in: chain points are hundreds of units apart, so the last stretch needs a finer potential
        d_prev, d_cur = dist(prev, g), dist(cur, g)
        if d_cur < 800.0 or d_prev < 800.0:
            r += (min(d_prev, 800.0) - min(d_cur, 800.0)) / 400.0
    return r - 0.002

def success(prev, cur, ctx):
    g = ctx["goal"]
    # the goal is a STATE: its place and its counters (a held boss, a collected star), not just its spot
    counters = all(float(cur.get(f, 0) or 0) >= float(g.get(f, 0) or 0) for f in PROGRESS)
    return cur[SCENE] == g[SCENE] and cur.get("area", 0) == g.get("area", 0) and at_goal(cur, g) and counters

def failure(prev, cur, ctx):
    return bool(cur.get("dead"))
'''

# Every earlier reference program, so stored practices can be refreshed.
TEMPLATE_HISTORY = (TEMPLATE_PROGRESS_V1, TEMPLATE_PROGRESS_V2, TEMPLATE_PROGRESS_V3)

__all__ = ["Programs", "ProgramError", "progress_along", "TEMPLATE_PROGRESS", "TEMPLATE_PROGRESS_V1",
           "TEMPLATE_PROGRESS_V2", "TEMPLATE_PROGRESS_V3", "TEMPLATE_HISTORY"]
