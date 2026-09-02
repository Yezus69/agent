"""The savestate archive: every place the agent has reached, as a state.

Go-Explore's cell archive. A cell is a coarse key (scene + progress
counters + place bin, per the game's MeasureSchema) with the state that
first reached it, its measure, a thumbnail, and its parent cell, so
root->cell chains double as reverse-curriculum ladders. Cells are only
ever minted from states the agent reached from the boot root.

Storage: index.json plus one file per cell. Keyframe cells hold the full
zlib state; other cells hold a zlib'd xor-delta against their parent
(neighbouring savestates share most bytes; deltas are ~40x smaller).
Compression and writes happen on a background thread, parent before
child, with backpressure, so the discovery loop never waits on zlib.

The archive also holds world knowledge that is not tied to one chain:
scene transitions ("from scene A you enter B at about here").
"""

from __future__ import annotations

import itertools
import json
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from agent.gamespec import MeasureSchema
from agent.measure import SM64_MEASURE


@dataclass
class Cell:
    id: int
    key: list
    parent: int | None
    depth: int
    measure: dict
    created_at: float
    blob: str
    thumb: str | None = None
    visits: int = 1
    chosen: int = 0
    first_of_level: bool = False
    steps_from_parent: int = 0
    rich: dict | None = None
    tags: list = field(default_factory=list)
    retired: bool = False   # duplicate under the current cell key (or a handover state); kept for chains only
    scene: int = -1         # the measure's scene id under the archive's schema
    actions: list | None = None   # the babble segment that led here from the parent (one [n_heads] row per decision)

    @property
    def level(self) -> int:
        return int(self.scene)


class Archive:
    KEYFRAME_EVERY = 8
    MAX_PENDING = 48

    def __init__(self, root: str | Path, *, schema: MeasureSchema | None = None, blob_cache: int = 96,
                 writer_threads: int = 3) -> None:
        self.root = Path(root)
        self.schema = schema or SM64_MEASURE
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        (self.root / "thumbs").mkdir(parents=True, exist_ok=True)
        self.cells: dict[tuple, Cell] = {}
        self.by_id: dict[int, Cell] = {}
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cache_n = int(blob_cache)
        self._lock = threading.Lock()
        self._writer = ThreadPoolExecutor(max_workers=int(writer_threads))
        self._pending: dict[int, bytes] = {}
        self._futures: dict[int, Future] = {}
        self.levels_seen: dict[int, int] = {}
        self.events: list[dict] = []
        self.transitions: dict[str, list[list[float]]] = {}
        self.bytes_written = 0
        if (self.root / "index.json").exists():
            self.load()

    # -- persistence ---------------------------------------------------
    def save(self) -> None:
        self.flush()
        data = {"cells": [asdict(c) for c in self.by_id.values()], "events": self.events[-500:],
                "transitions": self.transitions}
        tmp = self.root / "index.json.tmp"
        tmp.write_text(json.dumps(data))
        tmp.replace(self.root / "index.json")

    def load(self) -> None:
        """Load the index, recomputing keys under the current schema. When
        several stored cells fall into one key, the earliest stays active and
        the rest are retired (still resolvable for chains and blobs)."""
        data = json.loads((self.root / "index.json").read_text())
        retired = 0
        for d in sorted(data["cells"], key=lambda d: d["id"]):
            c = Cell(**d)
            c.scene = int(c.measure.get(self.schema.scene_field, -1))
            c.key = list(self.schema.cell_key(c.measure))
            handover = any(str(t).startswith("handover:") for t in (c.tags or []))
            c.retired = handover
            self.by_id[c.id] = c
            k = tuple(c.key)
            if handover:
                pass
            elif k in self.cells:
                c.retired = True
                self.cells[k].visits += c.visits
                retired += 1
            else:
                self.cells[k] = c
            self.levels_seen[c.level] = self.levels_seen.get(c.level, 0) + 1
        self.events = list(data.get("events", []))
        self.transitions = {str(k): [list(map(float, p)) for p in v] for k, v in (data.get("transitions") or {}).items()}
        self.retired_on_load = retired

    def flush(self) -> None:
        for f in list(self._futures.values()):
            f.result()

    def close(self) -> None:
        self.save()
        self._writer.shutdown(wait=True)

    # -- scene transitions (world knowledge) ---------------------------
    @staticmethod
    def _tkey(from_level: int, to_level: int) -> str:
        return f"{int(from_level)}->{int(to_level)}"

    def _place_vector(self, measure: dict) -> list[float]:
        if self.schema.place_fields and self.schema.has_place(measure):
            return [float(v) for v in self.schema.pos(measure)]
        return [float(measure.get(self.schema.place_code_field, -1))]

    def note_transition(self, from_level: int, to_level: int, measure: dict, keep: int = 40) -> None:
        pts = self.transitions.setdefault(self._tkey(from_level, to_level), [])
        pts.append(self._place_vector(measure))
        if len(pts) > keep:
            del pts[:-keep]

    def transition_point(self, from_level: int, to_level: int, min_n: int = 3) -> dict | None:
        """Mean recorded point (in the from-scene) where from->to was triggered,
        as a partial measure under the schema's place fields."""
        pts = self.transitions.get(self._tkey(from_level, to_level))
        if not pts or len(pts) < min_n:
            return None
        arr = np.array(pts)
        mean = arr.mean(axis=0)
        spread = float(np.sqrt(((arr - mean) ** 2).sum(axis=1).mean()))
        out = {"level": int(from_level), self.schema.scene_field: int(from_level), "n": len(pts), "spread": spread}
        if self.schema.place_fields and arr.shape[1] == len(self.schema.place_fields):
            for f, v in zip(self.schema.place_fields, mean):
                out[f] = float(v)
        else:
            out[self.schema.place_code_field] = int(round(float(mean[0])))
        return out

    # -- blobs ---------------------------------------------------------
    def _cache_put(self, cid: int, b: bytes) -> None:
        with self._lock:
            self._cache[cid] = b
            self._cache.move_to_end(cid)
            while len(self._cache) > self._cache_n:
                self._cache.popitem(last=False)

    def _cache_get(self, cid: int) -> bytes | None:
        with self._lock:
            b = self._cache.get(cid)
            if b is not None:
                self._cache.move_to_end(cid)
                return b
            return self._pending.get(cid)

    def _write_task(self, cid: int, blob: bytes, parent: int | None, parent_future: Future | None,
                    delta: bool) -> None:
        if parent_future is not None:
            parent_future.result()
        name = f"{cid:06d}.z"
        payload: bytes | None = None
        if delta and parent is not None:
            base = self.blob(parent)
            if len(base) == len(blob):
                d = np.bitwise_xor(np.frombuffer(blob, dtype=np.uint8), np.frombuffer(base, dtype=np.uint8))
                payload = zlib.compress(d.tobytes(), 1)
                name = f"{cid:06d}.dz"
        if payload is None:
            payload = zlib.compress(blob, 1)
            name = f"{cid:06d}.z"
        (self.root / "blobs" / name).write_bytes(payload)
        self.bytes_written += len(payload)
        with self._lock:
            self.by_id[cid].blob = name
            self._pending.pop(cid, None)
            self._futures.pop(cid, None)
        self._cache_put(cid, blob)

    def _queue_blob(self, cid: int, blob: bytes, parent: int | None, depth: int) -> str:
        delta = parent is not None and depth % self.KEYFRAME_EVERY != 0
        while len(self._pending) >= self.MAX_PENDING:
            time.sleep(0.005)
        with self._lock:
            self._pending[cid] = blob
            pf = self._futures.get(parent) if parent is not None else None
        fut = self._writer.submit(self._write_task, cid, blob, parent, pf, delta)
        with self._lock:
            self._futures[cid] = fut
        return "pending"

    def blob(self, cell: Cell | int) -> bytes:
        cid = cell if isinstance(cell, int) else cell.id
        b = self._cache_get(cid)
        if b is not None:
            return b
        c = self.by_id[cid]
        if c.blob == "pending":
            f = self._futures.get(cid)
            if f is not None:
                f.result()
            b = self._cache_get(cid)
            if b is not None:
                return b
        data = zlib.decompress((self.root / "blobs" / c.blob).read_bytes())
        if c.blob.endswith(".dz"):
            base = self.blob(c.parent)
            data = np.bitwise_xor(np.frombuffer(data, dtype=np.uint8), np.frombuffer(base, dtype=np.uint8)).tobytes()
        self._cache_put(cid, data)
        return data

    def set_thumb(self, cell: Cell, frame: np.ndarray) -> None:
        from PIL import Image
        p = self.root / "thumbs" / f"{cell.id:06d}.png"
        Image.fromarray(frame).save(p)
        cell.thumb = p.name

    def thumb_path(self, cell: Cell) -> Path | None:
        return None if cell.thumb is None else self.root / "thumbs" / cell.thumb

    # -- minting -------------------------------------------------------
    def add(self, blob: bytes, measure: dict, *, parent: int | None, steps_from_parent: int = 0,
            frame: np.ndarray | None = None, rich: dict | None = None, tags: list | None = None,
            force: bool = False, actions=None) -> Cell | None:
        """Mint a cell if its key is new. Returns the new cell or None.
        ``force`` mints even when the key exists (e.g. a skill's handover
        states); such cells are retired from exploration selection."""
        key = self.schema.cell_key(measure)
        duplicate = key in self.cells
        if duplicate and not force:
            self.cells[key].visits += 1
            return None
        cid = len(self.by_id)
        scene = int(measure.get(self.schema.scene_field, -1))
        first = scene not in self.levels_seen
        depth = 0 if parent is None else self.by_id[parent].depth + 1
        c = Cell(id=cid, key=list(key), parent=parent, depth=depth, measure=dict(measure),
                 created_at=time.time(), blob="pending", first_of_level=first,
                 steps_from_parent=int(steps_from_parent), rich=rich, tags=list(tags or []),
                 retired=duplicate or force, scene=scene,
                 actions=[[int(x) for x in row] for row in actions] if actions is not None else None)
        self.by_id[cid] = c
        if not duplicate and not force:
            self.cells[key] = c
        self.levels_seen[c.level] = self.levels_seen.get(c.level, 0) + 1
        c.blob = self._queue_blob(cid, blob, parent, depth)
        if frame is not None:
            self.set_thumb(c, frame)
        if first:
            self.events.append({"t": c.created_at, "event": "new_level", "level": c.level,
                                "name": self.schema.scene_name(c.level), "cell": cid})
        return c

    def has(self, measure: dict) -> bool:
        return self.schema.cell_key(measure) in self.cells

    # -- selection -----------------------------------------------------
    def select(self, rng: np.random.Generator, k: int, focus: dict | None = None) -> list[Cell]:
        """Go-Explore selection: rarely-chosen cells first, shaped by the
        coach's focus: {"levels": {id: weight}, "prefer": "none|high|far|new|frontier",
        "near_cell": id, "near": [coords], "near_level": id, "exclude_levels": [...],
        "y_min": v, "y_max": v} (height filters use the schema's height field)."""
        cells = [c for c in self.by_id.values() if not c.retired]
        focus = focus or {}
        sch = self.schema
        lv_w = {int(kk): float(v) for kk, v in (focus.get("levels") or {}).items()}
        excl = {int(v) for v in (focus.get("exclude_levels") or [])}
        prefer = focus.get("prefer", "none")
        near = focus.get("near")
        near_level = focus.get("near_level")
        if focus.get("near_cell") is not None and int(focus["near_cell"]) in self.by_id:
            nc = self.by_id[int(focus["near_cell"])]
            if sch.has_place(nc.measure):
                near = list(sch.pos(nc.measure))
                near_level = nc.level
        y_min = focus.get("y_min")
        y_max = focus.get("y_max")
        hf = sch.height_field
        w = np.zeros(len(cells))
        now = time.time()
        density = None
        if prefer == "frontier" and cells:
            density = self._density(cells)
        for i, c in enumerate(cells):
            if c.level in excl:
                continue
            if hf and y_min is not None and float(c.measure.get(hf, 0.0)) < float(y_min):
                continue
            if hf and y_max is not None and float(c.measure.get(hf, 0.0)) > float(y_max):
                continue
            base = 1.0 / np.sqrt(1.0 + c.chosen)
            base *= lv_w.get(c.level, 1.0)
            if prefer == "high" and hf and hf in c.measure:
                base *= np.exp(float(c.measure[hf]) / 600.0)
            elif prefer == "far":
                base *= 1.0 + 0.1 * c.depth
            elif prefer == "new":
                base *= 1.0 + 4.0 * np.exp(-(now - c.created_at) / 300.0)
            elif prefer == "frontier" and density is not None:
                base *= 1.0 / (1.0 + 0.5 * density[i])
            if near is not None and (near_level is None or int(near_level) == c.level) and sch.has_place(c.measure):
                pc = sch.pos(c.measure)
                d = np.sqrt(sum((float(pc[j]) - float(near[j])) ** 2 for j in range(min(len(pc), len(near)))))
                base *= 1.0 + 4.0 * np.exp(-d / 800.0)
            w[i] = base
        if w.sum() <= 0:
            w[:] = 1.0
        p = w / w.sum()
        idx = rng.choice(len(cells), size=k, replace=True, p=p)
        out = [cells[i] for i in idx]
        for c in out:
            c.chosen += 1
        return out

    def survey_candidates(self, rng: np.random.Generator, k: int, focus: dict | None = None) -> list[Cell]:
        """k spatially spread frontier cells (few explored neighbours), for
        the coach to look at. Does not count as a selection."""
        focus = focus or {}
        sch = self.schema
        cells = [c for c in self.by_id.values() if not c.retired]
        if focus.get("level") is not None:
            cells = [c for c in cells if c.level == int(focus["level"])]
        hf = sch.height_field
        if hf and focus.get("y_min") is not None:
            cells = [c for c in cells if float(c.measure.get(hf, 0.0)) >= float(focus["y_min"])]
        if not cells:
            return []
        dens = self._density(cells)
        order = np.argsort(dens + rng.random(len(cells)) * 0.5)
        pool = [cells[i] for i in order[: max(k * 6, 24)]]
        chosen: list[Cell] = []
        while pool and len(chosen) < k:
            if not chosen or not sch.place_fields:
                chosen.append(pool.pop(0))
                continue

            def far(c):
                if not sch.has_place(c.measure):
                    return 0.0
                pc = sch.pos(c.measure)
                ds = [sum((pc[j] - sch.pos(o.measure)[j]) ** 2 for j in range(len(pc)))
                      for o in chosen if sch.has_place(o.measure)]
                return min(ds) if ds else 0.0
            best = max(range(len(pool)), key=lambda i: far(pool[i]))
            chosen.append(pool.pop(best))
        return chosen

    def _density(self, cells: list[Cell], radius: float = 450.0) -> np.ndarray:
        """Explored neighbours per cell (same scene), via a coarse grid hash.
        Cached; recomputed when the archive has grown by more than 5%.
        Without continuous place fields every cell counts as frontier."""
        n = len(cells)
        key = (cells[0].id, cells[-1].id) if cells else (None, None)     # which list this is (a scene filter differs)
        cached = getattr(self, "_density_cache", None)
        if cached is not None and cached[1] == key and cached[0] * 1.05 >= n and len(cached[2]) <= n:
            d = cached[2]
            if len(d) < n:
                d = np.concatenate([d, np.zeros(n - len(d))])
            return d
        sch = self.schema
        if not sch.place_fields or not all(sch.has_place(c.measure) for c in cells):
            density = np.zeros(n)
            self._density_cache = (n, key, density)
            return density
        pos = np.array([list(sch.pos(c.measure)) for c in cells])
        lev = np.array([c.level for c in cells])
        g = np.floor(pos / radius).astype(np.int64)
        buckets: dict[tuple, list[int]] = {}
        for i in range(n):
            buckets.setdefault((int(lev[i]),) + tuple(int(v) for v in g[i]), []).append(i)
        density = np.zeros(n)
        r2 = radius * radius
        dims = pos.shape[1]
        for i in range(n):
            cand: list[int] = []
            for off in itertools.product((-1, 0, 1), repeat=dims):
                cand.extend(buckets.get((int(lev[i]),) + tuple(int(g[i, j]) + off[j] for j in range(dims)), ()))
            if cand:
                d2 = ((pos[cand] - pos[i]) ** 2).sum(axis=1)
                density[i] = float((d2 < r2).sum()) - 1.0
        self._density_cache = (n, key, density)
        return density

    # -- structure -----------------------------------------------------
    def chain(self, cell: Cell | int) -> list[Cell]:
        c = cell if isinstance(cell, Cell) else self.by_id[cell]
        out = [c]
        while c.parent is not None:
            c = self.by_id[c.parent]
            out.append(c)
        return out[::-1]

    def tagged(self, tag: str) -> list[Cell]:
        return [c for c in self.by_id.values() if tag in (c.tags or [])]

    def cells_in_level(self, level: int) -> list[Cell]:
        return [c for c in self.by_id.values() if c.level == int(level) and not c.retired]

    def firsts(self) -> list[Cell]:
        return [c for c in self.by_id.values() if c.first_of_level]

    def key_has_route(self, measure: dict) -> bool:
        """Does any cell (active or retired) with this measure's key carry a recorded route?"""
        k = tuple(self.schema.cell_key(measure))
        return any(tuple(c.key) == k and c.actions for c in self.by_id.values())

    def route_actions(self, from_cell, to_cell) -> list | None:
        """The recorded babble from ``from_cell`` down its chain to ``to_cell``
        (``from_cell`` must be an ancestor). None when any segment on the way
        was minted before segments were recorded. This is the agent's own
        lucky experience, replayable as a self-demonstration."""
        a = self.by_id[from_cell] if isinstance(from_cell, int) else from_cell
        b = self.by_id[to_cell] if isinstance(to_cell, int) else to_cell
        segs = []
        c = b
        while c is not None and c.id != a.id:
            if c.actions is None:
                return None
            segs.append(c.actions)
            c = self.by_id.get(c.parent) if c.parent is not None else None
        if c is None:
            return None            # a is not an ancestor of b
        out = []
        for s in reversed(segs):
            out.extend(s)
        return out

    def demo_route(self, from_cell, goal, schema, radius: float = 250.0) -> tuple[list | None, Cell | None]:
        """A replayable route from ``from_cell`` to some archived state that
        satisfies ``goal`` (same scene, within ``radius``, the goal's raised
        counters met) - the goal cell itself or any descendant state like it.
        Returns (actions, target cell) or (None, None)."""
        start = self.by_id[from_cell] if isinstance(from_cell, int) else from_cell
        g = self.by_id[goal] if isinstance(goal, int) else goal
        raised = [f for f in schema.progress_fields if float(g.measure.get(f, 0) or 0) > 0]
        best = None
        for c in self.by_id.values():
            if c.level != g.level:
                continue
            if not all(float(c.measure.get(f, 0) or 0) >= float(g.measure.get(f, 0) or 0) for f in raised):
                continue
            if schema.place_fields and (not schema.has_place(c.measure) or schema.dist(c.measure, g.measure) > radius):
                continue
            route = self.route_actions(start, c)
            if route is not None and (best is None or len(route) < len(best[0])):
                best = (route, c)
        return best if best is not None else (None, None)

    def progress_firsts(self, fields=None) -> list[tuple[str, int, int, Cell]]:
        """Objectives reached: for each progress counter (the schema's, plus any
        ``fields`` the caller adds - the coach passes its detectors), the earliest
        cell where it first exceeded its root value (a star collected, a boss
        held, a HUD counter read from pixels). Returns (field, from, to, cell)."""
        out = []
        cells = [c for c in self.by_id.values() if not c.retired]
        names = list(self.schema.progress_fields) + [f for f in (fields or []) if f not in self.schema.progress_fields]
        for f in names:
            vals = [c.measure.get(f) for c in cells if isinstance(c.measure.get(f), (int, float))]
            if not vals:
                continue
            if any(f not in c.measure for c in cells):
                vals.append(0)          # a counter added mid-run (a detector): cells before it count as 0
            base = min(vals)
            seen = set()
            for c in sorted(cells, key=lambda c: c.id):
                v = c.measure.get(f)
                if isinstance(v, (int, float)) and v > base and v not in seen:
                    seen.add(v)
                    out.append((f, int(base), int(v), c))
        return out

    @property
    def active(self) -> int:
        return len(self.cells)

    def summary(self) -> dict:
        per_level = {}
        hf = self.schema.height_field
        for c in self.by_id.values():
            if c.retired:
                continue
            d = per_level.setdefault(c.level, {"name": self.schema.scene_name(c.level), "cells": 0, "y_min": 1e9,
                                               "y_max": -1e9, "first_cell": None, "max_depth": 0})
            d["cells"] += 1
            hv = float(c.measure.get(hf, 0.0)) if hf else 0.0
            d["y_min"] = min(d["y_min"], hv)
            d["y_max"] = max(d["y_max"], hv)
            d["max_depth"] = max(d["max_depth"], c.depth)
            if c.first_of_level:
                d["first_cell"] = c.id
        return {"cells": len(self.cells), "stored": len(self.by_id), "levels": per_level,
                "events": self.events[-20:], "disk_mb": round(self.bytes_written / 1e6, 1),
                "transitions": {k: len(v) for k, v in self.transitions.items()}}


__all__ = ["Archive", "Cell"]
