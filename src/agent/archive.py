"""The savestate archive: every place the agent has reached, as a state.

Go-Explore's cell archive. A cell is a coarse key (scene + position bin)
with the savestate that first reached it, its measure, a thumbnail, and
its parent cell, so root->cell chains double as reverse-curriculum
ladders. Cells are only ever minted from states the agent reached from
the boot root.

Storage: index.json plus one file per cell. Keyframe cells hold the full
zlib savestate; other cells hold a zlib'd xor-delta against their parent
(neighbouring savestates share most bytes; deltas are ~40x smaller).
Compression and writes happen on a background thread, parent before
child, with backpressure, so the discovery loop never waits on zlib.
"""

from __future__ import annotations

import json
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from agent.measure import cell_key, level_name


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
    retired: bool = False   # duplicate under the current cell key; kept for chains only

    @property
    def level(self) -> int:
        return int(self.measure["level"])


class Archive:
    KEYFRAME_EVERY = 8
    MAX_PENDING = 48

    def __init__(self, root: str | Path, *, blob_cache: int = 96, writer_threads: int = 3) -> None:
        self.root = Path(root)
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
        # scene transitions are properties of the world, not of one chain:
        # "from scene A you enter scene B at about (x,y,z)". Learned by
        # practices from their own scene changes; shared by every skill.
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

    # -- scene transitions (world knowledge) ---------------------------
    @staticmethod
    def _tkey(from_level: int, to_level: int) -> str:
        return f"{int(from_level)}->{int(to_level)}"

    def note_transition(self, from_level: int, to_level: int, measure: dict, keep: int = 40) -> None:
        pts = self.transitions.setdefault(self._tkey(from_level, to_level), [])
        pts.append([float(measure["x"]), float(measure["y"]), float(measure["z"])])
        if len(pts) > keep:
            del pts[:-keep]

    def transition_point(self, from_level: int, to_level: int, min_n: int = 3) -> dict | None:
        """Mean recorded point (in the from-scene) where from->to was triggered."""
        pts = self.transitions.get(self._tkey(from_level, to_level))
        if not pts or len(pts) < min_n:
            return None
        arr = np.array(pts)
        mean = arr.mean(axis=0)
        spread = float(np.sqrt(((arr - mean) ** 2).sum(axis=1).mean()))
        return {"level": int(from_level), "x": float(mean[0]), "y": float(mean[1]), "z": float(mean[2]),
                "n": len(pts), "spread": spread}

    def load(self) -> None:
        """Load the index, recomputing keys under the current cell_key. When
        several stored cells fall into one key, the earliest stays active and
        the rest are retired (still resolvable for chains and blobs)."""
        data = json.loads((self.root / "index.json").read_text())
        retired = 0
        for d in sorted(data["cells"], key=lambda d: d["id"]):
            c = Cell(**d)
            c.key = list(cell_key(c.measure))
            c.retired = False
            self.by_id[c.id] = c
            k = tuple(c.key)
            if k in self.cells:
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
        """Wait for every queued blob write."""
        for f in list(self._futures.values()):
            f.result()

    def close(self) -> None:
        self.save()
        self._writer.shutdown(wait=True)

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
        # backpressure: never hold more than MAX_PENDING raw savestates in RAM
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
            force: bool = False) -> Cell | None:
        """Mint a cell if its key is new. Returns the new cell or None.
        ``force`` mints even when the key exists (e.g. a skill's handover
        states); such cells are retired from exploration selection."""
        key = cell_key(measure)
        duplicate = key in self.cells
        if duplicate and not force:
            self.cells[key].visits += 1
            return None
        cid = len(self.by_id)
        first = int(measure["level"]) not in self.levels_seen
        depth = 0 if parent is None else self.by_id[parent].depth + 1
        c = Cell(id=cid, key=list(key), parent=parent, depth=depth, measure=dict(measure),
                 created_at=time.time(), blob="pending", first_of_level=first,
                 steps_from_parent=int(steps_from_parent), rich=rich, tags=list(tags or []),
                 retired=duplicate)
        self.by_id[cid] = c
        if not duplicate:
            self.cells[key] = c
        self.levels_seen[c.level] = self.levels_seen.get(c.level, 0) + 1
        c.blob = self._queue_blob(cid, blob, parent, depth)
        if frame is not None:
            self.set_thumb(c, frame)
        if first:
            self.events.append({"t": c.created_at, "event": "new_level", "level": c.level,
                                "name": level_name(c.level), "cell": cid})
        return c

    def has(self, measure: dict) -> bool:
        return cell_key(measure) in self.cells

    # -- selection -----------------------------------------------------
    def select(self, rng: np.random.Generator, k: int, focus: dict | None = None) -> list[Cell]:
        """Go-Explore selection: rarely-chosen cells first, shaped by the
        coach's focus: {"levels": {id: weight}, "prefer": "none|high|far|new|frontier",
        "near": [x,y,z], "near_level": id, "exclude_levels": [...], "y_min": v, "y_max": v}"""
        cells = [c for c in self.by_id.values() if not c.retired]
        focus = focus or {}
        lv_w = {int(k): float(v) for k, v in (focus.get("levels") or {}).items()}
        excl = {int(v) for v in (focus.get("exclude_levels") or [])}
        prefer = focus.get("prefer", "none")
        near = focus.get("near")
        near_level = focus.get("near_level")
        if focus.get("near_cell") is not None and int(focus["near_cell"]) in self.by_id:
            nc = self.by_id[int(focus["near_cell"])]
            near = [nc.measure["x"], nc.measure["y"], nc.measure["z"]]
            near_level = nc.level
        y_min = focus.get("y_min")
        y_max = focus.get("y_max")
        w = np.zeros(len(cells))
        now = time.time()
        density = None
        if prefer == "frontier" and cells:
            density = self._density(cells)
        for i, c in enumerate(cells):
            if c.level in excl:
                continue
            if y_min is not None and c.measure["y"] < float(y_min):
                continue
            if y_max is not None and c.measure["y"] > float(y_max):
                continue
            base = 1.0 / np.sqrt(1.0 + c.chosen)
            base *= lv_w.get(c.level, 1.0)
            if prefer == "high":
                base *= np.exp((c.measure["y"] - 0.0) / 600.0)
            elif prefer == "far":
                base *= 1.0 + 0.1 * c.depth
            elif prefer == "new":
                base *= 1.0 + 4.0 * np.exp(-(now - c.created_at) / 300.0)
            elif prefer == "frontier" and density is not None:
                base *= 1.0 / (1.0 + 0.5 * density[i])
            if near is not None and (near_level is None or int(near_level) == c.level):
                d = np.sqrt((c.measure["x"] - near[0]) ** 2 + (c.measure["y"] - near[1]) ** 2 + (c.measure["z"] - near[2]) ** 2)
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
        cells = [c for c in self.by_id.values() if not c.retired]
        if focus.get("level") is not None:
            cells = [c for c in cells if c.level == int(focus["level"])]
        if focus.get("y_min") is not None:
            cells = [c for c in cells if c.measure["y"] >= float(focus["y_min"])]
        if not cells:
            return []
        dens = self._density(cells)
        order = np.argsort(dens + rng.random(len(cells)) * 0.5)
        pool = [cells[i] for i in order[: max(k * 6, 24)]]
        chosen: list[Cell] = []
        while pool and len(chosen) < k:
            if not chosen:
                chosen.append(pool.pop(0))
                continue
            def far(c):
                return min((c.measure["x"] - o.measure["x"]) ** 2 + (c.measure["z"] - o.measure["z"]) ** 2
                           + (c.measure["y"] - o.measure["y"]) ** 2 for o in chosen)
            best = max(range(len(pool)), key=lambda i: far(pool[i]))
            chosen.append(pool.pop(best))
        return chosen

    def _density(self, cells: list[Cell], radius: float = 450.0) -> np.ndarray:
        """Explored neighbours per cell (same scene), via a coarse grid hash.
        Cached; recomputed when the archive has grown by more than 5%."""
        n = len(cells)
        cached = getattr(self, "_density_cache", None)
        if cached is not None and cached[0] * 1.05 >= n:
            d = cached[1]
            if len(d) < n:
                d = np.concatenate([d, np.zeros(n - len(d))])
            return d
        pos = np.array([[c.measure["x"], c.measure["y"], c.measure["z"]] for c in cells])
        lev = np.array([c.level for c in cells])
        g = np.floor(pos / radius).astype(np.int64)
        buckets: dict[tuple, list[int]] = {}
        for i in range(n):
            buckets.setdefault((int(lev[i]), int(g[i, 0]), int(g[i, 1]), int(g[i, 2])), []).append(i)
        density = np.zeros(n)
        r2 = radius * radius
        for i in range(n):
            cand: list[int] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        cand.extend(buckets.get((int(lev[i]), int(g[i, 0]) + dx, int(g[i, 1]) + dy, int(g[i, 2]) + dz), ()))
            if cand:
                d2 = ((pos[cand] - pos[i]) ** 2).sum(axis=1)
                density[i] = float((d2 < r2).sum()) - 1.0
        self._density_cache = (n, density)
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

    @property
    def active(self) -> int:
        return len(self.cells)

    def summary(self) -> dict:
        per_level = {}
        for c in self.by_id.values():
            if c.retired:
                continue
            d = per_level.setdefault(c.level, {"name": level_name(c.level), "cells": 0, "y_min": 1e9, "y_max": -1e9,
                                               "first_cell": None, "max_depth": 0})
            d["cells"] += 1
            d["y_min"] = min(d["y_min"], c.measure["y"])
            d["y_max"] = max(d["y_max"], c.measure["y"])
            d["max_depth"] = max(d["max_depth"], c.depth)
            if c.first_of_level:
                d["first_cell"] = c.id
        return {"cells": len(self.cells), "stored": len(self.by_id), "levels": per_level,
                "events": self.events[-20:], "disk_mb": round(self.bytes_written / 1e6, 1)}


__all__ = ["Archive", "Cell"]
