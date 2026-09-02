"""The savestate archive: every place the agent has reached, as a state.

Go-Explore's cell archive. A cell is a coarse key (scene + position bin)
with the savestate that first reached it, its measure, a thumbnail, and
its parent cell, so root->cell chains double as reverse-curriculum
ladders. Cells are only ever minted from states the agent reached from
the boot root. Index is JSON, blobs are zlib on disk with a small LRU.
"""

from __future__ import annotations

import json
import time
import zlib
from collections import OrderedDict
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

    @property
    def level(self) -> int:
        return int(self.measure["level"])


class Archive:
    def __init__(self, root: str | Path, *, blob_cache: int = 64) -> None:
        self.root = Path(root)
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        (self.root / "thumbs").mkdir(parents=True, exist_ok=True)
        self.cells: dict[tuple, Cell] = {}
        self.by_id: dict[int, Cell] = {}
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cache_n = int(blob_cache)
        self.levels_seen: dict[int, int] = {}
        self.events: list[dict] = []
        if (self.root / "index.json").exists():
            self.load()

    # -- persistence ---------------------------------------------------
    def save(self) -> None:
        data = {"cells": [asdict(c) for c in self.by_id.values()], "events": self.events[-500:]}
        tmp = self.root / "index.json.tmp"
        tmp.write_text(json.dumps(data))
        tmp.replace(self.root / "index.json")

    def load(self) -> None:
        data = json.loads((self.root / "index.json").read_text())
        for d in data["cells"]:
            c = Cell(**d)
            self.by_id[c.id] = c
            self.cells[tuple(c.key)] = c
            self.levels_seen[c.level] = self.levels_seen.get(c.level, 0) + 1
        self.events = list(data.get("events", []))

    # -- blobs ---------------------------------------------------------
    def _write_blob(self, cid: int, blob: bytes) -> str:
        p = self.root / "blobs" / f"{cid:06d}.z"
        p.write_bytes(zlib.compress(blob, 1))
        return p.name

    def blob(self, cell: Cell | int) -> bytes:
        cid = cell if isinstance(cell, int) else cell.id
        b = self._cache.get(cid)
        if b is None:
            b = zlib.decompress((self.root / "blobs" / self.by_id[cid].blob).read_bytes())
            self._cache[cid] = b
            if len(self._cache) > self._cache_n:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(cid)
        return b

    def set_thumb(self, cell: Cell, frame: np.ndarray) -> None:
        from PIL import Image
        p = self.root / "thumbs" / f"{cell.id:06d}.png"
        Image.fromarray(frame).save(p)
        cell.thumb = p.name

    def thumb_path(self, cell: Cell) -> Path | None:
        return None if cell.thumb is None else self.root / "thumbs" / cell.thumb

    # -- minting -------------------------------------------------------
    def add(self, blob: bytes, measure: dict, *, parent: int | None, steps_from_parent: int = 0,
            frame: np.ndarray | None = None, rich: dict | None = None, tags: list | None = None) -> Cell | None:
        """Mint a cell if its key is new. Returns the new cell or None."""
        key = cell_key(measure)
        if key in self.cells:
            self.cells[key].visits += 1
            return None
        cid = len(self.by_id)
        first = int(measure["level"]) not in self.levels_seen
        depth = 0 if parent is None else self.by_id[parent].depth + 1
        c = Cell(id=cid, key=list(key), parent=parent, depth=depth, measure=dict(measure),
                 created_at=time.time(), blob=self._write_blob(cid, blob), first_of_level=first,
                 steps_from_parent=int(steps_from_parent), rich=rich, tags=list(tags or []))
        self.by_id[cid] = c
        self.cells[key] = c
        self.levels_seen[c.level] = self.levels_seen.get(c.level, 0) + 1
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
        coach's focus: {"levels": {id: weight}, "prefer": "none|high|far|new",
        "near": [x,y,z], "near_level": id, "exclude_levels": [...]}"""
        cells = list(self.by_id.values())
        focus = focus or {}
        lv_w = {int(k): float(v) for k, v in (focus.get("levels") or {}).items()}
        excl = {int(v) for v in (focus.get("exclude_levels") or [])}
        prefer = focus.get("prefer", "none")
        near = focus.get("near")
        near_level = focus.get("near_level")
        y_min = focus.get("y_min")
        y_max = focus.get("y_max")
        w = np.zeros(len(cells))
        now = time.time()
        density = None
        if prefer == "frontier" and cells:
            # neighbours within ~2 cells in the same scene: boundary cells have few
            pos = np.array([[c.measure["x"], c.measure["y"], c.measure["z"]] for c in cells])
            lev = np.array([c.level for c in cells])
            density = np.zeros(len(cells))
            for i in range(len(cells)):
                same = lev == lev[i]
                d2 = ((pos[same] - pos[i]) ** 2).sum(axis=1)
                density[i] = float((d2 < 450.0 ** 2).sum()) - 1.0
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
        idx = rng.choice(len(cells), size=k, replace=len(cells) < k or True, p=p)
        out = [cells[i] for i in idx]
        for c in out:
            c.chosen += 1
        return out

    # -- structure -----------------------------------------------------
    def chain(self, cell: Cell | int) -> list[Cell]:
        c = cell if isinstance(cell, Cell) else self.by_id[cell]
        out = [c]
        while c.parent is not None:
            c = self.by_id[c.parent]
            out.append(c)
        return out[::-1]

    def cells_in_level(self, level: int) -> list[Cell]:
        return [c for c in self.by_id.values() if c.level == int(level)]

    def firsts(self) -> list[Cell]:
        return [c for c in self.by_id.values() if c.first_of_level]

    def summary(self) -> dict:
        per_level = {}
        for c in self.by_id.values():
            d = per_level.setdefault(c.level, {"name": level_name(c.level), "cells": 0, "y_min": 1e9, "y_max": -1e9,
                                               "first_cell": None, "max_depth": 0})
            d["cells"] += 1
            d["y_min"] = min(d["y_min"], c.measure["y"])
            d["y_max"] = max(d["y_max"], c.measure["y"])
            d["max_depth"] = max(d["max_depth"], c.depth)
            if c.first_of_level:
                d["first_cell"] = c.id
        return {"cells": len(self.by_id), "levels": per_level, "events": self.events[-20:]}


__all__ = ["Archive", "Cell"]
