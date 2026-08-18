"""The archive: every visually-distinct state reached, and how to return.

Go-Explore's contract, built for a 3D game from pixels only:

- A CELL is a leader-clustered bucket over pooled-gray frame vectors
  (tolerant matching, not exact hashing -- measured 2026-08-15: exact
  hashes on this substrate split almost every moving frame, while the
  noise floor between bit-identical states is 0.000, so a distance
  threshold separates the two regimes cleanly).
- An ANCHOR is a cell that also holds a savestate payload and the
  ACTION SEGMENT that produced it from its parent anchor. Anchors form
  a lineage tree back to the reset root: any anchor's full trajectory
  can be re-materialised by restore+replay, which is what the video and
  behavioral-cloning stages consume. Nothing per-decision is logged.
- Selection is over anchors: prefer those whose expansions keep finding
  new cells, spread over those already milked, with an optional
  external bias in [0,1] (a VLM's yes/no binding, attached by key).

The selection state is pixels-derived only. Telemetry snapshots ride on
anchors as EVAL fields for reporting and never enter selection.
"""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ge.cells import CellParams


@dataclass
class Anchor:
    anchor_id: int
    cell_id: int
    parent: int                    # anchor_id of parent, -1 for a root
    actions: list                  # factored action tuples, parent -> here
    depth: int                     # decisions from root along the lineage
    state_file: str
    frame_file: str
    found_at: float
    chosen: int = 0
    yield_ema: float = 1.0         # new cells per expansion, decayed
    bias: float = 0.0              # external (VLM) bias, [0, 1]
    pos_eval: tuple = ()           # telemetry, EVAL/reporting only
    scene_eval: tuple = ()
    rollout: int = -1              # traj file holding the discovery segment
    offset: int = -1               # decisions into that rollout

    def meta(self) -> dict:
        return {
            "anchor_id": self.anchor_id, "cell_id": self.cell_id,
            "parent": self.parent, "n_actions": len(self.actions),
            "depth": self.depth, "state_file": self.state_file,
            "frame_file": self.frame_file, "found_at": self.found_at,
            "chosen": self.chosen, "yield_ema": round(self.yield_ema, 4),
            "bias": round(self.bias, 4),
            "pos_eval": list(self.pos_eval), "scene_eval": list(self.scene_eval),
            "rollout": self.rollout, "offset": self.offset,
        }


class Archive:
    def __init__(self, root: Path, dim: int, tau: float = 1.0,
                 anchor_tau: float = 1.4, capacity: int = 400_000,
                 max_anchors: int = 12_000,
                 params: CellParams | None = None) -> None:
        self.root = Path(root)
        (self.root / "states").mkdir(parents=True, exist_ok=True)
        (self.root / "frames").mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.tau = float(tau)
        self.anchor_tau = float(anchor_tau)
        self.capacity = int(capacity)
        self.max_anchors = int(max_anchors)
        self.centroids = np.zeros((capacity, dim), dtype=np.float32)
        self.visits = np.zeros(capacity, dtype=np.int64)
        self.n_cells = 0
        self.anchors: list[Anchor] = []
        self.anchor_cells: list[int] = []   # cell ids that are anchors
        self.actions_log = open(self.root / "anchors.jsonl", "a",
                                encoding="ascii")
        self._torch = None
        self._gpu = None
        self._live_t = None
        if not (self.root / "params.json").exists():
            (self.root / "params.json").write_text(json.dumps({
                "dim": dim, "tau": tau, "anchor_tau": anchor_tau,
                "cell_params": (params.meta() if params else None)},
                ), encoding="ascii")

    # -- matching ------------------------------------------------------
    def _ensure_torch(self) -> bool:
        if self._torch is False:
            return False
        if self._torch is None:
            try:
                import torch
            except Exception:
                self._torch = False
                return False
            self._torch = torch
            self._gpu = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu")
            # preallocated at capacity: minting is an in-place row write,
            # never a rebuild (a rebuild per mint is quadratic in cells)
            self._live_t = torch.zeros((self.capacity, self.dim),
                                       dtype=torch.float32, device=self._gpu)
            if self.n_cells:
                self._live_t[:self.n_cells] = torch.from_numpy(
                    self.centroids[:self.n_cells].copy()).to(self._gpu)
        return True

    def _distances(self, vecs: np.ndarray) -> np.ndarray:
        """[B, n_cells] L2 distances, on GPU past a small count."""

        if self.n_cells == 0:
            return np.full((vecs.shape[0], 0), np.inf, dtype=np.float32)
        if self.n_cells > 2_000 and self._ensure_torch():
            torch = self._torch
            q = torch.from_numpy(np.ascontiguousarray(vecs)).to(self._gpu)
            d = torch.cdist(q, self._live_t[:self.n_cells])
            return d.cpu().numpy()
        live = self.centroids[:self.n_cells]
        diffs = vecs[:, None, :] - live[None, :, :]
        return np.sqrt((diffs * diffs).sum(axis=2))

    def match(self, vecs: np.ndarray) -> list[dict]:
        """Assign each pooled vector to a cell; report novelty and
        whether the state deserves an anchor (far from every anchor)."""

        out = []
        dists = self._distances(vecs.astype(np.float32))
        minted: list[int] = []
        batch_anchor: list[int] = []   # cells this CALL declared
        # anchor-worthy: spacing must count them too, or two frames
        # 1.5 units apart in one fleet step both earn anchor=True
        # under anchor_tau=3 (owner's audit, reproduced)
        for b in range(vecs.shape[0]):
            row = dists[b] if dists.shape[1] else np.array([np.inf])
            best = int(np.argmin(row)) if dists.shape[1] else -1
            best_d = float(row[best]) if dists.shape[1] else np.inf
            # cells minted EARLIER IN THIS CALL are cells too: the
            # batch distance matrix predates them, so without this
            # check two identical frames in one fleet step mint two
            # cells (audit 2026-08-17, reproduced) -- inflating
            # novelty counts, attempt scores, and the store itself
            for idx in minted:
                d = float(np.linalg.norm(
                    vecs[b].astype(np.float32) - self.centroids[idx]))
                if d < best_d:
                    best, best_d = idx, d
            if best_d <= self.tau:
                self.visits[best] += 1
                gap = np.inf
                if self.anchor_cells and dists.shape[1]:
                    gap = float(np.min(row[self.anchor_cells]))
                out.append({"cell": best, "new": False, "anchor": False,
                            "dist": best_d, "anchor_gap": gap})
                continue
            cell = self._mint_cell(vecs[b])
            minted.append(cell)
            anchor_far = len(self.anchors) < self.max_anchors
            if anchor_far and self.anchor_cells and dists.shape[1]:
                # the row already holds distances to every existing cell,
                # and every anchor IS a cell -- no recompute
                anchor_far = bool(
                    float(np.min(row[self.anchor_cells])) > self.anchor_tau)
            if anchor_far:
                for idx in batch_anchor:
                    if float(np.linalg.norm(
                            vecs[b].astype(np.float32)
                            - self.centroids[idx])) <= self.anchor_tau:
                        anchor_far = False
                        break
            if anchor_far:
                batch_anchor.append(cell)
            out.append({"cell": cell, "new": True, "anchor": anchor_far,
                        "dist": best_d, "anchor_gap": np.inf})
        return out

    def _mint_cell(self, vec: np.ndarray) -> int:
        if self.n_cells >= self.capacity:
            raise RuntimeError("archive cell capacity reached")
        idx = self.n_cells
        self.centroids[idx] = vec
        self.visits[idx] = 1
        self.n_cells += 1
        if self._torch not in (None, False) and self._live_t is not None:
            self._live_t[idx] = self._torch.from_numpy(
                vec.astype(np.float32)).to(self._gpu)
        return idx

    # -- anchors -------------------------------------------------------
    def add_anchor(self, cell_id: int, parent: int, actions: list,
                   payload: bytes, frame_jpg: bytes,
                   pos_eval: tuple = (), scene_eval: tuple = (),
                   rollout: int = -1, offset: int = -1) -> Anchor:
        anchor_id = len(self.anchors)
        state_file = f"states/a{anchor_id:06d}.state.z"
        frame_file = f"frames/a{anchor_id:06d}.jpg"
        (self.root / state_file).write_bytes(zlib.compress(payload, 1))
        (self.root / frame_file).write_bytes(frame_jpg)
        depth = 0
        if parent >= 0:
            depth = self.anchors[parent].depth + len(actions)
        anchor = Anchor(anchor_id=anchor_id, cell_id=cell_id, parent=parent,
                        actions=list(actions), depth=depth,
                        state_file=state_file, frame_file=frame_file,
                        found_at=time.time(), pos_eval=tuple(pos_eval),
                        scene_eval=tuple(scene_eval),
                        rollout=int(rollout), offset=int(offset))
        self.anchors.append(anchor)
        self.anchor_cells.append(cell_id)
        self.actions_log.write(json.dumps(
            {**anchor.meta(), "actions": anchor.actions}) + "\n")
        self.actions_log.flush()
        return anchor

    def payload(self, anchor: Anchor) -> bytes:
        return zlib.decompress((self.root / anchor.state_file).read_bytes())

    def select(self, rng: np.random.Generator,
               bias_weight: float = 2.0, recency_pool: int = 100,
               recency_boost: float = 3.0) -> Anchor:
        """Weighted draw toward the spatial frontier.

        The currency of `yield_ema` is NEW ANCHORS per expansion (view
        cells mint everywhere and carry no direction; an anchor only
        mints beyond the explored envelope). Newest anchors get a flat
        boost -- the frontier IS the newest stratum -- and an external
        bias multiplies on top.
        """

        n = len(self.anchors)
        if n == 0:
            raise RuntimeError("no anchors to select")
        w = np.empty(n, dtype=np.float64)
        newest = n - int(recency_pool)
        for i, a in enumerate(self.anchors):
            w[i] = ((0.05 + a.yield_ema) / np.sqrt(1.0 + a.chosen)
                    * (1.0 + bias_weight * a.bias)
                    * (recency_boost if i >= newest else 1.0))
        # a floor of uniform choice keeps every anchor reachable
        roll = rng.random()
        if roll < 0.1:
            return self.anchors[int(rng.integers(n))]
        if roll < 0.25 and n > 32:
            # BIAS-ELITE: the reasoner's yes/no bindings pick states
            # worth RETURNING to, and those picks must not age out
            # under the flood of fresh anchors. Top-32 by bias, spread
            # by how little each has been milked.
            by_bias = sorted(range(n), key=lambda i: (
                -self.anchors[i].bias, self.anchors[i].chosen))
            elite = [i for i in by_bias[:32] if self.anchors[i].bias > 0]
            if elite:
                we = np.array([1.0 / np.sqrt(1.0 + self.anchors[i].chosen)
                               for i in elite])
                we /= we.sum()
                return self.anchors[int(rng.choice(elite, p=we))]
        if roll < 0.6 and n > 64:
            # ELITE DRAW: half of all expansions go to the top-64 by
            # weight. In a large archive the frontier's few high-weight
            # anchors otherwise get diluted to a draw every quarter hour,
            # and a ratchet that is rarely attempted rarely advances.
            elite = np.argpartition(w, -64)[-64:]
            we = w[elite] / w[elite].sum()
            return self.anchors[int(rng.choice(elite, p=we))]
        w = w / w.sum()
        return self.anchors[int(rng.choice(n, p=w))]

    def report_expansion(self, anchor: Anchor, new_cells: int) -> None:
        anchor.chosen += 1
        anchor.yield_ema = 0.7 * anchor.yield_ema + 0.3 * float(new_cells)

    def lineage(self, anchor: Anchor) -> list[Anchor]:
        chain = [anchor]
        while chain[-1].parent >= 0:
            chain.append(self.anchors[chain[-1].parent])
        return list(reversed(chain))

    # -- persistence / reporting --------------------------------------
    def snapshot(self) -> dict:
        depths = [a.depth for a in self.anchors] or [0]
        return {
            "cells": self.n_cells, "anchors": len(self.anchors),
            "max_depth": max(depths),
            "mean_yield": (round(float(np.mean(
                [a.yield_ema for a in self.anchors])), 3)
                if self.anchors else None),
        }

    def save_meta(self, block: bool = False) -> None:
        # concurrency + atomicity (audit 2026-08-16): overlapping
        # daemon saves interleaving on the same paths corrupt the
        # program-level archive; a daemon dying mid-write at process
        # exit truncates it. Non-blocking skip when a save is already
        # running; tmp + os.replace so readers never see a torn file.
        lock = getattr(self, "_save_lock", None)
        if lock is None:
            import threading
            lock = self._save_lock = threading.Lock()
        if not lock.acquire(blocking=block):
            return
        try:
            import os
            rows = [a.meta() for a in self.anchors]
            tmp_j = self.root / "anchors-snapshot.json.tmp"
            tmp_j.write_text(
                json.dumps({"snapshot": self.snapshot(),
                            "anchors": rows}), encoding="ascii")
            os.replace(tmp_j, self.root / "anchors-snapshot.json")
            tmp_c = self.root / "cells.npz.tmp"
            with open(tmp_c, "wb") as fh:
                np.savez_compressed(
                    fh, centroids=self.centroids[:self.n_cells],
                    visits=self.visits[:self.n_cells])
            os.replace(tmp_c, self.root / "cells.npz")
        finally:
            lock.release()

    @classmethod
    def load(cls, root: Path, require_cells: bool = True,
             **overrides) -> "Archive":
        """Load; `overrides` (tau, anchor_tau, capacity, max_anchors)
        replace the stored values and are persisted for the next load."""

        root = Path(root)
        params = json.loads((root / "params.json").read_text(encoding="ascii"))
        merged = {"tau": float(params["tau"]),
                  "anchor_tau": float(params["anchor_tau"]),
                  "capacity": int(params.get("capacity", 400_000)),
                  "max_anchors": int(params.get("max_anchors", 12_000))}
        merged.update({k: v for k, v in overrides.items() if v is not None})
        params.update(merged)
        (root / "params.json").write_text(json.dumps(params),
                                          encoding="ascii")
        archive = cls(root, dim=int(params["dim"]), **merged)
        if require_cells or (root / "cells.npz").exists():
            blob = np.load(root / "cells.npz")
            n = blob["centroids"].shape[0]
            archive.centroids[:n] = blob["centroids"]
            archive.visits[:n] = blob["visits"]
            archive.n_cells = n
        snap = json.loads((root / "anchors-snapshot.json").read_text(
            encoding="ascii"))
        actions = {}
        with open(root / "anchors.jsonl", encoding="ascii") as fh:
            for line in fh:
                row = json.loads(line)
                actions[row["anchor_id"]] = row["actions"]
        for meta in snap["anchors"]:
            anchor = Anchor(
                anchor_id=meta["anchor_id"], cell_id=meta["cell_id"],
                parent=meta["parent"], actions=actions[meta["anchor_id"]],
                depth=meta["depth"], state_file=meta["state_file"],
                frame_file=meta["frame_file"], found_at=meta["found_at"],
                chosen=meta["chosen"], yield_ema=meta["yield_ema"],
                bias=meta.get("bias", 0.0),
                pos_eval=tuple(meta.get("pos_eval", ())),
                scene_eval=tuple(meta.get("scene_eval", ())),
                rollout=int(meta.get("rollout", -1)),
                offset=int(meta.get("offset", -1)))
            archive.anchors.append(anchor)
            archive.anchor_cells.append(anchor.cell_id)
        return archive
