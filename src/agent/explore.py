"""Go-Explore discovery: return to an archived state, babble, archive firsts.

Runs blind (measures only) where the adapter offers it, because the
emulator is ~15x faster without frame readback; thumbnails for new cells
are captured lazily afterwards. The coach shapes cell selection with a
focus dict and reads the summary. Nothing here knows the game: the pad
comes from the GameSpec's ActionSpace, places from its MeasureSchema.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from agent.archive import Archive
from agent.gamespec import ActionSpace


class Babble:
    """Momentum-random actions for any factored action space: each head
    holds a value for a geometric number of decisions; two-way heads
    (buttons) are tapped occasionally rather than held."""

    def __init__(self, n: int, rng: np.random.Generator, space: ActionSpace, *,
                 hold_mean: float = 6.0, long_hold_mean: float = 25.0, long_p: float = 0.3,
                 tap_p: float = 0.06) -> None:
        self.n = n
        self.rng = rng
        self.space = space
        self.hold = np.zeros((n, space.n_heads), dtype=int)
        self.value = np.zeros((n, space.n_heads), dtype=np.int64)
        self.hold_mean = hold_mean
        self.long_hold_mean = long_hold_mean
        self.long_p = long_p
        self.tap_p = tap_p

    def reset(self, i: int) -> None:
        self.hold[i] = 0
        self.value[i] = 0

    def draw(self) -> np.ndarray:
        acts = np.zeros((self.n, self.space.n_heads), dtype=np.int64)
        for i in range(self.n):
            for h, head in enumerate(self.space.heads):
                if head.kind != "axis":
                    # a button (or a button group like the camera keys): short taps, otherwise released
                    if self.hold[i, h] > 0:
                        self.hold[i, h] -= 1
                        acts[i, h] = self.value[i, h]
                    elif self.rng.random() < (self.tap_p if head.size <= 2 else 0.4 * self.tap_p):
                        # button groups (a camera cluster) are tapped more rarely: every tap changes the view
                        self.hold[i, h] = int(self.rng.integers(0, 3))
                        self.value[i, h] = 1 if head.size <= 2 else int(self.rng.integers(1, head.size))
                        acts[i, h] = self.value[i, h]
                    continue
                if self.hold[i, h] <= 0:
                    # mostly move; sometimes commit to a direction long enough
                    # to push through a door or along a ledge
                    self.value[i, h] = 0 if self.rng.random() < 0.08 else int(self.rng.integers(1, head.size))
                    mean = self.long_hold_mean if self.rng.random() < self.long_p else self.hold_mean
                    self.hold[i, h] = int(self.rng.geometric(1.0 / mean))
                self.hold[i, h] -= 1
                acts[i, h] = self.value[i, h]
        return acts


class Explorer:
    def __init__(self, fleet, archive: Archive, out_dir: str | Path, *, log=print, seed: int = 0, approach=None) -> None:
        self.fleet = fleet
        self.approach = approach     # no restore: learned skills play us to the frontier before babbling
        self.archive = archive
        self.schema = archive.schema
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.rng = np.random.default_rng(seed)
        self.babble = Babble(fleet.n, self.rng, fleet.spec.actions)
        if not archive.by_id:
            root = archive.add(getattr(fleet, "boot_blob", None) or b"", fleet.boot_measure, parent=None, frame=fleet.boot_frame,
                               tags=["root"])
            log(f"explore: archive root = cell {root.id} {self.schema.scene_name(root.level)}")
        self._log_f = open(self.out / "explore.jsonl", "a", encoding="utf-8")

    def _raises_counter(self, m: dict) -> bool:
        """Does this measure carry a progress counter above the archive root's value?"""
        root = self.archive.by_id.get(min(self.archive.by_id)) if self.archive.by_id else None
        if root is None:
            return False
        for f in self.schema.progress_fields:
            try:
                if float(m.get(f, 0) or 0) > float(root.measure.get(f, 0) or 0):
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    @staticmethod
    def _step(fleet, acts):
        """Blind (measures only) where the adapter offers it; sighted otherwise -
        a TV-mode fleet has no measure without a frame."""
        blind = getattr(fleet, "step_blind", None)
        if blind is not None:
            return blind(acts)
        res = fleet.step(acts)
        return res.measures, list(res.restarted)

    def _approach_starts(self, n: int, max_steps: int = 3000):
        """No restore: restart every instance and let the approach (the learned
        skill chain) play each to where the leg of known world ends; babble
        starts there. Returns (parent cells, start measures)."""
        fleet, arch, schema = self.fleet, self.archive, self.schema
        ap = self.approach
        for i in range(n):
            ap.begin(i)
        frames = np.stack([fleet.current(i)[0] for i in range(n)])
        measures = [fleet.current(i)[1] for i in range(n)]
        prev = frames.copy()
        arrived = [False] * n
        neutral = fleet.spec.actions.neutral()
        for _ in range(max_steps):
            if all(arrived):
                break
            acts = np.stack([neutral] * n).astype(np.int64)
            for i in range(n):
                if arrived[i]:
                    continue
                a, done = ap.act(i, frames[i], prev[i], measures[i])
                if done:
                    arrived[i] = True
                elif a is not None:
                    acts[i] = a
            res = fleet.step(acts)
            for i in range(n):
                if arrived[i]:
                    continue
                v = "restart" if res.restarted[i] else ap.after_step(i, res.measures[i])
                if v == "arrived":
                    arrived[i] = True
                elif v == "restart":
                    ap.begin(i)
                    fr, mm = fleet.current(i)
                    res.frames[i] = fr
                    res.measures[i] = mm
            prev, frames = frames, res.frames
            measures = res.measures
        root = arch.by_id[min(arch.by_id)]
        parents = []
        for m in measures:
            c = arch.cells.get(tuple(schema.cell_key(m))) if m.get("valid", True) else None
            parents.append(c if c is not None else root)
        return parents, [dict(m) for m in measures]

    def run(self, seconds: float, *, focus: dict | None = None, rollout_len: int = 100,
            thumbs: bool = True, max_thumbs_per_batch: int = 3, dwell: int = 3,
            max_new_per_env: int = 4) -> dict:
        """``dwell``: a new cell is minted only after its key has held for this
        many consecutive decisions - a place is somewhere you can stay, so
        mid-jump and mid-transition states do not become cells.
        ``max_new_per_env``: cells minted per env per rollout; the first ones
        found are the closest to a known state, and the rest will be found
        again from them. Keeps savestate traffic bounded."""
        fleet, arch, schema = self.fleet, self.archive, self.schema
        n = fleet.n
        t0 = time.time()
        deadline = t0 + float(seconds)
        cells_before = len(arch.by_id)
        levels_before = set(arch.levels_seen)
        decisions = 0
        batches = 0
        last_log = t0
        last_save = t0
        new_level_events: list[dict] = []
        while time.time() < deadline:
            if self.approach is not None:
                starts, start_measures = self._approach_starts(n)
            else:
                starts = arch.select(self.rng, n, focus)
                fleet.load_many([(i, arch.blob(c)) for i, c in enumerate(starts)])
                start_measures = [dict(c.measure) for c in starts]
            parents = [c.id for c in starts]
            last_new = [0] * n
            alive = [True] * n
            held_key: list[tuple | None] = [None] * n
            held_for = [0] * n
            minted = [0] * n
            seg: list[list] = [[] for _ in range(n)]      # babble since the last mint, per env
            last_m: list[dict | None] = [dict(sm) for sm in start_measures]
            for i in range(n):
                self.babble.reset(i)
            fresh: list[tuple[int, object]] = []
            for t in range(rollout_len):
                acts = self.babble.draw()
                measures, restarted = self._step(fleet, acts)
                for i in range(n):
                    if alive[i]:
                        seg[i].append([int(x) for x in acts[i]])
                decisions += n
                for i in range(n):
                    if not alive[i]:
                        continue
                    if restarted[i]:
                        alive[i] = False
                        continue
                    m = measures[i]
                    if schema.death_field and m.get(schema.death_field):
                        alive[i] = False
                        continue
                    if not schema.playable(m) or (schema.pause_field and m.get(schema.pause_field)):
                        continue
                    k = schema.cell_key(m)
                    lm = last_m[i]
                    scene_now = int(m.get(schema.scene_field, -1))
                    if lm is None:
                        last_m[i] = dict(m)
                    elif int(lm.get(schema.scene_field, -1)) == scene_now and schema.dist(lm, m) < 400.0:
                        # continuous motion in the same scene: this is the newest
                        # candidate transition point. A scene change or a position
                        # reset (some engines zero the avatar while a scene loads)
                        # leaves the previous point in place.
                        last_m[i] = dict(m)
                    if k == held_key[i]:
                        held_for[i] += 1
                    else:
                        held_key[i], held_for[i] = k, 1
                    new_scene = scene_now not in arch.levels_seen
                    # an objective state (a raised progress counter) reached with a recorded route is worth a cell even
                    # when its key is known: the known cell may predate route recording, and the route is the point
                    routed_objective = (seg[i] and held_for[i] >= dwell and arch.has(m)
                                        and self._raises_counter(m) and not arch.key_has_route(m))
                    if held_for[i] >= dwell and (minted[i] < max_new_per_env or new_scene) and (not arch.has(m) or routed_objective):
                        parent_cell = arch.by_id[parents[i]]
                        rich = None
                        if scene_now != parent_cell.level and last_m[i] is not None \
                                and int(last_m[i].get(schema.scene_field, -1)) == parent_cell.level:
                            rich = {"entry_from": dict(last_m[i])}
                            arch.note_transition(parent_cell.level, scene_now, last_m[i])
                        blob = fleet.save(i) if hasattr(fleet, "save") else b""      # no restore: a place, not a start
                        c = arch.add(blob, m, parent=parents[i], steps_from_parent=len(seg[i]), rich=rich,
                                     actions=seg[i], force=bool(routed_objective))   # a routed duplicate is kept retired
                        if c is not None:
                            minted[i] += 1
                            seg[i] = []
                            fresh.append((i, c))
                            parents[i] = c.id
                            last_new[i] = t
                            if c.first_of_level:
                                ev = {"t": round(time.time() - t0, 1), "event": "new_level", "level": c.level,
                                      "name": schema.scene_name(c.level), "cell": c.id, "depth": c.depth}
                                new_level_events.append(ev)
                                self.log(f"explore: NEW SCENE {schema.scene_name(c.level)} (cell {c.id}, depth {c.depth})")
                if not any(alive):
                    break
            batches += 1
            if thumbs and fresh and hasattr(fleet, "load"):
                fresh.sort(key=lambda ic: (not ic[1].first_of_level, -ic[1].id))
                for i, c in fresh[:max_thumbs_per_batch]:
                    try:
                        fleet.load(i, arch.blob(c))
                        arch.set_thumb(c, fleet.snapshot(i))
                    except Exception as e:  # noqa: BLE001
                        self.log(f"explore: thumbnail failed for cell {c.id}: {e}")
            now = time.time()
            if now - last_save > 30.0:
                arch.save()
                last_save = now
            if now - last_log > 15.0:
                last_log = now
                rate = decisions / (now - t0)
                self.log(f"explore: {arch.active} cells (+{len(arch.by_id) - cells_before}), "
                         f"{batches} batches, {rate:.0f} dec/s, {arch.bytes_written / 1e6:.0f} MB, "
                         f"levels {sorted(arch.levels_seen)}")
        arch.save()
        elapsed = time.time() - t0
        rep = {
            "elapsed_s": round(elapsed, 1), "decisions": decisions, "decisions_per_s": round(decisions / max(1e-6, elapsed)),
            "batches": batches, "cells_total": len(arch.by_id), "cells_new": len(arch.by_id) - cells_before,
            "levels_new": [schema.scene_name(level) for level in sorted(set(arch.levels_seen) - levels_before)],
            "new_level_events": new_level_events, "summary": arch.summary(),
        }
        self._log_f.write(json.dumps(rep) + "\n")
        self._log_f.flush()
        return rep

    def close(self) -> None:
        self._log_f.close()


__all__ = ["Explorer", "Babble"]
