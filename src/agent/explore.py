"""Go-Explore discovery: return to an archived state, babble, archive firsts.

Runs blind (telemetry only) because the emulator is ~15x faster without
frame readback; thumbnails for new cells are captured lazily afterwards.
The coach shapes cell selection with a focus dict and reads the summary.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from agent import actions as A
from agent.archive import Archive
from agent.measure import in_world, level_name


class Babble:
    """Momentum-random pad: hold a direction, tap A now and then."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n = n
        self.rng = rng
        self.hold = np.zeros(n, dtype=int)
        self.stick = np.zeros(n, dtype=int)
        self.a_hold = np.zeros(n, dtype=int)

    def reset(self, i: int) -> None:
        self.hold[i] = 0
        self.a_hold[i] = 0

    def draw(self) -> np.ndarray:
        acts = np.zeros((self.n, A.N_HEADS), dtype=np.int64)
        for i in range(self.n):
            if self.hold[i] <= 0:
                u = self.rng.random()
                if u < 0.08:
                    self.stick[i] = 0
                else:
                    d = int(self.rng.integers(0, 8))
                    m = 2 if self.rng.random() < 0.75 else 1
                    self.stick[i] = 1 + 3 * d + m
                # mostly short segments; sometimes commit to a direction long
                # enough to push through a door or along a ledge
                mean = 25.0 if self.rng.random() < 0.3 else 6.0
                self.hold[i] = int(self.rng.geometric(1 / mean))
            self.hold[i] -= 1
            acts[i, 0] = self.stick[i]
            if self.a_hold[i] > 0:
                self.a_hold[i] -= 1
                acts[i, 1] = 1
            elif self.rng.random() < 0.08:
                self.a_hold[i] = int(self.rng.integers(1, 4))
                acts[i, 1] = 1
            acts[i, 2] = 1 if self.rng.random() < 0.02 else 0
            acts[i, 3] = 1 if self.rng.random() < 0.01 else 0
            acts[i, 4] = int(self.rng.integers(1, 5)) if self.rng.random() < 0.02 else 0
        return acts


class Explorer:
    def __init__(self, fleet, archive: Archive, out_dir: str | Path, *, log=print, seed: int = 0) -> None:
        self.fleet = fleet
        self.archive = archive
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.rng = np.random.default_rng(seed)
        self.babble = Babble(fleet.n, self.rng)
        if not archive.by_id:
            root = archive.add(fleet.boot_blob, fleet.boot_measure, parent=None, frame=fleet.boot_frame,
                               tags=["root"])
            log(f"explore: archive root = cell {root.id} {level_name(root.level)}")
        self._log_f = open(self.out / "explore.jsonl", "a", encoding="utf-8")

    def run(self, seconds: float, *, focus: dict | None = None, rollout_len: int = 100,
            thumbs: bool = True, max_thumbs_per_batch: int = 3, dwell: int = 3,
            max_new_per_env: int = 4) -> dict:
        """``dwell``: a new cell is minted only after its key has held for this
        many consecutive decisions - a place is somewhere you can stay, so
        mid-jump and mid-transition states do not become cells.
        ``max_new_per_env``: cells minted per env per rollout; the first ones
        found are the closest to a known state, and the rest will be found
        again from them. Keeps savestate traffic bounded."""
        from agent.measure import cell_key
        fleet, arch = self.fleet, self.archive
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
            starts = arch.select(self.rng, n, focus)
            fleet.load_many([(i, arch.blob(c)) for i, c in enumerate(starts)])
            parents = [c.id for c in starts]
            last_new = [0] * n
            alive = [True] * n
            held_key: list[tuple | None] = [None] * n
            held_for = [0] * n
            minted = [0] * n
            last_m: list[dict | None] = [dict(c.measure) for c in starts]
            for i in range(n):
                self.babble.reset(i)
            fresh: list[tuple[int, object]] = []
            for t in range(rollout_len):
                acts = self.babble.draw()
                measures, restarted = fleet.step_blind(acts)
                decisions += n
                for i in range(n):
                    if not alive[i]:
                        continue
                    if restarted[i]:
                        alive[i] = False
                        continue
                    m = measures[i]
                    if m["dead"]:
                        alive[i] = False
                        continue
                    if not in_world(m) or m["paused"]:
                        continue
                    k = cell_key(m)
                    lm = last_m[i]
                    if lm is None:
                        last_m[i] = dict(m)
                    elif int(lm["level"]) == int(m["level"]) and \
                            abs(m["x"] - lm["x"]) + abs(m["y"] - lm["y"]) + abs(m["z"] - lm["z"]) < 400.0:
                        # continuous motion in the same scene: this is the newest
                        # candidate transition point. A scene change or a position
                        # reset (the emulator zeroes Mario while a scene loads)
                        # leaves the previous point in place.
                        last_m[i] = dict(m)
                    if k == held_key[i]:
                        held_for[i] += 1
                    else:
                        held_key[i], held_for[i] = k, 1
                    new_scene = int(m["level"]) not in arch.levels_seen
                    if held_for[i] >= dwell and (minted[i] < max_new_per_env or new_scene) and not arch.has(m):
                        # a scene change: remember the last measure in the old
                        # scene - the exact point where the transition was
                        # triggered - so practices can reward progress through it
                        parent_cell = arch.by_id[parents[i]]
                        rich = None
                        if int(m["level"]) != parent_cell.level and last_m[i] is not None \
                                and int(last_m[i]["level"]) == parent_cell.level:
                            rich = {"entry_from": dict(last_m[i])}
                        c = arch.add(fleet.save(i), m, parent=parents[i], steps_from_parent=t - last_new[i], rich=rich)
                        if c is not None:
                            minted[i] += 1
                            fresh.append((i, c))
                            parents[i] = c.id
                            last_new[i] = t
                            if c.first_of_level:
                                ev = {"t": round(time.time() - t0, 1), "event": "new_level", "level": c.level,
                                      "name": level_name(c.level), "cell": c.id, "depth": c.depth}
                                new_level_events.append(ev)
                                self.log(f"explore: NEW SCENE {level_name(c.level)} (cell {c.id}, depth {c.depth})")
                if not any(alive):
                    break
            batches += 1
            if thumbs and fresh:
                # prioritize firsts, then newest; bounded per batch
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
            "levels_new": [level_name(l) for l in sorted(set(arch.levels_seen) - levels_before)],
            "new_level_events": new_level_events, "summary": arch.summary(),
        }
        self._log_f.write(json.dumps(rep) + "\n")
        self._log_f.flush()
        return rep

    def close(self) -> None:
        self._log_f.close()


__all__ = ["Explorer", "Babble"]
