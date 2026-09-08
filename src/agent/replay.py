"""Replay: the agent's own experience, ready for hindsight goals on the screen.

Without state restore there are no episodes to reset into; each instance lives one long stream cut into
SEGMENTS by scene cuts (a door, a death, a load). Every training example is a window of one segment: T
consecutive decisions, the actions executed from each, and a hindsight goal k decisions past the window.

The goal the pilot is trained on is a SCREEN POINT: where the body's feet stood k decisions later,
carried back into each window frame through the stored background homographies. That is the same
representation the mind hands the body live (a ring on the picture), so training and acting agree.
Windows that ended in a scene change the mind judged as progress ("enter" windows) use the objective
point that was being walked into instead.

Rows hold the frozen eye feature (fp16), a 45x80 thumbnail, the action executed from that frame, the feet
(NaN when the body was unknown), the frame-to-frame homography (NaN when no fit), the carried objective
point, which arm acted, event flags, the row's visual PLACE, and two rewards the critic learns from: NOVELTY,
paid on the row that ENTERED a place (1/sqrt of that place's entries, so the first sight of a place pays 1 and
standing in it pays nothing more) and EVENT, the mind's judged valence written once on the row where the judged
change happened. The VALENCE column is the pilot's: the same verdict smeared over the rows that led to it, as
a weight on their imitation. No full frames: ~20 KB per decision keeps hours of play.

The critic samples GOALS rather than windows: a row, a future foothold carried back into its frame as a point
that WAS reached, a point at the same distance that was not, and the discounted novelty-plus-event return along
the way (an event is worth reward 1 for the rest of the horizon).

Three tiers share one row-addressed store: the RING (recent steps), the RESERVOIR (fixed windows kept per
visual place under reservoir sampling, so no region is evicted) and the VALUED store (windows ending in
an event judged progress, never evicted, sampled by 1/sqrt(count per event key)).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

FLAG_CUT = 1          # the frame is not continuous with the previous one (scene load, death, restart)
FLAG_HUD = 2          # a HUD region changed
FLAG_BLACK = 4        # the frame is (nearly) black: loading
FLAG_EVENT = 16       # an event was recorded at this row
FLAG_FREEZE = 32      # the picture froze for a while (dialog, cutscene)

ARM_IDLE, ARM_SERVO, ARM_PILOT, ARM_REFLEX, ARM_PROGRAM = range(5)
DEMONSTRATION_ARMS = (ARM_IDLE, ARM_SERVO, ARM_PILOT)   # decisions the pilot may imitate as ways of reaching a point
KIND_REACH = 0            # a hindsight foothold; kinds 1.. are the adapter's programs, in order (a judged entry)
N_KINDS = 8


class PlaceIndex:
    """The visual places of a life: the first eye feature seen at each place is its centroid; a frame belongs to the
    most alike centroid at or above ``cos`` (the place it is in already holds it down to ``cos - hysteresis``, so a
    view on a boundary does not flicker between two places), else it founds a new place. A place's ENTRIES are
    the times an instance came into it from elsewhere."""

    def __init__(self, dim: int, *, cos: float = 0.92, hysteresis: float = 0.03, cap: int = 4096) -> None:
        self.C = np.zeros((int(cap), int(dim)), dtype=np.float32)
        self.entries = np.zeros(int(cap), dtype=np.int64)
        self.cos = float(cos)
        self.hysteresis = float(hysteresis)
        self.n = 0

    def assign(self, feats: np.ndarray, last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,D) features and each instance's previous place (-1: none) -> (place ids (N,), novelty (N,)): a row
        that entered its place earns 1/sqrt(entries), a row that stayed earns 0."""
        ids = np.zeros(len(feats), dtype=np.int64)
        nov = np.zeros(len(feats), dtype=np.float32)
        feats = np.asarray(feats, dtype=np.float32)
        feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        for i, f in enumerate(feats):
            j = -1
            if self.n:
                sims = self.C[:self.n] @ f
                j = int(np.argmax(sims))
                if 0 <= last[i] < self.n and sims[last[i]] >= self.cos - self.hysteresis:
                    j = int(last[i])
                elif sims[j] < self.cos and self.n < len(self.C):
                    j = -1
            if j < 0:
                j = self.n
                self.C[j] = f
                self.n += 1
            if j != last[i]:
                self.entries[j] += 1
                nov[i] = 1.0 / np.sqrt(self.entries[j])
            ids[i] = j
        return ids, nov


@dataclass
class GoalSample:
    """The critic's batch: rows, the reached point and a point not reached in each row's frame, the return."""
    rows: np.ndarray          # (B,) the decision rows
    k: np.ndarray             # (B,) decisions from the row to where the reached point was stood on
    pos: np.ndarray           # (B,2) the future feet carried back into the row's frame (normalised)
    pos_ok: np.ndarray        # (B,) the carry succeeded and the body was known there
    neg: np.ndarray           # (B,2) a point in the frame far from every future foothold
    neg_ok: np.ndarray        # (B,)
    matched: np.ndarray       # (B,) the negative lies at the positive's distance from the feet: telling them apart
                              #      takes the picture, not the distance
    ret: np.ndarray           # (B,) sum_{j=1..k} gamma^(j-1) (novelty + event / (1 - gamma)) along the path
    teacher: np.ndarray       # (B,2) where the teacher pointed in the row's frame
    teacher_ok: np.ndarray    # (B,) the teacher pointed somewhere in this frame
    teacher_neg: np.ndarray   # (B,2) a point in the frame far from where the teacher pointed


@dataclass
class Sample:
    """Index arrays into the store plus per-row hindsight goals."""
    rows: np.ndarray          # (B,T) the decision rows
    prev: np.ndarray          # (B,T) the row before (== rows where the segment starts)
    act_rows: np.ndarray      # (B,T,C) rows of the action chunk starting at t
    act_mask: np.ndarray      # (B,T,C) 1 where the chunk row exists and is not past the goal
    goal: np.ndarray          # (B,T,2) the hindsight goal point in each row's frame (normalised)
    goal_ok: np.ndarray       # (B,T) the goal could be carried into this frame
    kind: np.ndarray          # (B,) KIND_REACH, or 1 + the index of the program that made the entry
    k_rem: np.ndarray         # (B,T) decisions from t to the goal frame
    weight: np.ndarray        # (B,) valence weight for the imitation loss
    source: np.ndarray        # (B,) 0 ring, 1 reservoir, 2 valued


class Replay:
    COLUMNS = ("feat", "thumb", "action", "feet", "H", "objective", "arm", "segment", "flags", "valence",
               "place", "novelty", "event", "teacher", "step", "inst")

    def __init__(self, n_inst: int, feat_dim: int, n_heads: int, *, ring_steps: int = 50_000, window_len: int = 48,
                 reservoir_windows: int = 3000, valued_windows: int = 1000, per_place_cap: int = 6,
                 place_cos: float = 0.88, places: int = 4096, thumb_hw: tuple[int, int] = (45, 80), seed: int = 0) -> None:
        self.N = int(n_inst)
        self.D = int(feat_dim)
        self.L = int(window_len)
        self.blocks = max(4, int(ring_steps))
        self.R = self.blocks * self.N                      # ring rows [0, R)
        self.n_res = int(reservoir_windows)
        self.n_val = int(valued_windows)
        self.per_place_cap = int(per_place_cap)
        self.place_cos = float(place_cos)
        n_rows = self.R + (self.n_res + self.n_val) * self.L
        H, W = thumb_hw
        self.aspect = H / W
        self.feat = np.zeros((n_rows, self.D), dtype=np.float16)
        self.thumb = np.zeros((n_rows, H, W, 3), dtype=np.uint8)
        self.action = np.zeros((n_rows, int(n_heads)), dtype=np.int8)
        self.feet = np.full((n_rows, 2), np.nan, dtype=np.float32)
        self.H = np.full((n_rows, 3, 3), np.nan, dtype=np.float32)
        self.objective = np.full((n_rows, 2), np.nan, dtype=np.float32)
        self.arm = np.zeros((n_rows,), dtype=np.int8)
        self.segment = np.full((n_rows,), -1, dtype=np.int64)
        self.flags = np.zeros((n_rows,), dtype=np.uint8)
        self.valence = np.zeros((n_rows,), dtype=np.float32)
        self.place = np.full((n_rows,), -1, dtype=np.int32)
        self.novelty = np.zeros((n_rows,), dtype=np.float32)
        self.event = np.zeros((n_rows,), dtype=np.float32)
        self.teacher = np.full((n_rows, 2), np.nan, dtype=np.float32)   # where the teacher pointed in this frame
        self.step = np.full((n_rows,), -1, dtype=np.int64)
        self.inst = np.zeros((n_rows,), dtype=np.int8)
        self.index = PlaceIndex(self.D, cos=place_cos, cap=places)
        self.last_place = np.full((self.N,), -1, dtype=np.int64)
        self.written = 0
        self._next_segment = 0
        self.cur_segment = np.full((self.N,), -1, dtype=np.int64)
        self.prev_segment = np.full((self.N,), -1, dtype=np.int64)    # the segment before the last cut
        self.seg_len = np.zeros((self.N,), dtype=np.int64)
        for i in range(self.N):
            self.new_segment(i)
        self.rng = np.random.default_rng(seed)
        # reservoir: slots [0, n_res) -> row R + s*L, keyed by visual place (a centroid list)
        self.res_used: list[int] = []
        self.res_free: list[int] = list(range(self.n_res))
        self.res_by_place: dict[int, list[int]] = {}
        self.res_seen: dict[int, int] = {}
        self.places: list[np.ndarray] = []
        # valued: slots [n_res, n_res + n_val)
        self.val_used: list[int] = []
        self.val_free: list[int] = list(range(self.n_res, self.n_res + self.n_val))
        self.val_key: dict[int, str] = {}
        self.val_kind: dict[int, int] = {}
        self.val_len: dict[int, int] = {}          # rows a valued window holds (a short segment fills only the tail)
        self.val_count: dict[str, int] = {}
        self.stats = {"reservoir_offers": 0, "reservoir_kept": 0, "valued_pinned": 0}

    def save(self, path: str | Path) -> None:
        """Keep the actual demonstrations across compute budgets, including rare successful crossings."""
        rows = np.concatenate([np.arange(self.ring_size)] +
                              [np.arange(self._slot_rows(s).start, self._slot_rows(s).stop)
                               for s in self.res_used + self.val_used])
        meta = {"shape": [self.N, self.D, self.L, self.blocks, self.n_res, self.n_val],
                "written": self.written, "next_segment": self._next_segment,
                "res_used": self.res_used, "res_by_place": self.res_by_place, "res_seen": self.res_seen,
                "val_used": self.val_used, "val_key": self.val_key, "val_kind": self.val_kind, "val_len": self.val_len,
                "val_count": self.val_count, "stats": self.stats, "rng": self.rng.bit_generator.state}
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            np.savez(f, rows=rows, meta=np.array(json.dumps(meta)), centroids=self.index.C[:self.index.n],
                     entries=self.index.entries[:self.index.n], places=np.asarray(self.places, dtype=np.float32),
                     **{name: getattr(self, name)[rows] for name in self.COLUMNS})
        tmp.replace(path)

    def load(self, path: str | Path) -> None:
        """Resume learning from pixels and actions; the new game's first frame starts a new segment."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            shape = [self.N, self.D, self.L, self.blocks, self.n_res, self.n_val]
            if meta["shape"] != shape or len(data["centroids"]) > len(self.index.C):
                raise ValueError("Replay dimensions differ from the checkpoint; use the original run configuration.")
            rows = data["rows"]
            for name in self.COLUMNS:
                if data[name].shape != (len(rows), *getattr(self, name).shape[1:]):
                    raise ValueError(f"Replay checkpoint column {name} has incompatible dimensions.")
            for name in self.COLUMNS:
                getattr(self, name)[rows] = data[name]
            self.written = int(meta["written"])
            self._next_segment = int(meta["next_segment"])
            self.index.n = len(data["centroids"])
            self.index.C[:self.index.n] = data["centroids"]
            self.index.entries[:self.index.n] = data["entries"]
            self.places = list(data["places"])
            for name in ("res_used", "val_used", "val_count", "stats"):
                setattr(self, name, meta[name])
            for name in ("res_by_place", "res_seen", "val_key", "val_kind", "val_len"):
                setattr(self, name, {int(k): v for k, v in meta.get(name, {}).items()})
            self.res_free = sorted(set(range(self.n_res)) - set(self.res_used))
            self.val_free = sorted(set(range(self.n_res, self.n_res + self.n_val)) - set(self.val_used))
            self.rng.bit_generator.state = meta["rng"]
        for i in range(self.N):
            self.new_segment(i)
        self.prev_segment[:] = -1

    # -- segments and ring writes ---------------------------------------------------------------------
    def new_segment(self, i: int) -> int:
        self.prev_segment[i] = self.cur_segment[i]
        self.cur_segment[i] = self._next_segment
        self._next_segment += 1
        self.seg_len[i] = 0
        self.last_place[i] = -1                      # whatever the next frame shows is entered anew
        return int(self.cur_segment[i])

    @property
    def ring_size(self) -> int:
        return min(self.written, self.blocks) * self.N

    def _block_rows(self, step: int) -> slice:
        b = step % self.blocks
        return slice(b * self.N, (b + 1) * self.N)

    def add(self, feat: np.ndarray, thumb: np.ndarray, action: np.ndarray, feet: np.ndarray, H: np.ndarray,
            objective: np.ndarray, arm: np.ndarray) -> np.ndarray:
        """One fleet step for all instances (start new segments BEFORE adding a cut row). ``feet``/``objective``
        (N,2) NaN when unknown; ``H`` (N,3,3) the homography carrying the previous frame onto this one, NaN when
        there was no fit. Returns the rows written."""
        rows = self._block_rows(self.written)
        self.feat[rows] = feat.astype(np.float16, copy=False)
        self.thumb[rows] = thumb
        self.action[rows] = action
        self.feet[rows] = feet
        self.H[rows] = H
        self.objective[rows] = objective
        self.arm[rows] = arm
        self.segment[rows] = self.cur_segment
        self.flags[rows] = 0
        self.valence[rows] = 0.0
        self.place[rows], self.novelty[rows] = self.index.assign(feat, self.last_place)
        self.last_place[:] = self.place[rows]
        self.event[rows] = 0.0
        self.teacher[rows] = np.nan
        self.step[rows] = self.written
        self.inst[rows] = np.arange(self.N)
        self.seg_len += 1
        self.written += 1
        return np.arange(rows.start, rows.stop)

    def _seg(self, i: int, previous: bool) -> int:
        return int(self.prev_segment[i] if previous else self.cur_segment[i])

    def _segment_end_step(self, i: int, previous: bool, max_back: int = 600) -> int | None:
        """The newest fleet step whose row for instance i lies in the wanted segment."""
        seg = self._seg(i, previous)
        for m in range(int(max_back)):
            step = self.written - 1 - m
            if step < 0 or self.written - step > self.blocks:
                return None
            r = (step % self.blocks) * self.N + int(i)
            if self.segment[r] == seg:
                return step
            if not previous:
                return None
        return None

    def row_of(self, i: int, steps_back: int, previous: bool = False) -> int | None:
        """Ring row of instance i ``steps_back`` steps before the end of its current segment (``previous``: the
        segment before its last cut); None if gone or outside that segment."""
        end = self._segment_end_step(i, previous)
        if end is None:
            return None
        step = end - int(steps_back)
        if step < 0 or self.written - step > self.blocks:
            return None
        r = (step % self.blocks) * self.N + int(i)
        return int(r) if self.segment[r] == self._seg(i, previous) else None

    def row_at(self, i: int, step: int) -> int | None:
        """Ring row of instance i at fleet step ``step``, whatever segment it is in; None once overwritten."""
        if step < 0 or step >= self.written or self.written - step > self.blocks:
            return None
        return (int(step) % self.blocks) * self.N + int(i)

    def _event_row(self, i: int, at, previous: bool) -> int | None:
        """The row of a judged change: the frame at fleet step ``at`` (a change that was seen happen, judged later,
        maybe after a cut), else the end of the segment (``previous``: the one before the last cut)."""
        return self.row_at(i, at) if at is not None else self.row_of(i, 0, previous)

    def mark_valence(self, i: int, value: float, span: int, decay: float = 0.97, *, at=None, previous: bool = False) -> int:
        """Credit the ``span`` rows up to and before the event with a decaying share of value, inside its segment:
        the pilot's weight on imitating them. Recurring verdicts cannot push a row past one event's worth."""
        r = self._event_row(i, at, previous)
        if r is None:
            return 0
        age = self.step[r] - self.step
        affected = (self.inst == i) & (self.segment == self.segment[r]) & (age >= 0) & (age < int(span))
        self.valence[affected] = np.clip(self.valence[affected] + float(value) * decay ** age[affected], -1.0, 1.0)
        return int(affected[:self.R].sum())

    def mark_teacher(self, i: int, at: int, point) -> bool:
        """The teacher named a thing at ``point`` in the frame of fleet step ``at``: a label for the critic's
        teacher head, on that row and every copy of it."""
        r = self.row_at(i, at)
        if r is None:
            return False
        copies = (self.inst == i) & (self.step == self.step[r])
        self.teacher[copies] = np.asarray(point, dtype=np.float32)
        return True

    def mark_event(self, i: int, value: float, *, at=None, previous: bool = False) -> bool:
        """Write a judged change's valence once, on the row where it happened. The critic's reward."""
        r = self._event_row(i, at, previous)
        if r is None:
            return False
        # A verdict often arrives after the reservoir copied this row. Every copy is the same experience.
        copies = (self.inst == i) & (self.step == self.step[r])
        self.event[copies] = np.clip(self.event[copies] + value, -1.0, 1.0)
        return True

    # -- windows: copying out of the ring ----------------------------------------------------------------
    def _slot_rows(self, slot: int) -> slice:
        s = self.R + slot * self.L
        return slice(s, s + self.L)

    def _last_window_rows(self, i: int, previous: bool = False, at: int | None = None, min_rows: int | None = None) -> np.ndarray | None:
        """The last L rows of the wanted segment ending at ``at`` (or its end); with ``min_rows`` a shorter tail of
        the segment is accepted (a crossing made soon after the previous cut is still a crossing)."""
        end = self._segment_end_step(i, previous) if at is None else at
        if end is None or end >= self.written or self.written - end > self.blocks:
            return None
        steps = np.arange(max(0, end + 1 - self.L), end + 1)
        rows = (steps % self.blocks) * self.N + int(i)
        same = self.segment[rows] == self.segment[rows[-1]]
        if not same.all():
            rows = rows[len(rows) - int(np.argmin(same[::-1])):]
        if self.written - steps[0] > self.blocks or len(rows) < (self.L if min_rows is None else int(min_rows)):
            return None
        return rows

    def _copy(self, src_rows: np.ndarray, slot: int) -> None:
        """Copy rows into the slot's tail; a shorter window leaves invalid rows (segment -1) at its head."""
        s = self.R + slot * self.L
        dst = slice(s + self.L - len(src_rows), s + self.L)
        for name in self.COLUMNS:
            arr = getattr(self, name)
            arr[dst] = arr[src_rows]
        self.segment[s:dst.start] = -1
        self.step[s:dst.start] = -1
        self.feet[s:dst.start] = np.nan

    def _place_of(self, rows: np.ndarray) -> int:
        """The visual place of a window: the nearest remembered centroid of its mean feature, or a new one."""
        v = self.feat[rows].astype(np.float32).mean(axis=0)
        v /= (np.linalg.norm(v) + 1e-8)
        if self.places:
            sims = np.stack(self.places) @ v
            j = int(np.argmax(sims))
            if sims[j] >= self.place_cos:
                return j
        self.places.append(v)
        return len(self.places) - 1

    def offer_reservoir(self, i: int) -> bool:
        """Offer instance i's last window to the per-place reservoir (call every L steps)."""
        rows = self._last_window_rows(i)
        if rows is None:
            return False
        place = self._place_of(rows)
        self.stats["reservoir_offers"] += 1
        seen = self.res_seen.get(place, 0) + 1
        self.res_seen[place] = seen
        mine = self.res_by_place.setdefault(place, [])
        if len(mine) < self.per_place_cap:
            if self.res_free:
                slot = self.res_free.pop()
            else:
                big = max(self.res_by_place, key=lambda k: len(self.res_by_place[k]))
                if big == place or len(self.res_by_place[big]) <= 1:
                    return False
                slot = self.res_by_place[big].pop(int(self.rng.integers(0, len(self.res_by_place[big]))))
                self.res_used.remove(slot)
            mine.append(slot)
            self.res_used.append(slot)
        else:
            if self.rng.random() >= self.per_place_cap / seen:      # Vitter's algorithm R per place
                return False
            slot = mine[int(self.rng.integers(0, len(mine)))]
        self._copy(rows, slot)
        self.stats["reservoir_kept"] += 1
        return True

    def pin_valued(self, i: int, key: str, kind: int = KIND_REACH, previous: bool = False,
                   at: int | None = None) -> int | None:
        """Copy instance i's last window (which ends at the event) into the permanent store."""
        rows = self._last_window_rows(i, previous, at, min_rows=12)
        if rows is None or not self.val_free:
            self.stats["valued_rejected"] = self.stats.get("valued_rejected", 0) + 1
            return None
        slot = self.val_free.pop()
        self.val_used.append(slot)
        self.val_key[slot] = str(key)
        self.val_kind[slot] = int(kind)
        self.val_len[slot] = int(len(rows))
        self.val_count[key] = self.val_count.get(key, 0) + 1
        self._copy(rows, slot)
        self.stats["valued_pinned"] += 1
        return slot

    def unpin_valued(self, slot: int) -> bool:
        """Free a valued window whose event turned out not to be progress."""
        if slot not in self.val_used:
            return False
        self.val_used.remove(slot)
        self.val_free.append(slot)
        key = self.val_key.pop(slot, None)
        self.val_kind.pop(slot, None)
        self.val_len.pop(slot, None)
        if key is not None:
            self.val_count[key] = max(0, self.val_count.get(key, 1) - 1)
        self.valence[self._slot_rows(slot)] = 0.0
        self.stats["valued_unpinned"] = self.stats.get("valued_unpinned", 0) + 1
        return True

    # -- row arithmetic across both regions ---------------------------------------------------------------
    def advance(self, rows: np.ndarray, m) -> tuple[np.ndarray, np.ndarray]:
        """rows + m decisions of the same instance (m scalar or per-row): (new rows, valid mask). Ring rows step
        by N (mod R) with step/segment checks; window rows step by 1 inside their slot."""
        rows = np.asarray(rows, dtype=np.int64)
        m = np.broadcast_to(np.asarray(m, dtype=np.int64), rows.shape)
        out = rows.copy()
        valid = np.ones(rows.shape, dtype=bool)
        ring = rows < self.R
        if ring.any():
            r, mm = rows[ring], m[ring]
            nr = (r + mm * self.N) % self.R
            ok = (self.step[nr] == self.step[r] + mm) & (self.segment[nr] == self.segment[r]) & (self.step[nr] >= 0)
            out[ring] = np.where(ok, nr, r)
            valid[ring] = ok
        win = ~ring
        if win.any():
            r, mm = rows[win], m[win]
            start = self.R + ((r - self.R) // self.L) * self.L
            nr = r + mm
            ok = (nr >= start) & (nr < start + self.L)
            nr = np.where(ok, nr, r)
            ok &= self.segment[nr] == self.segment[r]
            out[win] = np.where(ok, nr, r)
            valid[win] = ok
        return out, valid

    # -- hindsight goals -------------------------------------------------------------------------------------
    @staticmethod
    def _inv3(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closed-form inverses of (B,3,3) matrices and a mask of the singular ones (numpy's batched inverse is a
        LAPACK call per matrix: it was most of a training batch's cost)."""
        a, b, c = H[:, 0, 0], H[:, 0, 1], H[:, 0, 2]
        d, e, f = H[:, 1, 0], H[:, 1, 1], H[:, 1, 2]
        g, h, i = H[:, 2, 0], H[:, 2, 1], H[:, 2, 2]
        A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
        det = a * A + b * B + c * C
        bad = ~np.isfinite(det) | (np.abs(det) < 1e-9)
        det = np.where(bad, 1.0, det)
        adj = np.stack([np.stack([A, -(b * i - c * h), b * f - c * e], -1),
                        np.stack([B, a * i - c * g, -(a * f - c * d)], -1),
                        np.stack([C, -(a * h - b * g), a * e - b * d], -1)], -2)
        return adj / det[:, None, None], bad

    def backproject(self, r0: np.ndarray, T: int, ks: np.ndarray, max_fails: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Carry the feet at the goal row (offset T-1+k from r0) back into every window frame.

        Returns goal (B,T,2) and goal_ok (B,T). Row t's goal is the goal frame's feet mapped through the
        inverse homographies of rows t+1..goal (each carries frame s-1 onto frame s). A missing fit is treated
        as a still camera; more than ``max_fails`` of them, an unknown body at the goal, or a point far outside
        the picture make the goal unusable."""
        B = len(r0)
        g_off = T - 1 + np.asarray(ks, dtype=np.int64)
        goal_rows, ok = self.advance(r0, g_off)
        p = self.feet[goal_rows].astype(np.float64)
        ok &= np.isfinite(p).all(axis=1)
        P = np.concatenate([np.where(ok[:, None], p, 0.5), np.ones((B, 1))], axis=1)
        fails = np.zeros(B, dtype=np.int64)
        goal = np.zeros((B, T, 2), dtype=np.float32)
        goal_ok = np.zeros((B, T), dtype=bool)
        eye = np.eye(3)
        for m in range(int(g_off.max()), 0, -1):
            active = g_off >= m
            rm, okm = self.advance(r0, m)
            Hm = self.H[rm].astype(np.float64)
            bad = ~np.isfinite(Hm).all(axis=(1, 2)) | ~okm
            inv, singular = self._inv3(np.where(bad[:, None, None], eye, Hm))
            bad |= singular
            inv = np.where(bad[:, None, None], eye, inv)
            fails += (bad & active).astype(np.int64)
            Q = np.einsum("bij,bj->bi", inv, P)
            P = np.where(active[:, None], Q, P)
            t = m - 1
            if t < T:
                z = P[:, 2:3]
                pt = P[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)
                goal[:, t] = pt
                inside = np.isfinite(pt).all(axis=1) & (pt >= -0.5).all(axis=1) & (pt <= 1.5).all(axis=1)
                goal_ok[:, t] = active & ok & (fails <= max_fails) & inside
        return goal, goal_ok

    def backproject_path(self, r0: np.ndarray, K: int, max_fails: int = 2):
        """Every future foothold of the next K decisions carried back into the frame of r0.

        Returns rows (B,K) at offsets 1..K with their validity (B,K) (the segment goes on), the points (B,K,2)
        and which of them are usable (B,K): carried through at most ``max_fails`` missing fits, the body known,
        inside the picture's surroundings."""
        B = len(r0)
        rows = np.zeros((B, K), dtype=np.int64)
        exists = np.zeros((B, K), dtype=bool)
        P = np.zeros((B, K, 3))
        P[..., 2] = 1.0
        known = np.zeros((B, K), dtype=bool)
        fails = np.zeros((B, K), dtype=np.int64)
        eye = np.eye(3)
        for m in range(K, 0, -1):
            rm, okm = self.advance(r0, m)
            rows[:, m - 1], exists[:, m - 1] = rm, okm
            p = self.feet[rm].astype(np.float64)
            known[:, m - 1] = okm & np.isfinite(p).all(axis=1)
            P[:, m - 1, :2] = np.where(known[:, m - 1, None], p, 0.5)
            Hm = self.H[rm].astype(np.float64)
            bad = ~np.isfinite(Hm).all(axis=(1, 2)) | ~okm
            inv, singular = self._inv3(np.where(bad[:, None, None], eye, Hm))
            bad |= singular
            inv = np.where(bad[:, None, None], eye, inv)
            P[:, m - 1:] = np.einsum("bij,bkj->bki", inv, P[:, m - 1:])
            fails[:, m - 1:] += bad[:, None]
        z = P[..., 2:3]
        pts = (P[..., :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)).astype(np.float32)
        inside = np.isfinite(pts).all(axis=2) & (pts >= -0.5).all(axis=2) & (pts <= 1.5).all(axis=2)
        return rows, exists, pts, known & (fails <= max_fails) & inside

    # -- sampling ----------------------------------------------------------------------------------------------
    def _draw_k(self, k_min: int, k_max: int, geometric: float, rng=None) -> int:
        return int(min(k_max, max(k_min, (self.rng if rng is None else rng).geometric(geometric))))

    def _ring_starts(self, T: int, k: int, rng, n: int = 8) -> list[int]:
        """Up to n ring rows whose next T-1+k rows exist, end on a known body and were all walked, from one
        vectorised draw of 64 candidates (a Python loop here starved the whole process of the interpreter lock)."""
        if self.ring_size < (T + k + 20) * self.N:
            return []
        oldest = max(0, self.written - self.blocks + 16)     # keep clear of the blocks about to be overwritten
        steps = rng.integers(oldest, self.written, size=64)
        r = (steps % self.blocks) * self.N + rng.integers(0, self.N, size=64)
        end, ok = self.advance(r, T - 1 + k)
        good = ok & np.isfinite(self.feet[end]).all(axis=1) & self._demonstration(r, T - 1 + k)
        return [int(v) for v in r[good][:n]]

    def _demonstration(self, r, n: int) -> np.ndarray:
        """Whether rows r..r+n were all made by a walking arm, per start row: a reflex, a camera turn or an entry
        program pushing into a wall is not a way of reaching a point (imitated, it taught the pilot to press the
        camera and to stand)."""
        r = np.atleast_1d(np.asarray(r, dtype=np.int64))
        rows, _ = self.advance(np.repeat(r, n + 1), np.tile(np.arange(n + 1), len(r)))
        return np.isin(self.arm[rows], DEMONSTRATION_ARMS).reshape(len(r), n + 1).all(axis=1)

    def _window_start(self, slot: int, T: int, k: int, at_end: bool, rng) -> tuple[int, int] | None:
        s = self.R + slot * self.L
        L = self.val_len.get(slot, self.L)
        if T + k + 1 > L:
            k = L - T - 1
            if k < 1:
                return None
        t0 = s + self.L - T - k if at_end else s + self.L - L + int(rng.integers(1, L - T - k + 1))
        return t0, k

    def _draw_starts(self, T: int, k: int, mix: tuple[float, float, float], rng=None) -> list[tuple]:
        """Window starts by the tier mix, as (row, k, source, kind) tuples: several from one ring draw, one from a
        reservoir or valued slot; empty when the drawn tier has nothing."""
        rng = self.rng if rng is None else rng
        u = rng.random()
        if u < mix[0] or (not self.res_used and not self.val_used):
            return [(r, k, 0, KIND_REACH) for r in self._ring_starts(T, k, rng)]
        if u < mix[0] + mix[1] and self.res_used:
            slot = self.res_used[int(rng.integers(0, len(self.res_used)))]
            ws = self._window_start(slot, T, k, False, rng)
            return [] if ws is None or not self._demonstration(ws[0], T - 1 + ws[1])[0] else [(*ws, 1, KIND_REACH)]
        if self.val_used:
            keys = [self.val_key[s] for s in self.val_used]
            wts = np.array([1.0 / np.sqrt(self.val_count.get(kk, 1)) for kk in keys])
            slot = self.val_used[int(rng.choice(len(self.val_used), p=wts / wts.sum()))]
            ws = self._window_start(slot, T, k, True, rng)
            return [] if ws is None else [(*ws, 2, self.val_kind.get(slot, KIND_REACH))]
        return []

    def sample(self, B: int, T: int, *, k_min: int = 2, k_max: int = 24, geometric: float = 0.2, chunk: int = 4,
               mix: tuple[float, float, float] = (0.6, 0.2, 0.2), rng=None,
               holdout: bool | None = None) -> Sample | None:
        """Sample independent learner streams; reserve one in five 128-decision blocks for validation.

        The previous thumbnail and complete hindsight path must stay in the same block. Original step and
        instance identities survive reservoir copies, so an evaluation window cannot leak through another tier.
        ``holdout=None`` retains unrestricted sampling for consumers that do not train the pilot.
        """
        rng = self.rng if rng is None else rng
        rows_l, k_l, src_l, kind_l = [], [], [], []
        tries = 0
        while len(rows_l) < B and tries < B * 2:
            tries += 1
            for r, k, src, kind in self._draw_starts(T, self._draw_k(k_min, k_max, geometric, rng), mix, rng):
                if holdout is not None:
                    step = int(self.step[r])
                    block = step // 128
                    if (step - 1) // 128 != block or (step + T - 1 + k) // 128 != block:
                        continue
                    if ((block + int(self.inst[r])) % 5 == 0) != holdout:
                        continue
                if len(rows_l) < B:
                    rows_l.append(r)
                    k_l.append(k)
                    src_l.append(src)
                    kind_l.append(kind)
        if not rows_l:
            return None
        B = len(rows_l)
        r0 = np.array(rows_l)
        ks = np.array(k_l)
        kind = np.array(kind_l, dtype=np.int64)
        rows = np.zeros((B, T), dtype=np.int64)
        for t in range(T):
            rows[:, t], _ = self.advance(r0, t)
        prev, ok = self.advance(rows[:, 0], -1)
        prev_rows = np.concatenate([np.where(ok, prev, rows[:, 0])[:, None], rows[:, :-1]], axis=1)
        act_rows = np.zeros((B, T, chunk), dtype=np.int64)
        act_mask = np.zeros((B, T, chunk), dtype=np.float32)
        for t in range(T):
            for m in range(chunk):
                ar, ok = self.advance(rows[:, t], m)
                act_rows[:, t, m] = ar
                # A foothold's final action moves away from it; a crossing's final action caused the entry.
                act_mask[:, t, m] = ok & (t + m < (T - 1) + ks + (kind != KIND_REACH))
        goal, goal_ok = self.backproject(r0, T, ks)
        enter = kind != KIND_REACH
        if enter.any():
            # the thing being walked into is the goal, wherever the feet ended (the scene changed)
            obj = self.objective[rows[enter]].astype(np.float32)
            has = np.isfinite(obj).all(axis=2)
            goal[enter] = np.where(has[..., None], obj, goal[enter])
            goal_ok[enter] = goal_ok[enter] | has
        k_rem = (T - 1 - np.arange(T))[None, :] + ks[:, None]
        val = self.valence[rows]
        # progress judged ahead weights the way there up; a setback or a respawn ahead weights it out entirely
        weight = np.where(val.min(axis=1) < -0.25, 0.0, np.clip(np.exp(3.0 * val.mean(axis=1)), 0.25, 4.0)).astype(np.float32)
        return Sample(rows, prev_rows, act_rows, act_mask, goal, goal_ok, kind, k_rem.astype(np.int64), weight,
                      np.array(src_l, dtype=np.int64))

    def _unreached(self, rng, anchors: np.ndarray, anchors_ok: np.ndarray, far: float, radius=None, tries: int = 8):
        """(B,2) points inside the picture at least ``far`` (in widths, isotropic in pixels) from every valid anchor
        of their row, and (B,) whether one was found. With ``radius`` (B,) the point is drawn on that circle around
        the row's first anchor (the feet) at a random angle, else uniformly over the picture."""
        B = anchors.shape[0]
        out = np.full((B, 2), 0.5, dtype=np.float32)
        found = np.zeros(B, dtype=bool)
        scale = np.array([1.0, self.aspect])
        for _ in range(tries):
            if radius is None:
                cand = rng.uniform([0.03, 0.08], [0.97, 0.97], size=(B, 2))
            else:
                th = rng.uniform(0.0, 2 * np.pi, size=B)
                cand = anchors[:, 0] + radius[:, None] * np.stack([np.cos(th), np.sin(th)], 1) / scale
            inside = (cand >= [0.03, 0.08]).all(axis=1) & (cand <= [0.97, 0.97]).all(axis=1)
            d = np.linalg.norm((cand[:, None, :] - anchors) * scale, axis=2)
            clear = inside & (np.where(anchors_ok, d, np.inf).min(axis=1) >= far)
            take = clear & ~found
            out[take] = cand[take]
            found |= clear
        return out, found

    def rewards(self, rows: np.ndarray, gamma: float) -> np.ndarray:
        """The critic's per-row reward, from the counts of NOW: novelty (1/sqrt of the place's entries, on the row
        that entered it, not during a camera reflex) plus a judged event worth 1 per decision for the rest of the
        horizon. Recomputing keeps old rows' novelty honest once their place is common."""
        prev, ok = self.advance(rows, -1)
        entered = ~ok | (self.place[rows] != self.place[prev])
        nov = entered / np.sqrt(np.maximum(self.index.entries[np.maximum(self.place[rows], 0)], 1))
        for m in range(1, 7):                                    # the frames a camera turn produced are not new places
            back, okm = self.advance(rows, -m)
            nov = np.where(okm & (self.arm[back] == ARM_REFLEX), 0.0, nov)
        return (nov + self.event[rows] / (1.0 - gamma)).astype(np.float32)

    def sample_goals(self, B: int, *, gamma: float = 0.95, k_min: int = 2, k_max: int = 48, geometric: float = 0.15,
                     mix: tuple[float, float, float] = (0.6, 0.2, 0.2), far: float = 0.12, rng=None) -> GoalSample | None:
        """The critic's batch (see GoalSample). ``far`` separates a point that was not reached from every foothold
        of the next K decisions, in widths. Half the horizons span the available range so distant achieved goals
        are learned too; the rest retain short control outcomes. Half the unreached points attempt to match the
        reached point's distance. ``rng`` belongs to the caller's learner thread."""
        rng = self.rng if rng is None else rng
        K = min(self.L - 1, int(k_max))
        starts = []
        tries = 0
        while len(starts) < B and tries < B * 2:
            tries += 1
            horizon = (int(rng.integers(min(k_min, K), K + 1)) if len(starts) % 2 else
                       min(self._draw_k(k_min, k_max, geometric, rng), K))
            starts.extend(d[:2] for d in self._draw_starts(1, horizon, mix, rng)[:max(1, B - len(starts))])
        if not starts:
            return None
        r0 = np.array([s[0] for s in starts])
        k = np.minimum(np.array([s[1] for s in starts]), K)
        rows, exists, pts, ok = self.backproject_path(r0, K)
        k = np.minimum(k, exists.sum(axis=1))          # a segment ending inside the horizon shortens the path
        idx = np.arange(len(r0))
        kk = np.maximum(k, 1) - 1
        pos = pts[idx, kk]
        pos_ok = ok[idx, kk] & (k >= 1)
        # an entry loses the body in the door: the thing being walked into is where the path reached
        obj = self.objective[r0].astype(np.float32)
        entered = ~pos_ok & (k >= 1) & (self.event[rows[idx, kk]] != 0) & np.isfinite(obj).all(axis=1)
        pos, pos_ok = np.where(entered[:, None], obj, pos), pos_ok | entered
        reward = self.rewards(rows.reshape(-1), gamma).reshape(rows.shape) * exists
        ret = np.cumsum(reward * gamma ** np.arange(K)[None, :], axis=1)[idx, kk] * pos_ok
        feet0 = self.feet[r0].astype(np.float32)
        anchors = np.concatenate([feet0[:, None, :], pts], axis=1)
        anchors_ok = np.concatenate([np.isfinite(feet0).all(axis=1)[:, None], ok], axis=1)
        radius = np.linalg.norm((pos - feet0) * [1.0, self.aspect], axis=1)
        matched = (idx % 4 < 2) & anchors_ok[:, 0] & pos_ok
        neg_m, ok_m = self._unreached(rng, anchors, anchors_ok, far, np.where(matched, radius, 0.2))
        neg_u, ok_u = self._unreached(rng, anchors, anchors_ok, far)
        matched &= ok_m
        neg = np.where(matched[:, None], neg_m, neg_u)
        neg_ok = np.where(matched, ok_m, ok_u) & pos_ok       # no footholds seen, no point called unreached
        teacher = self.teacher[r0].astype(np.float32)
        teacher_ok = np.isfinite(teacher).all(axis=1)
        teacher_neg, neg_found = self._unreached(rng, np.where(teacher_ok[:, None], teacher, 0.5)[:, None, :],
                                                 teacher_ok[:, None], far)
        return GoalSample(r0, k, pos, pos_ok, neg, neg_ok, matched, ret.astype(np.float32),
                          np.where(teacher_ok[:, None], teacher, 0.5).astype(np.float32), teacher_ok & neg_found, teacher_neg)

    def summary(self) -> dict:
        return {"ring_rows": self.ring_size, "written_steps": self.written, "reservoir_windows": len(self.res_used),
                "reservoir_places": len(self.res_by_place), "valued_windows": len(self.val_used),
                "valued_keys": dict(self.val_count), "places": self.index.n, **self.stats}


__all__ = ["Replay", "Sample", "GoalSample", "PlaceIndex", "FLAG_CUT", "FLAG_HUD", "FLAG_BLACK", "FLAG_EVENT", "FLAG_FREEZE",
           "ARM_IDLE", "ARM_SERVO", "ARM_PILOT", "ARM_REFLEX", "ARM_PROGRAM", "DEMONSTRATION_ARMS",
           "KIND_REACH", "N_KINDS"]
