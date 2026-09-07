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
point, which arm acted, event flags and a valence the mind's judgements write later. No full frames:
~20 KB per decision keeps hours of play.

Three tiers share one row-addressed store: the RING (recent steps), the RESERVOIR (fixed windows kept per
visual place under reservoir sampling, so no region is evicted) and the VALUED store (windows ending in
an event judged progress, never evicted, sampled by 1/sqrt(count per event key)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FLAG_CUT = 1          # the frame is not continuous with the previous one (scene load, death, restart)
FLAG_HUD = 2          # a HUD region changed
FLAG_BLACK = 4        # the frame is (nearly) black: loading
FLAG_EVENT = 16       # an event was recorded at this row
FLAG_FREEZE = 32      # the picture froze for a while (dialog, cutscene)

ARM_IDLE, ARM_SERVO, ARM_PILOT, ARM_REFLEX, ARM_BABBLE, ARM_TRIAL = range(6)
KIND_REACH, KIND_ENTER = 0, 1


@dataclass
class Sample:
    """Index arrays into the store plus per-row hindsight goals."""
    rows: np.ndarray          # (B,T) the decision rows
    prev: np.ndarray          # (B,T) the row before (== rows where the segment starts)
    act_rows: np.ndarray      # (B,T,C) rows of the action chunk starting at t
    act_mask: np.ndarray      # (B,T,C) 1 where the chunk row exists and is not past the goal
    goal: np.ndarray          # (B,T,2) the hindsight goal point in each row's frame (normalised)
    goal_ok: np.ndarray       # (B,T) the goal could be carried into this frame
    kind: np.ndarray          # (B,) KIND_REACH or KIND_ENTER
    k_rem: np.ndarray         # (B,T) decisions from t to the goal frame
    weight: np.ndarray        # (B,) valence weight for the imitation loss
    source: np.ndarray        # (B,) 0 ring, 1 reservoir, 2 valued


class Replay:
    def __init__(self, n_inst: int, feat_dim: int, n_heads: int, *, ring_steps: int = 50_000, window_len: int = 48,
                 reservoir_windows: int = 3000, valued_windows: int = 1000, per_place_cap: int = 6,
                 place_cos: float = 0.92, thumb_hw: tuple[int, int] = (45, 80), seed: int = 0) -> None:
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
        self.step = np.full((n_rows,), -1, dtype=np.int64)
        self.inst = np.zeros((n_rows,), dtype=np.int8)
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
        self.val_count: dict[str, int] = {}
        self.stats = {"reservoir_offers": 0, "reservoir_kept": 0, "valued_pinned": 0}

    # -- segments and ring writes ---------------------------------------------------------------------
    def new_segment(self, i: int) -> int:
        self.prev_segment[i] = self.cur_segment[i]
        self.cur_segment[i] = self._next_segment
        self._next_segment += 1
        self.seg_len[i] = 0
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
        self.step[rows] = self.written
        self.inst[rows] = np.arange(self.N)
        self.seg_len += 1
        self.written += 1
        return np.arange(rows.start, rows.stop)

    def _seg(self, i: int, previous: bool) -> int:
        return int(self.prev_segment[i] if previous else self.cur_segment[i])

    def _segment_end_step(self, i: int, previous: bool, max_back: int = 128) -> int | None:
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

    def mark_valence(self, i: int, value: float, span: int, decay: float = 0.97, previous: bool = False) -> int:
        """Credit the last ``span`` rows of instance i's segment with a decaying share of value."""
        n, v = 0, float(value)
        for m in range(int(span)):
            r = self.row_of(i, m, previous)
            if r is None:
                break
            self.valence[r] += v
            v *= decay
            n += 1
        return n

    # -- windows: copying out of the ring ----------------------------------------------------------------
    def _slot_rows(self, slot: int) -> slice:
        s = self.R + slot * self.L
        return slice(s, s + self.L)

    def _last_window_rows(self, i: int, previous: bool = False) -> np.ndarray | None:
        end = self._segment_end_step(i, previous)
        if end is None or end + 1 < self.L:
            return None
        steps = np.arange(end + 1 - self.L, end + 1)
        rows = (steps % self.blocks) * self.N + int(i)
        if self.written - steps[0] > self.blocks or not np.all(self.segment[rows] == self._seg(i, previous)):
            return None
        return rows

    def _copy(self, src_rows: np.ndarray, slot: int) -> None:
        dst = self._slot_rows(slot)
        for name in ("feat", "thumb", "action", "feet", "H", "objective", "arm", "segment", "flags", "valence",
                     "step", "inst"):
            arr = getattr(self, name)
            arr[dst] = arr[src_rows]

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

    def pin_valued(self, i: int, key: str, kind: int = KIND_REACH, previous: bool = False) -> int | None:
        """Copy instance i's last window (which ends at the event) into the permanent store."""
        rows = self._last_window_rows(i, previous)
        if rows is None or not self.val_free:
            return None
        slot = self.val_free.pop()
        self.val_used.append(slot)
        self.val_key[slot] = str(key)
        self.val_kind[slot] = int(kind)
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

    # -- sampling ----------------------------------------------------------------------------------------------
    def _draw_k(self, k_min: int, k_max: int, geometric: float) -> int:
        return int(min(k_max, max(k_min, self.rng.geometric(geometric))))

    def _ring_start(self, T: int, k: int) -> int | None:
        if self.ring_size < (T + k + 20) * self.N:
            return None
        oldest = max(0, self.written - self.blocks + 16)     # keep clear of the blocks about to be overwritten
        for _ in range(16):
            step = int(self.rng.integers(oldest, self.written))
            r = (step % self.blocks) * self.N + int(self.rng.integers(0, self.N))
            end, ok = self.advance(np.array([r]), T - 1 + k)
            if ok[0] and np.isfinite(self.feet[end[0]]).all():
                return r
        return None

    def _window_start(self, slot: int, T: int, k: int, at_end: bool) -> tuple[int, int] | None:
        s = self.R + slot * self.L
        if T + k + 1 > self.L:
            k = self.L - T - 1
            if k < 1:
                return None
        t0 = s + self.L - T - k if at_end else s + int(self.rng.integers(1, self.L - T - k + 1))
        return t0, k

    def sample(self, B: int, T: int, *, k_min: int = 2, k_max: int = 24, geometric: float = 0.2, chunk: int = 4,
               mix: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> Sample | None:
        rows_l, k_l, src_l, kind_l = [], [], [], []
        tries = 0
        while len(rows_l) < B and tries < B * 8:
            tries += 1
            u = self.rng.random()
            k = self._draw_k(k_min, k_max, geometric)
            kind = KIND_REACH
            if u < mix[0] or (not self.res_used and not self.val_used):
                r = self._ring_start(T, k)
                if r is None:
                    if self.res_used or self.val_used:
                        continue
                    break
                src = 0
            elif u < mix[0] + mix[1] and self.res_used:
                slot = self.res_used[int(self.rng.integers(0, len(self.res_used)))]
                ws = self._window_start(slot, T, k, at_end=False)
                if ws is None:
                    continue
                r, k = ws
                src = 1
            elif self.val_used:
                keys = [self.val_key[s] for s in self.val_used]
                wts = np.array([1.0 / np.sqrt(self.val_count.get(kk, 1)) for kk in keys])
                slot = self.val_used[int(self.rng.choice(len(self.val_used), p=wts / wts.sum()))]
                ws = self._window_start(slot, T, k, at_end=True)
                if ws is None:
                    continue
                r, k = ws
                src, kind = 2, self.val_kind.get(slot, KIND_REACH)
            else:
                continue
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
                # the action at the goal frame moves AWAY from it: only actions whose outcome is at or
                # before that frame demonstrated reaching the goal
                act_mask[:, t, m] = ok & (t + m < (T - 1) + ks)
        goal, goal_ok = self.backproject(r0, T, ks)
        enter = kind == KIND_ENTER
        if enter.any():
            # the thing being walked into is the goal, wherever the feet ended (the scene changed)
            obj = self.objective[rows[enter]].astype(np.float32)
            has = np.isfinite(obj).all(axis=2)
            goal[enter] = np.where(has[..., None], obj, goal[enter])
            goal_ok[enter] = goal_ok[enter] | has
        k_rem = (T - 1 - np.arange(T))[None, :] + ks[:, None]
        val = self.valence[rows].mean(axis=1)
        weight = np.clip(np.exp(val), 0.25, 4.0).astype(np.float32)
        return Sample(rows, prev_rows, act_rows, act_mask, goal, goal_ok, kind, k_rem.astype(np.int64), weight,
                      np.array(src_l, dtype=np.int64))

    def summary(self) -> dict:
        return {"ring_rows": self.ring_size, "written_steps": self.written, "reservoir_windows": len(self.res_used),
                "reservoir_places": len(self.res_by_place), "valued_windows": len(self.val_used),
                "valued_keys": dict(self.val_count), **self.stats}


__all__ = ["Replay", "Sample", "FLAG_CUT", "FLAG_HUD", "FLAG_BLACK", "FLAG_EVENT", "FLAG_FREEZE",
           "ARM_IDLE", "ARM_SERVO", "ARM_PILOT", "ARM_REFLEX", "ARM_BABBLE", "ARM_TRIAL", "KIND_REACH", "KIND_ENTER"]
