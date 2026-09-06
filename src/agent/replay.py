"""Replay v5: the agent's experience as features, in three tiers.

Without state restore there are no episodes to reset into; each instance
lives one long stream cut into SEGMENTS by scene cuts (a door, a death, a
load). Every training example is a window of one segment: T consecutive
decisions, the actions taken (a chunk of the next few per decision), and
a hindsight goal k decisions past the window's end.

Records are the frozen eye feature (4608 fp16), a 45x80 colour thumbnail,
the action, the atlas node, the segment, event flags and a valence the
events write later. No full frames: at ~20 KB per decision the store holds
hours, not minutes, which is what keeps the pilot from forgetting the
castle door while it learns the lobby.

Three tiers share one row-addressed store:
  * the RING: the most recent ring_steps fleet steps, written every step;
  * the RESERVOIR: fixed windows of L rows copied out of the ring, kept per
    atlas node under reservoir sampling, so no region of the world is ever
    fully evicted;
  * the VALUED store: windows that END in an event with positive valence,
    never evicted, sampled by 1/sqrt(count per event key) so one boss grab
    weighs as much as a thousand coins.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FLAG_CUT = 1          # the frame is not continuous with the previous one (scene load, death, restart)
FLAG_HUD = 2          # a HUD region changed
FLAG_BLACK = 4        # the frame is (nearly) black: loading
FLAG_RESTART = 8      # the platform restarted this instance (crash recovery, power-on)
FLAG_EVENT = 16       # an event was recorded at this row
FLAG_FREEZE = 32      # the screen froze while actions varied (dialog, cutscene)


@dataclass
class Sample:
    """Index arrays into the store (all (B,T) unless noted) plus per-sample weights."""
    rows: np.ndarray          # (B,T) the decision rows
    prev: np.ndarray          # (B,T) the row before (== rows where the segment starts)
    nxt: np.ndarray           # (B,T) the row after (inverse dynamics)
    act_rows: np.ndarray      # (B,T,C) rows of the action chunk starting at t
    act_mask: np.ndarray      # (B,T,C) 1 where the chunk row exists and is not past the goal
    goal_rows: np.ndarray     # (B,3) breadcrumb goal rows (k/3, 2k/3, k past the window end)
    k_rem: np.ndarray         # (B,T) decisions from t to the last goal
    weight: np.ndarray        # (B,) valence weight for the imitation loss
    source: np.ndarray        # (B,) 0 ring, 1 reservoir, 2 valued
    fwd_rows: np.ndarray | None = None    # (B,T) the row lag+chunk decisions after t (the forward model's target)
    fwd_mask: np.ndarray | None = None    # (B,T) 1 where that row exists in the segment


class Replay:
    def __init__(self, n_inst: int, feat_dim: int, n_heads: int, *, ring_steps: int = 50_000, window_len: int = 48,
                 reservoir_windows: int = 3000, valued_windows: int = 1000, per_node_cap: int = 6,
                 thumb_hw: tuple[int, int] = (45, 80), seed: int = 0) -> None:
        self.N = int(n_inst)
        self.D = int(feat_dim)
        self.L = int(window_len)
        self.blocks = max(4, int(ring_steps))
        self.R = self.blocks * self.N                      # ring rows [0, R)
        self.n_res = int(reservoir_windows)
        self.n_val = int(valued_windows)
        self.per_node_cap = int(per_node_cap)
        n_rows = self.R + (self.n_res + self.n_val) * self.L
        H, W = thumb_hw
        self.feat = np.zeros((n_rows, self.D), dtype=np.float16)
        self.thumb = np.zeros((n_rows, H, W, 3), dtype=np.uint8)
        self.action = np.zeros((n_rows, int(n_heads)), dtype=np.int8)
        self.node = np.full((n_rows,), -1, dtype=np.int32)
        self.segment = np.full((n_rows,), -1, dtype=np.int64)
        self.flags = np.zeros((n_rows,), dtype=np.uint8)
        self.valence = np.zeros((n_rows,), dtype=np.float32)
        self.goal_node = np.full((n_rows,), -1, dtype=np.int32)
        self.intent = np.zeros((n_rows,), dtype=np.int8)
        self.step = np.full((n_rows,), -1, dtype=np.int64)
        self.inst = np.zeros((n_rows,), dtype=np.int8)
        self.odo = np.zeros((n_rows, 6), dtype=np.float32)    # frame, x, z, heading, speed, quality (path integration)
        self.written = 0
        self._next_segment = 0
        self.cur_segment = np.full((self.N,), -1, dtype=np.int64)
        self.prev_segment = np.full((self.N,), -1, dtype=np.int64)    # the segment before the last cut (cut events credit it)
        self.seg_len = np.zeros((self.N,), dtype=np.int64)
        for i in range(self.N):
            self.new_segment(i)
        self.rng = np.random.default_rng(seed)
        # reservoir: slots [0, n_res) -> row R + s*L
        self.res_used: list[int] = []                  # slot ids in use
        self.res_free: list[int] = list(range(self.n_res))
        self.res_by_node: dict[int, list[int]] = {}
        self.res_seen: dict[int, int] = {}
        self.res_slot_node: dict[int, int] = {}
        # valued: slots [n_res, n_res + n_val)
        self.val_used: list[int] = []
        self.val_free: list[int] = list(range(self.n_res, self.n_res + self.n_val))
        self.val_key: dict[int, str] = {}
        self.val_count: dict[str, int] = {}
        self.stats = {"reservoir_offers": 0, "reservoir_kept": 0, "valued_pinned": 0}

    # -- segments -----------------------------------------------------------------
    def new_segment(self, i: int) -> int:
        self.prev_segment[i] = self.cur_segment[i]
        self.cur_segment[i] = self._next_segment
        self._next_segment += 1
        self.seg_len[i] = 0
        return int(self.cur_segment[i])

    # -- ring writes -------------------------------------------------------------------
    @property
    def ring_size(self) -> int:
        return min(self.written, self.blocks) * self.N

    def _block_rows(self, step: int) -> slice:
        b = step % self.blocks
        return slice(b * self.N, (b + 1) * self.N)

    def add(self, feat: np.ndarray, thumb: np.ndarray, action: np.ndarray, node: np.ndarray, flags: np.ndarray,
            goal_node: np.ndarray, intent: np.ndarray, odo: np.ndarray | None = None) -> np.ndarray:
        """One fleet step for all instances (start new segments BEFORE adding a cut row). Returns rows.
        ``odo`` (N,6): the path integration's (frame, x, z, heading, speed, quality) at this frame, if any."""
        rows = self._block_rows(self.written)
        r = np.arange(rows.start, rows.stop)
        self.odo[rows] = odo if odo is not None else 0.0
        self.feat[rows] = feat.astype(np.float16, copy=False)
        self.thumb[rows] = thumb
        self.action[rows] = action
        self.node[rows] = node
        self.segment[rows] = self.cur_segment
        self.flags[rows] = flags
        self.valence[rows] = 0.0
        self.goal_node[rows] = goal_node
        self.intent[rows] = intent
        self.step[rows] = self.written
        self.inst[rows] = np.arange(self.N)
        self.seg_len += 1
        self.written += 1
        return r

    def _seg(self, i: int, previous: bool) -> int:
        return int(self.prev_segment[i] if previous else self.cur_segment[i])

    def _segment_end_step(self, i: int, previous: bool, max_back: int = 128) -> int | None:
        """The newest fleet step whose row for instance i lies in the wanted segment (the current one ends at
        the latest step; the previous one ended at the last cut, a few steps back)."""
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
        """Ring row of instance i ``steps_back`` fleet steps before the end of its current segment
        (``previous``: the segment before its last cut); None if gone or outside that segment."""
        end = self._segment_end_step(i, previous)
        if end is None:
            return None
        step = end - int(steps_back)
        if step < 0 or self.written - step > self.blocks:
            return None
        r = (step % self.blocks) * self.N + int(i)
        if self.segment[r] != self._seg(i, previous):
            return None
        return int(r)

    def mark_valence(self, i: int, value: float, span: int, decay: float = 0.97, previous: bool = False) -> int:
        """Credit the last ``span`` rows of instance i's segment with a decaying share of value. A cut event
        (a door entered, a death) credits the segment that led to the cut (``previous=True``)."""
        n = 0
        v = float(value)
        for m in range(int(span)):
            r = self.row_of(i, m, previous)
            if r is None:
                break
            self.valence[r] += v
            v *= decay
            n += 1
        return n

    # -- windows: copying out of the ring ---------------------------------------------------
    def _slot_rows(self, slot: int) -> slice:
        s = self.R + slot * self.L
        return slice(s, s + self.L)

    def _last_window_rows(self, i: int, previous: bool = False) -> np.ndarray | None:
        """The last L ring rows of instance i's segment (the current one, or the one before its last cut)
        if they all lie in that segment."""
        end = self._segment_end_step(i, previous)
        if end is None or end + 1 < self.L:
            return None
        steps = np.arange(end + 1 - self.L, end + 1)
        rows = (steps % self.blocks) * self.N + int(i)
        if self.written - steps[0] > self.blocks:
            return None
        if not np.all(self.segment[rows] == self._seg(i, previous)):
            return None
        return rows

    def _copy(self, src_rows: np.ndarray, slot: int) -> None:
        dst = self._slot_rows(slot)
        for name in ("feat", "thumb", "action", "node", "segment", "flags", "valence", "goal_node", "intent",
                     "step", "inst", "odo"):
            arr = getattr(self, name)
            arr[dst] = arr[src_rows]

    def offer_reservoir(self, i: int) -> bool:
        """Offer instance i's last window to the per-node reservoir (call every L steps)."""
        rows = self._last_window_rows(i)
        if rows is None:
            return False
        node = int(self.node[rows[0]])
        if node < 0:
            vals = self.node[rows]
            vals = vals[vals >= 0]
            if len(vals) == 0:
                return False
            node = int(np.bincount(vals).argmax())
        self.stats["reservoir_offers"] += 1
        seen = self.res_seen.get(node, 0) + 1
        self.res_seen[node] = seen
        mine = self.res_by_node.setdefault(node, [])
        if len(mine) < self.per_node_cap:
            if self.res_free:
                slot = self.res_free.pop()
            else:
                # the reservoir is full: take a slot from the most represented node
                big = max(self.res_by_node, key=lambda k: len(self.res_by_node[k]))
                if big == node or len(self.res_by_node[big]) <= 1:
                    return False
                slot = self.res_by_node[big].pop(int(self.rng.integers(0, len(self.res_by_node[big]))))
                self.res_used.remove(slot)
            mine.append(slot)
            self.res_used.append(slot)
        else:
            # Vitter's algorithm R per node: keep with probability cap/seen, replacing one of ours
            if self.rng.random() >= self.per_node_cap / seen:
                return False
            slot = mine[int(self.rng.integers(0, len(mine)))]
        self.res_slot_node[slot] = node
        self._copy(rows, slot)
        self.stats["reservoir_kept"] += 1
        return True

    def pin_valued(self, i: int, key: str, previous: bool = False) -> int | None:
        """Copy instance i's last window (which ends at the event) into the permanent store."""
        rows = self._last_window_rows(i, previous)
        if rows is None:
            return None
        if not self.val_free:
            return None
        slot = self.val_free.pop()
        self.val_used.append(slot)
        self.val_key[slot] = str(key)
        self.val_count[key] = self.val_count.get(key, 0) + 1
        self._copy(rows, slot)
        self.stats["valued_pinned"] += 1
        return slot

    def unpin_valued(self, slot: int) -> bool:
        """Free a valued window (its event turned out to precede a death): it is training data no more."""
        if slot not in self.val_used:
            return False
        self.val_used.remove(slot)
        self.val_free.append(slot)
        key = self.val_key.pop(slot, None)
        if key is not None:
            self.val_count[key] = max(0, self.val_count.get(key, 1) - 1)
        self.valence[self._slot_rows(slot)] = 0.0
        self.stats["valued_unpinned"] = self.stats.get("valued_unpinned", 0) + 1
        return True

    # -- row arithmetic across both regions ----------------------------------------------------
    def advance(self, rows: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
        """rows + m decisions of the same instance: (new rows, valid mask). Ring rows step by N
        (mod R) with step/segment checks; window rows step by 1 inside their slot."""
        rows = np.asarray(rows, dtype=np.int64)
        out = rows.copy()
        valid = np.ones(rows.shape, dtype=bool)
        ring = rows < self.R
        if ring.any():
            r = rows[ring]
            nr = (r + m * self.N) % self.R
            ok = (self.step[nr] == self.step[r] + m) & (self.segment[nr] == self.segment[r]) & (self.step[nr] >= 0)
            out[ring] = np.where(ok, nr, r)
            valid[ring] = ok
        win = ~ring
        if win.any():
            r = rows[win]
            start = self.R + ((r - self.R) // self.L) * self.L
            nr = r + m
            ok = (nr >= start) & (nr < start + self.L)
            out[win] = np.where(ok, nr, r)
            valid[win] = ok
        return out, valid

    # -- sampling ------------------------------------------------------------------------------------
    def _draw_k(self, k_min: int, k_max: int, geometric: float) -> int:
        return int(min(k_max, max(k_min, self.rng.geometric(geometric))))

    def _ring_start(self, T: int, k: int) -> int | None:
        size = self.ring_size
        if size < (T + k + 20) * self.N:
            return None
        # keep clear of the blocks about to be overwritten
        oldest = max(0, self.written - self.blocks + 16)
        for _ in range(16):
            step = int(self.rng.integers(oldest, self.written))
            r = (step % self.blocks) * self.N + int(self.rng.integers(0, self.N))
            end, ok = self.advance(np.array([r]), T - 1 + k)
            if ok[0]:
                return r
        return None

    def _window_start(self, slot: int, T: int, k: int, at_end: bool) -> tuple[int, int] | None:
        s = self.R + slot * self.L
        if T + k + 1 > self.L:
            k = self.L - T - 1
            if k < 1:
                return None
        if at_end:
            t0 = s + self.L - T - k
        else:
            t0 = s + int(self.rng.integers(1, self.L - T - k + 1))
        return t0, k

    def sample(self, B: int, T: int, *, k_min: int = 4, k_max: int = 32, geometric: float = 0.08, chunk: int = 4,
               mix: tuple[float, float, float] = (0.6, 0.2, 0.2), jitter: int = 3, lag: int = 0) -> Sample | None:
        """``lag``: rows store the action EXECUTED during row -> row+1. With lag 1 the pilot decides one
        decision late (its decision at frame t is executed during t+1 -> t+2, overlapping the emulators), so
        the chunk targets for row t are the actions at rows t+1.., and its "previous action" input is the
        one executing now, action[row]."""
        rows_l, k_l, src_l = [], [], []
        tries = 0
        while len(rows_l) < B and tries < B * 8:
            tries += 1
            u = self.rng.random()
            k = self._draw_k(k_min, k_max, geometric)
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
                src = 2
            else:
                continue
            rows_l.append(r)
            k_l.append(k)
            src_l.append(src)
        if not rows_l:
            return None
        B = len(rows_l)
        r0 = np.array(rows_l)
        ks = np.array(k_l)
        rows = np.zeros((B, T), dtype=np.int64)
        for t in range(T):
            rows[:, t], _ = self.advance(r0, t)
        prev, ok = self.advance(rows[:, 0], -1)
        prev_rows = np.concatenate([np.where(ok, prev, rows[:, 0])[:, None], rows[:, :-1]], axis=1)
        nxt = np.zeros_like(rows)
        for t in range(T):
            nxt[:, t], _ = self.advance(rows[:, t], 1)
        end = rows[:, -1]
        act_rows = np.zeros((B, T, chunk), dtype=np.int64)
        act_mask = np.zeros((B, T, chunk), dtype=np.float32)
        for t in range(T):
            for m in range(chunk):
                ar, ok = self.advance(rows[:, t], m + lag)
                act_rows[:, t, m] = ar
                act_mask[:, t, m] = ok & (t + m + lag <= (T - 1) + ks)    # never imitate past the goal
        goal_rows = np.zeros((B, 3), dtype=np.int64)
        for b in range(B):
            k = int(ks[b])
            offs = [max(1, int(np.ceil(k / 3))), max(1, int(np.ceil(2 * k / 3))), k]
            lo = 1
            for j, o in enumerate(offs):
                if j < 2 and jitter > 0:
                    o = int(np.clip(o + self.rng.integers(-jitter, jitter + 1), lo, k))   # breadcrumbs stay in order
                lo = o
                gr, ok = self.advance(end[b:b + 1], o)
                goal_rows[b, j] = gr[0] if ok[0] else end[b]
        fwd_rows = np.zeros((B, T), dtype=np.int64)
        fwd_mask = np.zeros((B, T), dtype=np.float32)
        for t in range(T):
            fr, ok = self.advance(rows[:, t], lag + chunk)
            fwd_rows[:, t] = fr
            fwd_mask[:, t] = ok
        k_rem = (T - 1 - np.arange(T))[None, :] + ks[:, None]
        val = self.valence[rows].mean(axis=1)
        weight = np.clip(np.exp(np.clip(val, 0.0, None)), 1.0, 4.0).astype(np.float32)
        return Sample(rows, prev_rows, nxt, act_rows, act_mask, goal_rows, k_rem.astype(np.int64), weight,
                      np.array(src_l, dtype=np.int64), fwd_rows, fwd_mask)

    def summary(self) -> dict:
        return {"ring_rows": self.ring_size, "written_steps": self.written, "reservoir_windows": len(self.res_used),
                "reservoir_nodes": len(self.res_by_node), "valued_windows": len(self.val_used),
                "valued_keys": dict(self.val_count), **self.stats}


__all__ = ["Replay", "Sample", "FLAG_CUT", "FLAG_HUD", "FLAG_BLACK", "FLAG_RESTART", "FLAG_EVENT", "FLAG_FREEZE"]
