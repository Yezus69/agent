"""Streaming O(N)-RAM strictly causal life-long latch wrapper around frozen GoalAttainmentDetector.

Leaves couch/brain/goal_attainment.py (v4) completely unchanged:
- Uses ONLY the frozen detector's own weights, thresholds, hold_frames, pre_max_prob, min_rise,
  and max_anchor_cos (ZERO handwritten duration cutoffs or re-tuned thresholds).
- Supports online step-by-step scoring during live rollouts (zero 2 GB RGB retention) AND offline
  chunked scoring over arbitrarily long full-life recordings at configurable stride (stride=1,2,3...).
- Resets ONLY on `first[t] == True` (new launch / new life from power-on).
- Tracks exact continuous post-latch `latch_run_ticks` and `latch_run_open` (right-censoring flag)
  purely as observable diagnostics.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from couch.brain.goal_attainment import GoalAttainmentDetector
from couch.brain.transition_bank import NUM_CELLS, FineVisualEncoder, center_norm_fine


class LifeLatchedGoalTracker:
    """Streaming O(N)-RAM strictly causal life-long latch around frozen GoalAttainmentDetector."""

    def __init__(
        self,
        detector: GoalAttainmentDetector,
        encoder: FineVisualEncoder,
        num_bodies: int,
        stride: int = 1,
    ):
        self.detector = detector
        self.encoder = encoder
        self.num_bodies = int(num_bodies)
        self.num_goals = detector.num_goals
        self.stride = max(1, int(stride))
        self.hold_steps = max(1, int(math.ceil(detector.hold_frames / self.stride)))

        self.dev = encoder.device
        self.c_mean = detector.cell_mean.to(self.dev)
        self.sp_net = detector.spatial.to(self.dev).eval()
        self.tau = detector.thresholds.cpu().numpy().reshape(1, self.num_goals)
        self.feat_dim = NUM_CELLS * int(detector.cell_mean.shape[-1])
        self.reset_all()

    def reset_all(self):
        n, m = self.num_bodies, self.num_goals
        self.tick = np.zeros(n, dtype=np.int32)
        self.has_anchor = np.zeros(n, dtype=bool)
        self.q_anc = torch.zeros((n, self.feat_dim), device=self.dev, dtype=torch.float32)
        self.last_q = torch.zeros((n, self.feat_dim), device=self.dev, dtype=torch.float32)
        self.last_probs = np.zeros((n, m), dtype=np.float32)
        self.min_p_seen = np.ones((n, m), dtype=np.float32)
        self.run_state = np.zeros((n, m), dtype=np.int32)
        self.run_attain = np.zeros((n, m), dtype=np.int32)
        self.ever_seen_state = np.zeros((n, m), dtype=bool)
        self.latched_life = np.zeros((n, m), dtype=bool)
        self.first_latch_tick = np.full((n, m), -1, dtype=np.int32)
        self.latch_run_ticks = np.zeros((n, m), dtype=np.int32)
        self.latch_run_open = np.zeros((n, m), dtype=bool)

    def mark_decision(self, mask: np.ndarray | None = None) -> np.ndarray:
        """Snapshot causal anchor at decision time (NEVER resets latched_life!) and return eligibility [N, M]."""
        if mask is None:
            mask = np.ones(self.num_bodies, dtype=bool)
        else:
            mask = np.asarray(mask, dtype=bool)
        if mask.any():
            idx = torch.from_numpy(np.flatnonzero(mask)).to(self.dev)
            self.q_anc[idx] = self.last_q[idx]
            self.has_anchor[mask] = True
            self.run_attain[mask] = 0
        return self.eligible()

    def eligible(self) -> np.ndarray:
        """Bodies/goals eligible for a fresh life-long attainment right now: never latched, not in state, p < pre_max."""
        in_state = self.run_state >= self.hold_steps
        return (~self.latched_life) & (~in_state) & (self.last_probs < self.detector.pre_max_prob)

    def _apply_step(
        self,
        probs: np.ndarray,     # [N, M] f32
        qt: torch.Tensor,      # [N, feat_dim] f32 on self.dev
        bad: np.ndarray,       # [N] bool
        first: np.ndarray,     # [N] bool
        dt: int,
    ) -> dict[str, np.ndarray]:
        n, m = self.num_bodies, self.num_goals
        f_t = np.asarray(first, dtype=bool)
        if f_t.any():
            self.tick[f_t] = 0
            self.has_anchor[f_t] = False
            self.min_p_seen[f_t] = 1.0
            self.run_state[f_t] = 0
            self.run_attain[f_t] = 0
            self.ever_seen_state[f_t] = False
            self.latched_life[f_t] = False
            self.first_latch_tick[f_t] = -1
            self.latch_run_ticks[f_t] = 0
            self.latch_run_open[f_t] = False

        self.last_q.copy_(qt)
        self.last_probs[:] = probs

        need_anc = (~self.has_anchor) & (~bad)
        if need_anc.any():
            idx = torch.from_numpy(np.flatnonzero(need_anc)).to(self.dev)
            self.q_anc[idx] = qt[idx]
            self.has_anchor[need_anc] = True

        anc_cos = np.where(
            self.has_anchor,
            (qt * self.q_anc).sum(dim=-1).cpu().numpy(),
            1.0,
        ).astype(np.float32)

        raw_s = (probs >= self.tau) & (~bad[:, None])
        self.run_state = np.where(raw_s, self.run_state + 1, 0)
        state_hit = self.run_state >= self.hold_steps
        self.ever_seen_state |= state_hit

        still_open = self.latch_run_open & raw_s
        self.latch_run_ticks = np.where(still_open, self.latch_run_ticks + dt, self.latch_run_ticks)
        self.latch_run_open = still_open

        pre_low = self.min_p_seen < self.detector.pre_max_prob
        rose_ok = (probs - self.min_p_seen) >= self.detector.min_rise
        dep_ok = anc_cos[:, None] < self.detector.max_anchor_cos
        raw_a = raw_s & (~self.latched_life) & pre_low & rose_ok & dep_ok
        self.run_attain = np.where(raw_a, self.run_attain + 1, 0)

        fresh_latch = (self.run_attain >= self.hold_steps) & (~self.latched_life)
        if fresh_latch.any():
            self.latched_life |= fresh_latch
            t_cur = np.broadcast_to(self.tick[:, None], (n, m))
            self.first_latch_tick = np.where(fresh_latch, t_cur, self.first_latch_tick)
            self.latch_run_ticks = np.where(fresh_latch, dt, self.latch_run_ticks)
            self.latch_run_open |= fresh_latch

        valid_f = ~bad
        if valid_f.any():
            self.min_p_seen[valid_f] = np.minimum(self.min_p_seen[valid_f], probs[valid_f])

        self.tick += dt
        return {
            "probs": probs,
            "state_hit": state_hit,
            "fresh_latch": fresh_latch,
            "latched_life": self.latched_life.copy(),
            "first_latch_tick": self.first_latch_tick.copy(),
            "latch_run_ticks": self.latch_run_ticks.copy(),
            "latch_run_open": self.latch_run_open.copy(),
            "anc_cos": anc_cos,
            "bad": bad,
        }

    @torch.inference_mode()
    def _encode_flat(self, flat_frames: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
        p_l, q_l, b_l = [], [], []
        for j in range(0, len(flat_frames), batch_size):
            enc = self.encoder.encode_batch(np.ascontiguousarray(flat_frames[j : j + batch_size]))
            qg = center_norm_fine(enc["grid"], self.c_mean, joint_norm=True)
            logits = self.sp_net(qg, enc["depth"])
            p_l.append(torch.sigmoid(logits).cpu().numpy())
            q_l.append((qg.float().flatten(1) * (1.0 / math.sqrt(NUM_CELLS))).cpu())
            b_l.append((enc["fade"] | enc["occl"]).cpu().numpy())
        return np.concatenate(p_l, axis=0), torch.cat(q_l, dim=0), np.concatenate(b_l, axis=0)

    @torch.inference_mode()
    def step(
        self,
        frames: np.ndarray,           # [N, H, W, 3] uint8
        first: np.ndarray,            # [N] bool (True on launch / life reset)
        batch_size: int = 128,
        tick_step: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Process one sampled timestep across N bodies with O(N) RAM and zero future peeking."""
        assert frames.shape[0] == self.num_bodies, f"Expected {self.num_bodies} bodies, got {frames.shape[0]}"
        dt = self.stride if tick_step is None else int(tick_step)
        probs, q_cpu, bad = self._encode_flat(frames, batch_size=batch_size)
        return self._apply_step(probs, q_cpu.to(self.dev), bad, first, dt=dt)

    @torch.inference_mode()
    def score_sequence(
        self,
        rgb: np.ndarray,           # [T, N, H, W, 3] uint8 (mmap safe!)
        first: np.ndarray,         # [T, N] bool
        decision_tick: int | None = None,
        batch_size: int = 128,
    ) -> dict[str, np.ndarray]:
        """Offline chunked O(batch_size)-RAM scoring of an entire full-life recording at `self.stride`."""
        self.reset_all()
        t_len, n, h, w, c = rgb.shape
        assert n == self.num_bodies
        sample_ts = list(range(0, t_len, self.stride))
        s_len = len(sample_ts)
        m = self.num_goals

        fresh_events = np.zeros((s_len, n, m), dtype=bool)
        state_events = np.zeros((s_len, n, m), dtype=bool)
        elig_decision = np.ones((n, m), dtype=bool)
        dec_marked = False

        k_steps = max(1, batch_size // max(1, n))
        prev_t = 0
        for s0 in range(0, s_len, k_steps):
            s1 = min(s_len, s0 + k_steps)
            ts_blk = sample_ts[s0:s1]
            chunk = np.stack([np.array(rgb[t], copy=True) for t in ts_blk], axis=0).reshape((s1 - s0) * n, h, w, c)
            p_blk, q_blk, b_blk = self._encode_flat(chunk, batch_size=batch_size)
            p_blk = p_blk.reshape(s1 - s0, n, m)
            q_blk = q_blk.view(s1 - s0, n, -1)
            b_blk = b_blk.reshape(s1 - s0, n)

            for di, t in enumerate(ts_blk):
                si = s0 + di
                if si == 0:
                    f_step = np.asarray(first[0], dtype=bool)
                else:
                    f_step = np.asarray(first[prev_t + 1 : t + 1], dtype=bool).any(axis=0)
                prev_t = t
                out = self._apply_step(p_blk[di], q_blk[di].to(self.dev), b_blk[di], f_step, dt=self.stride)
                fresh_events[si] = out["fresh_latch"]
                state_events[si] = out["state_hit"]
                if decision_tick is not None and (not dec_marked) and t >= decision_tick:
                    elig_decision = self.mark_decision()
                    dec_marked = True

        return {
            "sample_ticks": np.asarray(sample_ts, dtype=np.int32),
            "fresh_events": fresh_events,
            "state_events": state_events,
            "latched_life": self.latched_life.copy(),
            "first_latch_tick": self.first_latch_tick.copy(),
            "latch_run_ticks": self.latch_run_ticks.copy(),
            "latch_run_censored": self.latch_run_open.copy(),
            "ever_seen_state": self.ever_seen_state.copy(),
            "elig_decision": elig_decision,
        }
