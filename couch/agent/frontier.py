"""100% Pixel-Only FrontierMemory (H4-Clean Go-Explore Without Savestates) for One-v7.

Strictly compliant with Charter H1-H7:
- H1 (Pixels in, pad out): Indexed strictly by `QuasimetricReachability` embeddings `z_s`
  plus purely pixel-sensed statistics (visit count `N(m)`, running `PrefEnsemble` utility
  `u(m)`, world-model epistemic uncertainty `unc(m)`, pixel-sensed objective/event
  proximity `obj_near(m)`, empirical reachability rate `reach_rate(m)`, and `symlog(sc)`).
  ZERO telemetry imports, labels, thresholds, or weights.
- H2/H6 (Same code for every game): Zero game-specific constants, zero 1D place ladder
  dependency, 100% scale-invariant adaptive quantile insertion radius `r_novel` and rank-
  normalized priority scores. Identical code & parameters across SM64, ViZDoom, and any game.
- H4 (Zero savestates / zero placement): Go-Explore without restores — `FrontierMemory`
  selects reachable frontier subgoals `g = z_m` so the agent walks itself back naturally
  from power-on via `GoalPolicyHead`, then switches cleanly into frontier-exploration mode
  upon arrival (`d(z_now, g) < r_reach`) for Breakthrough C's coherent interactive probes.
- H5 (Real time): Vectorized GPU quasimetric distance updates & cached `[K_max, K_max]`
  symmetric distance matrix for sub-millisecond batched updates and selection.
- H7 (Zero external archive at frozen exam time): Strictly refuses `frozen=True` on init,
  observation, selection, and body stepping; frozen exams use ONLY internal `SubgoalProposer`
  inside frozen network weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from couch.agent.quasimetric import symlog


def _rank01(x: torch.Tensor) -> torch.Tensor:
    """Scale-invariant rank normalization mapping a 1D tensor `[M]` into `[0, 1]`."""
    m = x.numel()
    if m <= 1:
        return torch.full_like(x, 0.5, dtype=torch.float32)
    xf = x.float()
    if float((xf.max() - xf.min()).item()) <= 1e-12:
        return torch.full_like(xf, 0.5)
    order = torch.argsort(xf)
    ranks = torch.empty_like(xf)
    ranks[order] = torch.linspace(0.0, 1.0, steps=m, device=xf.device, dtype=torch.float32)
    return ranks


def _unwrap_reach(reach_or_module: Any) -> Any:
    """Accept either a `QuasimetricReachability` or a `QuasimetricModule`."""
    if hasattr(reach_or_module, "reach") and hasattr(reach_or_module.reach, "pairwise_distance"):
        return reach_or_module.reach
    if hasattr(reach_or_module, "pairwise_distance") and hasattr(reach_or_module, "distance"):
        return reach_or_module
    raise TypeError("FrontierMemory requires a QuasimetricReachability or QuasimetricModule")


@dataclass
class FrontierConfig:
    """Game-agnostic, scale-invariant hyperparameters for `FrontierMemory` (H6)."""

    k_max: int = 512
    novel_quantile: float = 0.25          # Adaptive quantile of archive nearest-neighbor distances
    stream_floor_quantile: float = 0.04   # Scale-invariant camera-turn floor while archive fills
    reach_ratio: float = 0.90             # Arrival threshold r_reach = reach_ratio * r_novel
    t_goal: int = 200                     # Max ticks pursuing a goal before timeout (20s @ 10Hz)
    t_explore: int = 40                   # Ticks in frontier-exploration mode on arrival (4s @ 10Hz)
    ema_decay: float = 0.15               # EMA rate for node utility/uncertainty/obj_near updates
    r_ema: float = 0.10                   # EMA smoothing for adaptive r_novel & stream scale
    min_nodes_for_quantile: int = 24      # Nodes required before archive nn_dist quantile dominates
    iso_k: int = 5                        # k-NN neighborhood size for density-isolation scoring
    # Rank-normalized goal-selection weights (prioritize high-utility & objective frontiers)
    w_rarity: float = 0.7
    w_unc: float = 0.7
    w_util: float = 1.4
    w_obj: float = 1.2
    # High-utility frontier plateau exploration trigger (H6 scale-invariant, H7 training-only)
    plateau_quantile: float = 0.88        # Top 12% of archive utility triggers plateau probes
    plateau_min_std: float = 1e-3         # Guard against flat/constant-utility archives (e.g. zero-pref games)
    plateau_dwell: int = 6                # Consecutive ticks in top-utility basin before pulse (0.6s @ 10Hz)
    plateau_explore_ticks: int = 16       # Short coherent plateau explore pulse duration (1.6s @ 10Hz)
    plateau_cooldown: int = 60            # Per-body cooldown between plateau pulses (6s @ 10Hz)
    # Intermediate-horizon reachability sweet spot (scale-invariant quantile of d(z_now, z_m))
    sweet_q: float = 0.25
    sweet_sigma: float = 0.35
    select_temp: float = 0.50
    # Retention/eviction priority weights (protects isolated rare frontier & high-unc/util/event nodes)
    evict_iso_w: float = 1.80
    evict_rare_w: float = 0.80
    evict_util_w: float = 0.80
    evict_unc_w: float = 1.00
    evict_obj_w: float = 1.00
    # Beta-Bernoulli prior for empirical reachability success rate
    reach_alpha0: float = 1.0
    reach_beta0: float = 1.0
    # Optional mild HUD-context affinity weight (0 disables)
    sc_affinity_w: float = 0.15
    # Max incoming states sampled per batch to estimate stream distance scale
    stream_sample_max: int = 64


@dataclass
class FrontierBodyState:
    """Per-body Go-Explore pursuit & frontier-exploration state (H4-clean, zero savestates)."""

    goal_idx: np.ndarray        # [N] int64: assigned archive slot (-1 if none)
    goal_z: torch.Tensor        # [N, S, D_q] float32: target quasimetric embedding
    has_goal: np.ndarray        # [N] bool: True while actively walking to goal_z
    explore_mode: np.ndarray    # [N] bool: True right after arrival -> hand off to interactive probes
    goal_steps: np.ndarray      # [N] int32: ticks elapsed pursuing current goal
    explore_steps: np.ndarray   # [N] int32: ticks remaining in frontier-exploration mode
    arrived_last: np.ndarray    # [N] bool: arrival pulse on latest tick
    timed_out_last: np.ndarray  # [N] bool: timeout pulse on latest tick
    last_node: np.ndarray       # [N] int64: most recent nearest archive node (-1 if unknown)
    plateau_cooldown: np.ndarray  # [N] int32: ticks remaining before next high-utility plateau pulse
    plateau_streak: np.ndarray    # [N] int32: consecutive ticks dwelling in top-utility plateau basin
    plateau_last: np.ndarray      # [N] bool: high-utility plateau trigger pulse on latest tick

    @classmethod
    def zeros(
        cls,
        n_bodies: int,
        n_scales: int,
        d_q: int,
        device: torch.device | str = "cpu",
    ) -> "FrontierBodyState":
        return cls(
            goal_idx=np.full(n_bodies, -1, dtype=np.int64),
            goal_z=torch.zeros(n_bodies, n_scales, d_q, device=device, dtype=torch.float32),
            has_goal=np.zeros(n_bodies, dtype=np.bool_),
            explore_mode=np.zeros(n_bodies, dtype=np.bool_),
            goal_steps=np.zeros(n_bodies, dtype=np.int32),
            explore_steps=np.zeros(n_bodies, dtype=np.int32),
            arrived_last=np.zeros(n_bodies, dtype=np.bool_),
            timed_out_last=np.zeros(n_bodies, dtype=np.bool_),
            last_node=np.full(n_bodies, -1, dtype=np.int64),
            plateau_cooldown=np.zeros(n_bodies, dtype=np.int32),
            plateau_streak=np.zeros(n_bodies, dtype=np.int32),
            plateau_last=np.zeros(n_bodies, dtype=np.bool_),
        )


class FrontierMemory:
    """Fixed-capacity pixel-only visual frontier archive & H4-clean Go-Explore goal selector.

    Maintains up to `K_max` diverse visual frontier nodes indexed strictly by
    `QuasimetricReachability` embeddings `z_s`. Uses an adaptive, scale-invariant quantile
    insertion radius `r_novel` so camera-turn duplicates merge cleanly into existing nodes
    while physically distinct frontier regions claim dedicated slots even when rare.

    Strictly training-only (H7): refuses `frozen=True`. Frozen exams must use the internal
    weight-resident `SubgoalProposer` (`p_goal(z_g | h, sc)`).
    """

    def __init__(
        self,
        reach: Any,
        *,
        cfg: FrontierConfig | None = None,
        n_sc: int = 8,
        device: torch.device | str | None = None,
        frozen: bool = False,
    ):
        if frozen:
            raise RuntimeError(
                "FrontierMemory is strictly disabled when frozen=True "
                "(H7: frozen exams must use internal SubgoalProposer only with zero external archive)"
            )
        self.reach = _unwrap_reach(reach)
        self.cfg = FrontierConfig() if cfg is None else cfg
        if self.cfg.k_max < 2:
            raise ValueError(f"k_max must be >= 2, got {self.cfg.k_max}")
        self.k_max = int(self.cfg.k_max)
        self.n_scales = int(self.reach.n_scales)
        self.d_q = int(self.reach.d_q)
        self.n_sc = int(n_sc)
        self.frozen = False

        if device is None:
            try:
                dev = next(self.reach.parameters()).device
            except StopIteration:
                dev = torch.device("cpu")
        else:
            dev = torch.device(device)
        self.device = dev

        # Archive node buffers (strictly pixel-sensed, zero telemetry)
        self.z = torch.zeros(self.k_max, self.n_scales, self.d_q, device=dev, dtype=torch.float32)
        self.d_h: int = int(getattr(self.reach, "d_in", 0))
        self.h: torch.Tensor | None = (
            torch.zeros(self.k_max, self.d_h, device=dev, dtype=torch.float16) if self.d_h > 0 else None
        )
        self.h_valid = torch.zeros(self.k_max, device=dev, dtype=torch.bool)
        self.sc_sig = torch.zeros(self.k_max, self.n_sc, device=dev, dtype=torch.float32)
        self.sc_seen = torch.zeros(self.k_max, device=dev, dtype=torch.bool)
        self.visits = torch.zeros(self.k_max, device=dev, dtype=torch.float32)
        self.utility = torch.zeros(self.k_max, device=dev, dtype=torch.float32)
        self.uncertainty = torch.zeros(self.k_max, device=dev, dtype=torch.float32)
        self.obj_near = torch.zeros(self.k_max, device=dev, dtype=torch.float32)
        self.reach_attempts = torch.zeros(self.k_max, device=dev, dtype=torch.float32)
        self.reach_successes = torch.zeros(self.k_max, device=dev, dtype=torch.float32)
        self.first_step = torch.zeros(self.k_max, device=dev, dtype=torch.long)
        self.last_step = torch.zeros(self.k_max, device=dev, dtype=torch.long)
        self.parent = torch.full((self.k_max,), -1, device=dev, dtype=torch.long)

        # Exact cached symmetric pairwise distance matrix among active nodes (diag = +inf)
        self.d_sym_mat = torch.full((self.k_max, self.k_max), float("inf"), device=dev, dtype=torch.float32)

        self.size: int = 0
        self.step_count: int = 0
        self.r_novel: float = 0.0
        self._stream_floor: float = 0.0
        self._stream_median: float = 0.0

        # Diagnostic counters (zero telemetry)
        self.total_observed: int = 0
        self.total_inserted: int = 0
        self.total_replaced: int = 0
        self.total_merged: int = 0

    def _guard_not_frozen(self, frozen: bool = False) -> None:
        if frozen or self.frozen:
            raise RuntimeError(
                "FrontierMemory refused call under frozen=True "
                "(H7: zero external archive allowed at frozen exam time)"
            )

    def _format_z(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.detach().to(device=self.device, dtype=torch.float32)
        if zf.ndim == 2 and zf.shape[-1] == self.n_scales * self.d_q:
            zf = zf.view(-1, self.n_scales, self.d_q)
        elif zf.ndim == 1 and zf.shape[0] == self.n_scales * self.d_q:
            zf = zf.view(1, self.n_scales, self.d_q)
        elif zf.ndim == 2 and zf.shape == (self.n_scales, self.d_q):
            zf = zf.unsqueeze(0)
        if zf.ndim != 3 or zf.shape[1:] != (self.n_scales, self.d_q):
            raise ValueError(
                f"Expected z shape [B, {self.n_scales}, {self.d_q}] or [B, {self.n_scales * self.d_q}], "
                f"got {tuple(z.shape)}"
            )
        return zf

    def _format_h(self, h: torch.Tensor | None, b: int) -> torch.Tensor | None:
        if h is None:
            return None
        hf = h.detach().to(device=self.device, dtype=torch.float16)
        if hf.ndim == 1:
            hf = hf.unsqueeze(0)
        if hf.shape[0] != b:
            raise ValueError(f"Expected h_batch batch {b}, got {hf.shape[0]}")
        if self.h is None:
            self.d_h = int(hf.shape[-1])
            self.h = torch.zeros(self.k_max, self.d_h, device=self.device, dtype=torch.float16)
        elif hf.shape[-1] != self.d_h:
            raise ValueError(f"Expected h_batch dim {self.d_h}, got {hf.shape[-1]}")
        return hf

    def _format_sc(self, sc: torch.Tensor | None, b: int) -> torch.Tensor | None:
        if sc is None:
            return None
        sf = symlog(torch.as_tensor(sc, device=self.device, dtype=torch.float32))
        if sf.ndim == 1:
            sf = sf.unsqueeze(0)
        if sf.shape[0] != b:
            raise ValueError(f"Expected sc batch {b}, got {sf.shape[0]}")
        if sf.shape[-1] < self.n_sc:
            pad = torch.zeros(b, self.n_sc - sf.shape[-1], device=self.device, dtype=torch.float32)
            sf = torch.cat([sf, pad], dim=-1)
        elif sf.shape[-1] > self.n_sc:
            sf = sf[:, :self.n_sc]
        return sf

    @torch.no_grad()
    def _sym_pairwise(self, u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
        """Symmetrized quasimetric distance `0.5 * (d(a, b) + d(b, a))` for archive packing.

        Small for reversible camera turns (small in both directions); large across cliffs,
        one-way drops, and distinct 3D locations (large in at least one direction).
        """
        d_ab = self.reach.pairwise_distance(u_a, u_b)
        d_ba = self.reach.pairwise_distance(u_b, u_a).T
        return 0.5 * (d_ab + d_ba)

    @property
    def r_reach(self) -> float:
        """Adaptive scale-invariant arrival radius `r_reach = reach_ratio * r_novel`."""
        base = self.r_novel if self.r_novel > 0.0 else self._stream_floor
        return float(self.cfg.reach_ratio * max(base, 1e-6))

    @torch.no_grad()
    def reach_rates(self) -> torch.Tensor:
        """Beta-Bernoulli smoothed empirical reachability success rate `[size]` in `(0, 1)`."""
        if self.size == 0:
            return torch.empty(0, device=self.device, dtype=torch.float32)
        m = self.size
        a0, b0 = self.cfg.reach_alpha0, self.cfg.reach_beta0
        return (self.reach_successes[:m] + a0) / (self.reach_attempts[:m] + a0 + b0)

    @torch.no_grad()
    def nn_distances(self) -> torch.Tensor:
        """Exact nearest-neighbor symmetric quasimetric distance `[size]` inside the archive."""
        if self.size < 2:
            return torch.zeros(self.size, device=self.device, dtype=torch.float32)
        return self.d_sym_mat[:self.size, :self.size].min(dim=1).values

    @torch.no_grad()
    def knn_isolation(self) -> torch.Tensor:
        """Mean symmetric quasimetric distance to the `k = min(iso_k, size-1)` nearest archive nodes."""
        if self.size < 2:
            return torch.zeros(self.size, device=self.device, dtype=torch.float32)
        k = min(max(1, int(self.cfg.iso_k)), self.size - 1)
        return self.d_sym_mat[:self.size, :self.size].topk(k, largest=False, dim=1).values.mean(dim=1)

    @torch.no_grad()
    def _update_stream_scale(self, z_batch: torch.Tensor) -> None:
        b = z_batch.shape[0]
        if b < 4:
            return
        cap = min(b, self.cfg.stream_sample_max)
        if b > cap:
            idx = torch.linspace(0, b - 1, steps=cap, device=self.device).long()
            z_sub = z_batch[idx]
        else:
            z_sub = z_batch
        d_mat = self._sym_pairwise(z_sub, z_sub)
        eye = torch.eye(cap, device=self.device, dtype=torch.bool)
        off = d_mat[~eye]
        # Ignore exact identical duplicates (d == 0) when estimating spatial scale
        pos = off[off > 1e-6]
        if pos.numel() < 4:
            return
        q_floor = float(torch.quantile(pos, self.cfg.stream_floor_quantile).item())
        q_med = float(torch.quantile(pos, 0.50).item())
        if self._stream_floor <= 0.0:
            self._stream_floor = q_floor
            self._stream_median = q_med
        else:
            a = self.cfg.r_ema
            self._stream_floor = (1.0 - a) * self._stream_floor + a * q_floor
            self._stream_median = (1.0 - a) * self._stream_median + a * q_med

    @torch.no_grad()
    def _refresh_radius(self) -> None:
        cfg = self.cfg
        if self.size >= cfg.min_nodes_for_quantile:
            nn_d = self.d_sym_mat[:self.size, :self.size].min(dim=1).values
            q_nn = float(torch.quantile(nn_d, cfg.novel_quantile).item())
            if self.size < self.k_max:
                # Smoothly approach exact 25th-percentile nn_dist while keeping above camera-turn floor
                fill = float(self.size) / float(self.k_max)
                target = q_nn * (0.60 + 0.40 * fill)
                if self._stream_floor > 0.0:
                    target = max(target, self._stream_floor)
            else:
                target = q_nn
        elif self._stream_floor > 0.0:
            target = self._stream_floor
        elif self.size >= 2:
            nn_d = self.d_sym_mat[:self.size, :self.size].min(dim=1).values
            target = float(torch.quantile(nn_d, cfg.novel_quantile).item())
        else:
            return
        if self.r_novel <= 0.0:
            self.r_novel = target
        else:
            self.r_novel = (1.0 - cfg.r_ema) * self.r_novel + cfg.r_ema * target

    @torch.no_grad()
    def _keep_scores(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-node retention priority `[size]` and k-NN isolation `[size]`."""
        m = self.size
        cfg = self.cfg
        knn_d = self.knn_isolation()
        keep_score = (
            cfg.evict_iso_w * _rank01(knn_d)
            + cfg.evict_rare_w * _rank01(-torch.log1p(self.visits[:m]))
            + cfg.evict_util_w * _rank01(self.utility[:m])
            + cfg.evict_unc_w * _rank01(self.uncertainty[:m])
            + cfg.evict_obj_w * _rank01(self.obj_near[:m])
        )
        return keep_score, knn_d

    @torch.no_grad()
    def _pick_eviction_victim(self) -> int:
        """Select the most redundant, lowest-priority node to replace when at capacity `K_max`."""
        keep_score, _ = self._keep_scores()
        return int(torch.argmin(keep_score).item())

    @torch.no_grad()
    def _write_node(
        self,
        slot: int,
        z_i: torch.Tensor,
        u_i: float,
        unc_i: float,
        obj_i: float,
        sc_i: torch.Tensor | None,
        parent_i: int,
        d_to_existing: torch.Tensor | None = None,
        h_i: torch.Tensor | None = None,
    ) -> None:
        self.z[slot].copy_(z_i)
        if h_i is not None and self.h is not None:
            self.h[slot].copy_(h_i)
            self.h_valid[slot] = True
        else:
            self.h_valid[slot] = False
        self.visits[slot] = 1.0
        self.utility[slot] = u_i
        self.uncertainty[slot] = unc_i
        self.obj_near[slot] = obj_i
        self.reach_attempts[slot] = 0.0
        self.reach_successes[slot] = 0.0
        self.first_step[slot] = self.step_count
        self.last_step[slot] = self.step_count
        self.parent[slot] = parent_i
        if sc_i is not None:
            self.sc_sig[slot].copy_(sc_i)
            self.sc_seen[slot] = True
        else:
            self.sc_sig[slot].zero_()
            self.sc_seen[slot] = False

        if self.size > 1:
            if d_to_existing is None or d_to_existing.numel() != self.size:
                d_row = self._sym_pairwise(z_i.unsqueeze(0), self.z[:self.size]).squeeze(0)
            else:
                d_row = d_to_existing
            self.d_sym_mat[slot, :self.size] = d_row
            self.d_sym_mat[:self.size, slot] = d_row
        self.d_sym_mat[slot, slot] = float("inf")

    @torch.no_grad()
    def _merge_node(
        self,
        slot: int,
        u_i: float,
        unc_i: float,
        obj_i: float,
        sc_i: torch.Tensor | None,
        h_i: torch.Tensor | None = None,
        sc_seen_hint: bool | None = None,
        h_valid_hint: bool | None = None,
    ) -> None:
        a = self.cfg.ema_decay
        self.visits[slot] += 1.0
        self.utility[slot] = (1.0 - a) * self.utility[slot] + a * u_i
        self.uncertainty[slot] = (1.0 - a) * self.uncertainty[slot] + a * unc_i
        # obj_near spikes cleanly on positive event proximity and decays slowly (zero CPU sync!)
        prev_obj = self.obj_near[slot]
        self.obj_near[slot] = torch.maximum(prev_obj * (1.0 - 0.25 * a), (1.0 - a) * prev_obj + a * obj_i)
        self.last_step[slot] = self.step_count
        if sc_i is not None:
            seen_now = bool(self.sc_seen[slot].item()) if sc_seen_hint is None else sc_seen_hint
            if seen_now:
                self.sc_sig[slot].lerp_(sc_i, a)
            else:
                self.sc_sig[slot].copy_(sc_i)
                self.sc_seen[slot] = True
        if h_i is not None and self.h is not None:
            hv_now = bool(self.h_valid[slot].item()) if h_valid_hint is None else h_valid_hint
            if not hv_now:
                self.h[slot].copy_(h_i)
                self.h_valid[slot] = True

    @torch.no_grad()
    def refresh_embeddings(
        self,
        state: FrontierBodyState | None = None,
        *,
        frozen: bool = False,
    ) -> dict[str, Any]:
        """Re-encode stored archive hidden states `self.h[:size]` under updated `self.reach` weights.

        Eliminates quasimetric weight-drift staleness after policy reloads by refreshing `self.z`,
        recomputing exact `self.d_sym_mat`, snapping `r_novel` to the new geometry, and updating
        active `state.goal_z` for all bodies pursuing an archive node.
        """
        self._guard_not_frozen(frozen)
        m = self.size
        if m == 0 or self.h is None:
            return {
                "refreshed": 0,
                "goals_updated": 0,
                "size": m,
                "r_novel": self.r_novel,
                "r_reach": self.r_reach,
                "drift_p50": 0.0,
            }
        idx_ref = torch.nonzero(self.h_valid[:m], as_tuple=False).squeeze(-1)
        n_ref = int(idx_ref.numel())
        drift_p50 = 0.0
        if n_ref > 0:
            try:
                p_dtype = next(self.reach.parameters()).dtype
            except StopIteration:
                p_dtype = torch.float32
            h_in = self.h[idx_ref].to(device=self.device, dtype=p_dtype)
            z_old = self.z[idx_ref].clone()
            z_new = self.reach.encode(h_in).float()
            d_drift = self.reach.distance(z_old, z_new)
            drift_p50 = float(torch.median(d_drift).item())
            self.z[idx_ref] = z_new

        self.d_sym_mat.fill_(float("inf"))
        if m >= 2:
            d_all = self._sym_pairwise(self.z[:m], self.z[:m])
            d_all.fill_diagonal_(float("inf"))
            self.d_sym_mat[:m, :m].copy_(d_all)
            # Snap stream scale & adaptive radius immediately to the refreshed geometry (zero stale EMA lag)
            pos = d_all[torch.isfinite(d_all) & (d_all > 1e-6)]
            if pos.numel() >= 4:
                self._stream_floor = float(torch.quantile(pos, self.cfg.stream_floor_quantile).item())
                self._stream_median = float(torch.quantile(pos, 0.50).item())
            else:
                self._stream_floor = 0.0
                self._stream_median = 0.0
            self.r_novel = 0.0
            self._refresh_radius()

        goals_updated = 0
        if state is not None and m > 0:
            upd_mask = state.has_goal & (state.goal_idx >= 0) & (state.goal_idx < m)
            upd_idx = np.flatnonzero(upd_mask)
            if len(upd_idx) > 0:
                upd_t = torch.as_tensor(upd_idx, device=self.device, dtype=torch.long)
                gidx_t = torch.as_tensor(state.goal_idx[upd_idx], device=self.device, dtype=torch.long)
                state.goal_z[upd_t] = self.z[gidx_t]
                goals_updated = int(len(upd_idx))

        return {
            "refreshed": n_ref,
            "goals_updated": goals_updated,
            "size": m,
            "r_novel": self.r_novel,
            "r_reach": self.r_reach,
            "drift_p50": drift_p50,
        }

    @torch.no_grad()
    def observe(
        self,
        z_batch: torch.Tensor,
        *,
        h_batch: torch.Tensor | None = None,
        utility: torch.Tensor | np.ndarray | None = None,
        uncertainty: torch.Tensor | np.ndarray | None = None,
        obj_event: torch.Tensor | np.ndarray | None = None,
        sc: torch.Tensor | np.ndarray | None = None,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        parent_nodes: torch.Tensor | np.ndarray | None = None,
        frozen: bool = False,
    ) -> dict[str, Any]:
        """Ingest a batch of pixel-sensed quasimetric embeddings into `FrontierMemory`.

        Scale-invariant insertion rule:
        - States within `r_novel` of an existing node merge into their nearest node (updating
          visit count, utility, uncertainty, and objective proximity — eliminating camera-turn
          duplicates).
        - States strictly beyond `r_novel` from all active nodes (and from newly admitted
          nodes in the same batch) claim a new slot, or replace the most redundant lowest-
          priority node when at `K_max`.
        """
        self._guard_not_frozen(frozen)
        self.step_count += 1
        zf = self._format_z(z_batch)
        B = zf.shape[0]
        assigned = np.full(B, -1, dtype=np.int64)
        newly_admitted = np.zeros(B, dtype=np.bool_)
        discovered_frontier = np.zeros(B, dtype=np.bool_)
        if B == 0:
            return {
                "assigned": assigned,
                "newly_inserted_or_replaced": newly_admitted,
                "discovered_frontier": discovered_frontier,
                "inserted": 0,
                "replaced": 0,
                "merged": 0,
                "size": self.size,
                "r_novel": self.r_novel,
                "r_reach": self.r_reach,
            }

        if valid_mask is not None:
            vm = torch.as_tensor(valid_mask, device=self.device, dtype=torch.bool).reshape(B)
        else:
            vm = torch.ones(B, device=self.device, dtype=torch.bool)
        valid_idx = torch.nonzero(vm, as_tuple=False).squeeze(-1)
        n_val = int(valid_idx.numel())
        if n_val == 0:
            return {
                "assigned": assigned,
                "newly_inserted_or_replaced": newly_admitted,
                "discovered_frontier": discovered_frontier,
                "inserted": 0,
                "replaced": 0,
                "merged": 0,
                "size": self.size,
                "r_novel": self.r_novel,
                "r_reach": self.r_reach,
            }

        zv = zf[valid_idx]
        h_all = self._format_h(h_batch, B)
        hv = None if h_all is None else h_all[valid_idx]
        uv = torch.zeros(n_val, device=self.device) if utility is None else torch.as_tensor(utility, device=self.device, dtype=torch.float32).reshape(B)[valid_idx]
        uncv = torch.zeros(n_val, device=self.device) if uncertainty is None else torch.as_tensor(uncertainty, device=self.device, dtype=torch.float32).reshape(B)[valid_idx]
        objv = torch.zeros(n_val, device=self.device) if obj_event is None else torch.as_tensor(obj_event, device=self.device, dtype=torch.float32).reshape(B)[valid_idx]
        sc_all = self._format_sc(sc, B)
        scv = None if sc_all is None else sc_all[valid_idx]
        parv = torch.full((n_val,), -1, device=self.device, dtype=torch.long) if parent_nodes is None else torch.as_tensor(parent_nodes, device=self.device, dtype=torch.long).reshape(B)[valid_idx]

        self.total_observed += n_val
        self._update_stream_scale(zv)

        # Bootstrap adaptive radius on the very first batch
        if self.r_novel <= 0.0 and self._stream_floor > 0.0:
            self.r_novel = self._stream_floor

        inserted = 0
        replaced = 0
        merged = 0

        if self.size > 0:
            d_mat = self._sym_pairwise(zv, self.z[:self.size])  # [n_val, size]
            nn_d, nn_idx = d_mat.min(dim=1)
        else:
            d_mat = None
            nn_d = torch.full((n_val,), float("inf"), device=self.device)
            nn_idx = torch.zeros(n_val, device=self.device, dtype=torch.long)

        r_thr = self.r_novel

        # 1. Fast vectorized merge for incoming points clearly covered by an existing node.
        # At capacity K_max (or for high-frontier unc/util/obj states), allow finer resolution
        # down to `0.50 * r_novel` (still well above camera-turn noise!) so high-value frontier
        # regions earn higher node density than repetitive spawn/idle areas.
        if self.size > 0 and r_thr > 0.0:
            if self.size >= self.cfg.min_nodes_for_quantile:
                q75_unc = float(torch.quantile(self.uncertainty[:self.size], 0.75).item())
                q75_util = float(torch.quantile(self.utility[:self.size], 0.75).item())
                high_sig = (uncv > q75_unc) | (uv > q75_util) | (objv > 0.0)
                r_hi = 0.50 * r_thr
                cand_novel = (nn_d > r_thr) | ((nn_d > r_hi) & high_sig)
                near_mask = ~cand_novel
            else:
                high_sig = torch.zeros(n_val, device=self.device, dtype=torch.bool)
                near_mask = nn_d <= r_thr
        else:
            high_sig = torch.zeros(n_val, device=self.device, dtype=torch.bool)
            near_mask = torch.zeros(n_val, device=self.device, dtype=torch.bool)

        near_pos = torch.nonzero(near_mask, as_tuple=False).squeeze(-1)
        if near_pos.numel() > 0:
            near_pos_cpu = near_pos.cpu().tolist()
            v_idx_cpu = valid_idx[near_pos].cpu().numpy()
            tgt_cpu = nn_idx[near_pos].cpu().numpy()
            u_cpu = uv[near_pos].cpu().tolist()
            unc_cpu = uncv[near_pos].cpu().tolist()
            obj_cpu = objv[near_pos].cpu().tolist()
            sc_seen_cpu = self.sc_seen[:self.size].cpu().numpy() if scv is not None else None
            h_valid_cpu = self.h_valid[:self.size].cpu().numpy() if hv is not None else None
            for j, (orig_i, slot, u_val, unc_val, obj_val) in enumerate(zip(v_idx_cpu, tgt_cpu, u_cpu, unc_cpu, obj_cpu)):
                p_j = near_pos_cpu[j]
                sl_i = int(slot)
                sc_i = None if scv is None else scv[p_j]
                h_i = None if hv is None else hv[p_j]
                sc_hint = None if sc_seen_cpu is None else bool(sc_seen_cpu[sl_i])
                hv_hint = None if h_valid_cpu is None else bool(h_valid_cpu[sl_i])
                self._merge_node(sl_i, u_val, unc_val, obj_val, sc_i, h_i=h_i, sc_seen_hint=sc_hint, h_valid_hint=hv_hint)
                if sc_seen_cpu is not None and sc_i is not None:
                    sc_seen_cpu[sl_i] = True
                if h_valid_cpu is not None and h_i is not None:
                    h_valid_cpu[sl_i] = True
                assigned[int(orig_i)] = sl_i
                merged += 1

        # 2. Greedy novelty-first admission for uncovered candidates (prevents intra-batch clones!)
        novel_pos = torch.nonzero(~near_mask, as_tuple=False).squeeze(-1)
        if novel_pos.numel() > 0:
            # Prioritize most distant + highest event/uncertainty/utility candidates first
            if torch.isfinite(nn_d[novel_pos]).all():
                cand_score = _rank01(nn_d[novel_pos]) + 0.5 * _rank01(objv[novel_pos]) + 0.3 * _rank01(uncv[novel_pos]) + 0.2 * _rank01(uv[novel_pos])
                order = torch.argsort(cand_score, descending=True)
                novel_pos = novel_pos[order]

            new_slots: list[int] = []
            # Cache eviction priority tensors across candidates in this batch (invalidated only on replacement!)
            cached_keep: tuple[torch.Tensor, torch.Tensor, float] | None = None
            novel_pos_cpu = novel_pos.cpu().tolist()
            u_nov_cpu = uv[novel_pos].cpu().tolist()
            unc_nov_cpu = uncv[novel_pos].cpu().tolist()
            obj_nov_cpu = objv[novel_pos].cpu().tolist()
            par_nov_cpu = parv[novel_pos].cpu().tolist()
            orig_nov_cpu = valid_idx[novel_pos].cpu().tolist()
            nn_d_nov_cpu = nn_d[novel_pos].cpu().tolist()
            nn_idx_nov_cpu = nn_idx[novel_pos].cpu().tolist()
            hi_nov_cpu = high_sig[novel_pos].cpu().tolist()

            for j_nov, p_t in enumerate(novel_pos_cpu):
                z_i = zv[p_t]
                h_i = None if hv is None else hv[p_t]
                u_val = u_nov_cpu[j_nov]
                unc_val = unc_nov_cpu[j_nov]
                obj_val = obj_nov_cpu[j_nov]
                sc_i = None if scv is None else scv[p_t]
                par_i = par_nov_cpu[j_nov]
                orig_i = orig_nov_cpu[j_nov]

                # Re-check against any newly added/replaced nodes in this same batch
                cur_d_min = nn_d_nov_cpu[j_nov] if self.size > 0 else float("inf")
                cur_nn = nn_idx_nov_cpu[j_nov] if self.size > 0 else -1
                d_new: torch.Tensor | None = None
                new_idx_t: torch.Tensor | None = None
                if new_slots:
                    new_idx_t = torch.tensor(new_slots, device=self.device, dtype=torch.long)
                    d_new = self._sym_pairwise(z_i.unsqueeze(0), self.z[new_idx_t]).squeeze(0)
                    min_new_v, min_new_pos = d_new.min(dim=0)
                    min_new_f = float(min_new_v.item())
                    if min_new_f < cur_d_min:
                        cur_d_min = min_new_f
                        cur_nn = int(new_slots[int(min_new_pos.item())])

                r_cur = self.r_novel if self.r_novel > 0.0 else self._stream_floor
                is_hi = bool(hi_nov_cpu[j_nov])
                r_dup = (0.50 * r_cur) if (is_hi and self.size >= self.cfg.min_nodes_for_quantile) else r_cur
                if self.size > 0 and r_dup > 0.0 and cur_d_min <= r_dup:
                    self._merge_node(cur_nn, u_val, unc_val, obj_val, sc_i, h_i=h_i)
                    assigned[orig_i] = cur_nn
                    merged += 1
                    continue

                # Admit genuinely novel frontier state (with intrinsic-merit priority eviction at capacity)
                was_warm = self.size >= self.cfg.min_nodes_for_quantile
                did_replace = False
                is_major_frontier = False
                if self.size < self.k_max:
                    slot = self.size
                    self.size += 1
                    inserted += 1
                    self._write_node(slot, z_i, u_val, unc_val, obj_val, sc_i, par_i, h_i=h_i)
                    cached_keep = None
                    if was_warm and (obj_val >= 1.0 or (is_hi and r_cur > 0.0 and cur_d_min > 1.50 * r_cur)):
                        is_major_frontier = True
                else:
                    # Reuse precomputed `d_mat[p_t]` (patching only the few `new_slots` changed this batch!)
                    if d_mat is not None and d_mat.shape[1] == self.size:
                        d_to_all = d_mat[p_t].clone()
                        if d_new is not None and new_idx_t is not None:
                            d_to_all[new_idx_t] = d_new
                    else:
                        d_to_all = self._sym_pairwise(z_i.unsqueeze(0), self.z[:self.size]).squeeze(0)
                    k_iso = min(max(1, int(self.cfg.iso_k)), self.size)
                    cand_knn = float(d_to_all.topk(k_iso, largest=False).values.mean().item())
                    if cached_keep is None:
                        keep_s, knn_all = self._keep_scores()
                        q85_knn = float(torch.quantile(knn_all, 0.85).item())
                        cached_keep = (keep_s, knn_all, q85_knn)
                    else:
                        keep_s, knn_all, q85_knn = cached_keep
                    slot = int(torch.argmin(keep_s).item())
                    v_knn = float(knn_all[slot].item())
                    m = self.size
                    cfg = self.cfg
                    # Compare ONLY intrinsic frontier merit (isolation + utility + uncertainty + obj_near),
                    # never giving new low-value candidates a free `visits==1` rarity bonus over existing frontier!
                    # Vectorized 8-stat comparison in ONE GPU-to-CPU pull!
                    stats_t = torch.stack([
                        (knn_all < cand_knn).float().mean(),
                        (self.utility[:m] < u_val).float().mean(),
                        (self.uncertainty[:m] < unc_val).float().mean(),
                        (self.obj_near[:m] < obj_val).float().mean(),
                        (knn_all < v_knn).float().mean(),
                        (self.utility[:m] < self.utility[slot]).float().mean(),
                        (self.uncertainty[:m] < self.uncertainty[slot]).float().mean(),
                        (self.obj_near[:m] < self.obj_near[slot]).float().mean(),
                    ]).cpu().tolist()
                    c_iso, c_util, c_unc, c_obj, v_iso, v_util, v_unc, v_obj = stats_t
                    cand_merit = cfg.evict_iso_w * c_iso + cfg.evict_util_w * c_util + cfg.evict_unc_w * c_unc + cfg.evict_obj_w * c_obj
                    v_merit = cfg.evict_iso_w * v_iso + cfg.evict_util_w * v_util + cfg.evict_unc_w * v_unc + cfg.evict_obj_w * v_obj
                    expands_cov = (cur_d_min > r_cur) and (cand_knn > v_knn * 1.08)
                    beats_frontier = is_hi and (cand_merit > v_merit + 0.65) and (cand_knn >= v_knn * 0.70)
                    if not (expands_cov or beats_frontier):
                        nearest_now = int(torch.argmin(d_to_all).item())
                        self._merge_node(nearest_now, u_val, unc_val, obj_val, sc_i, h_i=h_i)
                        assigned[orig_i] = nearest_now
                        merged += 1
                        continue
                    replaced += 1
                    did_replace = True
                    self._write_node(slot, z_i, u_val, unc_val, obj_val, sc_i, par_i, d_to_existing=d_to_all, h_i=h_i)
                    cached_keep = None
                    # Trigger immediate discovery handoff ONLY on genuinely rare, high-merit frontiers
                    # (direct objective event OR top-15% archive isolation + high intrinsic merit),
                    # preventing routine archive refreshes from interrupting normal goal pursuit!
                    if was_warm and (obj_val >= 1.0 or (is_hi and cand_knn >= q85_knn and cur_d_min > 1.20 * r_cur)):
                        is_major_frontier = True

                new_slots.append(slot)
                assigned[orig_i] = slot
                newly_admitted[orig_i] = True
                if is_major_frontier:
                    discovered_frontier[orig_i] = True

                # Keep r_novel live as archive grows through bootstrap / eviction
                if self.size >= self.cfg.min_nodes_for_quantile and (inserted + replaced) % 8 == 0:
                    self._refresh_radius()

        self.total_inserted += inserted
        self.total_replaced += replaced
        self.total_merged += merged
        self._refresh_radius()

        return {
            "assigned": assigned,
            "newly_inserted_or_replaced": newly_admitted,
            "discovered_frontier": discovered_frontier,
            "inserted": inserted,
            "replaced": replaced,
            "merged": merged,
            "size": self.size,
            "r_novel": self.r_novel,
            "r_reach": self.r_reach,
        }

    @torch.no_grad()
    def record_reach_outcome(self, node_idx: int, succeeded: bool) -> None:
        if 0 <= node_idx < self.size:
            self.reach_attempts[node_idx] += 1.0
            if succeeded:
                self.reach_successes[node_idx] += 1.0

    @torch.no_grad()
    def node_priority_scores(self) -> torch.Tensor:
        """Compute scale-invariant intrinsic frontier priority `[size]` balancing rarity,
        epistemic uncertainty, PrefEnsemble utility, and objective proximity."""
        if self.size == 0:
            return torch.empty(0, device=self.device, dtype=torch.float32)
        m = self.size
        cfg = self.cfg
        rarity = torch.rsqrt(self.visits[:m] + 1.0)
        score = (
            cfg.w_rarity * _rank01(rarity)
            + cfg.w_unc * _rank01(self.uncertainty[:m])
            + cfg.w_util * _rank01(self.utility[:m])
            + cfg.w_obj * _rank01(self.obj_near[:m])
        )
        return score

    @torch.no_grad()
    def select_goals(
        self,
        z_now: torch.Tensor,
        sc_now: torch.Tensor | np.ndarray | None = None,
        rng: np.random.Generator | torch.Generator | None = None,
        *,
        frozen: bool = False,
        diversify: bool = True,
    ) -> tuple[torch.Tensor | None, np.ndarray | None, dict[str, Any]]:
        """Autonomous Frontier Goal Selector for `N` training bodies (H4/H7-clean).

        Samples an active reachable frontier subgoal `g = z_m` for each body balancing:
          1. Frontier rarity `1 / sqrt(N(m) + 1)`,
          2. World-model epistemic uncertainty `unc(m)`,
          3. Running `PrefEnsemble` utility `u(m)` + objective/event proximity `obj_near(m)`,
          4. Asymmetric forward reachability `d(z_now, z_m)` in an adaptive intermediate-horizon
             sweet spot weighted by empirical `reach_rate(m)`.

        Strictly raises `RuntimeError` if `frozen=True` (H7).
        """
        self._guard_not_frozen(frozen)
        zf = self._format_z(z_now)
        N = zf.shape[0]
        if self.size == 0 or N == 0:
            return None, None, {"size": self.size, "r_novel": self.r_novel, "r_reach": self.r_reach}

        m = self.size
        cfg = self.cfg
        d_fwd = self.reach.pairwise_distance(zf, self.z[:m])  # [N, M] asymmetric forward distance!
        node_val = self.node_priority_scores()                 # [M]
        rr = self.reach_rates()                                # [M] in (0, 1)

        # Intermediate-horizon reachability sweet spot (scale-invariant per body)
        r_reach = self.r_reach
        d_mid = torch.quantile(d_fwd, cfg.sweet_q, dim=1, keepdim=True).clamp(min=r_reach + 1e-3)
        sigma = (cfg.sweet_sigma * d_mid).clamp(min=1e-3)
        sweet = torch.exp(-0.5 * ((d_fwd - d_mid) / sigma).square())
        outside_reach = d_fwd > r_reach
        any_outside = outside_reach.any(dim=1, keepdim=True)
        valid_target = torch.where(any_outside, outside_reach, torch.ones_like(outside_reach))

        rr_factor = (0.25 + 0.75 * rr).clamp(min=1e-4)
        logits = (
            node_val[None, :]
            + 1.25 * torch.log(sweet.clamp(min=1e-4))
            + 0.50 * torch.log(rr_factor[None, :])
        )

        # Optional mild HUD-context affinity (supports multi-star / multi-loadout focus without blocking reuse)
        sc_f = self._format_sc(sc_now, N)
        if sc_f is not None and cfg.sc_affinity_w > 0.0 and bool(self.sc_seen[:m].any().item()):
            sc_nodes = self.sc_sig[:m]  # [M, n_sc]
            sc_dist = torch.cdist(sc_f, sc_nodes, p=2.0)  # [N, M]
            sc_scale = sc_dist.median().clamp(min=1e-3)
            sc_aff = torch.exp(-sc_dist / sc_scale)
            sc_aff = torch.where(self.sc_seen[:m][None, :], sc_aff, torch.full_like(sc_aff, 0.5))
            logits = logits + cfg.sc_affinity_w * sc_aff

        logits = logits.masked_fill(~valid_target, -1e9)
        probs = torch.softmax(logits / max(cfg.select_temp, 1e-3), dim=-1)  # [N, M]

        # Sample goals cleanly (optional soft fleet diversification when M >= 2)
        probs_np = probs.cpu().numpy().astype(np.float64)
        chosen = np.empty(N, dtype=np.int64)
        np_rng = rng if isinstance(rng, np.random.Generator) else None
        th_gen = rng if isinstance(rng, torch.Generator) else None
        if np_rng is None and th_gen is None:
            np_rng = np.random.default_rng()

        used_counts = np.zeros(m, dtype=np.float64)
        for i in range(N):
            p = probs_np[i].copy()
            if diversify and m > 1:
                p = p / np.sqrt(1.0 + used_counts)
            s = p.sum()
            if not np.isfinite(s) or s <= 0.0:
                p = np.full(m, 1.0 / m, dtype=np.float64)
            else:
                p /= s
            if np_rng is not None:
                c = int(np_rng.choice(m, p=p))
            else:
                pt = torch.as_tensor(p, dtype=torch.float32)
                c = int(torch.multinomial(pt, 1, generator=th_gen).item())
            chosen[i] = c
            used_counts[c] += 1.0

        chosen_t = torch.as_tensor(chosen, device=self.device, dtype=torch.long)
        goal_z = self.z[chosen_t].clone()
        d_sel = d_fwd[torch.arange(N, device=self.device), chosen_t]
        return goal_z, chosen, {
            "d_to_goal": d_sel.detach().cpu().numpy(),
            "r_novel": self.r_novel,
            "r_reach": r_reach,
            "size": self.size,
            "unique_selected": int(len(np.unique(chosen))),
        }

    @torch.no_grad()
    def high_utility_plateau_mask(
        self,
        state: FrontierBodyState,
        utility: torch.Tensor | np.ndarray | None = None,
        *,
        frozen: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Scale-invariant top-quantile high-utility frontier plateau detector (H6/H7 training-only).

        Returns `(in_top_q [N] bool, q_thr float, util_std float)`.
        Strictly returns all-False when the archive is cold (`size < min_nodes_for_quantile`)
        or when archive utilities lack spread (`std <= plateau_min_std`, guarding zero-pref
        constant-utility games from false triggers). Refuses `frozen=True` (H7).
        """
        self._guard_not_frozen(frozen)
        N = len(state.last_node)
        out = np.zeros(N, dtype=np.bool_)
        m = self.size
        if m < max(2, int(self.cfg.min_nodes_for_quantile)) or N == 0:
            return out, float("nan"), 0.0
        ut_m = self.utility[:m]
        u_std = float(ut_m.std(unbiased=False).item())
        if not math.isfinite(u_std) or u_std <= self.cfg.plateau_min_std:
            return out, float("nan"), u_std
        q_thr = float(torch.quantile(ut_m, self.cfg.plateau_quantile).item())

        u_body = np.full(N, np.nan, dtype=np.float32)
        ln = state.last_node
        ok_ln = (ln >= 0) & (ln < m)
        if ok_ln.any():
            ln_t = torch.as_tensor(ln[ok_ln], device=self.device, dtype=torch.long)
            u_body[ok_ln] = ut_m[ln_t].detach().cpu().numpy()
        if utility is not None:
            u_in = np.asarray(
                utility.detach().cpu().numpy() if torch.is_tensor(utility) else utility, dtype=np.float32
            ).reshape(N)
            missing = ~ok_ln
            if missing.any():
                u_body[missing] = u_in[missing]

        out = np.isfinite(u_body) & (u_body >= q_thr)
        return out, q_thr, u_std

    @torch.no_grad()
    def step_bodies(
        self,
        state: FrontierBodyState,
        z_now: torch.Tensor,
        first: torch.Tensor | np.ndarray,
        *,
        sc_now: torch.Tensor | np.ndarray | None = None,
        died: torch.Tensor | np.ndarray | None = None,
        assigned: np.ndarray | torch.Tensor | None = None,
        discovered: np.ndarray | torch.Tensor | None = None,
        utility: torch.Tensor | np.ndarray | None = None,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        rng: np.random.Generator | torch.Generator | None = None,
        frozen: bool = False,
    ) -> tuple[FrontierBodyState, dict[str, Any]]:
        """Step the H4-clean Go-Explore goal-reaching <-> frontier-exploration state machine.

        Lifecycle for each body `i`:
        - `first[i]`: session start -> clear explore mode and assign a reachable frontier goal.
        - `died[i] & ~first[i]`: natural respawn -> exit explore mode, assign/keep a frontier
          goal so `GoalPolicyHead` naturally returns to the frontier (zero savestates!).
        - `GOAL_REACHING`: track asymmetric `d(z_now[i], goal_z[i])`.
            * Arrival (`d < r_reach` OR Voronoi-basin match `assigned == g_id` with `d < 1.25 * r_novel`):
              log reach success, switch body `i` to `explore_mode=True` for `T_explore` ticks
              (clean handoff to Breakthrough C interactive probes!).
            * Timeout (`goal_steps >= T_goal`): log reach attempt (unreached), pick a new goal.
        - `DISCOVERY_HANDOFF`: when archive is warm (`size >= min_nodes_for_quantile`) and `discovered[i]`
          is True, immediately enter `explore_mode=True` for `T_explore` ticks on the newly discovered
          high-merit frontier state.
        - `PLATEAU_HANDOFF`: when archive is warm and archive utility has spread (`std > plateau_min_std`),
          a valid body dwelling for `plateau_dwell` ticks in a top-`1 - plateau_quantile` utility basin
          (with `plateau_cooldown == 0` and not already exploring) fires a short coherent
          `plateau_explore_ticks` probe pulse and enters `plateau_cooldown`.
        - `FRONTIER_EXPLORE`: count down `explore_steps`; upon expiry, return to `GOAL_REACHING`
          and select a new frontier goal.
        """
        self._guard_not_frozen(frozen)
        zf = self._format_z(z_now)
        N = zf.shape[0]
        first_np = np.asarray(first.detach().cpu().numpy() if torch.is_tensor(first) else first, dtype=np.bool_).reshape(N)
        if died is not None:
            died_np = np.asarray(died.detach().cpu().numpy() if torch.is_tensor(died) else died, dtype=np.bool_).reshape(N)
        else:
            died_np = np.zeros(N, dtype=np.bool_)
        asgn_np = (
            None
            if assigned is None
            else np.asarray(assigned.detach().cpu().numpy() if torch.is_tensor(assigned) else assigned, dtype=np.int64).reshape(N)
        )
        if valid_mask is not None:
            valid_np = np.asarray(
                valid_mask.detach().cpu().numpy() if torch.is_tensor(valid_mask) else valid_mask, dtype=np.bool_
            ).reshape(N)
        else:
            valid_np = np.ones(N, dtype=np.bool_)

        arrived = np.zeros(N, dtype=np.bool_)
        timed_out = np.zeros(N, dtype=np.bool_)
        discovered_out = np.zeros(N, dtype=np.bool_)
        plateau_out = np.zeros(N, dtype=np.bool_)
        d_to_goal = np.full(N, np.nan, dtype=np.float32)

        # 1. Handle session hard resets (`first`) and natural deaths (`died & ~first`)
        reset_mask = first_np | (died_np & ~first_np)
        if reset_mask.any():
            state.explore_mode[reset_mask] = False
            state.explore_steps[reset_mask] = 0
            state.has_goal[reset_mask] = False
            state.goal_steps[reset_mask] = 0
            state.goal_idx[reset_mask] = -1
            state.last_node[reset_mask] = -1
            state.plateau_cooldown[reset_mask] = 0
            state.plateau_streak[reset_mask] = 0
        if asgn_np is not None and self.size > 0:
            ok_asgn = (~reset_mask) & (asgn_np >= 0) & (asgn_np < self.size)
            if ok_asgn.any():
                state.last_node[ok_asgn] = asgn_np[ok_asgn]
        state.plateau_cooldown = np.maximum(state.plateau_cooldown - 1, 0)

        # 2. Tick active frontier-exploration mode bodies
        exp_idx = np.flatnonzero(state.explore_mode)
        if len(exp_idx) > 0:
            state.explore_steps[exp_idx] -= 1
            done_exp = exp_idx[state.explore_steps[exp_idx] <= 0]
            if len(done_exp) > 0:
                state.explore_mode[done_exp] = False
                state.explore_steps[done_exp] = 0
                state.has_goal[done_exp] = False

        # 3. Check arrival (radius OR Voronoi-basin) / timeout for bodies currently in goal-reaching mode
        active_idx = np.flatnonzero(state.has_goal & ~state.explore_mode)
        r_reach = self.r_reach
        r_base = self.r_novel if self.r_novel > 0.0 else self._stream_floor
        r_voronoi = 1.25 * max(r_base, 1e-6)
        if len(active_idx) > 0:
            act_t = torch.as_tensor(active_idx, device=self.device, dtype=torch.long)
            d_act = self.reach.distance(zf[act_t], state.goal_z[act_t]).detach().cpu().numpy()
            d_to_goal[active_idx] = d_act
            state.goal_steps[active_idx] += 1

            for loc, bi in enumerate(active_idx):
                g_id = int(state.goal_idx[bi])
                in_radius = d_act[loc] < r_reach
                in_voronoi = (
                    asgn_np is not None
                    and g_id >= 0
                    and int(asgn_np[bi]) == g_id
                    and d_act[loc] < r_voronoi
                )
                if in_radius or in_voronoi:
                    self.record_reach_outcome(g_id, True)
                    arrived[bi] = True
                    state.has_goal[bi] = False
                    state.goal_steps[bi] = 0
                    state.explore_mode[bi] = True
                    state.explore_steps[bi] = self.cfg.t_explore
                elif state.goal_steps[bi] >= self.cfg.t_goal:
                    self.record_reach_outcome(g_id, False)
                    timed_out[bi] = True
                    state.has_goal[bi] = False
                    state.goal_steps[bi] = 0
                    state.goal_idx[bi] = -1

        # 3b. Immediate frontier-discovery exploration handoff when archive is warm
        if discovered is not None and self.size >= self.cfg.min_nodes_for_quantile:
            disc_np = np.asarray(
                discovered.detach().cpu().numpy() if torch.is_tensor(discovered) else discovered, dtype=np.bool_
            ).reshape(N)
            trig_disc = disc_np & ~reset_mask & ~state.explore_mode & ~arrived
            if trig_disc.any():
                discovered_out[trig_disc] = True
                state.explore_mode[trig_disc] = True
                state.explore_steps[trig_disc] = self.cfg.t_explore
                state.has_goal[trig_disc] = False
                state.goal_steps[trig_disc] = 0
                state.goal_idx[trig_disc] = -1

        # 3c. High-utility frontier plateau exploration pulse (strictly guarded on warm non-flat archives!)
        in_top_q, _, _ = self.high_utility_plateau_mask(state, utility=utility, frozen=False)
        plat_ok = valid_np & ~reset_mask & in_top_q & ~state.explore_mode & ~arrived & ~discovered_out
        state.plateau_streak = np.where(plat_ok, state.plateau_streak + 1, 0).astype(np.int32)
        trig_plat = plat_ok & (state.plateau_streak >= self.cfg.plateau_dwell) & (state.plateau_cooldown == 0)
        if trig_plat.any():
            plateau_out[trig_plat] = True
            state.explore_mode[trig_plat] = True
            state.explore_steps[trig_plat] = self.cfg.plateau_explore_ticks
            state.plateau_cooldown[trig_plat] = self.cfg.plateau_cooldown + self.cfg.plateau_explore_ticks
            state.plateau_streak[trig_plat] = 0
            state.has_goal[trig_plat] = False
            state.goal_steps[trig_plat] = 0
            state.goal_idx[trig_plat] = -1

        # 4. Assign new frontier goals to bodies needing one
        need_idx = np.flatnonzero(~state.has_goal & ~state.explore_mode)
        if len(need_idx) > 0 and self.size > 0:
            need_t = torch.as_tensor(need_idx, device=self.device, dtype=torch.long)
            sc_sub = None
            if sc_now is not None:
                sc_t = torch.as_tensor(sc_now, device=self.device, dtype=torch.float32)
                sc_sub = sc_t[need_t]
            gz, gidx, sel_info = self.select_goals(zf[need_t], sc_now=sc_sub, rng=rng, frozen=False)
            if gz is not None and gidx is not None:
                state.goal_z[need_t] = gz
                state.goal_idx[need_idx] = gidx
                state.has_goal[need_idx] = True
                state.goal_steps[need_idx] = 0
                d_to_goal[need_idx] = sel_info["d_to_goal"]

        state.arrived_last = arrived
        state.timed_out_last = timed_out
        state.plateau_last = plateau_out
        return state, {
            "active_goal_mask": state.has_goal.copy(),
            "explore_mode": state.explore_mode.copy(),
            "arrived": arrived,
            "discovered": discovered_out,
            "plateau": plateau_out,
            "timed_out": timed_out,
            "d_to_goal": d_to_goal,
            "r_novel": self.r_novel,
            "r_reach": r_reach,
            "size": self.size,
        }

    def stats(self) -> dict[str, float]:
        """Summary statistics of archive health (100% pixel-sensed, zero telemetry)."""
        if self.size == 0:
            return {
                "frontier_size": 0.0,
                "frontier_r_novel": float(self.r_novel),
                "frontier_r_reach": float(self.r_reach),
                "frontier_visits_mean": 0.0,
                "frontier_reach_rate": 0.5,
                "frontier_inserted": float(self.total_inserted),
                "frontier_replaced": float(self.total_replaced),
                "frontier_merged": float(self.total_merged),
            }
        m = self.size
        nn_d = self.nn_distances()
        rr = self.reach_rates()
        return {
            "frontier_size": float(m),
            "frontier_r_novel": float(self.r_novel),
            "frontier_r_reach": float(self.r_reach),
            "frontier_nn_p50": float(torch.median(nn_d).item()) if m >= 2 else 0.0,
            "frontier_visits_mean": float(self.visits[:m].mean().item()),
            "frontier_visits_max": float(self.visits[:m].max().item()),
            "frontier_util_mean": float(self.utility[:m].mean().item()),
            "frontier_unc_mean": float(self.uncertainty[:m].mean().item()),
            "frontier_obj_mean": float(self.obj_near[:m].mean().item()),
            "frontier_reach_rate": float(rr.mean().item()),
            "frontier_inserted": float(self.total_inserted),
            "frontier_replaced": float(self.total_replaced),
            "frontier_merged": float(self.total_merged),
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize training-side archive state (NEVER loaded in frozen exams, H7)."""
        m = self.size
        return {
            "size": m,
            "step_count": self.step_count,
            "r_novel": self.r_novel,
            "stream_floor": self._stream_floor,
            "stream_median": self._stream_median,
            "z": self.z[:m].detach().cpu(),
            "h": None if self.h is None else self.h[:m].detach().cpu(),
            "h_valid": self.h_valid[:m].detach().cpu(),
            "sc_sig": self.sc_sig[:m].detach().cpu(),
            "sc_seen": self.sc_seen[:m].detach().cpu(),
            "visits": self.visits[:m].detach().cpu(),
            "utility": self.utility[:m].detach().cpu(),
            "uncertainty": self.uncertainty[:m].detach().cpu(),
            "obj_near": self.obj_near[:m].detach().cpu(),
            "reach_attempts": self.reach_attempts[:m].detach().cpu(),
            "reach_successes": self.reach_successes[:m].detach().cpu(),
            "first_step": self.first_step[:m].detach().cpu(),
            "last_step": self.last_step[:m].detach().cpu(),
            "parent": self.parent[:m].detach().cpu(),
            "d_sym_mat": self.d_sym_mat[:m, :m].detach().cpu(),
            "counters": (self.total_observed, self.total_inserted, self.total_replaced, self.total_merged),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._guard_not_frozen(False)
        m = min(int(state["size"]), self.k_max)
        self.size = m
        self.step_count = int(state.get("step_count", 0))
        self.r_novel = float(state.get("r_novel", 0.0))
        self._stream_floor = float(state.get("stream_floor", 0.0))
        self._stream_median = float(state.get("stream_median", 0.0))
        self.d_sym_mat.fill_(float("inf"))
        self.h_valid.zero_()
        if m > 0:
            self.z[:m].copy_(state["z"][:m].to(self.device))
            h_sd = state.get("h")
            if h_sd is not None:
                if self.h is None:
                    self.d_h = int(h_sd.shape[-1])
                    self.h = torch.zeros(self.k_max, self.d_h, device=self.device, dtype=torch.float16)
                if h_sd.shape[-1] == self.d_h:
                    self.h[:m].copy_(h_sd[:m].to(device=self.device, dtype=torch.float16))
                    hv_sd = state.get("h_valid")
                    if hv_sd is not None:
                        self.h_valid[:m].copy_(hv_sd[:m].to(device=self.device, dtype=torch.bool))
                    else:
                        self.h_valid[:m] = True
            self.sc_sig[:m].copy_(state["sc_sig"][:m].to(self.device))
            self.sc_seen[:m].copy_(state["sc_seen"][:m].to(self.device))
            self.visits[:m].copy_(state["visits"][:m].to(self.device))
            self.utility[:m].copy_(state["utility"][:m].to(self.device))
            self.uncertainty[:m].copy_(state["uncertainty"][:m].to(self.device))
            self.obj_near[:m].copy_(state["obj_near"][:m].to(self.device))
            self.reach_attempts[:m].copy_(state["reach_attempts"][:m].to(self.device))
            self.reach_successes[:m].copy_(state["reach_successes"][:m].to(self.device))
            self.first_step[:m].copy_(state["first_step"][:m].to(self.device))
            self.last_step[:m].copy_(state["last_step"][:m].to(self.device))
            self.parent[:m].copy_(state["parent"][:m].to(self.device))
            self.d_sym_mat[:m, :m].copy_(state["d_sym_mat"][:m, :m].to(self.device))
            self.d_sym_mat[:m, :m].fill_diagonal_(float("inf"))
        c = state.get("counters")
        if c is not None and len(c) == 4:
            self.total_observed, self.total_inserted, self.total_replaced, self.total_merged = map(int, c)
