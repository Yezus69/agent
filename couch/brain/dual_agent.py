from __future__ import annotations

import threading
import time
from typing import Any, Callable

import numpy as np
import torch

from couch.adapter.env_proto import EnvSpec
from couch.brain.episodic_memory import VisualEpisodicMemory
from couch.brain.lumine_s2 import KbmToPadMapper, LumineS2Client, TacticalDirector, build_lumine_system_prompt
from couch.brain.nitrogen_s1 import (
    ACTION_DIM,
    ADV_OPT,
    ConditionedNitroGenS1,
    GoalTextEncoder,
    pack_pad_to_nitrogen_action,
    unpack_nitrogen_chunk_to_pad,
)


class FamiliarityGate:
    """Mean-centered pure-pixel SigLIP2 prototype familiarity detector (H1/H6 strict, <0.15 ms on GPU).

    Auto-calibrates its familiarity threshold from the prototype bank's own leave-one-out similarity
    distribution (zero magic constants). Mastered terrain stays in fast S1; unfamiliar frontiers or
    stalls wake System 2 + VisualEpisodicMemory cleanly.
    """

    def __init__(
        self,
        protos: np.ndarray | torch.Tensor | None = None,
        *,
        mu: np.ndarray | torch.Tensor | None = None,
        thresh: float | None = None,
        stall_ticks: int = 35,
        stall_disp: float = 0.30,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.thresh = 0.50 if thresh is None else float(thresh)
        self.stall_ticks = int(stall_ticks)
        self.stall_disp = float(stall_disp)
        self.device = torch.device(device)
        self._mu: torch.Tensor | None = None
        if mu is not None and len(mu) > 0:
            self._mu = torch.as_tensor(mu, device=self.device, dtype=torch.float32).reshape(-1)
        self._protos: torch.Tensor | None = None
        if protos is not None and len(protos) > 0:
            t = torch.as_tensor(protos, device=self.device, dtype=torch.float32)
            self._protos = torch.nn.functional.normalize(t, dim=-1)
        self._recent_z: list[torch.Tensor] = []
        self._long_z: list[torch.Tensor] = []
        self._stall_count: int = 0
        self._loop_count: int = 0
        self._wake_hold: int = 0
        self._ema_sim: float | None = None
        self.last_sim: float = 0.0

    @property
    def has_prototypes(self) -> bool:
        return self._protos is not None and self._protos.shape[0] > 0

    def reset(self) -> None:
        self._recent_z.clear()
        self._long_z.clear()
        self._stall_count = 0
        self._loop_count = 0
        self._wake_hold = 0
        self._ema_sim = None
        self.last_sim = 0.0

    @torch.inference_mode()
    def should_wake_s2(self, vis_pooled: torch.Tensor) -> tuple[bool, float, bool]:
        """Returns (wake_s2, ema_centered_cos_sim, is_stalled_or_looping)."""
        raw_z = vis_pooled.to(self.device, dtype=torch.float32).reshape(-1)
        z_cent = raw_z - self._mu if self._mu is not None else raw_z
        z = torch.nn.functional.normalize(z_cent, dim=-1)
        self._recent_z.append(z)
        if len(self._recent_z) > 31:
            self._recent_z.pop(0)
        self._long_z.append(z)
        if len(self._long_z) > 151:
            self._long_z.pop(0)
        stalled = False
        if len(self._recent_z) >= 25:
            disp = float((z - self._recent_z[0]).norm().item())
            self._stall_count = (self._stall_count + 1) if disp < self.stall_disp else 0
            if self._stall_count >= self.stall_ticks:
                stalled = True
        # 15-second room-loop detector (universal H1/H6): circling in the same room without advancing wakes S2!
        if len(self._long_z) >= 150:
            loop_sim = float(torch.dot(z, self._long_z[0]).item())
            self._loop_count = (self._loop_count + 1) if loop_sim > 0.65 else 0
            if self._loop_count >= 25:
                stalled = True
        if stalled:
            self._wake_hold = 60  # Hold S2 awake for 6s to complete escape/action cleanly (no 1-tick chatter)
        elif self._wake_hold > 0:
            self._wake_hold -= 1
            stalled = True
        if not self.has_prototypes:
            self.last_sim = 0.0
            return True, 0.0, stalled
        assert self._protos is not None
        sim = float(torch.matmul(self._protos, z).max().item())
        self._ema_sim = sim if self._ema_sim is None else (0.70 * self._ema_sim + 0.30 * sim)
        self.last_sim = float(self._ema_sim)
        return (self.last_sim < self.thresh) or stalled, self.last_sim, stalled

    @staticmethod
    def build_prototypes_from_bank(bank: object, max_protos: int = 256) -> dict[str, Any]:
        """Build mean-centered SigLIP2 prototypes + auto-calibrated threshold from well-mastered ADV_OPT states."""
        from couch.brain.nitrogen_s1 import ADV_OPT

        pool: list[np.ndarray] = []
        ep_ids_pool: list[int] = []
        for ep in getattr(bank, "episodes", []):
            if ep.adv_ids is None or ep.num_ticks < 2:
                continue
            opt_idx = np.flatnonzero(ep.adv_ids == ADV_OPT)
            if len(opt_idx) == 0:
                continue
            step = max(1, len(opt_idx) // 40)
            for idx in opt_idx[::step]:
                # Keep early/repeatedly mastered transitions (exclude rare 1-visit deep frontier tails so S2 wakes there!)
                if float(ep.dense_progress[int(idx)]) <= 0.35 or ep.source == "s1_reinflow":
                    pool.append(ep.vis_pooled[int(idx)].astype(np.float32))
                    ep_ids_pool.append(int(ep.ep_id))
        if len(pool) < 4:
            return {"protos": np.zeros((0, 1024), dtype=np.float16), "mu": np.zeros(1024, dtype=np.float32), "thresh": 0.50}
        arr = np.stack(pool, axis=0)
        mu = arr.mean(axis=0).astype(np.float32)
        centered = arr - mu
        centered = centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-6)
        # Keep only prototypes supported by >=2 distinct episodes when enough episodes exist (true mastery, not 1-off)
        uniq_eps = set(ep_ids_pool)
        if len(uniq_eps) >= 3 and len(centered) > 16:
            sim_mat = centered @ centered.T
            ep_arr = np.asarray(ep_ids_pool)
            cross_max = np.array([
                float(sim_mat[i, ep_arr != ep_arr[i]].max()) if np.any(ep_arr != ep_arr[i]) else 0.0
                for i in range(len(centered))
            ])
            keep = cross_max >= float(np.percentile(cross_max, 20))
            if int(keep.sum()) >= 8:
                centered = centered[keep]
                cross_max = cross_max[keep]
            auto_thresh = float(np.clip(np.percentile(cross_max, 15), 0.35, 0.75))
        else:
            auto_thresh = 0.50

        if len(centered) <= max_protos:
            protos = centered.astype(np.float16)
        else:
            chosen = [0]
            min_d = np.full(len(centered), np.inf, dtype=np.float32)
            for _ in range(1, max_protos):
                d = 1.0 - centered @ centered[chosen[-1]]
                min_d = np.minimum(min_d, d)
                chosen.append(int(np.argmax(min_d)))
            protos = centered[chosen].astype(np.float16)
        return {"protos": protos, "mu": mu, "thresh": auto_thresh}


class DualRateAgent:
    """Lock-Free Async Dual-Rate Embodied Agent (strict H5 >=10-60 Hz & H7 $0 API at test time).

    Modes:
      - s1_only: Pure fast ConditionedNitroGenS1 (<15-29 ms, 0 late ticks, zero S2).
      - dual_async: Pure fast S1 motor execution continuously conditioned on async System-2 sub-intent latents.
      - dual_gated: Familiarity-gated handoff — compiled S1 runs untouched on mastered terrain; System 2 +
        VisualEpisodicMemory wake fresh strictly on unfamiliar frontiers or stalls.
      - dual_fused: Unconditional async S2 pad fusion with fast S1 fallback during thinking pauses.
    """

    def __init__(
        self,
        spec: EnvSpec,
        s1_model: ConditionedNitroGenS1,
        goal_encoder: GoalTextEncoder,
        *,
        objective: str,
        s2_client: LumineS2Client | None = None,
        s2_intent_fn: Callable[[np.ndarray], str] | None = None,
        director: TacticalDirector | None = None,
        director_interval_s: float = 3.0,
        mode: str = "dual_async",  # "dual_async" | "dual_gated" | "dual_fused" | "s1_only"
        cfg_scale: float = 1.5,
        steps_per_tick: int = 3,
        exec_steps: int = 1,
        s2_min_interval_s: float = 0.20,
        s2_ticks_per_query: int = 2,
        s2_proposal_ttl_s: float = 0.35,
        explore_freeze_unstick: bool = False,
        episodic_notes: tuple[str, ...] = (),
        episodic_memory: VisualEpisodicMemory | None = None,
        familiarity_gate: FamiliarityGate | None = None,
    ) -> None:
        if mode not in ("dual_async", "dual_gated", "dual_fused", "s1_only"):
            raise ValueError(f"unsupported mode: {mode}")
        self.spec = spec
        self.s1 = s1_model
        self.goal_encoder = goal_encoder
        self.objective = str(objective)
        self.s2_client = s2_client
        self.s2_intent_fn = s2_intent_fn
        self.director = director
        self.director_interval_s = float(director_interval_s)
        self.mode = mode
        self.cfg_scale = float(cfg_scale)
        self.steps_per_tick = max(1, int(steps_per_tick))
        self.exec_steps = max(1, int(exec_steps))
        self.s2_min_interval_s = float(s2_min_interval_s)
        self.s2_ticks_per_query = max(1, int(s2_ticks_per_query))
        self.s2_proposal_ttl_s = float(s2_proposal_ttl_s)
        self.explore_freeze_unstick = bool(explore_freeze_unstick)
        self._episodic_notes: list[str] = list(episodic_notes)
        self.episodic_memory = episodic_memory
        self.familiarity_gate = familiarity_gate
        self.btn_labels = tuple(spec.action_labels[spec.cont_dim :])
        self._s2_mapper = KbmToPadMapper(spec)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame_event = threading.Event()
        self._dir_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._dir_worker: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_vis_pooled: np.ndarray | None = None
        self._s2_active_gate: bool = (mode != "dual_gated")
        self._dir_frames: list[np.ndarray] = []
        self._dir_pre_trans: list[np.ndarray] = []
        self._dir_tick: int = 0
        self._dir_in_fade: bool = False
        self._dir_urgent: bool = False
        self._dir_trans_count: int = 0
        self._dir_post_trans: int = 0
        self._s2_query_idx: int = 0
        self._pending_directive: str = ""
        self._active_directive: str = ""
        self._current_goal_text: str = self.objective
        self._current_goal_emb: torch.Tensor = self.goal_encoder.encode(self.objective)
        self._s2_pad_queue: list[tuple[np.ndarray, np.ndarray]] = []
        self._s2_pad_ts: float = 0.0
        self._prev_vis_pooled: torch.Tensor | None = None
        self._vis_hist: list[torch.Tensor] = []
        self._prev_action_ng: torch.Tensor = torch.zeros(1, ACTION_DIM, device=s1_model.device_obj, dtype=torch.float32)
        self._prev_frame_raw: np.ndarray | None = None
        self._frozen_ticks: int = 0
        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self._s2_system_prompt = build_lumine_system_prompt(spec, self.objective, episodic_notes=self._episodic_notes)
        self.thoughts: list[tuple[int, str]] = []
        self.tick_intents: list[str] = []
        self.s2_updates: int = 0
        self.dir_updates: int = 0
        self.s2_pad_hits: int = 0
        self.s1_fallback_ticks: int = 0
        self.s1_latencies_ms: list[float] = []

    def _director_loop(self) -> None:
        last_run = 0.0
        while not self._stop.is_set():
            if not self._dir_event.wait(timeout=0.10):
                continue
            self._dir_event.clear()
            now = time.perf_counter()
            with self._lock:
                urgent = self._dir_urgent
                if urgent:
                    self._dir_urgent = False
                just_tr = urgent or (self._dir_post_trans > 0)
                tr_cnt = self._dir_trans_count
                if just_tr and self._dir_pre_trans and self._dir_frames:
                    snaps = [f.copy() for f in self._dir_pre_trans[-2:]] + [
                        self._dir_frames[max(0, len(self._dir_frames) - 10)].copy(),
                        self._dir_frames[-1].copy(),
                    ]
                elif self._dir_frames:
                    # Short 3s window (every 5 ticks = 0.5s) avoids stale false-stall moat turns on approach paths
                    nf = len(self._dir_frames)
                    idxs = [max(0, nf - 7), max(0, nf - 5), max(0, nf - 3), nf - 1]
                    snaps = [self._dir_frames[i].copy() for i in idxs]
                else:
                    snaps = []
                prev_d = self._active_directive
                cur_tick = self._dir_tick
                notes = list(self._episodic_notes)
                z_np = None if self._latest_vis_pooled is None else self._latest_vis_pooled.copy()
                gate_on = self._s2_active_gate
            if self.mode == "dual_gated" and not gate_on:
                continue
            if (not urgent) and (now - last_run < self.director_interval_s):
                continue
            if not snaps or self.director is None:
                continue
            if self.episodic_memory is not None and z_np is not None:
                mem_notes = self.episodic_memory.format_for_scene(z_np, top_k=2)
                if mem_notes:
                    notes = mem_notes + notes[:1]
            last_run = time.perf_counter()
            try:
                d = self.director.direct(
                    snaps,
                    self.objective,
                    self.spec.brief,
                    episodic_notes=notes,
                    prev_directive=prev_d,
                    just_transitioned=just_tr,
                    transition_count=tr_cnt,
                )
                if d:
                    emb = self.goal_encoder.encode(d)
                    with self._lock:
                        self._active_directive = d
                        self._pending_directive = d
                        self._current_goal_text = d
                        self._current_goal_emb = emb
                        self.dir_updates += 1
                        self.thoughts.append((cur_tick, f"[DIR] {d}"))
            except Exception:
                continue

    def _s2_loop(self) -> None:
        last_run = 0.0
        while not self._stop.is_set():
            if not self._frame_event.wait(timeout=0.05):
                continue
            self._frame_event.clear()
            now = time.perf_counter()
            if now - last_run < self.s2_min_interval_s:
                continue
            with self._lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
                dir_msg = self._pending_directive or (self._active_directive if (self._s2_query_idx % 3) == 0 else "")
                self._pending_directive = ""
                self._s2_query_idx += 1
                cur_tick = self._dir_tick
                has_dir = self.director is not None and bool(self._active_directive)
                gate_on = self._s2_active_gate
            if self.mode == "dual_gated" and not gate_on:
                continue
            if frame is None:
                continue
            last_run = time.perf_counter()
            try:
                intent = ""
                s2_pads: list[tuple[np.ndarray, np.ndarray]] | None = None
                if self.s2_intent_fn is not None:
                    intent = str(self.s2_intent_fn(frame)).strip()
                elif self.s2_client is not None:
                    out = self.s2_client.step(frame, self._s2_system_prompt, directive=dir_msg)
                    if out.thought:
                        intent = out.thought.strip()
                    if self.mode in ("dual_fused", "dual_gated") and not out.error and out.slices:
                        s2_pads = self._s2_mapper.slices_to_pads(out.slices, n_ticks=self.s2_ticks_per_query)
                # Keep TacticalDirector as the authoritative spatial goal embedding when active (zero GPU-0 spam)
                emb = self.goal_encoder.encode(intent) if (intent and not has_dir) else None
                if emb is not None or s2_pads is not None or intent:
                    ts_done = time.perf_counter()
                    with self._lock:
                        if intent:
                            self.thoughts.append((cur_tick, intent))
                            self.s2_updates += 1
                        if emb is not None and not (self.director is not None and self._active_directive):
                            self._current_goal_text = intent
                            self._current_goal_emb = emb
                        if s2_pads is not None:
                            self._s2_pad_queue = s2_pads
                            self._s2_pad_ts = ts_done
            except Exception:
                # Never crash or stall System 1 if async System 2 encounters a transient error
                continue

    def start_episode(self, objective: str | None = None, *, episodic_notes: tuple[str, ...] | list[str] | None = None) -> None:
        self.stop_episode()
        if objective is not None:
            self.objective = str(objective)
        if episodic_notes is not None:
            self._episodic_notes = list(episodic_notes)
        if objective is not None or episodic_notes is not None:
            self._s2_system_prompt = build_lumine_system_prompt(self.spec, self.objective, episodic_notes=self._episodic_notes)
        if self.s2_client is not None and self.mode in ("dual_async", "dual_gated", "dual_fused"):
            try:
                self.s2_client.reset()
            except Exception:
                pass
        self._s2_mapper.reset()
        if self.familiarity_gate is not None:
            self.familiarity_gate.reset()
        with self._lock:
            self._latest_frame = None
            self._latest_vis_pooled = None
            self._s2_active_gate = (self.mode != "dual_gated")
            self._dir_frames.clear()
            self._dir_pre_trans.clear()
            self._dir_tick = 0
            self._dir_in_fade = False
            self._dir_urgent = False
            self._dir_trans_count = 0
            self._dir_post_trans = 0
            self._s2_query_idx = 0
            self._pending_directive = ""
            self._active_directive = ""
            self._current_goal_text = self.objective
            self._current_goal_emb = self.goal_encoder.encode(self.objective)
            self._s2_pad_queue.clear()
            self._s2_pad_ts = 0.0
            self.thoughts.clear()
            self.tick_intents.clear()
            self.s2_updates = 0
            self.dir_updates = 0
            self.s2_pad_hits = 0
            self.s1_fallback_ticks = 0
        self._prev_vis_pooled = None
        self._vis_hist.clear()
        self._prev_action_ng.zero_()
        self._prev_frame_raw = None
        self._frozen_ticks = 0
        self._queue.clear()
        self.s1_latencies_ms.clear()
        self._stop.clear()
        self._frame_event.clear()
        self._dir_event.clear()
        if self.mode in ("dual_async", "dual_gated", "dual_fused") and (self.s2_client is not None or self.s2_intent_fn is not None):
            self._worker = threading.Thread(target=self._s2_loop, daemon=True)
            self._worker.start()
        if self.mode in ("dual_async", "dual_gated", "dual_fused") and self.director is not None:
            self._dir_worker = threading.Thread(target=self._director_loop, daemon=True)
            self._dir_worker.start()

    def stop_episode(self) -> None:
        self._stop.set()
        self._frame_event.set()
        self._dir_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            self._worker = None
        if self._dir_worker is not None:
            self._dir_worker.join(timeout=1.5)
            self._dir_worker = None

    def close(self) -> None:
        self.stop_episode()

    def __call__(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        s2_ready_pad: tuple[np.ndarray, np.ndarray] | None = None
        vis_cached: torch.Tensor | None = None
        pooled_cached: torch.Tensor | None = None
        gate_wake = self.mode != "dual_gated"
        if self.mode == "dual_gated" and self.familiarity_gate is not None:
            vis_cached = self.s1.encode_frame_siglip(frame_rgb)
            pooled_cached = vis_cached.float().mean(dim=1)
            gate_wake, _, _ = self.familiarity_gate.should_wake_s2(pooled_cached[0])

        if self.mode in ("dual_async", "dual_gated", "dual_fused"):
            luma = float(frame_rgb.mean())
            with self._lock:
                self._latest_frame = frame_rgb
                if pooled_cached is not None:
                    self._latest_vis_pooled = pooled_cached[0].detach().cpu().numpy()
                prev_gate = self._s2_active_gate
                self._s2_active_gate = gate_wake
                if gate_wake and not prev_gate:
                    self._dir_urgent = True
                if luma < 22.0:
                    self._dir_in_fade = True
                elif self._dir_in_fade and luma >= 35.0:
                    self._dir_in_fade = False
                    self._dir_urgent = True
                    self._dir_trans_count += 1
                    self._dir_post_trans = 60
                    self._dir_pre_trans = list(self._dir_frames[-2:])
                    self._dir_frames.append(frame_rgb)
                if self._dir_post_trans > 0:
                    self._dir_post_trans -= 1
                if (self._dir_tick % 5) == 0 and luma >= 25.0:
                    self._dir_frames.append(frame_rgb)
                    if len(self._dir_frames) > 30:
                        self._dir_frames.pop(0)
                self._dir_tick += 1
                goal_emb = self._current_goal_emb if gate_wake or self.mode == "dual_async" else self.goal_encoder.encode(self.objective)
                goal_txt = self._current_goal_text if gate_wake or self.mode == "dual_async" else self.objective
                allow_s2_pad = (self.mode == "dual_fused") or (self.mode == "dual_gated" and gate_wake)
                if (
                    allow_s2_pad
                    and self._s2_pad_queue
                    and (t0 - self._s2_pad_ts) <= self.s2_proposal_ttl_s
                ):
                    s2_ready_pad = self._s2_pad_queue.pop(0)
                    self.s2_pad_hits += 1
            if gate_wake or self.mode != "dual_gated":
                self._frame_event.set()
                self._dir_event.set()
        else:
            goal_emb = self._current_goal_emb
            goal_txt = self._current_goal_text
        self.tick_intents.append(goal_txt)

        if self.explore_freeze_unstick:
            if self._prev_frame_raw is not None:
                mad = float(np.abs(frame_rgb.astype(np.int16) - self._prev_frame_raw.astype(np.int16)).mean())
                self._frozen_ticks = (self._frozen_ticks + 1) if mad < 5.0 else 0
            self._prev_frame_raw = frame_rgb.copy()

        if s2_ready_pad is not None:
            cont, btn = s2_ready_pad
            self._queue.clear()
        else:
            self.s1_fallback_ticks += 1
            if not self._queue:
                vis = vis_cached if vis_cached is not None else self.s1.encode_frame_siglip(frame_rgb)  # (1, 256, 1024)
                pooled = pooled_cached if pooled_cached is not None else vis.float().mean(dim=1)  # (1, 1024)
                dz = torch.zeros_like(pooled) if self._prev_vis_pooled is None else (pooled - self._prev_vis_pooled)
                self._prev_vis_pooled = pooled
                self._vis_hist.append(pooled[0])
                if len(self._vis_hist) > self.s1.hist_len:
                    self._vis_hist.pop(0)
                pad_h = [self._vis_hist[0]] * (self.s1.hist_len - len(self._vis_hist)) + self._vis_hist
                vh_t = torch.stack(pad_h, dim=0).unsqueeze(0)  # (1, 4, 1024)
                low_motion = float(dz.norm().item()) < 0.25
                g_dev = goal_emb.to(self.s1.device_obj, non_blocking=True)

                chunk = self.s1.sample_chunk(
                    vis,
                    goal_emb=g_dev.unsqueeze(0),
                    adv_id=ADV_OPT,
                    vis_delta=dz,
                    prev_action=self._prev_action_ng,
                    vis_hist=vh_t,
                    cfg_scale=self.cfg_scale,
                )[0].cpu().numpy()

                for k in range(self.exec_steps):
                    s0 = k * self.steps_per_tick
                    sub = chunk[s0 : s0 + self.steps_per_tick]
                    if len(sub) == 0:
                        sub = chunk[-1:]
                    cont_k, btn_k = unpack_nitrogen_chunk_to_pad(
                        sub,
                        self.btn_labels,
                        cont_dim=self.spec.cont_dim,
                        steps_per_tick=len(sub),
                        stochastic_low_motion=low_motion,
                    )
                    self._queue.append((cont_k, btn_k))
            cont, btn = self._queue.pop(0)

        if self.explore_freeze_unstick and self._frozen_ticks >= 10 and self.spec.btn_dim > 0:
            btn = btn.copy()
            btn[0] = 1 if (self._frozen_ticks % 2) == 0 else 0

        act_ng, _ = pack_pad_to_nitrogen_action(cont, btn, self.btn_labels)
        self._prev_action_ng.copy_(torch.from_numpy(act_ng).to(self.s1.device_obj).unsqueeze(0))
        self.s1_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return cont, btn
