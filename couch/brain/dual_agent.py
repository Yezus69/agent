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


class DualRateAgent:
    """Lock-Free Async Dual-Rate Embodied Agent (strict H5 >=10-60 Hz & H7 $0 API at test time).

    Modes:
      - s1_only: Pure fast ConditionedNitroGenS1 (~18.5 ms / 54 Hz, 0 late ticks, zero S2).
      - dual_async: Pure fast S1 motor execution continuously conditioned on async System-2 sub-intent latents.
      - dual_fused: Continuous async S2 streaming fusion with fast S1 fallback during thinking pauses.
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
        mode: str = "dual_async",  # "dual_async" | "dual_fused" | "s1_only"
        cfg_scale: float = 1.0,
        steps_per_tick: int = 3,
        exec_steps: int = 1,
        s2_min_interval_s: float = 0.20,
        s2_ticks_per_query: int = 2,
        s2_proposal_ttl_s: float = 0.35,
        explore_freeze_unstick: bool = False,
        episodic_notes: tuple[str, ...] = (),
        episodic_memory: VisualEpisodicMemory | None = None,
    ) -> None:
        if mode not in ("dual_async", "dual_fused", "s1_only"):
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
        self._objective_emb: torch.Tensor = self.goal_encoder.encode(self.objective)
        self._current_goal_emb: torch.Tensor = self._objective_emb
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
                    # Short 3s window (every 5 ticks = 0.5s) avoids stale false-stall turns on narrow approach paths
                    nf = len(self._dir_frames)
                    idxs = [max(0, nf - 7), max(0, nf - 5), max(0, nf - 3), nf - 1]
                    snaps = [self._dir_frames[i].copy() for i in idxs]
                else:
                    snaps = []
                prev_d = self._active_directive
                cur_tick = self._dir_tick
                notes = list(self._episodic_notes)
                z_np = None if self._latest_vis_pooled is None else self._latest_vis_pooled.copy()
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
                if hasattr(self.director, "direct_dual"):
                    s1_sub, d = self.director.direct_dual(
                        snaps,
                        self.objective,
                        self.spec.brief,
                        episodic_notes=notes,
                        prev_directive=prev_d,
                        just_transitioned=just_tr,
                        transition_count=tr_cnt,
                    )
                else:
                    d = self.director.direct(
                        snaps,
                        self.objective,
                        self.spec.brief,
                        episodic_notes=notes,
                        prev_directive=prev_d,
                        just_transitioned=just_tr,
                        transition_count=tr_cnt,
                    )
                    s1_sub = d
                if d or s1_sub:
                    emb = self.goal_encoder.encode(s1_sub or d)
                    with self._lock:
                        self._active_directive = d or s1_sub
                        self._pending_directive = d or s1_sub
                        self._current_goal_text = s1_sub or d
                        self._current_goal_emb = emb
                        self.dir_updates += 1
                        self.thoughts.append((cur_tick, f"[DIR] {s1_sub} | {d}"))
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
                    if self.mode == "dual_fused" and not out.error and out.slices:
                        s2_pads = self._s2_mapper.slices_to_pads(out.slices, n_ticks=self.s2_ticks_per_query)
                # Keep TacticalDirector as the authoritative spatial goal embedding when active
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
        if self.s2_client is not None and self.mode in ("dual_async", "dual_fused"):
            try:
                self.s2_client.reset()
            except Exception:
                pass
        self._s2_mapper.reset()
        with self._lock:
            self._latest_frame = None
            self._latest_vis_pooled = None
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
            self._objective_emb = self.goal_encoder.encode(self.objective)
            self._current_goal_emb = self._objective_emb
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
        if self.mode in ("dual_async", "dual_fused") and (self.s2_client is not None or self.s2_intent_fn is not None):
            self._worker = threading.Thread(target=self._s2_loop, daemon=True)
            self._worker.start()
        if self.mode in ("dual_async", "dual_fused") and self.director is not None:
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

        if self.mode in ("dual_async", "dual_fused"):
            luma = float(frame_rgb.mean())
            with self._lock:
                self._latest_frame = frame_rgb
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
                goal_emb = self._current_goal_emb
                goal_txt = self._current_goal_text
                if (
                    self.mode == "dual_fused"
                    and self._s2_pad_queue
                    and (t0 - self._s2_pad_ts) <= self.s2_proposal_ttl_s
                ):
                    s2_ready_pad = self._s2_pad_queue.pop(0)
                    self.s2_pad_hits += 1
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
            if self.episodic_memory is not None and (self._dir_tick % 5) == 0:
                vis_m = self.s1.encode_frame_siglip(frame_rgb)
                pooled_m = vis_m.float().mean(dim=1)[0].detach().cpu().numpy()
                with self._lock:
                    self._latest_vis_pooled = pooled_m
        else:
            self.s1_fallback_ticks += 1
            if not self._queue:
                vis = self.s1.encode_frame_siglip(frame_rgb)  # (1, 256, 1024)
                pooled = vis.float().mean(dim=1)  # (1, 1024)
                if self.episodic_memory is not None and (self._dir_tick % 5) == 0:
                    pooled_np = pooled[0].detach().cpu().numpy()
                    with self._lock:
                        self._latest_vis_pooled = pooled_np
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
