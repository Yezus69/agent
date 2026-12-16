from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import torch

from couch.adapter.env_proto import EnvSpec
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

    - Fast loop (main thread, GPU 0): ConditionedNitroGenS1 runs continuously (<20 ms) without
      EVER blocking on System 2.
    - Slow loop (background daemon thread, GPU 1/2): Lumine 2 SASH (or any async intent fn)
      consumes the newest frame snapshot and atomically updates the goal embedding g_t.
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
        cfg_scale: float = 1.5,
        steps_per_tick: int = 3,
        exec_steps: int = 1,
        s2_min_interval_s: float = 0.20,
        s2_ticks_per_query: int = 2,
        s2_proposal_ttl_s: float = 0.35,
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
        self.btn_labels = tuple(spec.action_labels[spec.cont_dim :])
        self._s2_mapper = KbmToPadMapper(spec)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._dir_worker: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._dir_frames: list[np.ndarray] = []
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
        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self._s2_system_prompt = build_lumine_system_prompt(spec, self.objective)
        self.s2_updates: int = 0
        self.dir_updates: int = 0
        self.s2_pad_hits: int = 0
        self.s1_fallback_ticks: int = 0
        self.s1_latencies_ms: list[float] = []

    def _director_loop(self) -> None:
        last_run = 0.0
        while not self._stop.is_set():
            if not self._frame_event.wait(timeout=0.10):
                continue
            now = time.perf_counter()
            with self._lock:
                urgent = self._dir_urgent
                if urgent:
                    self._dir_urgent = False
                just_tr = urgent or (self._dir_post_trans > 0)
                tr_cnt = self._dir_trans_count
                snaps = [f.copy() for f in self._dir_frames]
                prev_d = self._active_directive
            if (not urgent) and (now - last_run < self.director_interval_s):
                continue
            if not snaps or self.director is None:
                continue
            last_run = time.perf_counter()
            try:
                d = self.director.direct(
                    snaps,
                    self.objective,
                    self.spec.brief,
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
                emb = self.goal_encoder.encode(intent) if intent else None
                if emb is not None or s2_pads is not None:
                    ts_done = time.perf_counter()
                    with self._lock:
                        if emb is not None:
                            self._current_goal_text = intent
                            self._current_goal_emb = emb
                            self.s2_updates += 1
                        if s2_pads is not None:
                            self._s2_pad_queue = s2_pads
                            self._s2_pad_ts = ts_done
            except Exception:
                # Never crash or stall System 1 if async System 2 encounters a transient error
                continue

    def start_episode(self, objective: str | None = None) -> None:
        self.stop_episode()
        if objective is not None:
            self.objective = str(objective)
            self._s2_system_prompt = build_lumine_system_prompt(self.spec, self.objective)
        if self.s2_client is not None and self.mode in ("dual_async", "dual_fused"):
            try:
                self.s2_client.reset()
            except Exception:
                pass
        self._s2_mapper.reset()
        with self._lock:
            self._latest_frame = None
            self._dir_frames.clear()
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
            self.s2_updates = 0
            self.dir_updates = 0
            self.s2_pad_hits = 0
            self.s1_fallback_ticks = 0
        self._prev_vis_pooled = None
        self._vis_hist.clear()
        self._prev_action_ng.zero_()
        self._queue.clear()
        self.s1_latencies_ms.clear()
        self._stop.clear()
        self._frame_event.clear()
        if self.mode in ("dual_async", "dual_fused") and (self.s2_client is not None or self.s2_intent_fn is not None):
            self._worker = threading.Thread(target=self._s2_loop, daemon=True)
            self._worker.start()
        if self.mode in ("dual_async", "dual_fused") and self.director is not None:
            self._dir_worker = threading.Thread(target=self._director_loop, daemon=True)
            self._dir_worker.start()

    def stop_episode(self) -> None:
        self._stop.set()
        self._frame_event.set()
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
                    self._dir_frames = self._dir_frames[-2:] + [frame_rgb]
                if self._dir_post_trans > 0:
                    self._dir_post_trans -= 1
                if (self._dir_tick % 6) == 0 and luma >= 25.0:
                    self._dir_frames.append(frame_rgb)
                    if len(self._dir_frames) > 4:
                        self._dir_frames.pop(0)
                self._dir_tick += 1
                goal_emb = self._current_goal_emb
                if (
                    self.mode == "dual_fused"
                    and self._s2_pad_queue
                    and (t0 - self._s2_pad_ts) <= self.s2_proposal_ttl_s
                ):
                    s2_ready_pad = self._s2_pad_queue.pop(0)
                    self.s2_pad_hits += 1
            self._frame_event.set()
        else:
            goal_emb = self._current_goal_emb

        if s2_ready_pad is not None:
            cont, btn = s2_ready_pad
            self._queue.clear()
        else:
            self.s1_fallback_ticks += 1
            if not self._queue:
                vis = self.s1.encode_frame_siglip(frame_rgb)  # (1, 256, 1024)
                pooled = vis.float().mean(dim=1)  # (1, 1024)
                dz = torch.zeros_like(pooled) if self._prev_vis_pooled is None else (pooled - self._prev_vis_pooled)
                self._prev_vis_pooled = pooled
                self._vis_hist.append(pooled[0])
                if len(self._vis_hist) > self.s1.hist_len:
                    self._vis_hist.pop(0)
                pad_h = [self._vis_hist[0]] * (self.s1.hist_len - len(self._vis_hist)) + self._vis_hist
                vh_t = torch.stack(pad_h, dim=0).unsqueeze(0)  # (1, 4, 1024)
                low_motion = float(dz.norm().item()) < 0.25

                chunk = self.s1.sample_chunk(
                    vis,
                    goal_emb=goal_emb.unsqueeze(0),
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

        act_ng, _ = pack_pad_to_nitrogen_action(cont, btn, self.btn_labels)
        self._prev_action_ng.copy_(torch.from_numpy(act_ng).to(self.s1.device_obj).unsqueeze(0))
        self.s1_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return cont, btn
