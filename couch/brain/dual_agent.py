from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import torch

from couch.adapter.env_proto import EnvSpec
from couch.brain.lumine_s2 import LumineS2Client, build_lumine_system_prompt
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
        mode: str = "dual_async",  # "dual_async" | "s1_only"
        cfg_scale: float = 1.5,
        steps_per_tick: int = 3,
        exec_steps: int = 1,
        s2_min_interval_s: float = 0.25,
    ) -> None:
        if mode not in ("dual_async", "s1_only"):
            raise ValueError(f"unsupported mode: {mode}")
        self.spec = spec
        self.s1 = s1_model
        self.goal_encoder = goal_encoder
        self.objective = str(objective)
        self.s2_client = s2_client
        self.s2_intent_fn = s2_intent_fn
        self.mode = mode
        self.cfg_scale = float(cfg_scale)
        self.steps_per_tick = max(1, int(steps_per_tick))
        self.exec_steps = max(1, int(exec_steps))
        self.s2_min_interval_s = float(s2_min_interval_s)
        self.btn_labels = tuple(spec.action_labels[spec.cont_dim :])

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._current_goal_text: str = self.objective
        self._current_goal_emb: torch.Tensor = self.goal_encoder.encode(self.objective)
        self._prev_vis_pooled: torch.Tensor | None = None
        self._prev_action_ng: torch.Tensor = torch.zeros(1, ACTION_DIM, device=s1_model.device_obj, dtype=torch.float32)
        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self._s2_system_prompt = build_lumine_system_prompt(spec, self.objective)
        self.s2_updates: int = 0
        self.s1_latencies_ms: list[float] = []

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
            if frame is None:
                continue
            last_run = time.perf_counter()
            try:
                intent = ""
                if self.s2_intent_fn is not None:
                    intent = str(self.s2_intent_fn(frame)).strip()
                elif self.s2_client is not None:
                    out = self.s2_client.step(frame, self._s2_system_prompt)
                    if out.thought:
                        intent = out.thought.strip()
                if intent:
                    emb = self.goal_encoder.encode(intent)
                    with self._lock:
                        self._current_goal_text = intent
                        self._current_goal_emb = emb
                        self.s2_updates += 1
            except Exception:
                # Never crash or stall System 1 if async System 2 encounters a transient error
                continue

    def start_episode(self, objective: str | None = None) -> None:
        self.stop_episode()
        if objective is not None:
            self.objective = str(objective)
            self._s2_system_prompt = build_lumine_system_prompt(self.spec, self.objective)
        if self.s2_client is not None and self.mode == "dual_async":
            try:
                self.s2_client.reset()
            except Exception:
                pass
        with self._lock:
            self._latest_frame = None
            self._current_goal_text = self.objective
            self._current_goal_emb = self.goal_encoder.encode(self.objective)
            self.s2_updates = 0
        self._prev_vis_pooled = None
        self._prev_action_ng.zero_()
        self._queue.clear()
        self.s1_latencies_ms.clear()
        self._stop.clear()
        self._frame_event.clear()
        if self.mode == "dual_async" and (self.s2_client is not None or self.s2_intent_fn is not None):
            self._worker = threading.Thread(target=self._s2_loop, daemon=True)
            self._worker.start()

    def stop_episode(self) -> None:
        self._stop.set()
        self._frame_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            self._worker = None

    def close(self) -> None:
        self.stop_episode()

    def __call__(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        if self.mode == "dual_async":
            with self._lock:
                self._latest_frame = frame_rgb
                goal_emb = self._current_goal_emb
            self._frame_event.set()
        else:
            goal_emb = self._current_goal_emb

        if not self._queue:
            vis = self.s1.encode_frame_siglip(frame_rgb)  # (1, 256, 1024)
            pooled = vis.float().mean(dim=1)  # (1, 1024)
            dz = torch.zeros_like(pooled) if self._prev_vis_pooled is None else (pooled - self._prev_vis_pooled)
            self._prev_vis_pooled = pooled

            chunk = self.s1.sample_chunk(
                vis,
                goal_emb=goal_emb.unsqueeze(0),
                adv_id=ADV_OPT,
                vis_delta=dz,
                prev_action=self._prev_action_ng,
                cfg_scale=self.cfg_scale,
            )[0].cpu().numpy()

            for k in range(self.exec_steps):
                s0 = k * self.steps_per_tick
                sub = chunk[s0 : s0 + self.steps_per_tick]
                if len(sub) == 0:
                    sub = chunk[-1:]
                cont, btn = unpack_nitrogen_chunk_to_pad(
                    sub,
                    self.btn_labels,
                    cont_dim=self.spec.cont_dim,
                    steps_per_tick=len(sub),
                )
                self._queue.append((cont, btn))

        cont, btn = self._queue.pop(0)
        act_ng, _ = pack_pad_to_nitrogen_action(cont, btn, self.btn_labels)
        self._prev_action_ng.copy_(torch.from_numpy(act_ng).to(self.s1.device_obj).unsqueeze(0))
        self.s1_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return cont, btn
