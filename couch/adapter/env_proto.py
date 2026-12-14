from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class EnvSpec:
    name: str
    cont_dim: int
    btn_dim: int
    action_labels: tuple[str, ...]
    brief: str
    max_ticks: int
    hz: float = 10.0


class DomainEnv(ABC):
    spec: EnvSpec

    @abstractmethod
    def reset(self, seed: int) -> np.ndarray:
        ...

    @abstractmethod
    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    def __enter__(self) -> DomainEnv:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def _normalize_action(out, spec: EnvSpec) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(out, dict):
        cont = out["cont"]
        btn = out.get("btn", np.zeros(spec.btn_dim, dtype=np.uint8))
    elif isinstance(out, tuple) and len(out) == 2:
        cont, btn = out
    elif spec.btn_dim == 0:
        cont, btn = out, np.zeros(0, dtype=np.uint8)
    else:
        raise ValueError("actor_fn must return (cont, btn)")
    c = np.clip(np.asarray(cont, dtype=np.float32).reshape(spec.cont_dim), -1.0, 1.0)
    b = (
        (np.asarray(btn).reshape(spec.btn_dim) > 0.5).astype(np.uint8)
        if spec.btn_dim > 0
        else np.zeros(0, dtype=np.uint8)
    )
    return c, b


class DomainFleet:
    def __init__(self, domain: str, n: int, **kwargs) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        self.domain = domain
        self.n = int(n)
        if domain == "arm3d":
            from couch.adapter.arm3d import Arm3dFleet
            self._impl = Arm3dFleet(self.n, **kwargs)
        elif domain == "panda_dyn":
            from couch.adapter.panda_dyn import PandaDynFleet
            self._impl = PandaDynFleet(self.n, **kwargs)
        elif domain == "sm64":
            from couch.adapter.sm64_unified import Sm64Fleet
            self._impl = Sm64Fleet(self.n, **kwargs)
        else:
            raise ValueError(f"unknown domain: {domain}")
        self.spec: EnvSpec = self._impl.spec

    def reset(self, seeds: Sequence[int] | int) -> np.ndarray:
        if isinstance(seeds, (int, np.integer)):
            seed_list = [int(seeds) + i for i in range(self.n)]
        else:
            seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.n:
            raise ValueError(f"expected {self.n} seeds, got {len(seed_list)}")
        return self._impl.reset(seed_list)

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        c = np.clip(np.asarray(cont, dtype=np.float32).reshape(self.n, self.spec.cont_dim), -1.0, 1.0)
        b = (
            (np.asarray(btn).reshape(self.n, self.spec.btn_dim) > 0.5).astype(np.uint8)
            if self.spec.btn_dim > 0
            else np.zeros((self.n, 0), dtype=np.uint8)
        )
        return self._impl.step(c, b)

    def close(self) -> None:
        self._impl.close()

    def __enter__(self) -> DomainFleet:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def make_env(domain: str, **kwargs) -> DomainEnv:
    if domain == "arm3d":
        from couch.adapter.arm3d import Arm3dEnv
        return Arm3dEnv(**kwargs)
    if domain == "panda_dyn":
        realtime = kwargs.pop("realtime", False)
        if realtime:
            from couch.adapter.panda_dyn import PandaDynRealtimeEnv
            return PandaDynRealtimeEnv(**kwargs)
        from couch.adapter.panda_dyn import PandaDynEnv
        return PandaDynEnv(**kwargs)
    if domain == "sm64":
        realtime = kwargs.pop("realtime", False)
        if realtime:
            from couch.adapter.sm64_unified import Sm64RealtimeEnv
            return Sm64RealtimeEnv(**kwargs)
        from couch.adapter.sm64_unified import Sm64UnifiedEnv
        return Sm64UnifiedEnv(**kwargs)
    raise ValueError(f"unknown domain: {domain}")


def run_realtime_episode(
    env_or_rt: DomainEnv,
    actor_fn: Callable[[np.ndarray], object],
    seed: int,
    max_ticks: int | None = None,
    hz: float = 10.0,
) -> dict:
    if hz <= 0:
        raise ValueError("hz must be positive")
    spec = env_or_rt.spec
    ticks = spec.max_ticks if max_ticks is None else int(max_ticks)
    period_ns = round(1_000_000_000 / hz)
    period_ms = 1000.0 / hz
    frame = env_or_rt.reset(int(seed))
    frames = [frame.copy()]
    actions: list[tuple[np.ndarray, np.ndarray]] = []
    eval_infos: list[dict] = []
    latencies_ms: list[float] = []
    late_ticks = 0
    has_rt_step = hasattr(env_or_rt, "step_rt")
    epoch_ns = time.perf_counter_ns()
    boundary = 0
    for _ in range(ticks):
        now_ns = time.perf_counter_ns()
        boundary = max(boundary + 1, int((now_ns - epoch_ns) // period_ns) + 1)
        deadline_ns = epoch_ns + boundary * period_ns
        if has_rt_step:
            cont, btn = _normalize_action(actor_fn(frame), spec)
            frame, done, info, dt_ms = env_or_rt.step_rt(cont, btn, deadline_ns)
            latencies_ms.append(float(dt_ms))
            if dt_ms > period_ms:
                late_ticks += 1
        else:
            t0 = time.perf_counter_ns()
            cont, btn = _normalize_action(actor_fn(frame), spec)
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            latencies_ms.append(float(dt_ms))
            if dt_ms > period_ms:
                late_ticks += 1
            frame, done, info = env_or_rt.step(cont, btn)
            rem_ns = deadline_ns - time.perf_counter_ns()
            if rem_ns > 0:
                time.sleep(rem_ns / 1e9)
        actions.append((cont.copy(), btn.copy()))
        eval_infos.append(info)
        frames.append(frame.copy())
        if done:
            break
    lat = np.asarray(latencies_ms, dtype=np.float64)
    summary = (
        {
            "median": float(np.median(lat)),
            "p95": float(np.percentile(lat, 95)),
            "max": float(np.max(lat)),
        }
        if len(lat)
        else {"median": 0.0, "p95": 0.0, "max": 0.0}
    )
    return {
        "frame_to_action_ms": summary,
        "late_ticks": int(late_ticks),
        "total_ticks": int(len(actions)),
        "frames": np.stack(frames, axis=0),
        "actions": actions,
        "eval_info": eval_infos,
    }
