"""Coach-authored detectors: measurement from pixels, written as code.

A detector is a small Python function ``detect(frame) -> number`` over the
body's frame (H,W,3 uint8) that the coach writes and validates; its value
is merged into every Measure under the detector's name, so reward
programs, cell keys (as a progress counter), and the coach's own reading
of the game can use it. This is how a game that exposes nothing (a HUD
kill counter, a health bar, a money readout, a minimap heading) is
measured: the coach compiles its judgement into a cheap function that runs
at frame rate, and only the compilation step needs the slow model.

The fleet wrapper applies the registry to every sighted step; blind steps
(no frames) leave detector fields absent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from agent.programs import _SAFE_BUILTINS


class DetectorError(RuntimeError):
    pass


@dataclass
class Detector:
    name: str
    source: str
    fn: Callable
    notes: str = ""
    last: dict = field(default_factory=dict)


class Detectors:
    """A mutable registry shared by the coach and the fleet wrapper."""

    def __init__(self) -> None:
        self.items: dict[str, Detector] = {}

    def define(self, name: str, source: str, sample_frames: list[np.ndarray] | None = None, notes: str = "") -> Detector:
        name = "".join(ch for ch in str(name) if ch.isalnum() or ch == "_")[:32]
        if not name or name in ("valid", "level", "x", "y", "z", "place"):   # dead/paused may be taught from pixels
            raise DetectorError(f"bad detector name {name!r}")
        ns = {"__builtins__": dict(_SAFE_BUILTINS), "np": np, "math": math}
        try:
            import cv2  # noqa: F401
            ns["cv2"] = cv2
        except Exception:  # noqa: BLE001
            pass
        try:
            exec(compile(str(source), f"<detector {name}>", "exec"), ns)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            raise DetectorError(f"detector failed to compile: {type(e).__name__}: {e}") from e
        fn = ns.get("detect")
        if not callable(fn):
            raise DetectorError("detector must define detect(frame)")
        for f in (sample_frames or []):
            try:
                v = fn(np.asarray(f))
                v = float(v)
            except Exception as e:  # noqa: BLE001
                raise DetectorError(f"detect(frame) raised on a sample frame: {type(e).__name__}: {e}") from e
            if not math.isfinite(v):
                raise DetectorError("detect(frame) returned a non-finite value")
        d = Detector(name=name, source=str(source), fn=fn, notes=str(notes))
        self.items[name] = d
        return d

    def remove(self, name: str) -> bool:
        return self.items.pop(str(name), None) is not None

    def apply(self, frames: np.ndarray, measures: list[dict]) -> None:
        """Merge detector outputs into measures in place. Errors zero the field."""
        if not self.items:
            return
        for name, d in self.items.items():
            for i, m in enumerate(measures):
                try:
                    v = d.fn(frames[i])
                    v = float(v)
                    if not math.isfinite(v):
                        v = 0.0
                except Exception:  # noqa: BLE001
                    v = 0.0
                m[name] = int(v) if float(v).is_integer() else v

    def describe(self) -> str:
        if not self.items:
            return "(no detectors defined)"
        return "\n".join(f"- {n}: {d.notes or 'no notes'}" for n, d in self.items.items())


class DetectedFleet:
    """A fleet whose sighted steps carry detector fields in their measures.
    Everything else is delegated, so practices, discovery and the coach
    see one object."""

    def __init__(self, fleet, detectors: Detectors) -> None:
        self._fleet = fleet
        self.detectors = detectors

    def __getattr__(self, name):
        return getattr(self._fleet, name)

    def _with(self, res):
        self.detectors.apply(res.frames, res.measures)
        return res

    def step(self, actions, frames_per_decision=None):
        return self._with(self._fleet.step(actions, frames_per_decision))

    def observe(self):
        return self._with(self._fleet.observe())

    def current(self, i: int):
        frame, m = self._fleet.current(i)
        self.detectors.apply(frame[None], [m])
        return frame, m

    # step_blind is NOT defined here: __getattr__ delegates it when the inner fleet has one,
    # and raises AttributeError (so the explorer steps sighted) when it does not - e.g. TV mode.


__all__ = ["Detector", "Detectors", "DetectedFleet", "DetectorError"]
