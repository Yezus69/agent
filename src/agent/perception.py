"""Bounded, timestamped visual evidence for reconciling a delayed observer.

Background motion carries world landmarks. A controlled body's location must be
recovered from its own image evidence instead: seed its tracker in the frame the
observer actually saw, then replay every intervening frame. This history keeps
those frames and their original observations independent of reused input buffers.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, fields, replace

import numpy as np

from agent.ground import Motion


def _snapshot(value: np.ndarray | None) -> np.ndarray | None:
    if value is None:
        return None
    a = np.asarray(value)
    # A bytes owner prevents a consumer from re-enabling writes with setflags.
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


class _FrozenMotion(Motion):
    """A Motion with the usual carry/ok API and immutable captured evidence."""

    def __init__(self, source: Motion) -> None:
        for field in fields(Motion):
            value = getattr(source, field.name)
            object.__setattr__(self, field.name, _snapshot(value) if field.name == "H" else value)

    def __setattr__(self, name, value) -> None:
        raise AttributeError("visual motion snapshots are immutable")

    def __delattr__(self, name) -> None:
        raise AttributeError("visual motion snapshots are immutable")


@dataclass(frozen=True, slots=True)
class FrameObservation:
    step: int
    rgb: np.ndarray
    gray: np.ndarray
    motion: Motion
    box: np.ndarray | None
    feet: np.ndarray | None
    known: bool
    fresh: bool
    fixed: bool


def _body_snapshot(body) -> dict:
    return dict(box=_snapshot(body.box), feet=_snapshot(body.feet),
                known=bool(body.known), fresh=bool(body.fresh), fixed=bool(body.fixed))


class VisualHistory:
    """At most ``capacity`` working-resolution frames, indexed by decision step.

    Call ``append`` once per observation, using the tracker's working RGB/gray
    images (normally 320 pixels wide), rather than the full-resolution VLM frame.
    ``since`` returns exact transitions only; missing frames and scene cuts make
    an old observation unusable instead of silently carrying it into a new scene.
    """

    def __init__(self, capacity: int = 96) -> None:
        if int(capacity) != capacity or capacity < 1:
            raise ValueError("visual history capacity must be a positive integer")
        self.capacity = int(capacity)
        self._frames: OrderedDict[int, FrameObservation] = OrderedDict()

    def __len__(self) -> int:
        return len(self._frames)

    def append(self, step: int, rgb: np.ndarray, gray: np.ndarray, motion: Motion, body) -> None:
        if self._frames and step <= next(reversed(self._frames)):
            raise ValueError("visual observations must have increasing steps")
        record = FrameObservation(step=step, rgb=_snapshot(rgb), gray=_snapshot(gray),
                                  motion=_FrozenMotion(motion), **_body_snapshot(body))
        self._frames[step] = record
        if len(self._frames) > self.capacity:
            self._frames.popitem(last=False)

    def get(self, step: int) -> FrameObservation | None:
        return self._frames.get(step)

    def since(self, step: int, now: int) -> list[FrameObservation] | None:
        """Frames ``step + 1 .. now`` in order, or None without continuous evidence.

        The source frame must still exist, even at zero latency. A cut entering
        the source frame is harmless; a cut after it invalidates reconciliation.
        """
        if step > now or step not in self._frames or now not in self._frames:
            return None
        result = []
        for k in range(step + 1, now + 1):
            frame = self._frames.get(k)
            if frame is None or frame.motion.cut:
                return None
            result.append(frame)
        return result

    def retrack(self, step: int, body) -> FrameObservation | None:
        """Replace only the body's observation after replaying a corrected track.

        Pixel and motion evidence are shared unchanged. Existing references keep
        their original immutable body snapshots; an expired step is not revived.
        """
        frame = self._frames.get(step)
        if frame is None:
            return None
        updated = replace(frame, **_body_snapshot(body))
        self._frames[step] = updated
        return updated

    def clear(self) -> None:
        self._frames.clear()


__all__ = ["FrameObservation", "VisualHistory"]
