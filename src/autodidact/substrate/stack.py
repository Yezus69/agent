"""Owned chronological frame stacks for the online act path."""

from __future__ import annotations

from threading import RLock

import numpy as np

from autodidact.contracts import Observation

FRAME_STACK_SIZE = 4
FRAME_SHAPE = (90, 160, 3)
STACKED_FRAME_SHAPE = (FRAME_STACK_SIZE, *FRAME_SHAPE)


class FrameStackError(ValueError):
    """Base class for invalid frame-stack operations."""


class FrameStackEmptyError(FrameStackError):
    """No canonical observation has initialized the stack yet."""


class RetrogradeObservationError(FrameStackError):
    """An observation timestamp moved backwards within one episode."""


def _readonly_copy(value: np.ndarray) -> np.ndarray:
    copied = np.array(value, dtype=np.uint8, order="C", copy=True)
    copied.setflags(write=False)
    return copied


class FrameStack:
    """Maintain four owned low-resolution frames in chronological order.

    The first observation is repeated across all four positions so the actor
    can run immediately after an episode reset. Later observations shift the
    oldest frame out. Call :meth:`reset` at every episode boundary; a timestamp
    moving backwards without a reset fails closed.

    Snapshots are independent, read-only copies. Neither a producer reusing
    its framebuffer nor a consumer mutating its input can alter stack state.
    """

    def __init__(self) -> None:
        self._frames = np.zeros(STACKED_FRAME_SHAPE, dtype=np.uint8)
        self._count = 0
        self._last_t_game_ms: int | None = None
        self._lock = RLock()

    def __len__(self) -> int:
        """Return the number of accepted observations, capped at four."""

        with self._lock:
            return self._count

    @property
    def initialized(self) -> bool:
        """Whether at least one observation has initialized the stack."""

        with self._lock:
            return self._count > 0

    @property
    def full(self) -> bool:
        """Whether four distinct observation deliveries have been accepted."""

        with self._lock:
            return self._count == FRAME_STACK_SIZE

    @property
    def last_t_game_ms(self) -> int | None:
        with self._lock:
            return self._last_t_game_ms

    @property
    def frames(self) -> np.ndarray:
        """Return an owned read-only ``uint8[4,90,160,3]`` snapshot."""

        with self._lock:
            if self._count == 0:
                raise FrameStackEmptyError(
                    "frame stack requires an Observation before it can be read"
                )
            return _readonly_copy(self._frames)

    def reset(self) -> None:
        """Clear all pixels and timestamp history for a new episode."""

        with self._lock:
            self._frames.fill(0)
            self._count = 0
            self._last_t_game_ms = None

    def push(self, observation: Observation) -> np.ndarray:
        """Append one canonical observation and return the resulting snapshot."""

        if not isinstance(observation, Observation):
            raise TypeError("frame stack accepts only canonical Observation values")

        frame = observation.frame_u8
        if not isinstance(frame, np.ndarray):
            raise TypeError("Observation.frame_u8 must be a NumPy array")
        if frame.dtype != np.dtype(np.uint8):
            raise FrameStackError(
                f"Observation.frame_u8 dtype must be uint8, got {frame.dtype.name}"
            )
        if frame.shape != FRAME_SHAPE:
            raise FrameStackError(
                f"Observation.frame_u8 shape must be {FRAME_SHAPE}, got {frame.shape}"
            )

        timestamp = observation.t_game_ms
        with self._lock:
            previous = self._last_t_game_ms
            if previous is not None and timestamp < previous:
                raise RetrogradeObservationError(
                    "Observation.t_game_ms moved backwards from "
                    f"{previous} to {timestamp}; reset the stack at episode boundaries"
                )

            if self._count == 0:
                for destination in self._frames:
                    np.copyto(destination, frame, casting="no")
            else:
                self._frames[:-1] = self._frames[1:]
                np.copyto(self._frames[-1], frame, casting="no")
            self._count = min(FRAME_STACK_SIZE, self._count + 1)
            self._last_t_game_ms = timestamp
            return _readonly_copy(self._frames)

    append = push


__all__ = [
    "FRAME_SHAPE",
    "FRAME_STACK_SIZE",
    "STACKED_FRAME_SHAPE",
    "FrameStack",
    "FrameStackEmptyError",
    "FrameStackError",
    "RetrogradeObservationError",
]
