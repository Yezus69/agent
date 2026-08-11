#!/usr/bin/env python3
"""The action-chunk vocabulary U.

The campaign corpus was collected by PER-DECISION babble: the stick is
redrawn every 100 ms, so held directions never occur and the realised
displacement over any horizon is a near-zero-mean random walk. An
action-conditioned operator trained on that data would have to
extrapolate to every chunk it is asked about at control time. So the
operator's data is collected with an explicit chunk vocabulary, and the
same vocabulary is used offline and live.

Requirements this vocabulary must satisfy (principal directive):
  - a neutral/STOP primitive (round 1 had none; arrival was impossible);
  - camera actions (SM64 sticks are camera-relative, so turning the
    camera is a genuine control choice, not a nuisance);
  - buttons (A jump/long-jump, B dive/punch, Z crouch/ground-pound);
  - VARIABLE duration (short step vs long commit).

Domain-generality: the vocabulary is "hold one element of the native
controller's discrete alphabet for d decisions". Nothing in it names a
game object, a level, or a task.
"""

from __future__ import annotations

from dataclasses import dataclass

from sm64rl.env.actions import FactoredAction

# stick index = 1 + direction*3 + magnitude; magnitude 2 == native 127
FULL = tuple(1 + d * 3 + 2 for d in range(8))   # 8 compass, full deflection
HALF = tuple(1 + d * 3 + 0 for d in range(8))   # 8 compass, native 44


@dataclass(frozen=True, slots=True)
class Chunk:
    name: str
    stick_index: int
    a: bool
    b: bool
    z: bool
    start: bool
    c_index: int
    duration: int

    def action(self) -> FactoredAction:
        return FactoredAction(
            stick_index=self.stick_index, a=self.a, b=self.b, z=self.z,
            start=self.start, c_index=self.c_index,
        )


def _build() -> tuple[Chunk, ...]:
    rows: list[Chunk] = []
    for d in range(8):
        rows.append(Chunk(f"walk{d}", FULL[d], False, False, False, False,
                          0, 10))
    for d in range(8):
        rows.append(Chunk(f"jump{d}", FULL[d], True, False, False, False,
                          0, 10))
    for d in range(8):
        rows.append(Chunk(f"step{d}", HALF[d], False, False, False, False,
                          0, 4))
    rows.append(Chunk("stop", 0, False, False, False, False, 0, 10))
    rows.append(Chunk("camL", 0, False, False, False, False, 1, 6))
    rows.append(Chunk("camR", 0, False, False, False, False, 2, 6))
    rows.append(Chunk("camU", 0, False, False, False, False, 3, 4))
    rows.append(Chunk("camD", 0, False, False, False, False, 4, 4))
    rows.append(Chunk("dive", FULL[2], False, True, False, False, 0, 4))
    rows.append(Chunk("crouch", 0, False, False, True, False, 0, 4))
    # v2 append-only extension (ids 31+; every recorded chunk id stays
    # valid). Long jump = the Z+A+stick chord — same chord class as the
    # jump family (stick+A), nothing game-specific named. The 31-chunk
    # vocabulary was measured single-jump-only: consecutive jump chunks
    # hold A continuously, so higher-power moves were unreachable.
    for d in range(8):
        rows.append(Chunk(f"ljump{d}", FULL[d], True, False, True, False,
                          0, 8))
    rows.append(Chunk("grab", 0, False, True, False, False, 0, 4))
    return tuple(rows)


CHUNKS: tuple[Chunk, ...] = _build()
N_CHUNKS = len(CHUNKS)
NAMES = tuple(c.name for c in CHUNKS)
DURATIONS = tuple(c.duration for c in CHUNKS)
# index of the neutral/STOP primitive
STOP_INDEX = NAMES.index("stop")
# chunks that translate Mario (used only for reporting action diversity)
MOVE_INDICES = tuple(i for i, c in enumerate(CHUNKS)
                     if c.stick_index != 0)
# a one-off recovery primitive, emitted only by the sensory stall guard
UNSTICK = Chunk("start", 0, False, False, False, True, 0, 2)
