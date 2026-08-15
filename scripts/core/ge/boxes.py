"""Box calls and yes/no voting for a VLM at mandatory temperature 1.0.

Verbatim carriers of the measured protocol (moved here 2026-08-15 from
the retired rl.goalsetter / rl.bridge so the stack stands alone):
resolution-free 0-1000 boxes, None as a first-class truthful answer,
coordinatewise-median consensus, and per-vote salting so a majority is
never one cached sample served three times.
"""

from __future__ import annotations

import re
import time
from typing import Sequence

import numpy as np

# BOX. Localisation, in a resolution-free coordinate system so the
# answer does not depend on the frame size the log happened to store.
BOX_TEMPLATE = (
    "Where is {statement} in this image? Reply with exactly four "
    "integers separated by spaces -- left top right bottom -- as a box "
    "in a 0 to 1000 coordinate system, where 0 0 is the top left corner "
    "and 1000 1000 is the bottom right corner. If it is not visible in "
    "this image, reply with exactly NONE."
)

BOX_SCALE = 1000.0

_BOX = re.compile(r"(\d{1,4})\D+(\d{1,4})\D+(\d{1,4})\D+(\d{1,4})")
_YES = re.compile(r"\s*YES", re.IGNORECASE)


def parse_box(reply: str) -> tuple[float, float, float, float] | None:
    """Four integers in [0, 1000] -> a box in FRACTIONS, or None.

    None is a first-class answer, not a failure: "not visible" is what
    the template asks for when the thing is absent, and an unparseable
    reply is treated the same way. The caller must degrade, never guess.
    """

    match = _BOX.search(reply or "")
    if match is None:
        return None
    values = [int(v) for v in match.groups()]
    if max(values) > BOX_SCALE:
        return None
    x0, y0, x1, y1 = (v / BOX_SCALE for v in values)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def consensus_box(boxes: Sequence) -> tuple[float, float, float, float] | None:
    """Coordinatewise MEDIAN over votes.

    Temperature 1.0 is mandatory for this model (greedy degenerates), so
    one box is a draw and not an answer. The median, not the mean: one
    wild box out of three must not drag the consensus with it.
    """

    kept = [b for b in boxes if b is not None]
    if not kept:
        return None
    return tuple(float(v) for v in np.median(
        np.asarray(kept, dtype=np.float64), axis=0))


def box_area(box) -> float:
    return 0.0 if box is None else float((box[2] - box[0]) * (box[3] - box[1]))


def _says_yes(reply: str) -> bool:
    return bool(_YES.match(reply.strip()))


class VoteClient:
    """Thin ensemble wrapper over a VLM chat client.

    Temperature 1.0 is mandatory for this model (greedy degenerates --
    see NORTHSTAR L-7..L-9), so a single call is a biased draw, not an
    answer. The unit of judgement here is always a vote fraction.
    """

    def __init__(self, vlm, max_tokens: int = 8) -> None:
        self.vlm = vlm
        self.max_tokens = int(max_tokens)
        self.calls = 0
        self.seconds = 0.0

    def ask(self, images, prompt: str, max_tokens: int, salt: str) -> str:
        started = time.perf_counter()
        reply = self.vlm._generate(list(images), prompt, max_tokens, salt=salt)
        self.seconds += time.perf_counter() - started
        self.calls += 1
        return reply

    def fraction(self, image, prompt: str, votes: int, salt: str) -> float:
        hits = 0
        for index in range(int(votes)):
            hits += int(_says_yes(
                self.ask([image], prompt, self.max_tokens, f"{salt}-{index}")))
        return hits / float(max(1, votes))
