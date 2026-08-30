"""Stable pixel-only semantic verifier for the SM64 boot terminal.

The boot evidence format pins the 160x90 act-resolution RGB frame.  This
verifier therefore derives its VLM image from that exact array rather than
using an unbound high-resolution keyframe from the device.  A deterministic
nearest-neighbour enlargement preserves every source pixel while making the
small framebuffer legible to the configured local vision model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from threading import RLock
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from autodidact.contracts import Observation

from .config import CultureModelSpec
from .pilot import StructuredCultureClient

SM64_BOOT_TERMINAL_VERIFIER_ID = "sm64.menu-terminal-vlm/v1"
SM64_BOOT_TERMINAL_SAMPLES = 3
SM64_BOOT_TERMINAL_MAX_TOKENS = 128
SM64_BOOT_TERMINAL_PROMPT = (
    "Using only this current SM64 framebuffer, decide whether the declarative "
    "boot objective is visibly complete. Set objective_satisfied true only "
    "when file selection has finished and Mario is visibly alive and "
    "controllable in the first post-menu game scene, with the gameplay HUD and "
    "recognizable world geometry visible. Castle grounds are a positive "
    "terminal. Title, file select, dialog, letter, cinematic, pause, loading, "
    "and any other overlay are false. Never require entering the castle or a "
    "course. Report only evidence visible in this frame."
)


class _VisibleBootTerminal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    objective_satisfied: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
    ]


@dataclass(frozen=True, slots=True)
class Sm64BootTerminalSample:
    """One schema-validated VLM vote retained for durable certification."""

    objective_satisfied: bool
    visible_evidence: str


@dataclass(frozen=True, slots=True)
class Sm64BootTerminalReceipt:
    """The exact-frame semantic quorum produced by the stable verifier."""

    frame_pixel_sha256: str
    accepted: bool
    samples: tuple[Sm64BootTerminalSample, ...]


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _pixel_sha256(frame: np.ndarray) -> str:
    return hashlib.sha256(frame.tobytes(order="C")).hexdigest()


class Sm64BootTerminalVerifier:
    """Three-vote terminal verifier bound to one configured culture occupant.

    Successful and rejected receipts are cached by the exact canonical pixel
    digest.  This makes replaying a certified trajectory across a fleet cheap
    without weakening the evidence boundary: a different frame always causes
    a fresh semantic judgment.
    """

    verifier_id = SM64_BOOT_TERMINAL_VERIFIER_ID

    def __init__(self, client: StructuredCultureClient) -> None:
        complete = getattr(client, "complete_model", None)
        if not callable(complete):
            raise TypeError("client must implement complete_model")
        spec = getattr(client, "spec", None)
        if not isinstance(spec, CultureModelSpec):
            raise TypeError(
                "stable boot verification requires a client with CultureModelSpec"
            )
        config = {
            "schema_version": 1,
            "verifier_id": self.verifier_id,
            "model": asdict(spec),
            "pixel_input": {
                "source": "observation.frame_u8",
                "shape": [90, 160, 3],
                "transform": "nearest-repeat-4x",
            },
            "prompt": SM64_BOOT_TERMINAL_PROMPT,
            "response_schema": _VisibleBootTerminal.model_json_schema(),
            "samples": SM64_BOOT_TERMINAL_SAMPLES,
            "aggregation": "unanimous",
            "max_tokens": SM64_BOOT_TERMINAL_MAX_TOKENS,
        }
        self.config_sha256 = hashlib.sha256(_canonical_json(config)).hexdigest()
        self._config_json = _canonical_json(config)
        self._client = client
        self._lock = RLock()
        self._receipts: dict[str, Sm64BootTerminalReceipt] = {}

    @property
    def config_json(self) -> bytes:
        """Return the exact immutable configuration bytes behind the digest."""

        return bytes(self._config_json)

    def __call__(self, observation: Observation) -> bool:
        if type(observation) is not Observation:
            raise TypeError("observation must be the canonical Observation")
        frame = observation.frame_u8
        if type(frame) is not np.ndarray or frame.dtype != np.uint8:
            raise TypeError("observation.frame_u8 must be a NumPy uint8 array")
        if frame.shape != (90, 160, 3):
            raise ValueError("observation.frame_u8 must have shape (90, 160, 3)")
        owned = np.array(frame, dtype=np.uint8, copy=True, order="C")
        frame_sha256 = _pixel_sha256(owned)

        with self._lock:
            cached = self._receipts.get(frame_sha256)
            if cached is not None:
                return cached.accepted

            enlarged = np.repeat(np.repeat(owned, 4, axis=0), 4, axis=1)
            enlarged.setflags(write=False)
            samples: list[Sm64BootTerminalSample] = []
            for _sample_index in range(SM64_BOOT_TERMINAL_SAMPLES):
                response = self._client.complete_model(
                    (enlarged,),
                    SM64_BOOT_TERMINAL_PROMPT,
                    _VisibleBootTerminal,
                    max_tokens=SM64_BOOT_TERMINAL_MAX_TOKENS,
                )
                if type(response) is not _VisibleBootTerminal:
                    raise TypeError("culture client returned the wrong response model")
                samples.append(
                    Sm64BootTerminalSample(
                        objective_satisfied=response.objective_satisfied,
                        visible_evidence=response.visible_evidence,
                    )
                )
            receipt = Sm64BootTerminalReceipt(
                frame_pixel_sha256=frame_sha256,
                accepted=all(sample.objective_satisfied for sample in samples),
                samples=tuple(samples),
            )
            self._receipts[frame_sha256] = receipt
            return receipt.accepted

    def receipt_for(self, observation: Observation) -> Sm64BootTerminalReceipt:
        """Return (and if necessary produce) the receipt for exact pixels."""

        accepted = self(observation)
        del accepted
        frame = np.ascontiguousarray(observation.frame_u8, dtype=np.uint8)
        frame_sha256 = _pixel_sha256(frame)
        with self._lock:
            return self._receipts[frame_sha256]


__all__ = [
    "SM64_BOOT_TERMINAL_MAX_TOKENS",
    "SM64_BOOT_TERMINAL_PROMPT",
    "SM64_BOOT_TERMINAL_SAMPLES",
    "SM64_BOOT_TERMINAL_VERIFIER_ID",
    "Sm64BootTerminalReceipt",
    "Sm64BootTerminalSample",
    "Sm64BootTerminalVerifier",
]
