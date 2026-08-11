"""Policy-injected V5 prefix-replay canary verification.

This module verifies archived canaries and emits irreversible poison/discard
decisions. It intentionally does not execute a live environment or retry a
prefix. Live M-E integration must supply the Appendix A4 pinned comparison,
serialization, and fleet poison-rate policies through the explicit callbacks.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import struct
from typing import Generic, TypeVar


PREFIX_CANARY_INTERVAL = 300
PREFIX_POSITION_TOLERANCE = 2.0
POISON_RATE_HALT_THRESHOLD = 0.005
MIN_WORK_FRAMES_PER_MATERIALIZATION = 3_600
_MASK64 = (1 << 64) - 1
_XXH64_PRIME1 = 11_400_714_785_074_694_791
_XXH64_PRIME2 = 14_029_467_366_897_019_727
_XXH64_PRIME3 = 1_609_587_929_392_839_161
_XXH64_PRIME4 = 9_650_029_242_287_828_579
_XXH64_PRIME5 = 2_870_177_450_012_600_261


class PrefixVerificationError(RuntimeError):
    """Base class for prefix verification failures."""


class PrefixTerminalError(PrefixVerificationError):
    """A caller attempted to continue a terminal verifier."""


class PoisonSideEffectError(PrefixVerificationError):
    """One or more mandatory poison side effects failed."""

    def __init__(self, errors: Sequence[Exception]) -> None:
        self.errors = tuple(errors)
        super().__init__(
            "prefix verifier halted because mandatory poison side effects "
            f"failed ({len(self.errors)})"
        )


class PoisonRateHalt(PrefixVerificationError):
    """The injected one-hour poison rate exceeded the pinned threshold."""

    def __init__(self, rate: float) -> None:
        self.rate = float(rate)
        super().__init__(
            "prefix poison rate exceeds 0.5%/h; fleet must halt "
            f"({self.rate:.8f})"
        )


class PrefixVerifierState(str, Enum):
    ACTIVE = "active"
    VERIFIED = "verified"
    POISONED = "poisoned"
    HALTED = "halted"


class EpisodeTransactionState(str, Enum):
    OPEN = "open"
    COMMITTED = "committed"
    DISCARDED = "discarded"


class PrefixDivergenceKind(str, Enum):
    POSITION = "position"
    LEVEL = "level"
    POSITION_AND_LEVEL = "position_and_level"
    CANARY_INTEGRITY = "canary_integrity"
    CANARY_SCHEDULE = "canary_schedule"
    MISSING_CANARY = "missing_canary"


CanaryEncodingFunction = Callable[[object, object], bytes]
CanaryDistanceFunction = Callable[[object, object], float]
LevelMismatchPolicy = Callable[[object, object], bool]
PoisonCheckpoint = Callable[[Hashable, object], object]
DiscardEpisode = Callable[[], None]
PoisonRateCalculator = Callable[[], float]
StagedRecord = TypeVar("StagedRecord")


def _exact_nonnegative_int(value: object, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path} must be an exact non-negative integer")
    return value


def _rotl64(value: int, count: int) -> int:
    return ((value << count) | (value >> (64 - count))) & _MASK64


def _xxh64_round(accumulator: int, lane: int) -> int:
    accumulator = (
        accumulator + (lane * _XXH64_PRIME2)
    ) & _MASK64
    accumulator = _rotl64(accumulator, 31)
    return (accumulator * _XXH64_PRIME1) & _MASK64


def _xxh64_merge(accumulator: int, lane: int) -> int:
    accumulator ^= _xxh64_round(0, lane)
    return (
        accumulator * _XXH64_PRIME1 + _XXH64_PRIME4
    ) & _MASK64


def xxhash64(payload: bytes, *, seed: int = 0) -> int:
    """Return the reference XXH64 digest for explicit canary bytes."""

    if not isinstance(payload, bytes):
        raise TypeError("xxhash64 payload must be bytes")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("xxhash64 seed must be an int")
    if not 0 <= seed <= _MASK64:
        raise ValueError("xxhash64 seed must be in [0, 2**64 - 1]")

    length = len(payload)
    offset = 0
    if length >= 32:
        v1 = (seed + _XXH64_PRIME1 + _XXH64_PRIME2) & _MASK64
        v2 = (seed + _XXH64_PRIME2) & _MASK64
        v3 = seed
        v4 = (seed - _XXH64_PRIME1) & _MASK64
        limit = length - 32
        while offset <= limit:
            v1 = _xxh64_round(v1, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
            v2 = _xxh64_round(v2, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
            v3 = _xxh64_round(v3, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
            v4 = _xxh64_round(v4, struct.unpack_from("<Q", payload, offset)[0])
            offset += 8
        digest = (
            _rotl64(v1, 1)
            + _rotl64(v2, 7)
            + _rotl64(v3, 12)
            + _rotl64(v4, 18)
        ) & _MASK64
        digest = _xxh64_merge(digest, v1)
        digest = _xxh64_merge(digest, v2)
        digest = _xxh64_merge(digest, v3)
        digest = _xxh64_merge(digest, v4)
    else:
        digest = (seed + _XXH64_PRIME5) & _MASK64

    digest = (digest + length) & _MASK64
    while offset + 8 <= length:
        lane = struct.unpack_from("<Q", payload, offset)[0]
        lane = _xxh64_round(0, lane)
        digest ^= lane
        digest = (
            _rotl64(digest, 27) * _XXH64_PRIME1 + _XXH64_PRIME4
        ) & _MASK64
        offset += 8
    if offset + 4 <= length:
        lane32 = struct.unpack_from("<I", payload, offset)[0]
        digest ^= (lane32 * _XXH64_PRIME1) & _MASK64
        digest = (
            _rotl64(digest, 23) * _XXH64_PRIME2 + _XXH64_PRIME3
        ) & _MASK64
        offset += 4
    while offset < length:
        digest ^= (payload[offset] * _XXH64_PRIME5) & _MASK64
        digest = (_rotl64(digest, 11) * _XXH64_PRIME1) & _MASK64
        offset += 1

    digest ^= digest >> 33
    digest = (digest * _XXH64_PRIME2) & _MASK64
    digest ^= digest >> 29
    digest = (digest * _XXH64_PRIME3) & _MASK64
    digest ^= digest >> 32
    return digest & _MASK64


def xxhash64_hex(payload: bytes, *, seed: int = 0) -> str:
    return f"{xxhash64(payload, seed=seed):016x}"


def _canary_bytes(
    encode_canary: CanaryEncodingFunction,
    level_id: object,
    mario_xyz_quantized: object,
) -> bytes:
    if not callable(encode_canary):
        raise TypeError("encode_canary must be callable")
    encoded = encode_canary(level_id, mario_xyz_quantized)
    if not isinstance(encoded, bytes):
        raise TypeError("encode_canary must return bytes")
    return encoded


def _status_value(value: object) -> object:
    """Normalize common immutable telemetry values for durable JSON codecs."""

    if isinstance(value, tuple):
        return [_status_value(item) for item in value]
    if isinstance(value, list):
        return [_status_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _status_value(item) for key, item in value.items()
        }
    return value


@dataclass(frozen=True, slots=True)
class PrefixCanary:
    """A canary stores both the integrity hash and raw comparison fields."""

    frame: int
    level_id: object
    mario_xyz_quantized: object
    digest: object

    def __post_init__(self) -> None:
        frame = _exact_nonnegative_int(self.frame, path="canary.frame")
        if frame == 0 or frame % PREFIX_CANARY_INTERVAL != 0:
            raise ValueError(
                "prefix canary frame must be a positive multiple of 300"
            )
        if self.mario_xyz_quantized is None:
            raise ValueError("canary mario_xyz_quantized must be supplied")
        if self.digest is None:
            raise ValueError("canary digest must be supplied")

    @classmethod
    def capture(
        cls,
        *,
        frame: int,
        level_id: object,
        mario_xyz_quantized: object,
        encode_canary: CanaryEncodingFunction,
    ) -> "PrefixCanary":
        digest = xxhash64_hex(
            _canary_bytes(
                encode_canary,
                level_id,
                mario_xyz_quantized,
            )
        )
        return cls(
            frame=frame,
            level_id=level_id,
            mario_xyz_quantized=mario_xyz_quantized,
            digest=digest,
        )

    def has_valid_digest(
        self, encode_canary: CanaryEncodingFunction
    ) -> bool:
        expected = xxhash64_hex(
            _canary_bytes(
                encode_canary,
                self.level_id,
                self.mario_xyz_quantized,
            )
        )
        return expected == self.digest

    def as_dict(self) -> dict[str, object]:
        return {
            "frame": self.frame,
            "level_id": _status_value(self.level_id),
            "mario_xyz_quantized": _status_value(
                self.mario_xyz_quantized
            ),
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class PrefixDivergence:
    kind: PrefixDivergenceKind
    frame: int
    expected: PrefixCanary | None
    actual: PrefixCanary | None
    distance: float | None
    level_mismatch: bool | None

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "frame": self.frame,
            "expected": (
                None if self.expected is None else self.expected.as_dict()
            ),
            "actual": (
                None if self.actual is None else self.actual.as_dict()
            ),
            "distance": self.distance,
            "level_mismatch": self.level_mismatch,
        }


@dataclass(slots=True)
class PoisonRateGuard:
    """Evaluate an externally defined one-hour poison rate."""

    rate_calculator: PoisonRateCalculator
    on_halt: Callable[[PoisonRateHalt], None] | None = None
    _halt: PoisonRateHalt | None = None

    def __post_init__(self) -> None:
        if not callable(self.rate_calculator):
            raise TypeError("rate_calculator must be callable")
        if self.on_halt is not None and not callable(self.on_halt):
            raise TypeError("on_halt must be callable")

    @property
    def halted(self) -> bool:
        return self._halt is not None

    def check(self) -> float:
        if self._halt is not None:
            raise self._halt
        raw = self.rate_calculator()
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise PrefixVerificationError(
                "poison rate calculator must return a finite non-negative number"
            )
        rate = float(raw)
        if not math.isfinite(rate) or rate < 0.0:
            raise PrefixVerificationError(
                "poison rate calculator must return a finite non-negative number"
            )
        if rate > POISON_RATE_HALT_THRESHOLD:
            halt = PoisonRateHalt(rate)
            self._halt = halt
            if self.on_halt is not None:
                self.on_halt(halt)
            raise halt
        return rate


class PrefixVerifier:
    """Verify one archived prefix without any silent retry path."""

    def __init__(
        self,
        *,
        checkpoint_id: Hashable,
        prefix_frames: int,
        expected_canaries: Sequence[PrefixCanary],
        encode_canary: CanaryEncodingFunction,
        distance: CanaryDistanceFunction,
        level_mismatch: LevelMismatchPolicy,
        poison_checkpoint: PoisonCheckpoint,
        discard_episode: DiscardEpisode,
        poison_rate_guard: PoisonRateGuard,
    ) -> None:
        try:
            hash(checkpoint_id)
        except TypeError as error:
            raise TypeError("checkpoint_id must be hashable") from error
        frames = _exact_nonnegative_int(prefix_frames, path="prefix_frames")
        for name, callback in (
            ("encode_canary", encode_canary),
            ("distance", distance),
            ("level_mismatch", level_mismatch),
            ("poison_checkpoint", poison_checkpoint),
            ("discard_episode", discard_episode),
        ):
            if not callable(callback):
                raise TypeError(f"{name} must be callable")
        if not isinstance(poison_rate_guard, PoisonRateGuard):
            raise TypeError("poison_rate_guard must be a PoisonRateGuard")

        required_frames = tuple(
            range(
                PREFIX_CANARY_INTERVAL,
                frames + 1,
                PREFIX_CANARY_INTERVAL,
            )
        )
        expected_by_frame: dict[int, PrefixCanary] = {}
        for canary in expected_canaries:
            if not isinstance(canary, PrefixCanary):
                raise TypeError("expected_canaries must contain PrefixCanary values")
            if canary.frame in expected_by_frame:
                raise ValueError(f"duplicate prefix canary frame {canary.frame}")
            if not canary.has_valid_digest(encode_canary):
                raise PrefixVerificationError(
                    f"stored prefix canary digest is invalid at frame {canary.frame}"
                )
            expected_by_frame[canary.frame] = canary
        actual_frames = tuple(sorted(expected_by_frame))
        if actual_frames != required_frames:
            raise ValueError(
                "expected prefix canaries must cover every 300-frame boundary: "
                f"expected={required_frames}, actual={actual_frames}"
            )

        self.checkpoint_id = checkpoint_id
        self.prefix_frames = frames
        self._expected_by_frame = expected_by_frame
        self._required_frames = required_frames
        self._encode_canary = encode_canary
        self._distance = distance
        self._level_mismatch = level_mismatch
        self._poison_checkpoint = poison_checkpoint
        self._discard_episode = discard_episode
        self._poison_rate_guard = poison_rate_guard
        self._seen: list[int] = []
        self._state = PrefixVerifierState.ACTIVE
        self._divergence: PrefixDivergence | None = None

    @property
    def state(self) -> PrefixVerifierState:
        return self._state

    @property
    def divergence(self) -> PrefixDivergence | None:
        return self._divergence

    @property
    def seen_canary_frames(self) -> tuple[int, ...]:
        return tuple(self._seen)

    def _require_active(self) -> None:
        if self._state is not PrefixVerifierState.ACTIVE:
            raise PrefixTerminalError(
                f"prefix verifier is already terminal: {self._state.value}"
            )

    def _poison(self, divergence: PrefixDivergence) -> PrefixVerifierState:
        self._require_active()
        self._state = PrefixVerifierState.POISONED
        self._divergence = divergence
        failures: list[Exception] = []
        try:
            self._poison_checkpoint(
                self.checkpoint_id,
                divergence.as_dict(),
            )
        except Exception as error:
            failures.append(error)
        try:
            self._discard_episode()
        except Exception as error:
            failures.append(error)
        rate_failure: Exception | None = None
        try:
            self._poison_rate_guard.check()
        except Exception as error:
            rate_failure = error
        if failures:
            if rate_failure is not None:
                failures.append(rate_failure)
            self._state = PrefixVerifierState.HALTED
            raise PoisonSideEffectError(failures)
        if rate_failure is not None:
            self._state = PrefixVerifierState.HALTED
            raise rate_failure
        return self._state

    def observe_canary(self, actual: PrefixCanary) -> PrefixVerifierState:
        """Verify the next required canary or poison exactly once."""

        self._require_active()
        if not isinstance(actual, PrefixCanary):
            raise TypeError("actual canary must be a PrefixCanary")
        next_index = len(self._seen)
        if next_index >= len(self._required_frames):
            return self._poison(
                PrefixDivergence(
                    kind=PrefixDivergenceKind.CANARY_SCHEDULE,
                    frame=actual.frame,
                    expected=None,
                    actual=actual,
                    distance=None,
                    level_mismatch=None,
                )
            )
        expected_frame = self._required_frames[next_index]
        expected = self._expected_by_frame[expected_frame]
        if actual.frame != expected_frame:
            return self._poison(
                PrefixDivergence(
                    kind=PrefixDivergenceKind.CANARY_SCHEDULE,
                    frame=expected_frame,
                    expected=expected,
                    actual=actual,
                    distance=None,
                    level_mismatch=None,
                )
            )
        if not actual.has_valid_digest(self._encode_canary):
            return self._poison(
                PrefixDivergence(
                    kind=PrefixDivergenceKind.CANARY_INTEGRITY,
                    frame=actual.frame,
                    expected=expected,
                    actual=actual,
                    distance=None,
                    level_mismatch=None,
                )
            )

        mismatch = self._level_mismatch(expected.level_id, actual.level_id)
        if not isinstance(mismatch, bool):
            raise PrefixVerificationError(
                "level_mismatch policy must return an exact boolean"
            )
        raw_distance = self._distance(
            expected.mario_xyz_quantized,
            actual.mario_xyz_quantized,
        )
        if (
            isinstance(raw_distance, bool)
            or not isinstance(raw_distance, (int, float))
            or not math.isfinite(float(raw_distance))
            or float(raw_distance) < 0.0
        ):
            raise PrefixVerificationError(
                "distance function must return a finite non-negative number"
            )
        measured = float(raw_distance)
        position_mismatch = measured > PREFIX_POSITION_TOLERANCE
        if mismatch or position_mismatch:
            kind = (
                PrefixDivergenceKind.POSITION_AND_LEVEL
                if mismatch and position_mismatch
                else PrefixDivergenceKind.LEVEL
                if mismatch
                else PrefixDivergenceKind.POSITION
            )
            return self._poison(
                PrefixDivergence(
                    kind=kind,
                    frame=actual.frame,
                    expected=expected,
                    actual=actual,
                    distance=measured,
                    level_mismatch=mismatch,
                )
            )
        self._seen.append(actual.frame)
        return self._state

    def finish(self) -> PrefixVerifierState:
        """Commit only a fully verified prefix; missing canaries poison it."""

        self._require_active()
        if len(self._seen) != len(self._required_frames):
            missing_frame = self._required_frames[len(self._seen)]
            expected = self._expected_by_frame[missing_frame]
            return self._poison(
                PrefixDivergence(
                    kind=PrefixDivergenceKind.MISSING_CANARY,
                    frame=missing_frame,
                    expected=expected,
                    actual=None,
                    distance=None,
                    level_mismatch=None,
                )
            )
        self._state = PrefixVerifierState.HALTED
        self._poison_rate_guard.check()
        self._state = PrefixVerifierState.VERIFIED
        return self._state


class EpisodeStagingBuffer(Generic[StagedRecord]):
    """Hold work frames outside replay until a prefix is fully verified.

    Prefix materialization frames have no admission method. Only work records
    can be staged, and a successful commit requires both a verified prefix and
    at least 3,600 work frames.
    """

    def __init__(self, *, checkpoint_id: Hashable) -> None:
        try:
            hash(checkpoint_id)
        except TypeError as error:
            raise TypeError("checkpoint_id must be hashable") from error
        self.checkpoint_id = checkpoint_id
        self._records: list[StagedRecord] = []
        self._work_frames = 0
        self._state = EpisodeTransactionState.OPEN

    @property
    def state(self) -> EpisodeTransactionState:
        return self._state

    @property
    def work_frames(self) -> int:
        return self._work_frames

    @property
    def staged_records(self) -> tuple[StagedRecord, ...]:
        return tuple(self._records)

    def _require_open(self) -> None:
        if self._state is not EpisodeTransactionState.OPEN:
            raise PrefixTerminalError(
                f"episode transaction is already {self._state.value}"
            )

    def stage_work(
        self,
        record: StagedRecord,
        *,
        native_frames: int,
    ) -> None:
        self._require_open()
        if (
            isinstance(native_frames, bool)
            or not isinstance(native_frames, int)
            or native_frames <= 0
        ):
            raise ValueError("staged work must consume positive native frames")
        self._records.append(record)
        self._work_frames += native_frames

    def discard(self) -> None:
        self._require_open()
        self._records.clear()
        self._work_frames = 0
        self._state = EpisodeTransactionState.DISCARDED

    def commit(
        self,
        *,
        verifier: PrefixVerifier,
        commit_episode: Callable[[tuple[StagedRecord, ...]], None],
    ) -> None:
        self._require_open()
        if not isinstance(verifier, PrefixVerifier):
            raise TypeError("verifier must be a PrefixVerifier")
        if verifier.state is not PrefixVerifierState.VERIFIED:
            raise PrefixVerificationError(
                "episode cannot commit before prefix verification succeeds"
            )
        if verifier.checkpoint_id != self.checkpoint_id:
            raise PrefixVerificationError(
                "episode checkpoint_id differs from the verified prefix"
            )
        if self._work_frames < MIN_WORK_FRAMES_PER_MATERIALIZATION:
            raise PrefixVerificationError(
                "materialization must contain at least 3,600 work frames"
            )
        if not callable(commit_episode):
            raise TypeError("commit_episode must be callable")
        records = tuple(self._records)
        try:
            commit_episode(records)
        except Exception:
            self._records.clear()
            self._work_frames = 0
            self._state = EpisodeTransactionState.DISCARDED
            raise
        self._state = EpisodeTransactionState.COMMITTED


__all__ = [
    "CanaryDistanceFunction",
    "CanaryEncodingFunction",
    "DiscardEpisode",
    "LevelMismatchPolicy",
    "MIN_WORK_FRAMES_PER_MATERIALIZATION",
    "EpisodeStagingBuffer",
    "EpisodeTransactionState",
    "POISON_RATE_HALT_THRESHOLD",
    "PREFIX_CANARY_INTERVAL",
    "PREFIX_POSITION_TOLERANCE",
    "PoisonCheckpoint",
    "PoisonRateCalculator",
    "PoisonRateGuard",
    "PoisonRateHalt",
    "PoisonSideEffectError",
    "PrefixCanary",
    "PrefixDivergence",
    "PrefixDivergenceKind",
    "PrefixTerminalError",
    "PrefixVerificationError",
    "PrefixVerifier",
    "PrefixVerifierState",
    "xxhash64",
    "xxhash64_hex",
]
