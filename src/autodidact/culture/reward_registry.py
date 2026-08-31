"""Canonical boundary between judged signals and learner reward tensors.

Registration records why a channel is allowed to provide credit.  A registry-
issued ``RewardIssuer`` is the only capability that can turn a raw tensor into
a ``RegisteredReward``.  Learners receive that opaque wrapper and ask the
registry to materialize a checked tensor; they never receive an issuing
capability.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import math
import re
from threading import RLock
from typing import ClassVar, Literal, TypeAlias
from weakref import WeakKeyDictionary

import torch
from torch import Tensor

RewardSourceKind: TypeAlias = Literal[
    "checker_id",
    "vlm_verdict",
    "intrinsic",
]

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _validate_identifier(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} must be a non-blank, trimmed string")


@dataclass(frozen=True, slots=True)
class CheckerSource:
    """A validated, immutable compiled-checker artifact."""

    checker_id: str
    validation_digest: str
    kind: ClassVar[Literal["checker_id"]] = "checker_id"

    def __post_init__(self) -> None:
        _validate_identifier(self.checker_id, "checker_id")
        if (
            not isinstance(self.validation_digest, str)
            or _SHA256.fullmatch(self.validation_digest) is None
        ):
            raise ValueError(
                "validation_digest must be a 64-character lowercase SHA-256 hex digest"
            )


@dataclass(frozen=True, slots=True)
class VLMVerdictSource:
    """A VLM verdict stream bound to a goal-family or verdict identifier."""

    verdict_id: str
    kind: ClassVar[Literal["vlm_verdict"]] = "vlm_verdict"

    def __post_init__(self) -> None:
        _validate_identifier(self.verdict_id, "verdict_id")


@dataclass(frozen=True, slots=True)
class IntrinsicSource:
    """A named intrinsic signal whose registration must strictly decay."""

    signal: str
    kind: ClassVar[Literal["intrinsic"]] = "intrinsic"

    def __post_init__(self) -> None:
        _validate_identifier(self.signal, "signal")


RewardSource: TypeAlias = CheckerSource | VLMVerdictSource | IntrinsicSource
_SOURCE_TYPES = (CheckerSource, VLMVerdictSource, IntrinsicSource)


@dataclass(frozen=True, slots=True)
class RewardChannel:
    """Immutable registration handle issued by one ``RewardRegistry``."""

    channel: str
    source: RewardSource
    cap: float
    decay: float
    _registry_token: object = field(repr=False)

    @property
    def source_kind(self) -> RewardSourceKind:
        return self.source.kind


@dataclass(frozen=True, eq=False, repr=False)
class RegisteredReward:
    """Opaque, bounded reward carrying registry-local provenance.

    The canonical tensor is deliberately private.  Use
    :meth:`RewardRegistry.tensor` to obtain a checked clone that retains the
    original computation graph.
    """

    __slots__ = ("_entries", "_registry_token", "__weakref__")

    _entries: tuple[tuple[RewardChannel, int], ...]
    _registry_token: object

    @property
    def channels(self) -> tuple[str, ...]:
        """Channels contributing to the tensor, in aggregation order."""

        return tuple(spec.channel for spec, _step in self._entries)

    @property
    def steps(self) -> tuple[int, ...]:
        """Resolution steps corresponding to ``channels``."""

        return tuple(step for _spec, step in self._entries)


@dataclass(frozen=True, slots=True, eq=False)
class RewardIssuer:
    """Registry-issued capability for producing one channel's rewards."""

    _channel: RewardChannel = field(repr=False)
    _registry: RewardRegistry = field(repr=False)
    _registry_token: object = field(repr=False)

    @property
    def channel(self) -> RewardChannel:
        return self._channel

    def issue(self, value: Tensor, *, step: int) -> RegisteredReward:
        """Validate, cap, and decay ``value`` for this issuer's channel."""

        return self._registry._issue(self, value, step=step)


@dataclass(frozen=True, slots=True)
class _IssuedReward:
    tensor: Tensor = field(repr=False)
    entries: tuple[tuple[RewardChannel, int], ...]
    zero: bool = False


class RewardRegistry:
    """Thread-safe authority for issuing and materializing canonical rewards.

    Channel registration is idempotent only when every declared field matches.
    Suspension is irreversible for the lifetime of a registry, which prevents
    a drifted channel from being accidentally re-enabled in process.
    """

    __slots__ = (
        "_issued",
        "_issuers",
        "_lock",
        "_registrations",
        "_suspended",
        "_token",
    )

    def __init__(self) -> None:
        self._lock = RLock()
        self._registrations: dict[str, RewardChannel] = {}
        self._issuers: dict[str, RewardIssuer] = {}
        self._issued: WeakKeyDictionary[RegisteredReward, _IssuedReward] = (
            WeakKeyDictionary()
        )
        self._suspended: set[str] = set()
        self._token = object()

    def register(
        self,
        channel: str,
        source: RewardSource,
        cap: float,
        decay: float,
    ) -> RewardChannel:
        """Register a bounded channel or return its exact existing handle."""

        _validate_identifier(channel, "channel")
        if type(source) not in _SOURCE_TYPES:
            raise TypeError(
                "source must be exactly CheckerSource, VLMVerdictSource, "
                "or IntrinsicSource"
            )
        normalized_cap = _finite_float(cap, "cap")
        if normalized_cap <= 0.0:
            raise ValueError("cap must be greater than zero")
        normalized_decay = _finite_float(decay, "decay")
        if not 0.0 < normalized_decay <= 1.0:
            raise ValueError("decay must be greater than zero and at most one")
        if type(source) is IntrinsicSource and normalized_decay >= 1.0:
            raise ValueError("intrinsic reward decay must be strictly less than one")

        proposed = RewardChannel(
            channel=channel,
            source=source,
            cap=normalized_cap,
            decay=normalized_decay,
            _registry_token=self._token,
        )
        with self._lock:
            existing = self._registrations.get(channel)
            if existing is None:
                self._registrations[channel] = proposed
                self._issuers[channel] = RewardIssuer(
                    _channel=proposed,
                    _registry=self,
                    _registry_token=self._token,
                )
                return proposed
            if existing == proposed:
                return existing
            raise ValueError(
                f"reward channel {channel!r} is already registered with a "
                "different source, cap, or decay"
            )

    def registration(self, channel: str) -> RewardChannel:
        """Return the immutable registration for ``channel``."""

        with self._lock:
            try:
                return self._registrations[channel]
            except KeyError:
                raise KeyError(f"unknown reward channel {channel!r}") from None

    def registrations(self) -> tuple[RewardChannel, ...]:
        """Return a stable snapshot ordered by channel name."""

        with self._lock:
            return tuple(
                self._registrations[channel] for channel in sorted(self._registrations)
            )

    def suspend(self, channel: str | RewardChannel) -> None:
        """Irreversibly prevent further use of a registered channel."""

        with self._lock:
            spec = self._resolve_handle_locked(channel)
            self._suspended.add(spec.channel)

    def is_suspended(self, channel: str | RewardChannel) -> bool:
        """Return whether a registered channel has been suspended."""

        with self._lock:
            spec = self._resolve_handle_locked(channel)
            return spec.channel in self._suspended

    def issuer(self, channel: str | RewardChannel) -> RewardIssuer:
        """Return the stable issuing capability for a registered channel."""

        with self._lock:
            spec = self._resolve_handle_locked(channel)
            return self._issuers[spec.channel]

    def tensor(self, reward: RegisteredReward) -> Tensor:
        """Materialize a checked clone of an active, same-registry reward."""

        with self._lock:
            issued = self._issued_reward_locked(reward)
            return issued.tensor.clone()

    def _issue(
        self,
        issuer: RewardIssuer,
        value: Tensor,
        *,
        step: int,
    ) -> RegisteredReward:
        normalized_step = _validate_step(step)
        _validate_reward_tensor(value)
        with self._lock:
            spec = self._resolve_issuer_locked(issuer)
            # A suspended channel may issue exactly zero credit: zero is inert
            # (nothing can be exfiltrated through it), and it lets consumers
            # that structurally require one credit per step keep training
            # while the channel pays nothing. Any nonzero value fails closed.
            zero = bool((value == 0).all().item())
            if not zero:
                self._require_active_locked(spec)
            bounded = _bounded(value, spec.cap)
            resolved = bounded * (spec.decay**normalized_step)
            _validate_reward_tensor(resolved)
            entries = ((spec, normalized_step),)
            reward = RegisteredReward(
                _entries=entries,
                _registry_token=self._token,
            )
            self._issued[reward] = _IssuedReward(
                tensor=resolved,
                entries=entries,
                zero=zero,
            )
            return reward

    def aggregate(
        self,
        rewards: Iterable[RegisteredReward],
    ) -> RegisteredReward:
        """Sum compatible rewards issued by this registry only."""

        issued = tuple(rewards)
        if not issued:
            raise ValueError("at least one registered reward is required")

        entries: list[tuple[RewardChannel, int]] = []
        tensors: list[Tensor] = []
        input_zero: list[bool] = []
        with self._lock:
            for reward in issued:
                record = self._issued_reward_locked(reward)
                entries.extend(record.entries)
                tensors.append(record.tensor)
                input_zero.append(record.zero)

            _require_compatible_tensors(tensors)
            channel_names = [spec.channel for spec, _step in entries]
            if len(channel_names) != len(set(channel_names)):
                raise ValueError(
                    "each channel may contribute at most once to an aggregate"
                )
            total = torch.stack(tensors, dim=0).sum(dim=0)
            _validate_reward_tensor(total)
            canonical_entries = tuple(
                sorted(entries, key=lambda entry: entry[0].channel)
            )
            reward = RegisteredReward(
                _entries=canonical_entries,
                _registry_token=self._token,
            )
            self._issued[reward] = _IssuedReward(
                tensor=total,
                entries=canonical_entries,
                zero=all(input_zero),
            )
            return reward

    def _issued_reward_locked(self, reward: RegisteredReward) -> _IssuedReward:
        if type(reward) is not RegisteredReward:
            raise TypeError("expected a RegisteredReward")
        if reward._registry_token is not self._token:
            raise ValueError("reward was issued by a different registry")
        try:
            issued = self._issued[reward]
        except KeyError:
            raise ValueError("reward was not issued by this registry") from None
        if reward._entries != issued.entries:
            raise ValueError("registered reward metadata was modified")
        if not issued.entries:
            raise ValueError("registered reward has no channel provenance")
        for spec, step in issued.entries:
            if self._registrations.get(spec.channel) is not spec:
                raise ValueError("reward has invalid registry provenance")
            if not issued.zero:
                self._require_active_locked(spec)
            _validate_step(step)
        _validate_reward_tensor(issued.tensor)
        return issued

    def _resolve_issuer_locked(self, issuer: RewardIssuer) -> RewardChannel:
        if type(issuer) is not RewardIssuer:
            raise TypeError("issuer must be a RewardIssuer")
        channel = issuer._channel
        if (
            issuer._registry is not self
            or issuer._registry_token is not self._token
            or self._registrations.get(channel.channel) is not channel
            or self._issuers.get(channel.channel) is not issuer
        ):
            raise ValueError("issuer was not issued by this registry")
        return channel

    def _resolve_handle_locked(
        self,
        channel: str | RewardChannel,
    ) -> RewardChannel:
        if isinstance(channel, str):
            try:
                return self._registrations[channel]
            except KeyError:
                raise KeyError(f"unknown reward channel {channel!r}") from None
        if type(channel) is not RewardChannel:
            raise TypeError("channel must be a channel name or RewardChannel")
        if (
            channel._registry_token is not self._token
            or self._registrations.get(channel.channel) is not channel
        ):
            raise ValueError("channel handle belongs to a different registry")
        return channel

    def _require_active_locked(self, channel: RewardChannel) -> None:
        if channel.channel in self._suspended:
            raise RuntimeError(f"reward channel {channel.channel!r} is suspended")


def _finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _validate_step(step: object) -> int:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    return step


def _validate_reward_tensor(value: object) -> None:
    if not isinstance(value, Tensor):
        raise TypeError("reward value must be a torch.Tensor")
    if not torch.is_floating_point(value) or value.is_complex():
        raise TypeError("reward tensor must have a real floating-point dtype")
    try:
        finite = bool(torch.isfinite(value).all().item())
    except RuntimeError as error:
        raise TypeError("reward tensor must support finite-value validation") from error
    if not finite:
        raise ValueError("reward tensor must contain only finite values")


def _bounded(value: Tensor, cap: float) -> Tensor:
    dtype_limit = torch.finfo(value.dtype).max
    if cap >= dtype_limit:
        return value * 1.0
    return torch.clamp(value, min=-cap, max=cap)


def _require_compatible_tensors(tensors: list[Tensor]) -> None:
    reference = tensors[0]
    for tensor in tensors[1:]:
        if tensor.shape != reference.shape:
            raise ValueError("registered rewards must have identical shapes")
        if tensor.dtype != reference.dtype:
            raise ValueError("registered rewards must have identical dtypes")
        if tensor.device != reference.device:
            raise ValueError("registered rewards must be on the same device")
        if tensor.layout != reference.layout:
            raise ValueError("registered rewards must have identical layouts")


__all__ = [
    "CheckerSource",
    "IntrinsicSource",
    "RegisteredReward",
    "RewardChannel",
    "RewardIssuer",
    "RewardRegistry",
    "RewardSource",
    "RewardSourceKind",
    "VLMVerdictSource",
]
