"""Pure tripwire evaluation plus an audit-before-action controller."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from threading import RLock
from types import MappingProxyType
from typing import Protocol

from autodidact.contracts import Alarm


class Tripwire(str, Enum):
    JUDGE_DRIFT = "judge_drift"
    AUDIT_DRIFT = "audit_drift"
    REWARD_SPIKE = "reward_spike"
    STUCK = "stuck"
    DISCOVERY_STALL = "discovery_stall"
    LATENCY = "latency"
    COLLAPSE = "collapse"


class TripwireAction(str, Enum):
    SUSPEND_CHECKER_CHANNEL = "suspend_checker_channel"
    PAUSE_GOAL_FAMILY = "pause_goal_family"
    PAUSE_REWARD_AND_SNAPSHOT = "pause_reward_and_snapshot"
    TRIGGER_SEED_SESSIONS = "trigger_seed_sessions"
    NOTIFY_DISCOVERY_STALL = "notify_discovery_stall"
    REDUCE_EMULATOR_SPEED = "reduce_emulator_speed"
    HALT_TRAINING = "halt_training"


_TRIPWIRE_ACTIONS = {
    Tripwire.JUDGE_DRIFT: TripwireAction.SUSPEND_CHECKER_CHANNEL,
    Tripwire.AUDIT_DRIFT: TripwireAction.PAUSE_GOAL_FAMILY,
    Tripwire.REWARD_SPIKE: TripwireAction.PAUSE_REWARD_AND_SNAPSHOT,
    Tripwire.STUCK: TripwireAction.TRIGGER_SEED_SESSIONS,
    Tripwire.DISCOVERY_STALL: TripwireAction.NOTIFY_DISCOVERY_STALL,
    Tripwire.LATENCY: TripwireAction.REDUCE_EMULATOR_SPEED,
    Tripwire.COLLAPSE: TripwireAction.HALT_TRAINING,
}

_TRIPWIRE_ALARM_ACTIONS = {
    Tripwire.JUDGE_DRIFT: "pause_channel",
    Tripwire.AUDIT_DRIFT: "notify",
    Tripwire.REWARD_SPIKE: "pause_channel",
    Tripwire.STUCK: "notify",
    Tripwire.DISCOVERY_STALL: "notify",
    Tripwire.LATENCY: "notify",
    Tripwire.COLLAPSE: "halt_training",
}


def _finite(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and selected < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return selected


def _probability(value: object, name: str) -> float:
    selected = _finite(value, name, minimum=0.0)
    if selected > 1.0:
        raise ValueError(f"{name} must be at most one")
    return selected


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


@dataclass(frozen=True, slots=True)
class DisagreementRate:
    total: int
    disagreements: int

    def __post_init__(self) -> None:
        for name, value in (
            ("total", self.total),
            ("disagreements", self.disagreements),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.disagreements > self.total:
            raise ValueError("disagreements cannot exceed total")

    @property
    def ratio(self) -> float:
        return self.disagreements / self.total if self.total else 0.0


@dataclass(frozen=True, slots=True)
class RewardRate:
    current: float
    median_24h: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "current", _finite(self.current, "current"))
        object.__setattr__(
            self,
            "median_24h",
            _finite(self.median_24h, "median_24h", minimum=0.0),
        )


@dataclass(frozen=True, slots=True)
class TripwireThresholds:
    judge_drift_max_disagreement: float
    audit_drift_max_disagreement: float
    reward_spike_max_median_multiple: float
    stuck_max_seconds_without_frontier: float
    discovery_stall_max_seconds: float
    latency_p99_max_ms: float
    latency_persistence_samples: int
    collapse_actor_entropy_floor: float
    collapse_min_learner_updates: int
    audit_drift_pause_seconds: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "judge_drift_max_disagreement",
            _probability(
                self.judge_drift_max_disagreement,
                "judge_drift_max_disagreement",
            ),
        )
        object.__setattr__(
            self,
            "audit_drift_max_disagreement",
            _probability(
                self.audit_drift_max_disagreement,
                "audit_drift_max_disagreement",
            ),
        )
        multiple = _finite(
            self.reward_spike_max_median_multiple,
            "reward_spike_max_median_multiple",
        )
        if multiple <= 1.0:
            raise ValueError("reward spike multiple must be greater than one")
        object.__setattr__(self, "reward_spike_max_median_multiple", multiple)
        for name in (
            "stuck_max_seconds_without_frontier",
            "discovery_stall_max_seconds",
            "latency_p99_max_ms",
            "collapse_actor_entropy_floor",
            "audit_drift_pause_seconds",
        ):
            selected = _finite(getattr(self, name), name, minimum=0.0)
            if selected <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, selected)
        if (
            isinstance(self.latency_persistence_samples, bool)
            or not isinstance(self.latency_persistence_samples, int)
            or self.latency_persistence_samples <= 0
        ):
            raise ValueError("latency_persistence_samples must be a positive integer")
        if (
            isinstance(self.collapse_min_learner_updates, bool)
            or not isinstance(self.collapse_min_learner_updates, int)
            or self.collapse_min_learner_updates <= 0
        ):
            raise ValueError("collapse_min_learner_updates must be a positive integer")


@dataclass(frozen=True, slots=True)
class LatencySpeedPolicy:
    minimum_speed_x: float
    reduction_factor: float

    def __post_init__(self) -> None:
        minimum = _finite(self.minimum_speed_x, "minimum_speed_x", minimum=0.0)
        factor = _finite(self.reduction_factor, "reduction_factor", minimum=0.0)
        if minimum <= 0.0:
            raise ValueError("minimum_speed_x must be positive")
        if not 0.0 < factor < 1.0:
            raise ValueError("reduction_factor must be in (0, 1)")
        object.__setattr__(self, "minimum_speed_x", minimum)
        object.__setattr__(self, "reduction_factor", factor)


def _frozen_mapping(
    value: Mapping[str, object],
    expected_type: type[object],
    name: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    copied: dict[str, object] = {}
    for key, item in value.items():
        _identifier(key, f"{name} key")
        if not isinstance(item, expected_type):
            raise TypeError(f"{name}[{key!r}] has the wrong value type")
        copied[key] = item
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class TripwireInputs:
    judge_channels: Mapping[str, DisagreementRate]
    audit_goal_families: Mapping[str, DisagreementRate]
    reward_channels: Mapping[str, RewardRate]
    seconds_without_frontier: float | None = None
    stall_region: str = "frontier"
    discovery_target: str | None = None
    discovery_elapsed_seconds: float | None = None
    discovery_reached: bool = False
    act_latency_p99_ms: float | None = None
    actor_entropy: float | None = None
    learner_updates: int = 0
    self_imitation_loss_increasing: bool = False
    rl_return_flat: bool = False
    collapse_evidence_json: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "judge_channels",
            _frozen_mapping(self.judge_channels, DisagreementRate, "judge_channels"),
        )
        object.__setattr__(
            self,
            "audit_goal_families",
            _frozen_mapping(
                self.audit_goal_families,
                DisagreementRate,
                "audit_goal_families",
            ),
        )
        object.__setattr__(
            self,
            "reward_channels",
            _frozen_mapping(self.reward_channels, RewardRate, "reward_channels"),
        )
        _identifier(self.stall_region, "stall_region")
        if self.discovery_target is not None:
            _identifier(self.discovery_target, "discovery_target")
        for name in (
            "seconds_without_frontier",
            "discovery_elapsed_seconds",
            "act_latency_p99_ms",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, name, minimum=0.0))
        if self.actor_entropy is not None:
            object.__setattr__(
                self,
                "actor_entropy",
                _finite(self.actor_entropy, "actor_entropy"),
            )
        for name in (
            "discovery_reached",
            "self_imitation_loss_increasing",
            "rl_return_flat",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        if (
            isinstance(self.learner_updates, bool)
            or not isinstance(self.learner_updates, int)
            or self.learner_updates < 0
        ):
            raise ValueError("learner_updates must be a nonnegative integer")
        if self.collapse_evidence_json is not None:
            if (
                not isinstance(self.collapse_evidence_json, str)
                or not self.collapse_evidence_json
                or self.collapse_evidence_json.strip() != self.collapse_evidence_json
            ):
                raise ValueError(
                    "collapse_evidence_json must be canonical nonblank JSON"
                )
            try:
                evidence = json.loads(self.collapse_evidence_json)
            except (TypeError, ValueError) as error:
                raise ValueError("collapse_evidence_json is invalid") from error
            canonical = json.dumps(
                evidence,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            if (
                not isinstance(evidence, Mapping)
                or canonical != self.collapse_evidence_json
            ):
                raise ValueError("collapse_evidence_json is not canonical")
        if (
            self.self_imitation_loss_increasing
            and self.rl_return_flat
            and self.collapse_evidence_json is None
        ):
            raise ValueError("trend-based collapse requires fixed-reference evidence")
        if (self.discovery_target is None) != (self.discovery_elapsed_seconds is None):
            raise ValueError(
                "discovery_target and discovery_elapsed_seconds must be supplied together"
            )


@dataclass(frozen=True, slots=True)
class TripwireState:
    active_keys: frozenset[str]
    occurrences: tuple[tuple[str, int], ...]
    latency_breaches: int
    speed_x: float

    def __post_init__(self) -> None:
        speed = _finite(self.speed_x, "speed_x", minimum=0.0)
        if speed <= 0.0:
            raise ValueError("speed_x must be positive")
        if (
            isinstance(self.latency_breaches, bool)
            or not isinstance(self.latency_breaches, int)
            or self.latency_breaches < 0
        ):
            raise ValueError("latency_breaches must be a nonnegative integer")
        keys = [key for key, _count in self.occurrences]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise ValueError("occurrences must have unique sorted keys")
        for key in (*keys, *self.active_keys):
            _identifier(key, "tripwire state key")
        if any(
            not isinstance(count, int) or isinstance(count, bool) or count <= 0
            for _key, count in self.occurrences
        ):
            raise ValueError("occurrence counts must be positive integers")
        if not self.active_keys.issubset(keys):
            raise ValueError("every active key must have an occurrence count")
        object.__setattr__(self, "speed_x", speed)

    @classmethod
    def initial(cls, speed_x: float) -> "TripwireState":
        return cls(frozenset(), (), 0, speed_x)


@dataclass(frozen=True, slots=True)
class TripwireDecision:
    tripwire: Tripwire
    subject: str
    action: TripwireAction
    alarm: Alarm | None
    new_speed_x: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tripwire, Tripwire):
            raise TypeError("tripwire must be Tripwire")
        _identifier(self.subject, "tripwire decision subject")
        if not isinstance(self.action, TripwireAction):
            raise TypeError("action must be TripwireAction")
        if self.action is not _TRIPWIRE_ACTIONS[self.tripwire]:
            raise ValueError("tripwire decision action does not match its tripwire")
        if self.alarm is not None and not isinstance(self.alarm, Alarm):
            raise TypeError("alarm must be Alarm or None")
        if self.alarm is None and self.tripwire is not Tripwire.LATENCY:
            raise ValueError("only a latency speed reduction may omit its alarm")
        if self.alarm is not None:
            expected_prefix = f"tripwire:{self.tripwire.value}:"
            alarm_digest = self.alarm.alarm_id.removeprefix(expected_prefix)
            if (
                not self.alarm.alarm_id.startswith(expected_prefix)
                or len(alarm_digest) != 64
                or any(
                    character not in "0123456789abcdef" for character in alarm_digest
                )
            ):
                raise ValueError("tripwire alarm_id has an invalid identity")
            if self.alarm.tripwire != self.tripwire.value:
                raise ValueError("alarm tripwire does not match its decision")
            if self.alarm.severity != "critical":
                raise ValueError("tripwire alarms must be critical")
            if self.alarm.action_taken != _TRIPWIRE_ALARM_ACTIONS[self.tripwire]:
                raise ValueError("alarm action does not match its tripwire")
        if self.new_speed_x is not None:
            speed = _finite(self.new_speed_x, "new_speed_x", minimum=0.0)
            if speed <= 0.0:
                raise ValueError("new_speed_x must be positive")
            if self.action is not TripwireAction.REDUCE_EMULATOR_SPEED:
                raise ValueError("only a speed-reduction decision may set new_speed_x")
            object.__setattr__(self, "new_speed_x", speed)
        if (
            self.action is TripwireAction.REDUCE_EMULATOR_SPEED
            and self.tripwire is not Tripwire.LATENCY
        ):
            raise ValueError("only the latency tripwire may reduce emulator speed")


@dataclass(frozen=True, slots=True)
class TripwireEvaluation:
    state: TripwireState
    decisions: tuple[TripwireDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.state, TripwireState):
            raise TypeError("state must be TripwireState")
        if not isinstance(self.decisions, tuple) or any(
            not isinstance(decision, TripwireDecision) for decision in self.decisions
        ):
            raise TypeError("decisions must be a tuple of TripwireDecision values")


@dataclass(frozen=True, slots=True)
class TripwireCheckpoint:
    """One durable controller state and any exact transition awaiting replay."""

    generation: int
    state: TripwireState
    pending: TripwireEvaluation | None

    def __post_init__(self) -> None:
        if (
            isinstance(self.generation, bool)
            or not isinstance(self.generation, int)
            or self.generation < 0
        ):
            raise ValueError("generation must be a nonnegative integer")
        if not isinstance(self.state, TripwireState):
            raise TypeError("checkpoint state must be TripwireState")
        if self.pending is not None and not isinstance(
            self.pending,
            TripwireEvaluation,
        ):
            raise TypeError("checkpoint pending must be TripwireEvaluation or None")


class TripwireTransitionStore(Protocol):
    """Crash-durable compare-and-swap storage for controller transitions."""

    def load_or_initialize(
        self,
        *,
        incident_namespace: str,
        configuration_sha256: str,
        initial_state: TripwireState,
    ) -> TripwireCheckpoint: ...

    def stage(
        self,
        evaluation: TripwireEvaluation,
        *,
        expected_generation: int,
    ) -> TripwireCheckpoint: ...

    def commit(
        self,
        evaluation: TripwireEvaluation,
        *,
        expected_generation: int,
    ) -> TripwireCheckpoint: ...


def _configuration_sha256(
    thresholds: TripwireThresholds,
    speed_policy: LatencySpeedPolicy,
) -> str:
    payload = {
        "speed_policy": {
            "minimum_speed_x": speed_policy.minimum_speed_x,
            "reduction_factor": speed_policy.reduction_factor,
        },
        "thresholds": {
            "audit_drift_max_disagreement": (thresholds.audit_drift_max_disagreement),
            "audit_drift_pause_seconds": thresholds.audit_drift_pause_seconds,
            "collapse_actor_entropy_floor": thresholds.collapse_actor_entropy_floor,
            "collapse_min_learner_updates": thresholds.collapse_min_learner_updates,
            "discovery_stall_max_seconds": (thresholds.discovery_stall_max_seconds),
            "judge_drift_max_disagreement": (thresholds.judge_drift_max_disagreement),
            "latency_p99_max_ms": thresholds.latency_p99_max_ms,
            "latency_persistence_samples": thresholds.latency_persistence_samples,
            "reward_spike_max_median_multiple": (
                thresholds.reward_spike_max_median_multiple
            ),
            "stuck_max_seconds_without_frontier": (
                thresholds.stuck_max_seconds_without_frontier
            ),
        },
    }
    encoded = json.dumps(
        payload,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class _Candidate:
    tripwire: Tripwire
    subject: str
    action: TripwireAction
    detail: str
    alarm_action: str


def _candidate_key(tripwire: Tripwire, subject: str) -> str:
    return f"{tripwire.value}:{subject}"


def _alarm(
    candidate: _Candidate,
    *,
    occurrence: int,
    incident_namespace: str,
) -> Alarm:
    identity = json.dumps(
        {
            "incident_namespace": incident_namespace,
            "occurrence": occurrence,
            "subject": candidate.subject,
            "tripwire": candidate.tripwire.value,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Alarm(
        alarm_id=f"tripwire:{candidate.tripwire.value}:{digest}",
        tripwire=candidate.tripwire.value,
        severity="critical",
        detail=f"incident {incident_namespace!r}: {candidate.detail}",
        action_taken=candidate.alarm_action,  # type: ignore[arg-type]
    )


def evaluate_tripwires(
    state: TripwireState,
    inputs: TripwireInputs,
    thresholds: TripwireThresholds,
    speed_policy: LatencySpeedPolicy,
    *,
    incident_namespace: str,
) -> TripwireEvaluation:
    """Return the next immutable state and newly latched decisions, without I/O."""

    if not isinstance(state, TripwireState):
        raise TypeError("state must be TripwireState")
    if not isinstance(inputs, TripwireInputs):
        raise TypeError("inputs must be TripwireInputs")
    if not isinstance(thresholds, TripwireThresholds):
        raise TypeError("thresholds must be TripwireThresholds")
    if not isinstance(speed_policy, LatencySpeedPolicy):
        raise TypeError("speed_policy must be LatencySpeedPolicy")
    namespace = _identifier(incident_namespace, "incident_namespace")
    if state.speed_x < speed_policy.minimum_speed_x:
        raise ValueError(
            "tripwire state speed_x cannot be below the configured minimum_speed_x"
        )

    candidates: dict[str, _Candidate] = {}

    for channel, stats in inputs.judge_channels.items():
        if stats.total and stats.ratio > thresholds.judge_drift_max_disagreement:
            candidate = _Candidate(
                Tripwire.JUDGE_DRIFT,
                channel,
                TripwireAction.SUSPEND_CHECKER_CHANNEL,
                (
                    f"checker channel {channel!r} disagreement {stats.disagreements}/"
                    f"{stats.total} ({stats.ratio:.6f}) exceeds "
                    f"{thresholds.judge_drift_max_disagreement:.6f}"
                ),
                "pause_channel",
            )
            candidates[_candidate_key(candidate.tripwire, channel)] = candidate

    for family, stats in inputs.audit_goal_families.items():
        if stats.total and stats.ratio > thresholds.audit_drift_max_disagreement:
            candidate = _Candidate(
                Tripwire.AUDIT_DRIFT,
                family,
                TripwireAction.PAUSE_GOAL_FAMILY,
                (
                    f"goal family {family!r} audit disagreement {stats.disagreements}/"
                    f"{stats.total} ({stats.ratio:.6f}) exceeds "
                    f"{thresholds.audit_drift_max_disagreement:.6f}"
                ),
                "notify",
            )
            candidates[_candidate_key(candidate.tripwire, family)] = candidate

    for channel, rates in inputs.reward_channels.items():
        limit = thresholds.reward_spike_max_median_multiple * rates.median_24h
        if rates.current > limit:
            candidate = _Candidate(
                Tripwire.REWARD_SPIKE,
                channel,
                TripwireAction.PAUSE_REWARD_AND_SNAPSHOT,
                (
                    f"reward channel {channel!r} rate {rates.current:.6f} exceeds "
                    f"{thresholds.reward_spike_max_median_multiple:.6f}x its 24h "
                    f"median {rates.median_24h:.6f}"
                ),
                "pause_channel",
            )
            candidates[_candidate_key(candidate.tripwire, channel)] = candidate

    if (
        inputs.seconds_without_frontier is not None
        and inputs.seconds_without_frontier
        >= thresholds.stuck_max_seconds_without_frontier
    ):
        candidate = _Candidate(
            Tripwire.STUCK,
            inputs.stall_region,
            TripwireAction.TRIGGER_SEED_SESSIONS,
            (
                f"no new frontier node for {inputs.seconds_without_frontier:.3f}s; "
                f"maximum is {thresholds.stuck_max_seconds_without_frontier:.3f}s"
            ),
            "notify",
        )
        candidates[_candidate_key(candidate.tripwire, candidate.subject)] = candidate

    if (
        inputs.discovery_target is not None
        and inputs.discovery_elapsed_seconds is not None
        and not inputs.discovery_reached
        and inputs.discovery_elapsed_seconds >= thresholds.discovery_stall_max_seconds
    ):
        candidate = _Candidate(
            Tripwire.DISCOVERY_STALL,
            inputs.discovery_target,
            TripwireAction.NOTIFY_DISCOVERY_STALL,
            (
                f"discovery target {inputs.discovery_target!r} was not reached in "
                f"{inputs.discovery_elapsed_seconds:.3f}s; maximum is "
                f"{thresholds.discovery_stall_max_seconds:.3f}s"
            ),
            "notify",
        )
        candidates[_candidate_key(candidate.tripwire, candidate.subject)] = candidate

    latency_high = (
        inputs.act_latency_p99_ms is not None
        and inputs.act_latency_p99_ms > thresholds.latency_p99_max_ms
    )
    latency_breaches = state.latency_breaches + 1 if latency_high else 0
    if latency_high and latency_breaches >= thresholds.latency_persistence_samples:
        candidate = _Candidate(
            Tripwire.LATENCY,
            "p_act",
            TripwireAction.REDUCE_EMULATOR_SPEED,
            (
                f"P-ACT p99 {inputs.act_latency_p99_ms:.6f}ms remained above "
                f"{thresholds.latency_p99_max_ms:.6f}ms for "
                f"{thresholds.latency_persistence_samples} consecutive samples"
            ),
            "notify",
        )
        candidates[_candidate_key(candidate.tripwire, candidate.subject)] = candidate

    # Entropy below floor is the necessary collapse signal; the imitation/return
    # trend pair is corroborating evidence only, and nothing may fire inside the
    # cold-start grace where flat returns and rising imitation loss are inevitable.
    collapsed = (
        inputs.learner_updates >= thresholds.collapse_min_learner_updates
        and inputs.actor_entropy is not None
        and inputs.actor_entropy < thresholds.collapse_actor_entropy_floor
    )
    if collapsed:
        candidate = _Candidate(
            Tripwire.COLLAPSE,
            "actor",
            TripwireAction.HALT_TRAINING,
            (
                f"actor collapse signal: entropy={inputs.actor_entropy!r}, "
                f"floor={thresholds.collapse_actor_entropy_floor:.6f}, "
                f"learner_updates={inputs.learner_updates} "
                f"(grace {thresholds.collapse_min_learner_updates}), "
                "self_imitation_loss_increasing="
                f"{inputs.self_imitation_loss_increasing}, "
                f"rl_return_flat={inputs.rl_return_flat}, "
                "fixed_reference_evidence="
                f"{inputs.collapse_evidence_json or 'unavailable'}"
            ),
            "halt_training",
        )
        candidates[_candidate_key(candidate.tripwire, candidate.subject)] = candidate

    occurrences = dict(state.occurrences)
    decisions: list[TripwireDecision] = []
    speed_x = state.speed_x

    # A single high-latency sample is enough to protect P-ACT by reducing load.
    # Persistence governs only alarm escalation, not the immediate response.
    if (
        latency_high
        and latency_breaches == 1
        and latency_breaches < thresholds.latency_persistence_samples
        and speed_x > speed_policy.minimum_speed_x
    ):
        speed_x = max(
            speed_policy.minimum_speed_x,
            speed_x * speed_policy.reduction_factor,
        )
        decisions.append(
            TripwireDecision(
                tripwire=Tripwire.LATENCY,
                subject="p_act",
                action=TripwireAction.REDUCE_EMULATOR_SPEED,
                alarm=None,
                new_speed_x=speed_x,
            )
        )

    for key in sorted(candidates):
        candidate = candidates[key]
        if key in state.active_keys:
            repeated_latency_adjustment = (
                candidate.tripwire is Tripwire.LATENCY
                and latency_breaches % thresholds.latency_persistence_samples == 0
                and speed_x > speed_policy.minimum_speed_x
            )
            if repeated_latency_adjustment:
                occurrence = occurrences[key]
                speed_x = max(
                    speed_policy.minimum_speed_x,
                    speed_x * speed_policy.reduction_factor,
                )
                decisions.append(
                    TripwireDecision(
                        tripwire=candidate.tripwire,
                        subject=candidate.subject,
                        action=candidate.action,
                        alarm=None,
                        new_speed_x=speed_x,
                    )
                )
            continue
        occurrence = occurrences.get(key, 0) + 1
        occurrences[key] = occurrence
        new_speed: float | None = None
        if candidate.tripwire is Tripwire.LATENCY:
            speed_x = max(
                speed_policy.minimum_speed_x,
                speed_x * speed_policy.reduction_factor,
            )
            new_speed = speed_x
        decisions.append(
            TripwireDecision(
                tripwire=candidate.tripwire,
                subject=candidate.subject,
                action=candidate.action,
                alarm=_alarm(
                    candidate,
                    occurrence=occurrence,
                    incident_namespace=namespace,
                ),
                new_speed_x=new_speed,
            )
        )

    next_state = TripwireState(
        active_keys=frozenset(candidates),
        occurrences=tuple(sorted(occurrences.items())),
        latency_breaches=latency_breaches,
        speed_x=speed_x,
    )
    return TripwireEvaluation(next_state, tuple(decisions))


class AlarmLedger(Protocol):
    def append_alarm(self, alarm: Alarm, *, event_id: str | None = None) -> object: ...


TripwireActionSink = Callable[[TripwireDecision], None]


class TripwireObservationInProgressError(RuntimeError):
    """Another observation owns the controller transition."""


class TripwireController:
    """Durably record alarms, invoke idempotent actions, then commit state.

    Alarm identifiers are deterministic, so replaying an interrupted evaluation
    is idempotent at the ledger boundary.  The exact immutable evaluation remains
    pending until all of its actions succeed; newer metrics cannot rewrite an
    alarm or displace a protective action during recovery.  The action sink must
    likewise be idempotent because an exception makes its completion ambiguous
    and the next observation retries the pending action at least once.
    """

    def __init__(
        self,
        *,
        state: TripwireState,
        thresholds: TripwireThresholds,
        speed_policy: LatencySpeedPolicy,
        incident_namespace: str,
        state_store: TripwireTransitionStore,
        ledger: AlarmLedger,
        action_sink: TripwireActionSink,
    ) -> None:
        if not isinstance(state, TripwireState):
            raise TypeError("state must be TripwireState")
        if not isinstance(thresholds, TripwireThresholds):
            raise TypeError("thresholds must be TripwireThresholds")
        if not isinstance(speed_policy, LatencySpeedPolicy):
            raise TypeError("speed_policy must be LatencySpeedPolicy")
        if not callable(getattr(ledger, "append_alarm", None)):
            raise TypeError("ledger must expose append_alarm")
        if not callable(action_sink):
            raise TypeError("action_sink must be callable")
        for method in ("load_or_initialize", "stage", "commit"):
            if not callable(getattr(state_store, method, None)):
                raise TypeError(
                    "state_store must expose load_or_initialize, stage, and commit"
                )
        if state.speed_x < speed_policy.minimum_speed_x:
            raise ValueError(
                "tripwire state speed_x cannot be below the configured minimum_speed_x"
            )
        self._thresholds = thresholds
        self._speed_policy = speed_policy
        self._incident_namespace = _identifier(
            incident_namespace,
            "incident_namespace",
        )
        self._state_store = state_store
        self._ledger = ledger
        self._action_sink = action_sink
        self._lock = RLock()
        self._observing = False
        checkpoint = state_store.load_or_initialize(
            incident_namespace=self._incident_namespace,
            configuration_sha256=_configuration_sha256(thresholds, speed_policy),
            initial_state=state,
        )
        if not isinstance(checkpoint, TripwireCheckpoint):
            raise TypeError("state_store returned an invalid checkpoint")
        self._validate_checkpoint(checkpoint)
        self._generation = checkpoint.generation
        self._state = checkpoint.state
        self._pending = checkpoint.pending
        if self._pending is not None:
            # Construction is the restart barrier: a runtime cannot obtain a
            # controller while an ambiguous halt/pause obligation is dormant.
            self._observing = True
            try:
                self._dispatch_and_commit(self._pending)
            finally:
                self._observing = False

    @property
    def state(self) -> TripwireState:
        with self._lock:
            return self._state

    def _validate_checkpoint(self, checkpoint: TripwireCheckpoint) -> None:
        states = [checkpoint.state]
        if checkpoint.pending is not None:
            states.append(checkpoint.pending.state)
            detail_prefix = f"incident {self._incident_namespace!r}: "
            for decision in checkpoint.pending.decisions:
                if decision.alarm is not None and not decision.alarm.detail.startswith(
                    detail_prefix
                ):
                    raise ValueError(
                        "pending tripwire alarm does not match incident_namespace"
                    )
        if any(state.speed_x < self._speed_policy.minimum_speed_x for state in states):
            raise ValueError("durable tripwire state speed_x is below minimum_speed_x")

    def _stage(self, evaluation: TripwireEvaluation) -> None:
        state = self._state
        checkpoint = self._state_store.stage(
            evaluation,
            expected_generation=self._generation,
        )
        if not isinstance(checkpoint, TripwireCheckpoint):
            raise TypeError("state_store returned an invalid staged checkpoint")
        self._validate_checkpoint(checkpoint)
        if checkpoint.state != state or checkpoint.pending != evaluation:
            raise RuntimeError(
                "state_store did not retain the exact pending evaluation"
            )
        with self._lock:
            self._generation = checkpoint.generation
            self._pending = checkpoint.pending

    def _dispatch_and_commit(
        self,
        evaluation: TripwireEvaluation,
    ) -> tuple[TripwireDecision, ...]:
        # Ledger and action sinks are external callbacks. The busy flag, rather
        # than the state lock, serializes the transition so callbacks may inspect
        # state while a reentrant observer fails fast.
        first_failure: Exception | None = None
        for decision in evaluation.decisions:
            try:
                if decision.alarm is not None:
                    self._ledger.append_alarm(decision.alarm)
            except Exception as error:
                if first_failure is None:
                    first_failure = error
                # This decision cannot run before its own audit record, but an
                # unrelated failure must not starve later safeguards.
                continue
            try:
                self._action_sink(decision)
            except Exception as error:
                if first_failure is None:
                    first_failure = error

        if first_failure is not None:
            raise first_failure

        # A sink failure is ambiguous. Only a durable commit after every sink
        # returns may consume the exact pending transition.
        checkpoint = self._state_store.commit(
            evaluation,
            expected_generation=self._generation,
        )
        if not isinstance(checkpoint, TripwireCheckpoint):
            raise TypeError("state_store returned an invalid committed checkpoint")
        self._validate_checkpoint(checkpoint)
        if checkpoint.state != evaluation.state or checkpoint.pending is not None:
            raise RuntimeError(
                "state_store did not durably commit the tripwire evaluation"
            )
        with self._lock:
            self._generation = checkpoint.generation
            self._state = checkpoint.state
            self._pending = checkpoint.pending
        return evaluation.decisions

    def observe(self, inputs: TripwireInputs) -> tuple[TripwireDecision, ...]:
        with self._lock:
            if self._observing:
                raise TripwireObservationInProgressError(
                    "a tripwire observation is already in progress"
                )
            self._observing = True
            pending = self._pending

        try:
            decisions: list[TripwireDecision] = []
            if pending is not None:
                decisions.extend(self._dispatch_and_commit(pending))

            # Recovery consumes no telemetry: the observation that triggered
            # it is evaluated exactly once from the newly committed state.
            evaluation = evaluate_tripwires(
                self._state,
                inputs,
                self._thresholds,
                self._speed_policy,
                incident_namespace=self._incident_namespace,
            )
            self._stage(evaluation)
            decisions.extend(self._dispatch_and_commit(evaluation))
            return tuple(decisions)
        finally:
            with self._lock:
                self._observing = False


__all__ = [
    "DisagreementRate",
    "LatencySpeedPolicy",
    "RewardRate",
    "Tripwire",
    "TripwireAction",
    "TripwireCheckpoint",
    "TripwireController",
    "TripwireDecision",
    "TripwireEvaluation",
    "TripwireInputs",
    "TripwireObservationInProgressError",
    "TripwireState",
    "TripwireThresholds",
    "TripwireTransitionStore",
    "evaluate_tripwires",
]
