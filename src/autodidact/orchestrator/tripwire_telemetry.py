"""Bounded, evidence-derived telemetry for the runtime tripwire controller.

The tripwire evaluator deliberately accepts already-aggregated values.  This
module is the production bridge from append-only runtime evidence and live
learner observations to those values.  Missing evidence remains missing:
there are no fabricated zero disagreement rates, zero reward rates, or safe
latency values.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
import sqlite3
from statistics import median
from threading import RLock
from types import MappingProxyType

from autodidact.contracts import GoalSpec, Verdict
from autodidact.memory import Ledger
from autodidact.selfplay import FrontierArchive

from .durable_day_cycle import DiscoveryStallClock
from .p_learn import PLearnMetrics
from .tripwires import DisagreementRate, RewardRate, TripwireInputs


class TripwireTelemetryError(RuntimeError):
    """Live evidence was inconsistent and cannot safely drive tripwires."""


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


def _nonnegative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return selected


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _ledger_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as error:
        raise TripwireTelemetryError("ledger timestamp is invalid") from error
    return _utc(parsed, "ledger timestamp")


@dataclass(frozen=True, slots=True)
class TripwireTelemetryPolicy:
    """Capacity, time horizon, and trend semantics for live aggregation."""

    comparison_window_seconds: float = 24.0 * 60.0 * 60.0
    reward_window_seconds: float = 24.0 * 60.0 * 60.0
    max_history_samples: int = 16_384
    max_pending_verdict_attempts: int = 4096
    max_goal_records: int = 4096
    reward_min_baseline_samples: int = 8
    collapse_window_samples: int = 8
    collapse_min_samples: int = 6
    self_imitation_rise_relative: float = 0.01
    self_imitation_rise_absolute: float = 1e-8
    rl_return_flat_relative: float = 0.01
    rl_return_flat_absolute: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("comparison_window_seconds", "reward_window_seconds"):
            object.__setattr__(
                self,
                name,
                _positive_float(getattr(self, name), name),
            )
        for name in (
            "max_history_samples",
            "max_pending_verdict_attempts",
            "max_goal_records",
            "reward_min_baseline_samples",
            "collapse_window_samples",
            "collapse_min_samples",
        ):
            object.__setattr__(self, name, _positive_int(getattr(self, name), name))
        if self.reward_min_baseline_samples >= self.max_history_samples:
            raise ValueError(
                "reward_min_baseline_samples must be below max_history_samples"
            )
        if self.collapse_min_samples > self.collapse_window_samples:
            raise ValueError(
                "collapse_min_samples cannot exceed collapse_window_samples"
            )
        if self.collapse_window_samples > self.max_history_samples:
            raise ValueError(
                "collapse_window_samples cannot exceed max_history_samples"
            )
        for name in (
            "self_imitation_rise_relative",
            "self_imitation_rise_absolute",
            "rl_return_flat_relative",
            "rl_return_flat_absolute",
        ):
            object.__setattr__(
                self,
                name,
                _nonnegative_float(getattr(self, name), name),
            )


@dataclass(frozen=True, slots=True)
class TripwireTelemetryMetrics:
    """Operational diagnostics showing which tripwire signals have evidence."""

    ledger_sequence: int
    frontier_entries: int
    latest_frontier_at_utc: datetime | None
    learner_history_samples: int
    reward_history_samples: int
    judge_window_samples: int
    audit_window_samples: int
    pending_verdict_attempts: int
    evicted_unpaired_attempts: int
    collapse_pair_samples: int
    collapse_trend_ready: bool
    available_signals: frozenset[str]
    checker_channels: frozenset[str]
    goal_families: frozenset[str]
    reward_channels: frozenset[str]


@dataclass(frozen=True, slots=True)
class TripwireTelemetrySnapshot:
    """One atomic controller input plus evidence-availability diagnostics."""

    inputs: TripwireInputs
    metrics: TripwireTelemetryMetrics


@dataclass(frozen=True, slots=True)
class _TimedScalar:
    observed_at: datetime
    value: float


@dataclass(frozen=True, slots=True)
class _TimedComparison:
    observed_at: datetime
    subject: str
    disagreed: bool


@dataclass(frozen=True, slots=True)
class _LearnerSample:
    observed_at: datetime
    update_count: int
    actor_entropy: float | None
    actor_return: float | None
    self_imitation_loss: float | None


@dataclass(slots=True)
class _VerdictAttempt:
    verdicts: dict[str, tuple[Verdict, datetime]] = field(default_factory=dict)
    judge_emitted: bool = False
    audit_emitted: bool = False


GoalFamilyResolver = Callable[[GoalSpec], str]
LearnerMetricsProvider = Callable[[], PLearnMetrics]
DiscoveryProvider = Callable[[], DiscoveryStallClock]
LatencyProvider = Callable[[], float | None]


class RollingTripwireTelemetry:
    """Aggregate only observed live evidence into bounded tripwire inputs.

    ``snapshot`` is safe to call from the tripwire worker.  It incrementally
    consumes the verified ledger, reads the archive's durable creation time,
    samples P-LEARN, and reads the durable discovery clock.  The returned
    subject names are the exact identifiers an action sink should route:
    checker id, resolved goal family, registered reward channel, and latest
    frontier node respectively.
    """

    def __init__(
        self,
        *,
        ledger: Ledger,
        archive: FrontierArchive,
        learner_metrics: LearnerMetricsProvider,
        discovery: DiscoveryProvider,
        act_latency_p99_ms: LatencyProvider,
        intrinsic_reward_channel: str,
        initial_stall_region: str,
        run_started_at: datetime,
        goal_family: GoalFamilyResolver | None = None,
        policy: TripwireTelemetryPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be FrontierArchive")
        for callback, name in (
            (learner_metrics, "learner_metrics"),
            (discovery, "discovery"),
            (act_latency_p99_ms, "act_latency_p99_ms"),
        ):
            if not callable(callback):
                raise TypeError(f"{name} must be callable")
        if goal_family is not None and not callable(goal_family):
            raise TypeError("goal_family must be callable or None")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")
        selected_policy = policy or TripwireTelemetryPolicy()
        if not isinstance(selected_policy, TripwireTelemetryPolicy):
            raise TypeError("policy must be TripwireTelemetryPolicy or None")

        self.ledger = ledger
        self.archive = archive
        self.learner_metrics = learner_metrics
        self.discovery = discovery
        self.act_latency_p99_ms = act_latency_p99_ms
        self.intrinsic_reward_channel = _identifier(
            intrinsic_reward_channel,
            "intrinsic_reward_channel",
        )
        self.initial_stall_region = _identifier(
            initial_stall_region,
            "initial_stall_region",
        )
        self.run_started_at = _utc(run_started_at, "run_started_at")
        self.goal_family = goal_family or (lambda goal: goal.context.place_node)
        self.policy = selected_policy
        self.clock = clock or (lambda: datetime.now(timezone.utc))

        capacity = selected_policy.max_history_samples
        self._lock = RLock()
        self._last_now: datetime | None = None
        self._ledger_sequence = 0
        self._goals: OrderedDict[str, GoalSpec] = OrderedDict()
        self._attempts: OrderedDict[tuple[str, str], _VerdictAttempt] = OrderedDict()
        self._completed_attempts: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._evicted_unpaired_attempts = 0
        self._judge: deque[_TimedComparison] = deque(maxlen=capacity)
        self._audit: deque[_TimedComparison] = deque(maxlen=capacity)
        self._learner: deque[_LearnerSample] = deque(maxlen=capacity)
        self._reward: deque[_TimedScalar] = deque(maxlen=capacity)
        self._last_learner_update = 0
        self._last_learner_signature: tuple[object, ...] | None = None

    def observe_learner(
        self,
        metrics: PLearnMetrics,
        *,
        observed_at: datetime | None = None,
    ) -> bool:
        """Record one P-LEARN optimizer boundary, deduplicated by update id."""

        if not isinstance(metrics, PLearnMetrics):
            raise TypeError("metrics must be PLearnMetrics")
        at = self._now(observed_at)
        with self._lock:
            return self._observe_learner_locked(metrics, at)

    def snapshot(self, *, now: datetime | None = None) -> TripwireTelemetrySnapshot:
        """Return one atomic, evidence-derived input for ``TripwireController``."""

        current = self._now(now)
        with self._lock:
            self._refresh_ledger_locked()
            metrics = self.learner_metrics()
            if not isinstance(metrics, PLearnMetrics):
                raise TypeError("learner_metrics must return PLearnMetrics")
            self._observe_learner_locked(metrics, current)
            frontier_count, frontier_at, stall_region = self._frontier_locked()
            self._prune_locked(current)

            judge = self._comparison_rates(self._judge)
            audit = self._comparison_rates(self._audit)
            rewards = self._reward_rates()
            trend_samples = self._collapse_samples()
            trend_ready = len(trend_samples) >= self.policy.collapse_min_samples
            imitation_increasing = False
            return_flat = False
            if trend_ready:
                imitation_increasing, return_flat = self._collapse_signals(
                    trend_samples
                )

            entropy = self._latest_entropy()
            latency = self.act_latency_p99_ms()
            if latency is not None:
                latency = _nonnegative_float(latency, "act_latency_p99_ms")
            discovery = self.discovery()
            if not isinstance(discovery, DiscoveryStallClock):
                raise TypeError("discovery must return DiscoveryStallClock")
            target, elapsed, reached = self._discovery_fields(discovery, current)
            seconds_without_frontier = max(
                0.0,
                (current - (frontier_at or self.run_started_at)).total_seconds(),
            )

            inputs = TripwireInputs(
                judge_channels=judge,
                audit_goal_families=audit,
                reward_channels=rewards,
                seconds_without_frontier=seconds_without_frontier,
                stall_region=stall_region,
                discovery_target=target,
                discovery_elapsed_seconds=elapsed,
                discovery_reached=reached,
                act_latency_p99_ms=latency,
                actor_entropy=entropy,
                self_imitation_loss_increasing=imitation_increasing,
                rl_return_flat=return_flat,
            )
            available: set[str] = {"frontier"}
            if judge:
                available.add("judge_drift")
            if audit:
                available.add("audit_drift")
            if rewards:
                available.add("reward_spike")
            if target is not None or reached:
                available.add("discovery_stall")
            if latency is not None:
                available.add("latency")
            if entropy is not None:
                available.add("actor_entropy")
            if trend_ready:
                available.add("collapse_trend")
            diagnostics = TripwireTelemetryMetrics(
                ledger_sequence=self._ledger_sequence,
                frontier_entries=frontier_count,
                latest_frontier_at_utc=frontier_at,
                learner_history_samples=len(self._learner),
                reward_history_samples=len(self._reward),
                judge_window_samples=len(self._judge),
                audit_window_samples=len(self._audit),
                pending_verdict_attempts=len(self._attempts),
                evicted_unpaired_attempts=self._evicted_unpaired_attempts,
                collapse_pair_samples=len(trend_samples),
                collapse_trend_ready=trend_ready,
                available_signals=frozenset(available),
                checker_channels=frozenset(judge),
                goal_families=frozenset(audit),
                reward_channels=frozenset(rewards),
            )
            return TripwireTelemetrySnapshot(inputs, diagnostics)

    def _now(self, selected: datetime | None) -> datetime:
        current = _utc(self.clock() if selected is None else selected, "telemetry time")
        with self._lock:
            if self._last_now is not None and current < self._last_now:
                raise TripwireTelemetryError("telemetry wall clock regressed")
            self._last_now = current
        return current

    def _observe_learner_locked(self, metrics: PLearnMetrics, at: datetime) -> bool:
        update = metrics.update_count
        if isinstance(update, bool) or not isinstance(update, int) or update < 0:
            raise TripwireTelemetryError(
                "P-LEARN update_count must be a nonnegative integer"
            )
        values = {
            "actor_entropy": metrics.actor_entropy,
            "actor_mean_return": metrics.actor_mean_return,
            "actor_imitation": metrics.actor_imitation,
            "intrinsic_issued_mean": metrics.intrinsic_issued_mean,
        }
        normalized: dict[str, float | None] = {}
        for name, value in values.items():
            if value is None:
                normalized[name] = None
                continue
            if name == "intrinsic_issued_mean":
                normalized[name] = _nonnegative_float(value, name)
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TripwireTelemetryError(f"P-LEARN {name} is not numeric")
                selected = float(value)
                if not math.isfinite(selected):
                    raise TripwireTelemetryError(f"P-LEARN {name} is not finite")
                normalized[name] = selected
        signature: tuple[object, ...] = (
            update,
            normalized["actor_entropy"],
            normalized["actor_mean_return"],
            normalized["actor_imitation"],
            normalized["intrinsic_issued_mean"],
        )
        if update < self._last_learner_update:
            raise TripwireTelemetryError("P-LEARN update_count regressed")
        if update == self._last_learner_update:
            if (
                self._last_learner_signature is not None
                and signature != self._last_learner_signature
            ):
                raise TripwireTelemetryError(
                    "P-LEARN metrics changed without an optimizer update"
                )
            self._last_learner_signature = signature
            return False
        self._last_learner_update = update
        self._last_learner_signature = signature
        self._learner.append(
            _LearnerSample(
                observed_at=at,
                update_count=update,
                actor_entropy=normalized["actor_entropy"],
                actor_return=normalized["actor_mean_return"],
                self_imitation_loss=normalized["actor_imitation"],
            )
        )
        issued = normalized["intrinsic_issued_mean"]
        if issued is not None:
            self._reward.append(_TimedScalar(at, issued))
        return True

    def _refresh_ledger_locked(self) -> None:
        verification = self.ledger.verify_integrity()
        if verification.record_count < self._ledger_sequence:
            raise TripwireTelemetryError("ledger record count regressed")
        records = self.ledger.records(after_sequence=self._ledger_sequence)
        expected = self._ledger_sequence + 1
        for record in records:
            if record.sequence != expected:
                raise TripwireTelemetryError("ledger incremental sequence has a gap")
            if isinstance(record.payload, GoalSpec):
                self._remember_goal(record.payload)
            elif isinstance(record.payload, Verdict):
                self._remember_verdict(record.payload, _ledger_time(record.recorded_at))
            self._ledger_sequence = record.sequence
            expected += 1

    def _remember_goal(self, goal: GoalSpec) -> None:
        existing = self._goals.get(goal.goal_id)
        if existing is not None and existing != goal:
            raise TripwireTelemetryError("goal identity changed in the ledger")
        self._goals[goal.goal_id] = goal
        self._goals.move_to_end(goal.goal_id)
        while len(self._goals) > self.policy.max_goal_records:
            self._goals.popitem(last=False)
        for key, attempt in tuple(self._attempts.items()):
            if key[0] == goal.goal_id:
                self._emit_comparisons(key, attempt)

    def _remember_verdict(self, verdict: Verdict, recorded_at: datetime) -> None:
        key = (verdict.goal_id, verdict.episode_id)
        if key in self._completed_attempts:
            return
        attempt = self._attempts.setdefault(key, _VerdictAttempt())
        self._attempts.move_to_end(key)
        existing = attempt.verdicts.get(verdict.source)
        if existing is not None:
            if existing[0].result != verdict.result:
                raise TripwireTelemetryError(
                    "one goal attempt has conflicting verdicts from the same source"
                )
            return
        attempt.verdicts[verdict.source] = (verdict, recorded_at)
        self._emit_comparisons(key, attempt)
        while len(self._attempts) > self.policy.max_pending_verdict_attempts:
            _evicted_key, evicted = self._attempts.popitem(last=False)
            if not (evicted.judge_emitted and evicted.audit_emitted):
                self._evicted_unpaired_attempts += 1

    def _emit_comparisons(
        self,
        key: tuple[str, str],
        attempt: _VerdictAttempt,
    ) -> None:
        goal = self._goals.get(key[0])
        if goal is None:
            return
        checker = attempt.verdicts.get("checker")
        vlm = attempt.verdicts.get("vlm")
        auditor = attempt.verdicts.get("auditor")
        if checker is not None and vlm is not None and not attempt.judge_emitted:
            self._judge.append(
                _TimedComparison(
                    max(checker[1], vlm[1]),
                    goal.predicate.checker_id,
                    checker[0].result != vlm[0].result,
                )
            )
            attempt.judge_emitted = True
        if vlm is not None and auditor is not None and not attempt.audit_emitted:
            family = _identifier(self.goal_family(goal), "resolved goal family")
            self._audit.append(
                _TimedComparison(
                    max(vlm[1], auditor[1]),
                    family,
                    vlm[0].result != auditor[0].result,
                )
            )
            attempt.audit_emitted = True
        if attempt.judge_emitted and attempt.audit_emitted:
            self._attempts.pop(key, None)
            self._completed_attempts[key] = None
            self._completed_attempts.move_to_end(key)
            while (
                len(self._completed_attempts) > self.policy.max_pending_verdict_attempts
            ):
                self._completed_attempts.popitem(last=False)

    def _frontier_locked(self) -> tuple[int, datetime | None, str]:
        self.archive.verify_integrity()
        entries = self.archive.entries()
        if not entries:
            return 0, None, self.initial_stall_region
        latest = entries[-1]
        try:
            with sqlite3.connect(
                self.archive.database_path,
                timeout=30.0,
                isolation_level=None,
            ) as connection:
                row = connection.execute(
                    "SELECT created_at FROM frontier_entries WHERE entry_id = ?",
                    (latest.entry_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise TripwireTelemetryError(
                "failed to read durable frontier creation time"
            ) from error
        if row is None:
            raise TripwireTelemetryError("latest public frontier entry disappeared")
        try:
            created_at = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00"))
        except ValueError as error:
            raise TripwireTelemetryError(
                "frontier creation timestamp is invalid"
            ) from error
        return (
            len(entries),
            _utc(created_at, "frontier creation timestamp"),
            latest.place_node.node_id,
        )

    def _prune_locked(self, now: datetime) -> None:
        comparison_cutoff = now - timedelta(
            seconds=self.policy.comparison_window_seconds
        )
        reward_cutoff = now - timedelta(seconds=self.policy.reward_window_seconds)
        while self._judge and self._judge[0].observed_at < comparison_cutoff:
            self._judge.popleft()
        while self._audit and self._audit[0].observed_at < comparison_cutoff:
            self._audit.popleft()
        while self._reward and self._reward[0].observed_at < reward_cutoff:
            self._reward.popleft()
        while self._learner and self._learner[0].observed_at < reward_cutoff:
            self._learner.popleft()

    @staticmethod
    def _comparison_rates(
        observations: deque[_TimedComparison],
    ) -> Mapping[str, DisagreementRate]:
        totals: dict[str, list[int]] = {}
        for observation in observations:
            counts = totals.setdefault(observation.subject, [0, 0])
            counts[0] += 1
            counts[1] += int(observation.disagreed)
        return MappingProxyType(
            {
                subject: DisagreementRate(total, disagreements)
                for subject, (total, disagreements) in sorted(totals.items())
            }
        )

    def _reward_rates(self) -> Mapping[str, RewardRate]:
        minimum = self.policy.reward_min_baseline_samples
        if len(self._reward) <= minimum:
            return MappingProxyType({})
        baseline = tuple(item.value for item in self._reward)[:-1]
        if len(baseline) < minimum:
            return MappingProxyType({})
        current = self._reward[-1].value
        return MappingProxyType(
            {
                self.intrinsic_reward_channel: RewardRate(
                    current=current,
                    median_24h=float(median(baseline)),
                )
            }
        )

    def _collapse_samples(self) -> tuple[_LearnerSample, ...]:
        paired = tuple(
            sample
            for sample in self._learner
            if sample.self_imitation_loss is not None
            and sample.actor_return is not None
        )
        return paired[-self.policy.collapse_window_samples :]

    def _collapse_signals(
        self,
        samples: tuple[_LearnerSample, ...],
    ) -> tuple[bool, bool]:
        midpoint = len(samples) // 2
        if midpoint == 0:
            return False, False
        early = samples[:midpoint]
        late = samples[midpoint:]
        early_loss = float(
            median(sample.self_imitation_loss for sample in early)  # type: ignore[arg-type]
        )
        late_loss = float(
            median(sample.self_imitation_loss for sample in late)  # type: ignore[arg-type]
        )
        loss_tolerance = max(
            self.policy.self_imitation_rise_absolute,
            self.policy.self_imitation_rise_relative * abs(early_loss),
        )
        increasing = late_loss > early_loss + loss_tolerance

        early_return = float(
            median(sample.actor_return for sample in early)  # type: ignore[arg-type]
        )
        late_return = float(
            median(sample.actor_return for sample in late)  # type: ignore[arg-type]
        )
        return_tolerance = max(
            self.policy.rl_return_flat_absolute,
            self.policy.rl_return_flat_relative
            * max(abs(early_return), abs(late_return)),
        )
        flat = abs(late_return - early_return) <= return_tolerance
        return increasing, flat

    def _latest_entropy(self) -> float | None:
        return next(
            (
                sample.actor_entropy
                for sample in reversed(self._learner)
                if sample.actor_entropy is not None
            ),
            None,
        )

    @staticmethod
    def _discovery_fields(
        discovery: DiscoveryStallClock,
        now: datetime,
    ) -> tuple[str | None, float | None, bool]:
        if discovery.reached_at_utc is not None:
            return None, None, True
        if not discovery.armed:
            return None, None, False
        if discovery.milestone is None:
            raise TripwireTelemetryError(
                "armed discovery clock has no milestone identity"
            )
        elapsed = discovery.elapsed_seconds(now)
        if elapsed is None:
            raise TripwireTelemetryError("armed discovery clock has no elapsed time")
        return discovery.milestone, elapsed, False


__all__ = [
    "RollingTripwireTelemetry",
    "TripwireTelemetryError",
    "TripwireTelemetryMetrics",
    "TripwireTelemetryPolicy",
    "TripwireTelemetrySnapshot",
]
