"""Bounded integration-smoke harness for the AUTODIDACT process graph."""

from __future__ import annotations

import argparse
import importlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

REQUIRED_FLOW_COUNTERS = (
    "observations",
    "actions",
    "replay_steps",
    "learner_updates",
    "ledger_events",
)


class SmokeProbe(Protocol):
    """Lifecycle and counters exposed by the WP-12 integrated system."""

    def start(self) -> None: ...

    def snapshot(self) -> Mapping[str, int]: ...

    def stop(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SmokeReport:
    elapsed_seconds: float
    samples: int
    deltas: tuple[tuple[str, int], ...]

    @property
    def delta_by_counter(self) -> dict[str, int]:
        return dict(self.deltas)


class SmokeFailure(RuntimeError):
    """The integration graph failed to demonstrate valid forward flow."""


def _validated_snapshot(
    raw: Mapping[str, int], required_counters: Sequence[str]
) -> dict[str, int]:
    missing = set(required_counters) - set(raw)
    if missing:
        raise SmokeFailure(f"smoke snapshot is missing counters: {sorted(missing)}")
    result: dict[str, int] = {}
    for name in required_counters:
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SmokeFailure(f"smoke counter {name!r} must be a nonnegative integer")
        result[name] = value
    return result


def run_smoke(
    probe: SmokeProbe,
    *,
    duration_seconds: float,
    sample_interval_seconds: float = 1.0,
    required_counters: Sequence[str] = REQUIRED_FLOW_COUNTERS,
    clock: Callable[[], float] = time.monotonic,
    wait: Callable[[float], None] = time.sleep,
) -> SmokeReport:
    """Run a probe for a bounded interval and require monotonic forward flow."""

    if (
        not math.isfinite(duration_seconds)
        or duration_seconds <= 0
        or not math.isfinite(sample_interval_seconds)
        or sample_interval_seconds <= 0
    ):
        raise ValueError(
            "smoke duration and sample interval must be finite and positive"
        )
    if not required_counters or len(required_counters) != len(set(required_counters)):
        raise ValueError("required counters must be nonempty and unique")

    snapshots: list[dict[str, int]] = []
    max_samples = math.ceil(duration_seconds / sample_interval_seconds) + 2
    probe.start()
    try:
        # Startup may include native process creation, certified boot replay, and
        # model loading. The requested duration measures the live graph.
        started = clock()
        deadline = started + duration_seconds
        snapshots.append(_validated_snapshot(probe.snapshot(), required_counters))
        previous_time = started
        while clock() < deadline:
            remaining = deadline - clock()
            wait(min(sample_interval_seconds, max(0.0, remaining)))
            current_time = clock()
            if current_time < previous_time:
                raise SmokeFailure("monotonic clock moved backwards")
            snapshots.append(_validated_snapshot(probe.snapshot(), required_counters))
            previous_time = current_time
            if len(snapshots) > max_samples and current_time < deadline:
                raise SmokeFailure("smoke wait/clock did not advance as requested")
    finally:
        probe.stop()

    for before, after in zip(snapshots, snapshots[1:]):
        regressed = [name for name in required_counters if after[name] < before[name]]
        if regressed:
            raise SmokeFailure(f"smoke counters regressed: {regressed}")

    first, last = snapshots[0], snapshots[-1]
    deltas = tuple((name, last[name] - first[name]) for name in required_counters)
    stalled = [name for name, delta in deltas if delta <= 0]
    if stalled:
        raise SmokeFailure(f"smoke counters made no forward progress: {stalled}")
    return SmokeReport(
        elapsed_seconds=max(0.0, clock() - started),
        samples=len(snapshots),
        deltas=deltas,
    )


def _load_factory(reference: str) -> Callable[[], SmokeProbe]:
    module_name, separator, attribute = reference.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("probe factory must use module:attribute syntax")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise TypeError(f"smoke probe factory is not callable: {reference}")
    return factory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-seconds", required=True, type=float)
    parser.add_argument("--sample-interval-seconds", type=float, default=1.0)
    parser.add_argument(
        "--probe-factory",
        default="autodidact.orchestrator.run:create_smoke_probe",
        help="integrated probe factory as module:attribute",
    )
    args = parser.parse_args(argv)
    probe = _load_factory(args.probe_factory)()
    report = run_smoke(
        probe,
        duration_seconds=args.duration_seconds,
        sample_interval_seconds=args.sample_interval_seconds,
    )
    print(f"smoke passed in {report.elapsed_seconds:.1f}s ({dict(report.deltas)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "REQUIRED_FLOW_COUNTERS",
    "SmokeFailure",
    "SmokeProbe",
    "SmokeReport",
    "run_smoke",
]
