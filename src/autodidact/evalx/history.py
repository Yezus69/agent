"""Validated frozen-policy evaluation records backed by append-only SQLite."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


def _require_identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonblank string without edge whitespace")
    return value


def _require_integer(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_finite(name: str, value: object, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return result


def _require_probability(name: str, value: object) -> float:
    result = _require_finite(name, value)
    if result > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return result


@dataclass(frozen=True, slots=True)
class GoalFamilyScore:
    """Observed successes and attempts for one legible goal family."""

    family: str
    successes: int
    attempts: int

    def __post_init__(self) -> None:
        _require_identifier("family", self.family)
        _require_integer("successes", self.successes)
        _require_integer("attempts", self.attempts, minimum=1)
        if self.successes > self.attempts:
            raise ValueError("successes cannot exceed attempts")

    @property
    def rate(self) -> float:
        return self.successes / self.attempts


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """One sealed-seed result from an identified frozen policy."""

    evaluation_id: str
    policy_id: str
    config_hash: str
    seed: int
    started_at_ms: int
    duration_ms: int
    boot_to_star_ms: int | None
    stars_reached: int
    goal_families: tuple[GoalFamilyScore, ...]
    place_graph_coverage: float
    verdict_agreement: float
    act_latency_p99_ms: float
    actor_entropy: float
    unresolved_critical_alarms: int = 0

    def __post_init__(self) -> None:
        _require_identifier("evaluation_id", self.evaluation_id)
        _require_identifier("policy_id", self.policy_id)
        _require_identifier("config_hash", self.config_hash)
        _require_integer("seed", self.seed)
        _require_integer("started_at_ms", self.started_at_ms)
        _require_integer("duration_ms", self.duration_ms, minimum=1)
        if self.boot_to_star_ms is not None:
            _require_integer("boot_to_star_ms", self.boot_to_star_ms, minimum=1)
            if self.boot_to_star_ms > self.duration_ms:
                raise ValueError("boot_to_star_ms cannot exceed duration_ms")
        _require_integer("stars_reached", self.stars_reached)
        _require_probability("place_graph_coverage", self.place_graph_coverage)
        _require_probability("verdict_agreement", self.verdict_agreement)
        _require_finite("act_latency_p99_ms", self.act_latency_p99_ms)
        _require_finite("actor_entropy", self.actor_entropy)
        _require_integer("unresolved_critical_alarms", self.unresolved_critical_alarms)
        if not isinstance(self.goal_families, tuple):
            raise ValueError("goal_families must be a tuple")
        if not all(isinstance(score, GoalFamilyScore) for score in self.goal_families):
            raise ValueError("goal_families must contain GoalFamilyScore values")
        families = [score.family for score in self.goal_families]
        if len(families) != len(set(families)):
            raise ValueError("goal family names must be unique")

    def to_payload(self) -> dict[str, object]:
        return {
            "evaluation_id": self.evaluation_id,
            "policy_id": self.policy_id,
            "config_hash": self.config_hash,
            "seed": self.seed,
            "started_at_ms": self.started_at_ms,
            "duration_ms": self.duration_ms,
            "boot_to_star_ms": self.boot_to_star_ms,
            "stars_reached": self.stars_reached,
            "goal_families": [
                {
                    "family": score.family,
                    "successes": score.successes,
                    "attempts": score.attempts,
                }
                for score in sorted(self.goal_families, key=lambda item: item.family)
            ],
            "place_graph_coverage": self.place_graph_coverage,
            "verdict_agreement": self.verdict_agreement,
            "act_latency_p99_ms": self.act_latency_p99_ms,
            "actor_entropy": self.actor_entropy,
            "unresolved_critical_alarms": self.unresolved_critical_alarms,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> EvaluationResult:
        expected = {
            "evaluation_id",
            "policy_id",
            "config_hash",
            "seed",
            "started_at_ms",
            "duration_ms",
            "boot_to_star_ms",
            "stars_reached",
            "goal_families",
            "place_graph_coverage",
            "verdict_agreement",
            "act_latency_p99_ms",
            "actor_entropy",
            "unresolved_critical_alarms",
        }
        if set(payload) != expected:
            raise ValueError("evaluation payload has missing or unexpected fields")
        raw_families = payload["goal_families"]
        if not isinstance(raw_families, list):
            raise ValueError("goal_families must be a JSON array")
        families: list[GoalFamilyScore] = []
        for item in raw_families:
            if not isinstance(item, dict) or set(item) != {
                "family",
                "successes",
                "attempts",
            }:
                raise ValueError("goal family payload is malformed")
            families.append(
                GoalFamilyScore(
                    family=item["family"],
                    successes=item["successes"],
                    attempts=item["attempts"],
                )
            )
        return cls(
            evaluation_id=payload["evaluation_id"],
            policy_id=payload["policy_id"],
            config_hash=payload["config_hash"],
            seed=payload["seed"],
            started_at_ms=payload["started_at_ms"],
            duration_ms=payload["duration_ms"],
            boot_to_star_ms=payload["boot_to_star_ms"],
            stars_reached=payload["stars_reached"],
            goal_families=tuple(families),
            place_graph_coverage=payload["place_graph_coverage"],
            verdict_agreement=payload["verdict_agreement"],
            act_latency_p99_ms=payload["act_latency_p99_ms"],
            actor_entropy=payload["actor_entropy"],
            unresolved_critical_alarms=payload["unresolved_critical_alarms"],
        )


class EvaluationStore:
    """Append-only evaluation history with one transaction per public call."""

    _SCHEMA = """
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS evaluation_results (
            evaluation_id TEXT PRIMARY KEY,
            policy_id TEXT NOT NULL,
            started_at_ms INTEGER NOT NULL,
            payload_json TEXT NOT NULL
        ) STRICT;
        CREATE INDEX IF NOT EXISTS evaluation_results_started
            ON evaluation_results(started_at_ms, evaluation_id);
        CREATE TRIGGER IF NOT EXISTS evaluation_results_no_update
            BEFORE UPDATE ON evaluation_results
            BEGIN SELECT RAISE(ABORT, 'evaluation history is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS evaluation_results_no_delete
            BEFORE DELETE ON evaluation_results
            BEGIN SELECT RAISE(ABORT, 'evaluation history is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS evaluation_results_no_replace
            BEFORE INSERT ON evaluation_results
            WHEN EXISTS (
                SELECT 1 FROM evaluation_results
                WHERE evaluation_id = NEW.evaluation_id
            )
            BEGIN SELECT RAISE(ABORT, 'evaluation history is append-only'); END;
        COMMIT;
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(self._SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        try:
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA recursive_triggers=ON")
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()
                    if mode is None or str(mode[0]).casefold() != "wal":
                        raise RuntimeError("SQLite did not enable WAL mode")
                    break
                except sqlite3.OperationalError as exc:
                    if (
                        "locked" not in str(exc).casefold()
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(0.01)
            connection.execute("PRAGMA synchronous=FULL")
            return connection
        except BaseException:
            connection.close()
            raise

    def append(self, result: EvaluationResult) -> None:
        payload = json.dumps(
            result.to_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_results(
                    evaluation_id, policy_id, started_at_ms, payload_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    result.evaluation_id,
                    result.policy_id,
                    result.started_at_ms,
                    payload,
                ),
            )

    def results(self, *, policy_id: str | None = None) -> tuple[EvaluationResult, ...]:
        parameters: tuple[object, ...] = ()
        where = ""
        if policy_id is not None:
            _require_identifier("policy_id", policy_id)
            where = " WHERE policy_id = ?"
            parameters = (policy_id,)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload_json FROM evaluation_results"
                + where
                + " ORDER BY started_at_ms, evaluation_id",
                parameters,
            ).fetchall()
        return tuple(
            EvaluationResult.from_payload(json.loads(payload_json))
            for (payload_json,) in rows
        )

    def latest(self, *, policy_id: str | None = None) -> EvaluationResult | None:
        results = self.results(policy_id=policy_id)
        return results[-1] if results else None


__all__ = ["EvaluationResult", "EvaluationStore", "GoalFamilyScore"]
