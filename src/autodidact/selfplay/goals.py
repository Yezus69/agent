"""Frontier-banded goal proposal and achieved-goal crystallization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Protocol, Sequence

import numpy as np

from autodidact.contracts import GoalSpec, PlaceNode, SkillRecord, Verdict
from autodidact.memory import LedgerRecord

from ._ledger_receipts import (
    LedgerReceiptSource,
    open_verified_ledger,
    require_durable_event,
    require_durable_receipt,
    require_receipt_source,
)
from .archive import EarnedState, FrontierArchive


FRONTIER_SUCCESS_MIN = 0.30
FRONTIER_SUCCESS_MAX = 0.70


class GoalEngineError(RuntimeError):
    """A proposal or outcome violates the goal-engine boundary."""


class GoalDirector(Protocol):
    """Injected Director seat; transport and model choice remain in culture."""

    def propose(self, request: "GoalProposalRequest") -> GoalSpec: ...


class GoalLedger(LedgerReceiptSource, Protocol):
    def append_goal(
        self, goal: GoalSpec, *, event_id: str | None = None
    ) -> LedgerRecord: ...


class SkillStatisticsStore(Protocol):
    def skills(self, *, context_sig: str | None = None) -> Sequence[SkillRecord]: ...

    def register(self, skill: SkillRecord) -> SkillRecord: ...

    def record_attempt(
        self,
        skill_id: str,
        *,
        success: bool,
        duration_ms: int,
        attempt_id: str,
    ) -> SkillRecord: ...


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-blank")
    return value.strip()


def _require_duration(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("duration_ms must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class SkillStatistic:
    skill_id: str
    name: str
    attempts: int
    successes: int
    success_estimate: float

    @classmethod
    def from_record(cls, record: SkillRecord) -> "SkillStatistic":
        if type(record) is not SkillRecord:
            raise TypeError("skill statistics require SkillRecord values")
        # The same Beta(1, 1) estimate exposed by SkillLibrary. Keeping the
        # arithmetic here makes the complete snapshot coherent under one read.
        estimate = (record.n_success + 1.0) / (record.n + 2.0)
        return cls(
            skill_id=record.skill_id,
            name=record.name,
            attempts=record.n,
            successes=record.n_success,
            success_estimate=estimate,
        )


@dataclass(frozen=True, slots=True)
class FrontierSnapshot:
    """Non-capability frontier context safe to pass to the Director seat."""

    entry_id: str
    archive_key: str
    place_node: PlaceNode
    tier: str
    save_slot: str | None

    @classmethod
    def from_entry(cls, entry: EarnedState) -> "FrontierSnapshot":
        return cls(
            entry_id=entry.entry_id,
            archive_key=entry.archive_key,
            place_node=PlaceNode.model_validate(
                entry.place_node.model_dump(mode="json")
            ),
            tier=entry.tier,
            save_slot=entry.goal_save_slot,
        )


@dataclass(frozen=True, slots=True)
class GoalProposalRequest:
    """Complete, immutable context supplied to an injected Director."""

    frontier: FrontierSnapshot
    frontier_context: str
    place_context: str
    skill_statistics: tuple[SkillStatistic, ...]
    success_band: tuple[float, float] = (
        FRONTIER_SUCCESS_MIN,
        FRONTIER_SUCCESS_MAX,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.frontier, FrontierSnapshot):
            raise TypeError("frontier must be a non-capability FrontierSnapshot")
        _require_text(self.frontier_context, "frontier_context")
        _require_text(self.place_context, "place_context")
        if not isinstance(self.skill_statistics, tuple) or any(
            not isinstance(item, SkillStatistic) for item in self.skill_statistics
        ):
            raise TypeError("skill_statistics must be a tuple of SkillStatistic")
        if self.success_band != (FRONTIER_SUCCESS_MIN, FRONTIER_SUCCESS_MAX):
            raise ValueError("the architecture frontier band is fixed at 30-70%")


class FrontierGoalEngine:
    """Validate Director proposals before they become ledger objectives."""

    def __init__(
        self,
        archive: FrontierArchive,
        director: GoalDirector,
        skills: SkillStatisticsStore,
        ledger: GoalLedger,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be a FrontierArchive")
        if not callable(getattr(director, "propose", None)):
            raise TypeError("director must provide propose(request)")
        for target, method, name in (
            (skills, "skills", "skills"),
            (skills, "register", "skills"),
            (skills, "record_attempt", "skills"),
            (ledger, "append_goal", "ledger"),
        ):
            if not callable(getattr(target, method, None)):
                raise TypeError(f"{name} must provide {method}()")
        self._archive = archive
        self._director = director
        self._skills = skills
        require_receipt_source(ledger)
        self._ledger = ledger

    def propose(
        self,
        frontier: EarnedState,
        *,
        frontier_context: str,
        place_context: str,
    ) -> GoalSpec:
        """Ask once, validate the frozen contract and frontier, then persist."""

        frontier = self._archive.require_owned(frontier)
        records = tuple(self._skills.skills(context_sig=frontier.archive_key))
        statistics = tuple(
            SkillStatistic.from_record(record)
            for record in sorted(records, key=lambda item: item.skill_id)
        )
        request = GoalProposalRequest(
            frontier=FrontierSnapshot.from_entry(frontier),
            frontier_context=_require_text(frontier_context, "frontier_context"),
            place_context=_require_text(place_context, "place_context"),
            skill_statistics=statistics,
        )
        goal = self._director.propose(request)
        self._validate_goal(goal, frontier)
        ledger_record = self._ledger.append_goal(goal)
        with open_verified_ledger(self._ledger) as reader:
            durable_goal, _ = require_durable_receipt(
                reader,
                ledger_record,
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=goal,
            )
            canonical_goal, _ = require_durable_event(
                reader,
                f"goal:{goal.goal_id}",
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=goal,
            )
        if durable_goal != canonical_goal:
            raise GoalEngineError("goal receipt is not the canonical ledger event")
        return goal

    @staticmethod
    def _validate_goal(goal: GoalSpec, frontier: EarnedState) -> None:
        if type(goal) is not GoalSpec:
            raise TypeError("director must return the canonical GoalSpec")
        if goal.proposer != "director":
            raise GoalEngineError(
                "the Director proposer loop requires proposer='director'"
            )
        if not FRONTIER_SUCCESS_MIN <= goal.difficulty_est <= FRONTIER_SUCCESS_MAX:
            raise GoalEngineError(
                "goal estimate is outside the architecture frontier band [0.30, 0.70]"
            )
        if goal.context.place_node != frontier.place_node.node_id:
            raise GoalEngineError("goal context does not name the supplied frontier")
        if goal.context.save_slot != frontier.goal_save_slot:
            raise GoalEngineError(
                "goal save slot is not the archive-owned return reference"
            )

    def crystallize_achieved_goal(
        self,
        frontier: EarnedState,
        goal: GoalSpec,
        verdict_receipt: LedgerRecord,
        *,
        goal_embedding: np.ndarray,
        duration_ms: int,
    ) -> SkillRecord:
        """Turn one durably recorded stable verdict into a skill attempt."""

        frontier = self._archive.require_owned(frontier)
        self._validate_goal(goal, frontier)
        with open_verified_ledger(self._ledger) as reader:
            goal_record, _ = require_durable_event(
                reader,
                f"goal:{goal.goal_id}",
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=goal,
            )
            durable_verdict_record, verdict = require_durable_receipt(
                reader,
                verdict_receipt,
                kind="verdict",
                payload_type=Verdict,
            )
        if durable_verdict_record.sequence <= goal_record.sequence:
            raise GoalEngineError("verdict must be recorded after its goal")
        if verdict.goal_id != goal.goal_id:
            raise GoalEngineError("verdict does not name the achieved goal")
        if verdict.result != "achieved":
            raise GoalEngineError("only achieved goals crystallize into skills")
        if verdict.flips != 0:
            raise GoalEngineError("flip-unstable verdicts cannot crystallize skills")
        duration = _require_duration(duration_ms)
        identity = hashlib.sha256(
            f"{goal.goal_id}\0{frontier.archive_key}".encode("utf-8")
        ).hexdigest()
        skill_id = f"skill_{identity[:32]}"
        fresh = SkillRecord(
            skill_id=skill_id,
            name=goal.text,
            goal_embedding=goal_embedding,
            context_sig=frontier.archive_key,
            n=0,
            n_success=0,
            dur_ms_p50=0,
        )
        registered = self._skills.register(fresh)
        if registered.skill_id != skill_id:
            raise GoalEngineError("skill store returned the wrong skill identity")
        attempt_digest = hashlib.sha256(
            f"{verdict.episode_id}\0{verdict.goal_id}\0{frontier.archive_key}".encode(
                "utf-8"
            )
        ).hexdigest()
        return self._skills.record_attempt(
            skill_id,
            success=True,
            duration_ms=duration,
            attempt_id=f"attempt_{attempt_digest}",
        )


__all__ = [
    "FRONTIER_SUCCESS_MAX",
    "FRONTIER_SUCCESS_MIN",
    "FrontierSnapshot",
    "FrontierGoalEngine",
    "GoalDirector",
    "GoalEngineError",
    "GoalProposalRequest",
    "SkillStatistic",
]
