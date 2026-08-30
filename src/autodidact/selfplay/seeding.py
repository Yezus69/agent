"""Bounded direct seeding, verified handoff, and context-bound hint bias."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from threading import RLock
from typing import Callable, Protocol, Sequence, TYPE_CHECKING
from uuid import uuid4
from weakref import ReferenceType, ref

from autodidact.contracts import Action, EpisodeMeta, GoalSpec, Verdict
from autodidact.culture.macros import MacroCommand, MacroCompiler
from autodidact.culture.pilot import PilotRunResult, PilotRunStatus
from autodidact.memory import EvidenceRef, LedgerRecord, SeedSessionRecord

from ._ledger_receipts import (
    LedgerReceiptSource,
    open_verified_ledger,
    require_durable_event,
    require_durable_receipt,
    require_receipt_source,
)
from .archive import (
    EarnedState,
    FrontierArchive,
    ReachabilityLineage,
    TierAAnchorReference,
)

if TYPE_CHECKING:
    import torch

    from autodidact.actor.imitation import VerifiedSelfImitationBatch
    from autodidact.worldmodel.replay import ReplayStore, ShardInfo


class SeedStartController(Protocol):
    """Injected authority for declarative boot and earned-anchor starts."""

    def start_from_boot(self, device: object) -> None: ...

    def start_from_earned(self, device: object, anchor: EarnedState) -> None: ...


class SeedPilot(Protocol):
    def run(
        self,
        device: object,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult: ...


class SeedLineageScope(Protocol):
    """Expose the active lineage to runtime observation/anchor monitors."""

    def activate(
        self,
        lineage: ReachabilityLineage,
        device: object,
    ) -> AbstractContextManager[None]: ...


class ActiveSeedSessionObserver(Protocol):
    """Observe one S1 session while its exact device lineage is active.

    S3 needs this narrow lifetime: its checkpoint capability and achieved
    verdict must both be bound before the one-use lineage is deactivated.
    Observers are optional, and receive no authority to manufacture a root;
    ``start`` is the archive-owned value already admitted by ``S1SeedRunner``.
    """

    def session_started(
        self,
        *,
        episode_meta: EpisodeMeta,
        lineage: ReachabilityLineage,
        goal: GoalSpec,
        start: EarnedState | None,
        device: object,
    ) -> None: ...

    def session_completed(
        self,
        result: "SeedSessionResult",
        device: object,
    ) -> None: ...

    def session_aborted(
        self,
        *,
        episode_meta: EpisodeMeta,
        lineage: ReachabilityLineage,
        device: object,
    ) -> None: ...


class SeedEvidenceCollector(Protocol):
    def capture(
        self,
        request: "SeedEvidenceRequest",
        device: object,
    ) -> Sequence[EvidenceRef]: ...


class SeedLedger(LedgerReceiptSource, Protocol):
    def append_seed_session(
        self,
        session: SeedSessionRecord,
        *,
        event_id: str | None = None,
    ) -> LedgerRecord: ...


def _require_opaque(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty string without edge whitespace")
    return value


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_speed(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("speed_x must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("speed_x must be a finite positive number")
    return result


def _default_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


@dataclass(frozen=True, slots=True)
class SeedEvidenceRequest:
    session_id: str
    episode_meta: EpisodeMeta
    lineage: ReachabilityLineage
    goal: GoalSpec
    pilot_result: PilotRunResult
    start_anchor_id: str | None


_SEED_RESULT_AUTHORITY_SEAL = object()


@dataclass(frozen=True, slots=True, init=False)
class SeedSessionResult:
    """S1-issued audited output; the pilot's stop is never a verdict."""

    episode_meta: EpisodeMeta
    lineage: ReachabilityLineage
    goal: GoalSpec
    pilot_result: PilotRunResult
    start_receipt: LedgerRecord
    session_record: SeedSessionRecord
    session_receipt: LedgerRecord
    start_anchor_id: str | None
    _authority_token: object = field(repr=False, compare=False)

    def __new__(
        cls,
        *_args: object,
        _seal: object | None = None,
        **_kwargs: object,
    ) -> "SeedSessionResult":
        if _seal is not _SEED_RESULT_AUTHORITY_SEAL:
            raise TypeError("SeedSessionResult values are issued by S1SeedRunner")
        return object.__new__(cls)


class S1SeedRunner:
    """Run one direct seed episode under hard time and decision budgets."""

    def __init__(
        self,
        archive: FrontierArchive,
        starts: SeedStartController,
        lineage_scope: SeedLineageScope,
        evidence: SeedEvidenceCollector,
        ledger: SeedLedger,
        *,
        run_id: str,
        config_hash: str,
        adapter: str,
        speed_x: float,
        max_simulated_ms: int,
        max_decisions: int,
        id_factory: Callable[[str], str] = _default_id,
        active_session_observer: ActiveSeedSessionObserver | None = None,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be a FrontierArchive")
        for target, method, name in (
            (starts, "start_from_boot", "starts"),
            (starts, "start_from_earned", "starts"),
            (lineage_scope, "activate", "lineage_scope"),
            (evidence, "capture", "evidence"),
            (ledger, "append_seed_session", "ledger"),
        ):
            if not callable(getattr(target, method, None)):
                raise TypeError(f"{name} must provide {method}()")
        if not callable(id_factory):
            raise TypeError("id_factory must be callable")
        if active_session_observer is not None:
            for method in (
                "session_started",
                "session_completed",
                "session_aborted",
            ):
                if not callable(getattr(active_session_observer, method, None)):
                    raise TypeError(
                        "active_session_observer must provide "
                        f"{method}()"
                    )
        self._archive = archive
        self._starts = starts
        self._lineage_scope = lineage_scope
        self._evidence = evidence
        require_receipt_source(ledger)
        self._ledger = ledger
        self._run_id = _require_opaque(run_id, "run_id")
        self._config_hash = _require_opaque(config_hash, "config_hash")
        self._adapter = _require_opaque(adapter, "adapter")
        self._speed_x = _require_speed(speed_x)
        self._max_simulated_ms = _require_positive_int(
            max_simulated_ms, "max_simulated_ms"
        )
        self._max_decisions = _require_positive_int(max_decisions, "max_decisions")
        self._id_factory = id_factory
        self._active_session_observer = active_session_observer

    def run(
        self,
        pilot: SeedPilot,
        device: object,
        goal: GoalSpec,
        *,
        start: EarnedState | None = None,
    ) -> SeedSessionResult:
        if not callable(getattr(pilot, "run", None)):
            raise TypeError("pilot must provide run()")
        if type(goal) is not GoalSpec:
            raise TypeError("goal must be the canonical GoalSpec")

        episode_id = _require_opaque(self._id_factory("episode"), "episode_id")
        session_id = _require_opaque(self._id_factory("seed"), "session_id")

        owned_start: EarnedState | None = None
        if start is None:
            if goal.context.save_slot is not None:
                raise ValueError("a boot seed goal cannot claim an earned anchor")
            origin = None
        else:
            owned_start = self._archive.require_owned(start)
            if not isinstance(owned_start.return_reference, TierAAnchorReference):
                raise ValueError(
                    "S1 direct anchor starts require a Tier-A earned state"
                )
            reference = owned_start.return_reference
            if goal.context.place_node != owned_start.place_node.node_id:
                raise ValueError("earned seed goal must name the selected start place")
            if goal.context.save_slot != reference.anchor_id:
                raise ValueError(
                    "earned seed goal save_slot must name the selected anchor_id"
                )
            origin = reference.anchor_id

        with open_verified_ledger(self._ledger) as reader:
            goal_receipt, _ = require_durable_event(
                reader,
                f"goal:{goal.goal_id}",
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=goal,
            )

        meta = EpisodeMeta(
            episode_id=episode_id,
            source="director_seed",
            config_hash=self._config_hash,
            adapter=self._adapter,
            speed_x=self._speed_x,
            save_slot_origin=origin,
        )
        started_session = SeedSessionRecord(
            session_id=session_id,
            episode_ids=(episode_id,),
            goal_ids=(goal.goal_id,),
            summary=(
                "S1 started; "
                f"start={'boot' if origin is None else origin}; "
                "outcome=pending"
            ),
            evidence=(
                EvidenceRef(
                    uri=f"ledger:{goal_receipt.event_id}",
                    sha256=f"sha256:{goal_receipt.record_hash}",
                    note="durable seed authorization",
                ),
            ),
        )
        start_receipt = self._ledger.append_seed_session(
            started_session,
            event_id=f"seed_session_start:{session_id}",
        )
        with open_verified_ledger(self._ledger) as reader:
            require_durable_receipt(
                reader,
                start_receipt,
                kind="seed_session",
                payload_type=SeedSessionRecord,
                expected_payload=started_session,
            )
        if owned_start is None:
            self._starts.start_from_boot(device)
            lineage = self._archive.begin_power_on_episode(
                meta,
                run_id=self._run_id,
            )
        else:
            self._starts.start_from_earned(device, owned_start)
            lineage = self._archive.begin_from_earned_state(
                meta,
                owned_start,
                run_id=self._run_id,
            )
        observer = self._active_session_observer
        with self._lineage_scope.activate(lineage, device):
            observer_started = False
            observer_completed = False
            try:
                if observer is not None:
                    observer.session_started(
                        episode_meta=meta,
                        lineage=lineage,
                        goal=goal,
                        start=owned_start,
                        device=device,
                    )
                    observer_started = True
                pilot_result = pilot.run(
                    device,
                    max_simulated_ms=self._max_simulated_ms,
                    max_decisions=self._max_decisions,
                )
                if type(pilot_result) is not PilotRunResult:
                    raise TypeError("seed pilot must return PilotRunResult")
                if not isinstance(pilot_result.status, PilotRunStatus):
                    raise TypeError("seed pilot result must use PilotRunStatus")
                for observed, limit, name in (
                    (
                        pilot_result.simulated_ms,
                        self._max_simulated_ms,
                        "simulated_ms",
                    ),
                    (pilot_result.decisions, self._max_decisions, "decisions"),
                ):
                    if isinstance(observed, bool) or not isinstance(observed, int):
                        raise TypeError(f"seed pilot {name} must be an integer")
                    if observed < 0 or observed > limit:
                        raise ValueError(f"seed pilot exceeded its {name} budget")
                evidence_request = SeedEvidenceRequest(
                    session_id=session_id,
                    episode_meta=meta,
                    lineage=lineage,
                    goal=goal,
                    pilot_result=pilot_result,
                    start_anchor_id=origin,
                )
                evidence = tuple(self._evidence.capture(evidence_request, device))
                if any(type(item) is not EvidenceRef for item in evidence):
                    raise TypeError(
                        "seed evidence collector must return EvidenceRef values"
                    )
                result = self._complete_result(
                    episode_id=episode_id,
                    session_id=session_id,
                    meta=meta,
                    lineage=lineage,
                    goal=goal,
                    pilot_result=pilot_result,
                    evidence=evidence,
                    start_receipt=start_receipt,
                    origin=origin,
                )
                if observer is not None:
                    observer.session_completed(result, device)
                    observer_completed = True
            except BaseException as error:
                if observer is not None and observer_started and not observer_completed:
                    try:
                        observer.session_aborted(
                            episode_meta=meta,
                            lineage=lineage,
                            device=device,
                        )
                    except BaseException as cleanup_error:
                        # Python 3.10 has no BaseException.add_note().  Keep
                        # the session failure primary while retaining the
                        # observer cleanup failure as its explicit cause.
                        raise error from cleanup_error
                raise
        return result

    def _complete_result(
        self,
        *,
        episode_id: str,
        session_id: str,
        meta: EpisodeMeta,
        lineage: ReachabilityLineage,
        goal: GoalSpec,
        pilot_result: PilotRunResult,
        evidence: tuple[EvidenceRef, ...],
        start_receipt: LedgerRecord,
        origin: str | None,
    ) -> SeedSessionResult:
        summary = (
            f"S1 {pilot_result.status.value}; decisions={pilot_result.decisions}; "
            f"simulated_ms={pilot_result.simulated_ms}; "
            f"start={'boot' if origin is None else origin}; "
            f"lineage={lineage.lineage_id}"
        )
        session = SeedSessionRecord(
            session_id=session_id,
            episode_ids=(episode_id,),
            goal_ids=(goal.goal_id,),
            summary=summary,
            evidence=evidence,
        )
        session_receipt = self._ledger.append_seed_session(session)
        with open_verified_ledger(self._ledger) as reader:
            require_durable_receipt(
                reader,
                session_receipt,
                kind="seed_session",
                payload_type=SeedSessionRecord,
                expected_payload=session,
            )
        result = SeedSessionResult.__new__(
            SeedSessionResult,
            _seal=_SEED_RESULT_AUTHORITY_SEAL,
        )
        object.__setattr__(result, "episode_meta", meta)
        object.__setattr__(result, "lineage", lineage)
        object.__setattr__(result, "goal", goal)
        object.__setattr__(result, "pilot_result", pilot_result)
        object.__setattr__(result, "start_receipt", start_receipt)
        object.__setattr__(result, "session_record", session)
        object.__setattr__(result, "session_receipt", session_receipt)
        object.__setattr__(result, "start_anchor_id", origin)
        object.__setattr__(result, "_authority_token", _SEED_RESULT_AUTHORITY_SEAL)
        return result


_HANDOFF_AUTHORITY_SEAL = object()


class _WeakReferenceableHandoff:
    __slots__ = ("__weakref__",)


@dataclass(frozen=True, slots=True)
class _LedgerLocation:
    database_path: Path


@dataclass(frozen=True, slots=True)
class _HandoffIssuance:
    episode_meta: EpisodeMeta
    verdict: Verdict
    goal: GoalSpec
    started_session: SeedSessionRecord
    completed_session: SeedSessionRecord
    lineage: ReachabilityLineage
    goal_receipt: LedgerRecord
    seed_start_receipt: LedgerRecord
    seed_session_receipt: LedgerRecord
    verdict_receipt: LedgerRecord
    ledger: _LedgerLocation
    archive_path: Path
    replay: "ReplayStore"
    replay_snapshot: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True, init=False)
class VerifiedSuccessHandoff(_WeakReferenceableHandoff):
    """Durably proven achieved seed outcome admitted to actor SI."""

    episode_meta: EpisodeMeta
    verdict: Verdict
    goal_receipt: LedgerRecord
    seed_start_receipt: LedgerRecord
    seed_session_receipt: LedgerRecord
    verdict_receipt: LedgerRecord
    _replay: "ReplayStore" = field(repr=False, compare=False)
    _replay_snapshot: tuple[tuple[str, str, str], ...] = field(
        repr=False,
        compare=False,
    )
    _authority_token: object = field(repr=False, compare=False)

    def __new__(
        cls,
        *_args: object,
        _seal: object | None = None,
        **_kwargs: object,
    ) -> "VerifiedSuccessHandoff":
        if _seal is not _HANDOFF_AUTHORITY_SEAL:
            raise TypeError(
                "VerifiedSuccessHandoff values are issued from durable receipts"
            )
        return object.__new__(cls)

    @classmethod
    def admit(
        cls,
        seed: SeedSessionResult,
        verdict_receipt: LedgerRecord,
        *,
        ledger: LedgerReceiptSource,
        archive: FrontierArchive,
        replay: "ReplayStore",
    ) -> "VerifiedSuccessHandoff":
        from autodidact.worldmodel.replay import ReplayStore

        if (
            type(seed) is not SeedSessionResult
            or getattr(seed, "_authority_token", None)
            is not _SEED_RESULT_AUTHORITY_SEAL
        ):
            raise TypeError("seed must be issued by S1SeedRunner")
        if type(archive) is not FrontierArchive:
            raise TypeError("archive must be the seed's FrontierArchive")
        if type(replay) is not ReplayStore:
            raise TypeError("replay must be the configured ReplayStore")
        archive.verify_integrity()
        durable_lineages = tuple(
            lineage
            for lineage in archive.lineages()
            if lineage.lineage_id == seed.lineage.lineage_id
        )
        if len(durable_lineages) != 1 or durable_lineages[0] != seed.lineage:
            raise ValueError("seed lineage does not match the durable frontier archive")
        durable_lineage = durable_lineages[0]
        if seed.episode_meta != durable_lineage.episode_meta:
            raise ValueError("seed EpisodeMeta does not match its durable lineage")
        if durable_lineage.root_entry_id is None:
            if seed.start_anchor_id is not None:
                raise ValueError("power-on seed cannot claim an earned start")
        else:
            root = archive.get(durable_lineage.root_entry_id)
            if root is None or seed.start_anchor_id != root.anchor_ref:
                raise ValueError("seed start does not match its durable lineage root")
        source = require_receipt_source(ledger)
        with open_verified_ledger(source) as reader:
            goal_receipt, durable_goal = require_durable_event(
                reader,
                f"goal:{seed.goal.goal_id}",
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=seed.goal,
            )
            seed_start_receipt, started_session = require_durable_receipt(
                reader,
                seed.start_receipt,
                kind="seed_session",
                payload_type=SeedSessionRecord,
            )
            session_receipt, session = require_durable_receipt(
                reader,
                seed.session_receipt,
                kind="seed_session",
                payload_type=SeedSessionRecord,
                expected_payload=seed.session_record,
            )
            durable_verdict_receipt, verdict = require_durable_receipt(
                reader,
                verdict_receipt,
                kind="verdict",
                payload_type=Verdict,
            )
        if not (
            goal_receipt.sequence
            < seed_start_receipt.sequence
            < session_receipt.sequence
            < durable_verdict_receipt.sequence
        ):
            raise ValueError(
                "goal, seed session, and verdict receipts are out of order"
            )
        if started_session.session_id != seed.session_record.session_id:
            raise ValueError("seed start does not match its completed session")
        if started_session.episode_ids != (seed.episode_meta.episode_id,):
            raise ValueError("seed start must name exactly the handed-off episode")
        if started_session.goal_ids != (seed.goal.goal_id,):
            raise ValueError("seed start must name exactly the handed-off goal")
        if session.session_id != seed.session_record.session_id:
            raise ValueError("seed result does not match its durable session")
        if session.episode_ids != (seed.episode_meta.episode_id,):
            raise ValueError("seed session must name exactly the handed-off episode")
        if session.goal_ids != (seed.goal.goal_id,):
            raise ValueError("seed session must name exactly the handed-off goal")
        if seed.episode_meta.source != "director_seed":
            raise ValueError("S1 verified handoff requires director_seed provenance")
        if verdict.episode_id != seed.episode_meta.episode_id:
            raise ValueError("verdict and seed provenance must name one episode")
        if verdict.goal_id != seed.goal.goal_id:
            raise ValueError("verdict does not name the seed session goal")
        if verdict.result != "achieved":
            raise ValueError("only achieved seed episodes enter self-imitation")
        if verdict.flips != 0:
            raise ValueError("flip-unstable verdicts cannot enter self-imitation")
        replay_shards = tuple(
            sorted(
                (
                    info
                    for info in replay.list_shards()
                    if info.episode_meta == seed.episode_meta
                ),
                key=lambda info: info.shard_id,
            )
        )
        if not replay_shards:
            raise ValueError("verified seed episode has no durable replay shards")
        if any(info.goal_id != verdict.goal_id for info in replay_shards):
            raise ValueError(
                "every seed replay shard must bind the durable verdict goal_id"
            )
        for info in replay_shards:
            with replay.open_sample(info):
                pass
        replay_snapshot = tuple(
            (info.shard_id, info.generation_id, info.manifest_sha256)
            for info in replay_shards
        )
        value = cls.__new__(cls, _seal=_HANDOFF_AUTHORITY_SEAL)
        object.__setattr__(value, "episode_meta", durable_lineage.episode_meta)
        object.__setattr__(value, "verdict", verdict)
        object.__setattr__(value, "goal_receipt", goal_receipt)
        object.__setattr__(value, "seed_start_receipt", seed_start_receipt)
        object.__setattr__(value, "seed_session_receipt", session_receipt)
        object.__setattr__(value, "verdict_receipt", durable_verdict_receipt)
        object.__setattr__(value, "_replay", replay)
        object.__setattr__(
            value,
            "_replay_snapshot",
            replay_snapshot,
        )
        object.__setattr__(value, "_authority_token", _HANDOFF_AUTHORITY_SEAL)
        _register_handoff_issuance(
            value,
            _HandoffIssuance(
                episode_meta=durable_lineage.episode_meta,
                verdict=verdict,
                goal=durable_goal,
                started_session=started_session,
                completed_session=session,
                lineage=durable_lineage,
                goal_receipt=goal_receipt,
                seed_start_receipt=seed_start_receipt,
                seed_session_receipt=session_receipt,
                verdict_receipt=durable_verdict_receipt,
                ledger=_LedgerLocation(source.database_path.resolve(strict=True)),
                archive_path=archive.database_path.resolve(strict=True),
                replay=replay,
                replay_snapshot=replay_snapshot,
            ),
        )
        return value

    @classmethod
    def admit_from_durable_receipts(
        cls,
        goal_receipt: LedgerRecord,
        seed_start_receipt: LedgerRecord,
        seed_session_receipt: LedgerRecord,
        verdict_receipt: LedgerRecord,
        *,
        ledger: LedgerReceiptSource,
        archive: FrontierArchive,
        replay: "ReplayStore",
    ) -> "VerifiedSuccessHandoff":
        """Recover an S1/S3 handoff from its complete durable authority chain.

        This constructor exists for the runtime self-imitation outbox.  It does
        not broaden seed authority: the exact goal, start, completion, verdict,
        archive lineage, and replay generations are revalidated before a new
        process-local sealed handoff is issued.
        """

        from autodidact.worldmodel.replay import ReplayStore

        for receipt, name in (
            (goal_receipt, "goal_receipt"),
            (seed_start_receipt, "seed_start_receipt"),
            (seed_session_receipt, "seed_session_receipt"),
            (verdict_receipt, "verdict_receipt"),
        ):
            if type(receipt) is not LedgerRecord:
                raise TypeError(f"{name} must be a canonical LedgerRecord")
        if type(archive) is not FrontierArchive:
            raise TypeError("archive must be the seed's FrontierArchive")
        if type(replay) is not ReplayStore:
            raise TypeError("replay must be the configured ReplayStore")

        archive.verify_integrity()
        source = require_receipt_source(ledger)
        with open_verified_ledger(source) as reader:
            durable_goal_receipt, goal = require_durable_receipt(
                reader,
                goal_receipt,
                kind="goal",
                payload_type=GoalSpec,
            )
            durable_start_receipt, started_session = require_durable_receipt(
                reader,
                seed_start_receipt,
                kind="seed_session",
                payload_type=SeedSessionRecord,
            )
            durable_session_receipt, completed_session = require_durable_receipt(
                reader,
                seed_session_receipt,
                kind="seed_session",
                payload_type=SeedSessionRecord,
            )
            durable_verdict_receipt, verdict = require_durable_receipt(
                reader,
                verdict_receipt,
                kind="verdict",
                payload_type=Verdict,
            )
            canonical_goal_receipt, _ = require_durable_event(
                reader,
                f"goal:{goal.goal_id}",
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=goal,
            )
        if canonical_goal_receipt != durable_goal_receipt:
            raise ValueError("seed goal receipt is not the canonical goal event")
        if not (
            durable_goal_receipt.sequence
            < durable_start_receipt.sequence
            < durable_session_receipt.sequence
            < durable_verdict_receipt.sequence
        ):
            raise ValueError(
                "goal, seed start, seed completion, and verdict are out of order"
            )
        if started_session.session_id != completed_session.session_id:
            raise ValueError("seed start and completion name different sessions")
        if durable_start_receipt.event_id != (
            f"seed_session_start:{started_session.session_id}"
        ):
            raise ValueError("seed start receipt is not the canonical start event")
        if durable_session_receipt.event_id != (
            f"seed_session:{completed_session.session_id}"
        ):
            raise ValueError(
                "seed completion receipt is not the canonical completion event"
            )
        if started_session.episode_ids != completed_session.episode_ids or (
            started_session.goal_ids != completed_session.goal_ids
        ):
            raise ValueError("seed start and completion provenance differ")
        if len(completed_session.episode_ids) != 1 or len(
            completed_session.goal_ids
        ) != 1:
            raise ValueError("seed receipts must name exactly one episode and goal")
        episode_id = completed_session.episode_ids[0]
        goal_id = completed_session.goal_ids[0]
        if goal_id != goal.goal_id:
            raise ValueError("seed receipt goal does not match the durable goal")
        if verdict.episode_id != episode_id or verdict.goal_id != goal_id:
            raise ValueError("seed verdict does not match the durable session")
        if verdict.result != "achieved" or verdict.flips != 0:
            raise ValueError(
                "only zero-flip achieved seed episodes enter self-imitation"
            )

        durable_lineages = tuple(
            lineage
            for lineage in archive.lineages()
            if lineage.episode_meta.episode_id == episode_id
        )
        if len(durable_lineages) != 1:
            raise ValueError("seed episode does not resolve one durable lineage")
        lineage = durable_lineages[0]
        episode_meta = lineage.episode_meta
        if episode_meta.source != "director_seed":
            raise ValueError("S1 verified handoff requires director_seed provenance")
        if lineage.root_entry_id is None:
            if episode_meta.save_slot_origin is not None:
                raise ValueError("power-on seed lineage claims an earned start")
            if goal.context.save_slot is not None:
                raise ValueError("power-on seed goal claims an earned start")
        else:
            root = archive.get(lineage.root_entry_id)
            if root is None or not isinstance(
                root.return_reference,
                TierAAnchorReference,
            ):
                raise ValueError("seed lineage root is not a durable Tier-A anchor")
            if episode_meta.save_slot_origin != root.return_reference.anchor_id:
                raise ValueError("seed EpisodeMeta does not match its lineage root")
            if goal.context.save_slot != root.return_reference.anchor_id:
                raise ValueError("seed goal does not match its lineage root")

        replay_shards = tuple(
            sorted(
                (
                    info
                    for info in replay.list_shards()
                    if info.episode_meta == episode_meta
                ),
                key=lambda info: info.shard_id,
            )
        )
        if not replay_shards:
            raise ValueError("verified seed episode has no durable replay shards")
        if any(info.goal_id != goal_id for info in replay_shards):
            raise ValueError(
                "every seed replay shard must bind the durable verdict goal_id"
            )
        for info in replay_shards:
            with replay.open_sample(info):
                pass
        replay_snapshot = tuple(
            (info.shard_id, info.generation_id, info.manifest_sha256)
            for info in replay_shards
        )

        value = cls.__new__(cls, _seal=_HANDOFF_AUTHORITY_SEAL)
        object.__setattr__(value, "episode_meta", episode_meta)
        object.__setattr__(value, "verdict", verdict)
        object.__setattr__(value, "goal_receipt", durable_goal_receipt)
        object.__setattr__(value, "seed_start_receipt", durable_start_receipt)
        object.__setattr__(value, "seed_session_receipt", durable_session_receipt)
        object.__setattr__(value, "verdict_receipt", durable_verdict_receipt)
        object.__setattr__(value, "_replay", replay)
        object.__setattr__(value, "_replay_snapshot", replay_snapshot)
        object.__setattr__(value, "_authority_token", _HANDOFF_AUTHORITY_SEAL)
        _register_handoff_issuance(
            value,
            _HandoffIssuance(
                episode_meta=episode_meta,
                verdict=verdict,
                goal=goal,
                started_session=started_session,
                completed_session=completed_session,
                lineage=lineage,
                goal_receipt=durable_goal_receipt,
                seed_start_receipt=durable_start_receipt,
                seed_session_receipt=durable_session_receipt,
                verdict_receipt=durable_verdict_receipt,
                ledger=_LedgerLocation(source.database_path.resolve(strict=True)),
                archive_path=archive.database_path.resolve(strict=True),
                replay=replay,
                replay_snapshot=replay_snapshot,
            ),
        )
        return value

    @classmethod
    def require_issued(
        cls,
        value: object,
    ) -> "VerifiedSuccessHandoff":
        """Require a handoff minted by :meth:`admit`, not only its class."""

        _require_handoff_issuance(value)
        return value

    @property
    def replay_root(self) -> str:
        """Resolved replay root bound when the handoff was admitted."""

        issuance = _require_handoff_issuance(self)
        return str(issuance.replay.root)

    def require_replay_shard(
        self,
        shard_id: str,
    ) -> tuple["ReplayStore", "ShardInfo"]:
        """Resolve one exact generation from the admission-time snapshot."""

        issuance = _require_handoff_issuance(self)
        _revalidate_handoff_durability(issuance)
        snapshot = {
            item_shard: (generation, manifest_sha256)
            for item_shard, generation, manifest_sha256 in issuance.replay_snapshot
        }.get(shard_id)
        if snapshot is None:
            raise ValueError(
                "replay shard is not part of the verified episode snapshot"
            )
        expected_generation, expected_manifest_sha256 = snapshot
        info = issuance.replay.get_info(shard_id)
        if info.generation_id != expected_generation:
            raise ValueError("verified replay shard generation has changed")
        if info.manifest_sha256 != expected_manifest_sha256:
            raise ValueError("verified replay shard manifest has changed")
        if info.episode_meta != issuance.episode_meta:
            raise ValueError("replay shard does not match the verified episode")
        if info.goal_id != issuance.verdict.goal_id:
            raise ValueError("replay shard does not match the durable verdict goal")
        return issuance.replay, info

    def to_self_imitation_batch(
        self,
        *,
        shard_id: str,
        start: int = 0,
        stop: int | None = None,
        device: "torch.device | str | None" = None,
    ) -> "VerifiedSelfImitationBatch":
        """Load an episode-bound replay interval into the actor SI contract."""

        from autodidact.actor.imitation import VerifiedSelfImitationBatch

        return VerifiedSelfImitationBatch.from_verified_replay(
            self,
            shard_id=shard_id,
            start=start,
            stop=stop,
            device=device,
        )


_HANDOFF_ISSUANCE_LOCK = RLock()
_HANDOFF_ISSUANCES: dict[
    int,
    tuple[ReferenceType[VerifiedSuccessHandoff], _HandoffIssuance],
] = {}


def _register_handoff_issuance(
    value: VerifiedSuccessHandoff,
    issuance: _HandoffIssuance,
) -> None:
    identity = id(value)

    def discard(released: ReferenceType[VerifiedSuccessHandoff]) -> None:
        with _HANDOFF_ISSUANCE_LOCK:
            current = _HANDOFF_ISSUANCES.get(identity)
            if current is not None and current[0] is released:
                del _HANDOFF_ISSUANCES[identity]

    reference = ref(value, discard)
    with _HANDOFF_ISSUANCE_LOCK:
        _HANDOFF_ISSUANCES[identity] = (reference, issuance)


def _require_handoff_issuance(value: object) -> _HandoffIssuance:
    if type(value) is not VerifiedSuccessHandoff:
        raise TypeError("handoff was not issued from durable receipts")
    with _HANDOFF_ISSUANCE_LOCK:
        registered = _HANDOFF_ISSUANCES.get(id(value))
        if registered is None or registered[0]() is not value:
            raise TypeError("handoff was not issued from durable receipts")
        issuance = registered[1]
    if (
        value.episode_meta != issuance.episode_meta
        or value.verdict != issuance.verdict
        or value.goal_receipt != issuance.goal_receipt
        or value.seed_start_receipt != issuance.seed_start_receipt
        or value.seed_session_receipt != issuance.seed_session_receipt
        or value.verdict_receipt != issuance.verdict_receipt
        or value._replay is not issuance.replay
        or value._replay_snapshot != issuance.replay_snapshot
        or value._authority_token is not _HANDOFF_AUTHORITY_SEAL
    ):
        raise ValueError("handoff provenance changed after durable issuance")
    return issuance


def _revalidate_handoff_durability(issuance: _HandoffIssuance) -> None:
    with open_verified_ledger(issuance.ledger) as reader:
        require_durable_receipt(
            reader,
            issuance.goal_receipt,
            kind="goal",
            payload_type=GoalSpec,
            expected_payload=issuance.goal,
        )
        require_durable_receipt(
            reader,
            issuance.seed_start_receipt,
            kind="seed_session",
            payload_type=SeedSessionRecord,
            expected_payload=issuance.started_session,
        )
        require_durable_receipt(
            reader,
            issuance.seed_session_receipt,
            kind="seed_session",
            payload_type=SeedSessionRecord,
            expected_payload=issuance.completed_session,
        )
        require_durable_receipt(
            reader,
            issuance.verdict_receipt,
            kind="verdict",
            payload_type=Verdict,
            expected_payload=issuance.verdict,
        )
    with FrontierArchive(issuance.archive_path) as archive:
        archive.verify_integrity()
        durable_lineages = tuple(
            lineage
            for lineage in archive.lineages()
            if lineage.lineage_id == issuance.lineage.lineage_id
        )
    if len(durable_lineages) != 1 or durable_lineages[0] != issuance.lineage:
        raise ValueError("handoff lineage no longer matches the durable archive")


@dataclass(frozen=True, slots=True, init=False)
class ContextualControlHint:
    """One bounded compiled macro applicable at exactly one place context."""

    goal: GoalSpec
    command: MacroCommand
    actions: tuple[Action, ...]

    @classmethod
    def compile(
        cls,
        goal: GoalSpec,
        command: MacroCommand,
        compiler: MacroCompiler,
    ) -> "ContextualControlHint":
        if type(goal) is not GoalSpec:
            raise TypeError("goal must be the canonical GoalSpec")
        if not isinstance(command, MacroCommand):
            raise TypeError("command must be a validated MacroCommand")
        if not isinstance(compiler, MacroCompiler):
            raise TypeError("compiler must be a MacroCompiler")
        actions = compiler.compile(command)
        if not actions:
            raise ValueError("a declared-done command cannot be an exploration hint")
        value = object.__new__(cls)
        object.__setattr__(value, "goal", goal)
        object.__setattr__(value, "command", command)
        object.__setattr__(value, "actions", actions)
        return value

    @property
    def place_node(self) -> str:
        return self.goal.context.place_node


@dataclass(frozen=True, slots=True)
class HintMixDecision:
    actions: tuple[Action, ...]
    used_hint: bool
    place_node: str
    save_slot_origin: str | None

    def __post_init__(self) -> None:
        if not self.actions or any(
            type(action) is not Action for action in self.actions
        ):
            raise ValueError("hint mix decisions need non-empty canonical actions")
        if type(self.used_hint) is not bool:
            raise TypeError("used_hint must be a bool")
        _require_opaque(self.place_node, "place_node")
        if self.save_slot_origin is not None:
            _require_opaque(self.save_slot_origin, "save_slot_origin")


class HintBiasMixer:
    """Declare episode provenance, then mix hints at their exact context."""

    def __init__(self, epsilon: float, *, random_source: object | None = None) -> None:
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise TypeError("epsilon must be a finite probability")
        value = float(epsilon)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        source = random.Random() if random_source is None else random_source
        if not callable(getattr(source, "random", None)):
            raise TypeError("random_source must provide random()")
        self._epsilon = value
        self._random = source

    @property
    def s2_enabled(self) -> bool:
        """Whether this mixer can select a hint during the episode."""

        return self._epsilon > 0.0

    def prepare_episode_meta(
        self,
        *,
        episode_id: str,
        config_hash: str,
        adapter: str,
        speed_x: float,
        save_slot_origin: str | None,
    ) -> EpisodeMeta:
        """Tag S2 eligibility before an immutable lineage is minted.

        Provenance is deliberately conservative: a positive epsilon means the
        whole episode is ``hint_biased`` even if no contextual draw eventually
        selects a hint.  ``HintMixDecision.used_hint`` remains the finer-grain
        analysis signal and never rewrites episode provenance after the fact.
        """

        origin = (
            None
            if save_slot_origin is None
            else _require_opaque(save_slot_origin, "save_slot_origin")
        )
        return EpisodeMeta(
            episode_id=_require_opaque(episode_id, "episode_id"),
            source="hint_biased" if self.s2_enabled else "actor",
            config_hash=_require_opaque(config_hash, "config_hash"),
            adapter=_require_opaque(adapter, "adapter"),
            speed_x=_require_speed(speed_x),
            save_slot_origin=origin,
        )

    def mix(
        self,
        actor_action: Action,
        hinted_goal: ContextualControlHint,
        *,
        current_place_node: str,
        current_save_slot: str | None,
    ) -> HintMixDecision:
        if type(actor_action) is not Action:
            raise TypeError("actor_action must be the canonical Action")
        if not isinstance(hinted_goal, ContextualControlHint):
            raise TypeError("hinted_goal must be a compiled ContextualControlHint")
        current = _require_opaque(current_place_node, "current_place_node")
        if current_save_slot is not None:
            current_save_slot = _require_opaque(current_save_slot, "current_save_slot")
        in_context = (
            current == hinted_goal.place_node
            and current_save_slot == hinted_goal.goal.context.save_slot
        )
        use_hint = False
        if in_context and self._epsilon > 0.0:
            draw = float(self._random.random())
            if not math.isfinite(draw) or not 0.0 <= draw < 1.0:
                raise ValueError("random_source.random() must return a value in [0, 1)")
            use_hint = draw < self._epsilon
        return HintMixDecision(
            actions=(hinted_goal.actions if use_hint else (actor_action,)),
            used_hint=use_hint,
            place_node=current,
            save_slot_origin=current_save_slot,
        )


__all__ = [
    "ActiveSeedSessionObserver",
    "ContextualControlHint",
    "HintBiasMixer",
    "HintMixDecision",
    "S1SeedRunner",
    "SeedEvidenceCollector",
    "SeedEvidenceRequest",
    "SeedLedger",
    "SeedLineageScope",
    "SeedPilot",
    "SeedSessionResult",
    "SeedStartController",
    "VerifiedSuccessHandoff",
]
