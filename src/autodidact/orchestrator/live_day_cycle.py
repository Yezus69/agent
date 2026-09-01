"""Live evidence-backed adapters for production day-cycle jobs.

The durable scheduler and :class:`ProductionDayCycleJobs` own callback
ordering, retries, and ledger publication.  This module supplies the concrete
nightly capabilities.  Every result is derived from a freshly verified ledger,
frontier archive, or replay catalog; an empty result means those stores were
actually scanned and contained no eligible input.

The module deliberately does not create replacement labels.  Checker/VLM
verdicts remain the verdict authority, registered intrinsic rewards remain the
intrinsic authority, and reverse-curriculum reset capabilities remain owned by
``ReverseCurriculum``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Protocol

import numpy as np
import torch

from autodidact.actor.imitation import (
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
)
from autodidact.actor.policy import GoalConditionedActor
from autodidact.contracts import EpisodeMeta, GoalSpec, Verdict, VerdictEvidence
from autodidact.culture.director import FrozenHashTextEncoder
from autodidact.culture.judges import PixelClip, VLMClipJudge
from autodidact.culture.transport import CultureClient
from autodidact.culture.reward_registry import (
    IntrinsicSource,
    RegisteredReward,
    RewardRegistry,
)
from autodidact.memory import Ledger, LedgerRecord, SeedSessionRecord
from autodidact.selfplay import (
    EarnedState,
    FrontierArchive,
    ReverseCurriculum,
    ReverseCurriculumLadder,
    SuccessfulTrajectory,
    TierAAnchorReference,
)
from autodidact.worldmodel.replay import (
    ProtectionReason,
    ReplayStore,
    ShardInfo,
)
from autodidact.worldmodel.sequences import (
    AUDIT_FRAME_ARRAY,
    CONTINUE_ARRAY,
    GAME_TIME_MS_ARRAY,
    IS_FIRST_ARRAY,
)

from .day_cycle_jobs import (
    AnchorBackedReplayAuthority,
    LiveDayCycleResult,
    RuntimeDayCycleIntegrityError,
)
from .durable_day_cycle import DayCycleInvocation


_TRAINING_SOURCES = frozenset({"actor", "hint_biased", "director_seed"})
_ACTOR_SOURCES = frozenset({"actor", "hint_biased"})
_FIRST_COURSE_PATTERN = re.compile(r"sm64\.first_course\.[0-9a-f]{24}\Z")
_FIRST_COURSE_NAME = "First agent-reached playable course"
_AGENT_AREA_PATTERN = re.compile(r"sm64\.agent_area\.[0-9a-f]{24}\Z")
_AGENT_AREA_NAME = "Agent-reached playable area"
_RM_SCHEMA_VERSION = "1"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _nonblank(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be a nonblank unpadded string")
    return value


def _nonnegative(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive(value: object, name: str) -> int:
    selected = _nonnegative(value, name)
    if selected == 0:
        raise ValueError(f"{name} must be positive")
    return selected


def _replay_catalog_high_water(shards: Sequence[ShardInfo]) -> str:
    payload = [
        {
            "generation_id": shard.generation_id,
            "manifest_sha256": shard.manifest_sha256,
            "shard_id": shard.shard_id,
            "state_revision": shard.state_revision,
        }
        for shard in sorted(shards, key=lambda item: item.shard_id)
    ]
    return f"replay_catalog:{len(payload)}:sha256:{_sha256(_canonical_bytes(payload))}"


def _combined_high_water(
    ledger_records: Sequence[LedgerRecord],
    ledger_head: str,
    shards: Sequence[ShardInfo],
) -> str:
    return (
        f"ledger:{len(ledger_records)}:{ledger_head};"
        f"{_replay_catalog_high_water(shards)}"
    )


@dataclass(frozen=True, slots=True)
class DurableOutcomeEvidence:
    """One stable verdict joined to its exact internal replay generation."""

    goal_record: LedgerRecord
    verdict_record: LedgerRecord
    goal: GoalSpec
    verdict: Verdict
    episode_meta: EpisodeMeta
    shards: tuple[ShardInfo, ...]


@dataclass(frozen=True, slots=True)
class DurableEvidenceScan:
    records: tuple[LedgerRecord, ...]
    ledger_head_sha256: str
    shards: tuple[ShardInfo, ...]
    eligible: tuple[DurableOutcomeEvidence, ...]
    verdicts_seen: int
    unstable_histories: int
    undecided_histories: int
    missing_goal: int
    missing_or_unsealed_replay: int
    missing_provenance_receipt: int


class DurableOutcomeScanner:
    """Join only internally generated, durable, stable outcome evidence."""

    def __init__(
        self,
        ledger: Ledger,
        archive: FrontierArchive,
        replay: ReplayStore,
    ) -> None:
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be the configured Ledger")
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be the configured FrontierArchive")
        if not isinstance(replay, ReplayStore):
            raise TypeError("replay must be the configured ReplayStore")
        self.ledger = ledger
        self.archive = archive
        self.replay = replay

    def scan(self) -> DurableEvidenceScan:
        ledger_verification = self.ledger.verify_integrity()
        self.archive.verify_integrity()
        records = self.ledger.records()
        # The ledger legitimately grows while the runtime lives - a crashed
        # nightly resumes at boot alongside live collection, which made a
        # frozen-count assertion poison every restart. The verified chain up
        # to its own head is the authority; the scan simply bounds itself to
        # those records and ignores later appends.
        if len(records) < ledger_verification.record_count:
            raise RuntimeDayCycleIntegrityError(
                "verified ledger shrank during durable outcome scan"
            )
        records = records[: ledger_verification.record_count]
        shards = self.replay.list_shards()
        goals = self._goals(records)
        seed_sessions = tuple(
            record
            for record in records
            if record.kind == "seed_session"
            and isinstance(record.payload, SeedSessionRecord)
        )
        archive_lineages = self.archive.lineages()
        grouped_shards: dict[tuple[str, str], list[ShardInfo]] = defaultdict(list)
        for shard in shards:
            if (
                shard.episode_meta.source in _TRAINING_SOURCES
                and shard.goal_id is not None
                and SELF_IMITATION_RETURN_ARRAY not in shard.array_names
            ):
                grouped_shards[(shard.episode_meta.episode_id, shard.goal_id)].append(
                    shard
                )

        verdict_groups: dict[tuple[str, str], list[LedgerRecord]] = defaultdict(list)
        for record in records:
            if record.kind != "verdict":
                continue
            if not isinstance(record.payload, Verdict):
                raise RuntimeDayCycleIntegrityError(
                    "verdict ledger row has the wrong payload type"
                )
            verdict_groups[(record.payload.episode_id, record.payload.goal_id)].append(
                record
            )

        eligible: list[DurableOutcomeEvidence] = []
        unstable = 0
        undecided = 0
        missing_goal = 0
        missing_replay = 0
        missing_provenance = 0
        for identity, history in sorted(verdict_groups.items()):
            verdicts = tuple(record.payload for record in history)
            if any(not isinstance(verdict, Verdict) for verdict in verdicts):
                raise AssertionError("verdict group payload type changed")
            latest_record = history[-1]
            latest = latest_record.payload
            assert isinstance(latest, Verdict)
            decisive = tuple(
                verdict.result for verdict in verdicts if verdict.result != "undecided"
            )
            if latest.result == "undecided":
                undecided += 1
                continue
            if (
                any(verdict.flips != 0 for verdict in verdicts)
                or len(set(decisive)) != 1
            ):
                unstable += 1
                continue
            goal_record = goals.get(latest.goal_id)
            if goal_record is None or goal_record.sequence >= latest_record.sequence:
                missing_goal += 1
                continue
            goal = goal_record.payload
            assert isinstance(goal, GoalSpec)
            source_shards = tuple(
                sorted(
                    grouped_shards.get(identity, ()),
                    key=lambda item: (item.created_ns, item.shard_id),
                )
            )
            if not source_shards or not self._sealed_episode(source_shards):
                missing_replay += 1
                continue
            meta = source_shards[0].episode_meta
            if any(
                shard.episode_meta != meta or shard.goal_id != latest.goal_id
                for shard in source_shards
            ):
                raise RuntimeDayCycleIntegrityError(
                    "one durable episode has ambiguous replay provenance"
                )
            if not self._has_provenance_receipt(
                meta,
                goal,
                latest_record,
                seed_sessions,
                archive_lineages,
            ):
                missing_provenance += 1
                continue
            eligible.append(
                DurableOutcomeEvidence(
                    goal_record=goal_record,
                    verdict_record=latest_record,
                    goal=goal,
                    verdict=latest,
                    episode_meta=meta,
                    shards=source_shards,
                )
            )
        return DurableEvidenceScan(
            records=records,
            ledger_head_sha256=ledger_verification.head_hash,
            shards=shards,
            eligible=tuple(eligible),
            verdicts_seen=sum(len(history) for history in verdict_groups.values()),
            unstable_histories=unstable,
            undecided_histories=undecided,
            missing_goal=missing_goal,
            missing_or_unsealed_replay=missing_replay,
            missing_provenance_receipt=missing_provenance,
        )

    @staticmethod
    def _goals(records: Sequence[LedgerRecord]) -> dict[str, LedgerRecord]:
        grouped: dict[str, list[LedgerRecord]] = defaultdict(list)
        for record in records:
            if record.kind == "goal":
                if not isinstance(record.payload, GoalSpec):
                    raise RuntimeDayCycleIntegrityError(
                        "goal ledger row has the wrong payload type"
                    )
                grouped[record.payload.goal_id].append(record)
        selected: dict[str, LedgerRecord] = {}
        for goal_id, matches in grouped.items():
            first = matches[0]
            if any(record.payload != first.payload for record in matches[1:]):
                raise RuntimeDayCycleIntegrityError(
                    f"durable goal identity {goal_id!r} is ambiguous"
                )
            selected[goal_id] = first
        return selected

    def _sealed_episode(self, shards: Sequence[ShardInfo]) -> bool:
        first_flags: list[np.ndarray] = []
        continues: list[np.ndarray] = []
        for shard in shards:
            if not {IS_FIRST_ARRAY, CONTINUE_ARRAY} <= set(shard.array_names):
                return False
            with self.replay.open_sample(shard) as opened:
                reset = np.array(opened[IS_FIRST_ARRAY], copy=True)
                continuation = np.array(opened[CONTINUE_ARRAY], copy=True)
            if reset.shape != (shard.step_count,) or continuation.shape != (
                shard.step_count,
            ):
                raise RuntimeDayCycleIntegrityError(
                    "replay reset/continuation arrays have invalid shapes"
                )
            if not np.isin(reset, (False, True, 0, 1)).all():
                raise RuntimeDayCycleIntegrityError("replay reset flags are invalid")
            if not np.isin(continuation, (0.0, 1.0)).all():
                raise RuntimeDayCycleIntegrityError(
                    "replay continuation labels are invalid"
                )
            first_flags.append(reset.astype(np.bool_, copy=False))
            continues.append(continuation.astype(np.float32, copy=False))
        reset_all = np.concatenate(first_flags)
        continue_all = np.concatenate(continues)
        return bool(
            reset_all[0]
            and int(np.count_nonzero(reset_all)) == 1
            and continue_all[-1] == 0.0
            and bool(np.all(continue_all[:-1] == 1.0))
        )

    @staticmethod
    def _has_provenance_receipt(
        meta: EpisodeMeta,
        goal: GoalSpec,
        verdict_record: LedgerRecord,
        seed_sessions: Sequence[LedgerRecord],
        archive_lineages: Sequence[object],
    ) -> bool:
        matching_lineages = tuple(
            lineage
            for lineage in archive_lineages
            if getattr(lineage, "episode_meta", None) == meta
        )
        if len(matching_lineages) != 1:
            return False
        if meta.source in _ACTOR_SOURCES:
            return True
        if meta.source != "director_seed":
            return False
        matching_sessions = tuple(
            record
            for record in seed_sessions
            if isinstance(record.payload, SeedSessionRecord)
            and record.payload.episode_ids == (meta.episode_id,)
            and record.payload.goal_ids == (goal.goal_id,)
        )
        by_session: dict[str, list[LedgerRecord]] = defaultdict(list)
        for record in matching_sessions:
            assert isinstance(record.payload, SeedSessionRecord)
            by_session[record.payload.session_id].append(record)
        valid_sessions = 0
        for session_id, records in by_session.items():
            started = tuple(
                record
                for record in records
                if record.event_id == f"seed_session_start:{session_id}"
            )
            completed = tuple(
                record
                for record in records
                if record.event_id == f"seed_session:{session_id}"
            )
            if (
                len(started) == 1
                and len(completed) == 1
                and started[0].sequence < completed[0].sequence
                and started[0].sequence < verdict_record.sequence
            ):
                valid_sessions += 1
        return valid_sessions == 1


class DurableOutcomeRejudge(Protocol):
    def __call__(self, evidence: DurableOutcomeEvidence) -> Verdict: ...


class _CaptureOnlyVerdictLedger:
    """Capture one VLM judge write without exposing the production ledger."""

    def __init__(self) -> None:
        self._captured: list[tuple[Verdict, str | None]] = []

    def reset(self) -> None:
        self._captured.clear()

    def append_verdict(
        self,
        verdict: Verdict,
        *,
        event_id: str | None = None,
    ) -> object:
        if not isinstance(verdict, Verdict):
            raise TypeError("captured VLM payload must be a Verdict")
        self._captured.append((verdict, event_id))
        return verdict

    def one(self) -> tuple[Verdict, str | None]:
        if len(self._captured) != 1:
            raise RuntimeDayCycleIntegrityError(
                "accepted VLM judge did not emit exactly one captured verdict"
            )
        return self._captured[0]


class VLMReplayOutcomeRejudge:
    """Persist an Auditor verdict backed by an accepted VLM replay judgment.

    ``VLMClipJudge`` normally appends its model-authored ``source='vlm'``
    verdict.  A nightly audit is a distinct authority, so this adapter gives
    the judge a capture-only ledger and appends exactly one wrapped
    ``source='auditor'`` verdict to the configured durable ledger.
    """

    def __init__(
        self,
        client: CultureClient,
        ledger: Ledger,
        replay: ReplayStore,
    ) -> None:
        if not isinstance(client, CultureClient):
            raise TypeError("client must be the accepted CultureClient")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be the configured Ledger")
        if not isinstance(replay, ReplayStore):
            raise TypeError("replay must be the configured ReplayStore")
        self._capture = _CaptureOnlyVerdictLedger()
        self._judge = VLMClipJudge(client, ledger=self._capture)
        self._ledger = ledger
        self._authority = {
            "backend": client.spec.backend,
            "model_id": client.spec.model_id,
            "revision": client.spec.revision,
        }
        self.replay = replay
        self._lock = RLock()

    def __call__(self, evidence: DurableOutcomeEvidence) -> Verdict:
        if not isinstance(evidence, DurableOutcomeEvidence):
            raise TypeError("evidence must be DurableOutcomeEvidence")
        frames: list[np.ndarray] = []
        times: list[np.ndarray] = []
        for shard in evidence.shards:
            if not {AUDIT_FRAME_ARRAY, GAME_TIME_MS_ARRAY} <= set(shard.array_names):
                raise RuntimeDayCycleIntegrityError(
                    "Auditor re-judgment requires exact frame_u8/t_game_ms replay"
                )
            with self.replay.open_sample(shard) as opened:
                shard_frames = np.array(opened[AUDIT_FRAME_ARRAY], copy=True)
                shard_times = np.array(opened[GAME_TIME_MS_ARRAY], copy=True)
            if (
                shard_frames.shape != (shard.step_count, 90, 160, 3)
                or shard_frames.dtype != np.dtype(np.uint8)
                or shard_times.shape != (shard.step_count,)
                or shard_times.dtype.kind not in "iu"
            ):
                raise RuntimeDayCycleIntegrityError(
                    "Auditor replay frames or timestamps are malformed"
                )
            frames.append(shard_frames)
            times.append(shard_times.astype(np.int64, copy=False))
        all_frames = np.concatenate(frames)
        all_times = np.concatenate(times)
        if bool(np.any(all_times < 0)) or bool(np.any(np.diff(all_times) <= 0)):
            raise RuntimeDayCycleIntegrityError(
                "Auditor replay timestamps are not one strict game-time sequence"
            )
        center = max(item.t_ms for item in evidence.verdict.evidence)
        before = int(round(float(evidence.goal.verify.clip_pre_s) * 1_000.0))
        after = int(round(float(evidence.goal.verify.clip_post_s) * 1_000.0))
        indexes = np.flatnonzero(
            (all_times >= center - before) & (all_times <= center + after)
        )
        if indexes.size == 0 or center not in frozenset(
            int(all_times[index]) for index in indexes.tolist()
        ):
            raise RuntimeDayCycleIntegrityError(
                "Auditor cannot reconstruct the verdict's exact outcome clip"
            )
        clip = PixelClip(
            frame_seq=np.ascontiguousarray(all_frames[indexes], dtype=np.uint8),
            t_game_ms=tuple(int(all_times[index]) for index in indexes.tolist()),
        )
        with self._lock:
            self._capture.reset()
            judgment = self._judge.evaluate(
                evidence.goal,
                evidence.episode_meta.episode_id,
                clip,
            )
            captured, captured_event_id = self._capture.one()
            if captured != judgment.verdict or captured_event_id is None:
                raise RuntimeDayCycleIntegrityError(
                    "captured VLM judgment does not match the accepted judge result"
                )
            audited = Verdict(
                goal_id=captured.goal_id,
                episode_id=captured.episode_id,
                result=captured.result,
                confidence=captured.confidence,
                source="auditor",
                evidence=tuple(
                    VerdictEvidence(
                        t_ms=item.t_ms,
                        note=(
                            "Auditor VLM replay re-judgment: "
                            + json.dumps(
                                {
                                    "authority": self._authority,
                                    "clip_sha256": judgment.clip_digest,
                                    "vlm_evidence": item.note,
                                    "vlm_event_id": captured_event_id,
                                },
                                allow_nan=False,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                sort_keys=True,
                            )
                        ),
                    )
                    for item in captured.evidence
                ),
                flips=captured.flips,
            )
            envelope = {
                "auditor_verdict": audited.model_dump(mode="json"),
                "authority": self._authority,
                "clip_sha256": judgment.clip_digest,
                "underlying_vlm_event_id": captured_event_id,
                "underlying_vlm_verdict": captured.model_dump(mode="json"),
                "version": 1,
            }
            event_digest = _sha256(_canonical_bytes(envelope))
            self._ledger.append_verdict(
                audited,
                event_id=(f"verdict:auditor:{judgment.clip_digest}:{event_digest}"),
            )
            return audited


class DurableEvidenceAuditor:
    """Re-judge stable checker/VLM receipts and verify agreeing replay."""

    def __init__(
        self,
        scanner: DurableOutcomeScanner,
        rejudge: DurableOutcomeRejudge,
    ) -> None:
        if not isinstance(scanner, DurableOutcomeScanner):
            raise TypeError("scanner must be DurableOutcomeScanner")
        if not callable(rejudge):
            raise TypeError("rejudge must be a callable durable outcome Auditor")
        self.scanner = scanner
        self.rejudge = rejudge

    def run_auditor(self, invocation: DayCycleInvocation) -> LiveDayCycleResult:
        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        scan = self.scanner.scan()
        newly_protected = 0
        newly_verified = 0
        audited_shards = 0
        disagreements = 0
        stale_references = 0
        for evidence in scan.eligible:
            audited = self.rejudge(evidence)
            if not isinstance(audited, Verdict):
                raise TypeError("durable outcome Auditor must return a Verdict")
            if (
                audited.goal_id != evidence.goal.goal_id
                or audited.episode_id != evidence.episode_meta.episode_id
                or audited.source != "auditor"
            ):
                raise RuntimeDayCycleIntegrityError(
                    "Auditor verdict does not name the exact goal/episode authority"
                )
            durable_audits = tuple(
                record
                for record in self.scanner.ledger.records(kind="verdict")
                if record.payload == audited
            )
            if not durable_audits:
                raise RuntimeDayCycleIntegrityError(
                    "Auditor returned a verdict without a durable ledger receipt"
                )
            agrees = (
                audited.result == evidence.verdict.result
                and audited.result != "undecided"
                and audited.flips == 0
            )
            disagreements += int(not agrees)
            for snapshot in evidence.shards:
                current = self.scanner.replay.get_info(snapshot.shard_id)
                if (
                    current.generation_id != snapshot.generation_id
                    or current.manifest_sha256 != snapshot.manifest_sha256
                ):
                    # Generations legitimately advance while the runtime lives
                    # (stamping and retention annotations bump them); overnight
                    # drift between admission and audit is expected operation,
                    # not corruption. Treating it as a terminal integrity error
                    # killed the third M0.5 soak at its first nightly window.
                    stale_references += 1
                    continue
                was_protected = current.retention.has_verdict
                was_verified = current.training.verified
                protected = self.scanner.replay.protect(
                    current,
                    ProtectionReason.VERDICT,
                )
                verified = self.scanner.replay.update_training_signals(
                    protected,
                    verified=agrees,
                )
                if verified.generation_id != snapshot.generation_id:
                    raise RuntimeDayCycleIntegrityError(
                        "Auditor replay annotation changed shard generation"
                    )
                newly_protected += int(not was_protected)
                newly_verified += int(agrees and not was_verified)
                audited_shards += 1
        after_verification = self.scanner.ledger.verify_integrity()
        after_records = self.scanner.ledger.records()
        after = self.scanner.replay.list_shards()
        counts = {
            "actor_outcomes": sum(
                item.episode_meta.source in _ACTOR_SOURCES for item in scan.eligible
            ),
            "audited_outcomes": len(scan.eligible),
            "audited_shards": audited_shards,
            "eligible_inputs": len(scan.eligible),
            "missing_goal": scan.missing_goal,
            "missing_or_unsealed_replay": scan.missing_or_unsealed_replay,
            "missing_provenance_receipt": scan.missing_provenance_receipt,
            "newly_protected_shards": newly_protected,
            "newly_verified_shards": newly_verified,
            "rejudge_disagreements": disagreements,
            "rejudged_outcomes": len(scan.eligible),
            "stale_replay_references": stale_references,
            "seed_outcomes": sum(
                item.episode_meta.source == "director_seed" for item in scan.eligible
            ),
            "undecided_histories": scan.undecided_histories,
            "unstable_histories": scan.unstable_histories,
            "verdicts_seen": scan.verdicts_seen,
        }
        return LiveDayCycleResult(
            component="durable_checker_vlm_evidence_auditor",
            status=("completed" if scan.eligible else "skipped_no_eligible_inputs"),
            counts=counts,
            high_water=_combined_high_water(
                after_records,
                after_verification.head_hash,
                after,
            ),
            details={
                "authority": (
                    "stable checker/VLM receipts plus an Auditor-wrapped accepted "
                    "VLM replay re-judgment"
                ),
                "mutation": "verdict retention and agreement-gated verified replay annotations",
            },
        )


class FrozenGoalEmbeddingProvider:
    """The accepted frozen 256-wide text representation for durable goals."""

    def __init__(self) -> None:
        self._encoder = FrozenHashTextEncoder(
            256,
            namespace="autodidact-director-text-v1",
        )

    def embed_goal(self, goal: GoalSpec) -> np.ndarray:
        if not isinstance(goal, GoalSpec):
            raise TypeError("goal must be the canonical GoalSpec")
        value = self._encoder.encode(goal.text)
        result = np.array(value.detach().cpu().numpy(), dtype=np.float32, copy=True)
        if result.shape != (256,) or not np.isfinite(result).all():
            raise RuntimeDayCycleIntegrityError(
                "frozen goal encoder returned an invalid embedding"
            )
        result.setflags(write=False)
        return result


class ReplayVerdictDurationProvider:
    """Resolve a verdict duration from exact persisted game-time rows."""

    def __init__(self, replay: ReplayStore) -> None:
        if not isinstance(replay, ReplayStore):
            raise TypeError("replay must be the configured ReplayStore")
        self.replay = replay

    def duration_ms_for(self, goal: GoalSpec, verdict: Verdict) -> int:
        self._validate_request(goal, verdict)
        shards = self._source_shards(verdict.episode_id, verdict.goal_id)
        if not shards:
            raise RuntimeDayCycleIntegrityError(
                "verdict has no exact durable source replay"
            )
        source_identity = self._source_identity(shards)
        duration_ms = self._duration_ms_for_shards(verdict, shards)
        self._require_source_catalog(
            verdict.episode_id,
            verdict.goal_id,
            source_identity,
        )
        return duration_ms

    def has_exact_source(self, goal: GoalSpec, verdict: Verdict) -> bool:
        """Report only whether the immutable catalog has the direct goal key."""

        self._validate_request(goal, verdict)
        return bool(self._source_shards(verdict.episode_id, verdict.goal_id))

    def duration_ms_for_anchor(
        self,
        goal: GoalSpec,
        verdict: Verdict,
        authority: AnchorBackedReplayAuthority,
    ) -> int:
        """Resolve a standing verdict through its exact seed replay receipt."""

        self._validate_request(goal, verdict)
        if not isinstance(authority, AnchorBackedReplayAuthority):
            raise TypeError("authority must be an AnchorBackedReplayAuthority")
        if (
            authority.episode_meta.episode_id != verdict.episode_id
            or authority.source_goal_id == verdict.goal_id
        ):
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed replay authority does not name the verdict episode"
            )
        shards = self._source_shards(
            verdict.episode_id,
            authority.source_goal_id,
        )
        if not shards:
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed verdict has no exact durable seed replay"
            )
        source_identity = self._source_identity(shards)
        if source_identity != authority.source_identity:
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed replay catalog changed from its durable audit"
            )
        if any(shard.episode_meta != authority.episode_meta for shard in shards):
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed replay disagrees with its durable episode lineage"
            )
        final = shards[-1]
        if AUDIT_FRAME_ARRAY not in final.immutable_array_names:
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed replay lacks an immutable terminal audit frame"
            )
        with self.replay.open_sample(final) as opened:
            terminal_audit = np.array(opened[AUDIT_FRAME_ARRAY], copy=True)
        if (
            terminal_audit.dtype != np.dtype(np.uint8)
            or terminal_audit.shape != (final.step_count, 90, 160, 3)
            or _sha256(terminal_audit[-1].tobytes(order="C"))
            != authority.terminal_audit_sha256
        ):
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed replay terminal audit frame changed"
            )
        duration_ms = self._duration_ms_for_shards(
            verdict,
            shards,
            expected_terminal_t_game_ms=authority.terminal_t_game_ms,
        )
        self._require_source_catalog(
            verdict.episode_id,
            authority.source_goal_id,
            authority.source_identity,
        )
        return duration_ms

    @staticmethod
    def _validate_request(goal: GoalSpec, verdict: Verdict) -> None:
        if not isinstance(goal, GoalSpec):
            raise TypeError("goal must be the canonical GoalSpec")
        if not isinstance(verdict, Verdict):
            raise TypeError("verdict must be the canonical Verdict")
        if verdict.goal_id != goal.goal_id:
            raise ValueError("verdict does not name the supplied goal")
        if verdict.result == "undecided" or verdict.flips != 0:
            raise RuntimeDayCycleIntegrityError(
                "verdict is not a stable decisive duration input"
            )

    def _source_shards(
        self,
        episode_id: str,
        goal_id: str,
    ) -> tuple[ShardInfo, ...]:
        return tuple(
            sorted(
                (
                    shard
                    for shard in self.replay.list_shards()
                    if shard.episode_meta.episode_id == episode_id
                    and shard.goal_id == goal_id
                    and shard.episode_meta.source in _TRAINING_SOURCES
                    and SELF_IMITATION_RETURN_ARRAY not in shard.array_names
                ),
                key=lambda item: (item.created_ns, item.shard_id),
            )
        )

    @staticmethod
    def _source_identity(
        shards: tuple[ShardInfo, ...],
    ) -> tuple[tuple[str, str, str], ...]:
        return tuple(
            (shard.shard_id, shard.generation_id, shard.manifest_sha256)
            for shard in shards
        )

    def _require_source_catalog(
        self,
        episode_id: str,
        goal_id: str,
        expected: tuple[tuple[str, str, str], ...],
    ) -> None:
        """Reject a raw source append or replacement concurrent with array reads."""

        current = self._source_identity(self._source_shards(episode_id, goal_id))
        if current != expected:
            raise RuntimeDayCycleIntegrityError(
                "verdict replay source catalog changed while arrays were read"
            )

    def _duration_ms_for_shards(
        self,
        verdict: Verdict,
        shards: tuple[ShardInfo, ...],
        *,
        expected_terminal_t_game_ms: int | None = None,
    ) -> int:
        if not shards:
            raise AssertionError("duration shard validation requires replay input")
        episode_meta = shards[0].episode_meta
        if any(shard.episode_meta != episode_meta for shard in shards[1:]):
            raise RuntimeDayCycleIntegrityError(
                "verdict replay has ambiguous episode provenance"
            )
        times: list[np.ndarray] = []
        continuation: list[np.ndarray] = []
        resets: list[np.ndarray] = []
        for shard in shards:
            if not {
                GAME_TIME_MS_ARRAY,
                CONTINUE_ARRAY,
                IS_FIRST_ARRAY,
            } <= set(shard.array_names):
                raise RuntimeDayCycleIntegrityError(
                    "verdict replay lacks exact t_game_ms/continue/is_first arrays"
                )
            with self.replay.open_sample(shard) as opened:
                shard_times = np.array(opened[GAME_TIME_MS_ARRAY], copy=True)
                shard_continue = np.array(opened[CONTINUE_ARRAY], copy=True)
                shard_resets = np.array(opened[IS_FIRST_ARRAY], copy=True)
            if (
                shard_times.shape != (shard.step_count,)
                or shard_times.dtype.kind not in "iu"
                or shard_continue.shape != (shard.step_count,)
                or shard_resets.shape != (shard.step_count,)
            ):
                raise RuntimeDayCycleIntegrityError(
                    "verdict replay time/continue/reset arrays are malformed"
                )
            times.append(shard_times.astype(np.int64, copy=False))
            continuation.append(shard_continue.astype(np.float32, copy=False))
            resets.append(shard_resets)
        timeline = np.concatenate(times)
        continues = np.concatenate(continuation)
        is_first = np.concatenate(resets)
        if (
            bool(np.any(timeline < 0))
            or bool(np.any(np.diff(timeline) <= 0))
            or not np.isin(continues, (0.0, 1.0)).all()
            or not np.isin(is_first, (False, True, 0, 1)).all()
            or not bool(is_first[0])
            or int(np.count_nonzero(is_first)) != 1
            or continues[-1] != 0.0
            or bool(np.any(continues[:-1] != 1.0))
        ):
            raise RuntimeDayCycleIntegrityError(
                "verdict replay is ambiguous or not a sealed episode"
            )
        if (
            expected_terminal_t_game_ms is not None
            and int(timeline[-1]) != expected_terminal_t_game_ms
        ):
            raise RuntimeDayCycleIntegrityError(
                "anchor-backed replay terminal time changed from its durable audit"
            )
        evidence_times = tuple(item.t_ms for item in verdict.evidence)
        available = frozenset(int(value) for value in timeline.tolist())
        if any(timestamp not in available for timestamp in evidence_times):
            raise RuntimeDayCycleIntegrityError(
                "verdict evidence does not reference an exact replay timestamp"
            )
        duration = max(evidence_times) - int(timeline[0])
        if duration < 0:
            raise RuntimeDayCycleIntegrityError(
                "verdict evidence predates its durable episode"
            )
        return duration


class Sm64KnownCourseResolver:
    """Conservatively partition exact places established by runtime gates."""

    def course_id_for(self, entry: EarnedState) -> str:
        if not isinstance(entry, EarnedState):
            raise TypeError("entry must be a FrontierArchive EarnedState")
        node = entry.place_node
        reference = entry.return_reference
        recognized_name = (
            _FIRST_COURSE_PATTERN.fullmatch(node.node_id) is not None
            and node.name == _FIRST_COURSE_NAME
        ) or (
            _AGENT_AREA_PATTERN.fullmatch(node.node_id) is not None
            and node.name == _AGENT_AREA_NAME
        )
        if (
            recognized_name
            and isinstance(reference, TierAAnchorReference)
            and reference.runtime_lineage.place_node == node.node_id
            and reference.runtime_lineage.episode_meta.source in _TRAINING_SOURCES
        ):
            # The binary scene gate proves playable in-course control, not a
            # stable SM64 course identity. Reset ancestry is also insufficient:
            # an episode may exit or warp after restore. Until learned course
            # evidence exists, each node is its own conservative partition;
            # this can split a course but can never falsely merge two courses.
            return node.node_id
        raise RuntimeDayCycleIntegrityError(
            f"unknown SM64 place/course identity {entry.place_node.node_id!r}"
        )


@dataclass(frozen=True, slots=True)
class IntrinsicReplayReference:
    shard_id: str
    generation_id: str
    manifest_sha256: str
    start: int
    stop: int

    def __post_init__(self) -> None:
        _nonblank(self.shard_id, "shard_id")
        _nonblank(self.generation_id, "generation_id")
        if re.fullmatch(r"[0-9a-f]{64}", self.manifest_sha256) is None:
            raise ValueError("manifest_sha256 must be lowercase SHA-256")
        start = _nonnegative(self.start, "start")
        stop = _positive(self.stop, "stop")
        if stop <= start:
            raise ValueError("intrinsic replay interval must be nonempty")


class DurableRMLabelStore:
    """FULL-synchronous immutable verdict/intrinsic RM label materialization."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve(strict=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA busy_timeout=30000")
            self._initialize()
        except BaseException:
            self._connection.close()
            raise

    def _initialize(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS rm_metadata(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS intrinsic_evidence(
                    evidence_id TEXT PRIMARY KEY,
                    channel TEXT NOT NULL,
                    reward_step INTEGER NOT NULL CHECK(reward_step >= 0),
                    replay_json TEXT NOT NULL,
                    tensor_npy BLOB NOT NULL,
                    tensor_sha256 TEXT NOT NULL CHECK(length(tensor_sha256) = 64),
                    payload_sha256 TEXT NOT NULL CHECK(length(payload_sha256) = 64),
                    sequence INTEGER NOT NULL UNIQUE
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS rm_labels(
                    label_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN ('verdict','intrinsic')),
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL CHECK(length(payload_sha256) = 64)
                ) WITHOUT ROWID;
                CREATE TRIGGER IF NOT EXISTS intrinsic_evidence_no_update
                BEFORE UPDATE ON intrinsic_evidence
                BEGIN SELECT RAISE(ABORT, 'intrinsic evidence is immutable'); END;
                CREATE TRIGGER IF NOT EXISTS intrinsic_evidence_no_delete
                BEFORE DELETE ON intrinsic_evidence
                BEGIN SELECT RAISE(ABORT, 'intrinsic evidence is immutable'); END;
                CREATE TRIGGER IF NOT EXISTS rm_labels_no_update
                BEFORE UPDATE ON rm_labels
                BEGIN SELECT RAISE(ABORT, 'RM labels are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS rm_labels_no_delete
                BEFORE DELETE ON rm_labels
                BEGIN SELECT RAISE(ABORT, 'RM labels are immutable'); END;
                COMMIT;
                """
            )
            row = self._connection.execute(
                "SELECT value FROM rm_metadata WHERE key='schema_version'"
            ).fetchone()
            if row is None:
                self._connection.execute(
                    "INSERT INTO rm_metadata(key,value) VALUES('schema_version',?)",
                    (_RM_SCHEMA_VERSION,),
                )
            elif str(row[0]) != _RM_SCHEMA_VERSION:
                raise RuntimeDayCycleIntegrityError(
                    "unsupported durable RM label schema"
                )
            self.verify_integrity()

    def record_intrinsic(
        self,
        evidence_id: str,
        reward: RegisteredReward,
        *,
        registry: RewardRegistry,
        replay: ReplayStore,
        references: Sequence[IntrinsicReplayReference],
    ) -> bool:
        selected_id = _nonblank(evidence_id, "evidence_id")
        if not isinstance(registry, RewardRegistry):
            raise TypeError("registry must be RewardRegistry")
        if not isinstance(replay, ReplayStore):
            raise TypeError("replay must be ReplayStore")
        if type(reward) is not RegisteredReward:
            raise TypeError("reward must be a RegisteredReward")
        refs = tuple(references)
        if not refs or not all(
            isinstance(item, IntrinsicReplayReference) for item in refs
        ):
            raise ValueError("references must contain IntrinsicReplayReference values")
        if len(reward.channels) != 1 or len(reward.steps) != 1:
            raise ValueError("intrinsic evidence must name exactly one reward channel")
        channel = registry.registration(reward.channels[0])
        if not isinstance(channel.source, IntrinsicSource):
            raise ValueError("RM intrinsic evidence requires an intrinsic channel")
        tensor = registry.tensor(reward).detach().to(device="cpu").contiguous()
        if tensor.ndim != 2 or tensor.shape[0] != len(refs):
            raise ValueError(
                "intrinsic tensor needs one leading row per replay reference"
            )
        for row, reference in enumerate(refs):
            info = replay.get_info(reference.shard_id)
            if (
                info.generation_id != reference.generation_id
                or info.manifest_sha256 != reference.manifest_sha256
                or reference.stop > info.step_count
                or tensor.shape[1] < reference.stop - reference.start
            ):
                raise RuntimeDayCycleIntegrityError(
                    f"intrinsic replay reference {row} is stale or out of bounds"
                )
            # Identity checks above suffice: the learner digest-verified these
            # exact shards through the sampling path within this same update;
            # re-opening here re-hashed gigabytes per update on the hot path.
        buffer = io.BytesIO()
        np.save(buffer, tensor.numpy(), allow_pickle=False)
        tensor_npy = buffer.getvalue()
        replay_payload = [
            {
                "generation_id": item.generation_id,
                "manifest_sha256": item.manifest_sha256,
                "shard_id": item.shard_id,
                "start": item.start,
                "stop": item.stop,
            }
            for item in refs
        ]
        replay_json = _canonical_bytes(replay_payload).decode("utf-8")
        envelope = {
            "channel": channel.channel,
            "evidence_id": selected_id,
            "replay": replay_payload,
            "reward_step": reward.steps[0],
            "tensor_sha256": _sha256(tensor_npy),
        }
        payload_sha256 = _sha256(_canonical_bytes(envelope))
        values = (
            selected_id,
            channel.channel,
            reward.steps[0],
            replay_json,
            tensor_npy,
            envelope["tensor_sha256"],
            payload_sha256,
        )
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                existing = self._connection.execute(
                    "SELECT * FROM intrinsic_evidence WHERE evidence_id=?",
                    (selected_id,),
                ).fetchone()
                if existing is not None:
                    actual = tuple(
                        existing[name]
                        for name in (
                            "evidence_id",
                            "channel",
                            "reward_step",
                            "replay_json",
                            "tensor_npy",
                            "tensor_sha256",
                            "payload_sha256",
                        )
                    )
                    if actual != values:
                        raise RuntimeDayCycleIntegrityError(
                            "intrinsic evidence id names different registered reward"
                        )
                    self._connection.execute("COMMIT")
                    return False
                row = self._connection.execute(
                    "SELECT COALESCE(MAX(sequence),0)+1 FROM intrinsic_evidence"
                ).fetchone()
                assert row is not None
                self._connection.execute(
                    """
                    INSERT INTO intrinsic_evidence(
                        evidence_id,channel,reward_step,replay_json,tensor_npy,
                        tensor_sha256,payload_sha256,sequence
                    ) VALUES(?,?,?,?,?,?,?,?)
                    """,
                    (*values, int(row[0])),
                )
                self._connection.execute("COMMIT")
                return True
            except BaseException:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise

    def intrinsic_rows(self) -> tuple[sqlite3.Row, ...]:
        with self._lock:
            return tuple(
                self._connection.execute(
                    "SELECT * FROM intrinsic_evidence ORDER BY sequence"
                ).fetchall()
            )

    def insert_label(
        self,
        label_id: str,
        kind: str,
        payload: Mapping[str, object],
    ) -> bool:
        content = _canonical_bytes(dict(payload))
        digest = _sha256(content)
        values = (
            _nonblank(label_id, "label_id"),
            kind,
            content.decode("utf-8"),
            digest,
        )
        with self._lock:
            existing = self._connection.execute(
                "SELECT kind,payload_json,payload_sha256 FROM rm_labels WHERE label_id=?",
                (values[0],),
            ).fetchone()
            if existing is not None:
                if tuple(existing) != values[1:]:
                    raise RuntimeDayCycleIntegrityError(
                        "RM label identity names different evidence"
                    )
                return False
            self._connection.execute(
                "INSERT INTO rm_labels(label_id,kind,payload_json,payload_sha256) VALUES(?,?,?,?)",
                values,
            )
            return True

    def label_count(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT COUNT(*) FROM rm_labels").fetchone()
        assert row is not None
        return int(row[0])

    def verify_integrity(self) -> None:
        with self._lock:
            result = self._connection.execute("PRAGMA integrity_check").fetchone()
            foreign = self._connection.execute("PRAGMA foreign_key_check").fetchall()
        if result is None or result[0] != "ok" or foreign:
            raise RuntimeDayCycleIntegrityError("durable RM label store is corrupt")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "DurableRMLabelStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class DurableRMLabelRefresher:
    """Materialize RM labels from stable verdict and intrinsic authorities."""

    def __init__(
        self,
        scanner: DurableOutcomeScanner,
        store: DurableRMLabelStore,
    ) -> None:
        if not isinstance(scanner, DurableOutcomeScanner):
            raise TypeError("scanner must be DurableOutcomeScanner")
        if not isinstance(store, DurableRMLabelStore):
            raise TypeError("store must be DurableRMLabelStore")
        self.scanner = scanner
        self.store = store

    def refresh_rm_labels(
        self,
        invocation: DayCycleInvocation,
    ) -> LiveDayCycleResult:
        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        scan = self.scanner.scan()
        self.store.verify_integrity()
        new_verdict = 0
        for evidence in scan.eligible:
            current = tuple(
                self.scanner.replay.get_info(shard.shard_id)
                for shard in evidence.shards
            )
            if any(
                not shard.training.verified or not shard.retention.has_verdict
                for shard in current
            ):
                # Auditor ordering is a scheduler invariant; refusing here also
                # prevents labels from bypassing the nightly evidence pass.
                raise RuntimeDayCycleIntegrityError(
                    "RM verdict label was not admitted by the durable Auditor"
                )
            payload = {
                "confidence": evidence.verdict.confidence,
                "episode_id": evidence.verdict.episode_id,
                "goal_id": evidence.verdict.goal_id,
                "label": 1 if evidence.verdict.result == "achieved" else 0,
                "replay": [
                    {
                        "generation_id": shard.generation_id,
                        "manifest_sha256": shard.manifest_sha256,
                        "shard_id": shard.shard_id,
                    }
                    for shard in current
                ],
                "source": evidence.verdict.source,
                "verdict_record_sha256": evidence.verdict_record.record_hash,
                "verdict_sequence": evidence.verdict_record.sequence,
            }
            new_verdict += int(
                self.store.insert_label(
                    f"verdict:{evidence.verdict_record.record_hash}",
                    "verdict",
                    payload,
                )
            )

        intrinsic_rows = self.store.intrinsic_rows()
        new_intrinsic = 0
        for row in intrinsic_rows:
            payload = {
                "channel": str(row["channel"]),
                "evidence_id": str(row["evidence_id"]),
                "replay": json.loads(str(row["replay_json"])),
                "reward_step": int(row["reward_step"]),
                "tensor_sha256": str(row["tensor_sha256"]),
            }
            new_intrinsic += int(
                self.store.insert_label(
                    f"intrinsic:{row['payload_sha256']}",
                    "intrinsic",
                    payload,
                )
            )
        self.store.verify_integrity()
        eligible_inputs = len(scan.eligible) + len(intrinsic_rows)
        return LiveDayCycleResult(
            component="durable_registered_rm_label_projector",
            status=("completed" if eligible_inputs else "skipped_no_eligible_inputs"),
            counts={
                "eligible_inputs": eligible_inputs,
                "intrinsic_evidence_seen": len(intrinsic_rows),
                "new_intrinsic_labels": new_intrinsic,
                "new_verdict_labels": new_verdict,
                "total_rm_labels": self.store.label_count(),
                "verdict_evidence_seen": len(scan.eligible),
            },
            high_water=(
                _combined_high_water(
                    scan.records,
                    scan.ledger_head_sha256,
                    self.scanner.replay.list_shards(),
                )
                + f";intrinsic_sequence:{len(intrinsic_rows)}"
            ),
            details={
                "intrinsic_authority": "RewardRegistry-issued durable evidence",
                "verdict_authority": "stable outcome receipts admitted by the Auditor",
            },
        )


class SuccessfulTrajectoryProvider(Protocol):
    def __call__(self) -> Iterable[SuccessfulTrajectory]: ...


class CurriculumPublisher(Protocol):
    def __call__(self, ladder: ReverseCurriculumLadder) -> object: ...


class LiveCurriculumUpdater:
    """Build S3 ladders only from live ReverseCurriculum-issued trajectories."""

    def __init__(
        self,
        archive: FrontierArchive,
        ledger: Ledger,
        *,
        reverse_curriculum: ReverseCurriculum | None = None,
        trajectories: SuccessfulTrajectoryProvider | None = None,
        publish: CurriculumPublisher | None = None,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be FrontierArchive")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        if reverse_curriculum is not None and not isinstance(
            reverse_curriculum,
            ReverseCurriculum,
        ):
            raise TypeError("reverse_curriculum must be ReverseCurriculum or None")
        if trajectories is not None and not callable(trajectories):
            raise TypeError("trajectories must be callable or None")
        if publish is not None and not callable(publish):
            raise TypeError("publish must be callable or None")
        self.archive = archive
        self.ledger = ledger
        self.reverse_curriculum = reverse_curriculum
        self.trajectories = trajectories
        self.publish = publish
        self._published_verdicts: set[str] = set()

    def update_curriculum(
        self,
        invocation: DayCycleInvocation,
    ) -> LiveDayCycleResult:
        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        archive_verification = self.archive.verify_integrity()
        ledger_verification = self.ledger.verify_integrity()
        entries = self.archive.entries()
        tier_a = tuple(
            entry
            for entry in entries
            if isinstance(entry.return_reference, TierAAnchorReference)
        )
        supplied = () if self.trajectories is None else tuple(self.trajectories())
        if any(type(item) is not SuccessfulTrajectory for item in supplied):
            raise TypeError(
                "trajectory provider must return SuccessfulTrajectory values"
            )
        pending = tuple(
            item
            for item in supplied
            if item.verdict_receipt.record_hash not in self._published_verdicts
        )
        if pending and self.reverse_curriculum is None:
            raise RuntimeDayCycleIntegrityError(
                "successful trajectories exist without their ReverseCurriculum owner"
            )
        if pending and self.publish is None:
            raise RuntimeDayCycleIntegrityError(
                "issued curriculum ladders have no live scheduler publisher"
            )
        ladders = 0
        starts = 0
        for trajectory in pending:
            assert self.reverse_curriculum is not None
            assert self.publish is not None
            ladder = self.reverse_curriculum.build_ladder(trajectory)
            self.reverse_curriculum.require_owned_ladder(ladder)
            self.publish(ladder)
            self._published_verdicts.add(trajectory.verdict_receipt.record_hash)
            ladders += 1
            starts += len(ladder.starts)
        high_water_payload = [
            {
                "entry_id": entry.entry_id,
                "lineage_id": entry.lineage_id,
                "node_id": entry.place_node.node_id,
                "observed_at_ms": entry.observed_at_ms,
            }
            for entry in entries
        ]
        return LiveDayCycleResult(
            component="frontier_reverse_curriculum_updater",
            status=("completed" if pending else "skipped_no_eligible_inputs"),
            counts={
                "eligible_inputs": len(pending),
                "frontier_entries_scanned": len(entries),
                "ladders_published": ladders,
                "starts_published": starts,
                "successful_trajectories_seen": len(supplied),
                "tier_a_roots_scanned": len(tier_a),
            },
            high_water=(
                f"ledger:{ledger_verification.record_count}:"
                f"{ledger_verification.head_hash};archive:"
                f"{archive_verification.entry_count}:sha256:"
                f"{_sha256(_canonical_bytes(high_water_payload))}"
            ),
            details={
                "zero_eligibility_reason": (
                    None
                    if pending
                    else "no unconsumed ReverseCurriculum-issued successful trajectory"
                )
            },
        )


@dataclass(frozen=True, slots=True)
class FrozenActorSnapshot:
    """A detached evaluation-only copy of one current actor boundary."""

    policy_id: str
    update_count: int
    actor: GoalConditionedActor

    def __post_init__(self) -> None:
        _nonblank(self.policy_id, "policy_id")
        _nonnegative(self.update_count, "update_count")
        if not isinstance(self.actor, GoalConditionedActor):
            raise TypeError("actor must be GoalConditionedActor")
        if self.actor.training:
            raise ValueError("frozen evaluation actor must be in eval mode")
        if any(parameter.device.type != "cpu" for parameter in self.actor.parameters()):
            raise ValueError("frozen evaluation actor must be detached on CPU")
        if any(parameter.requires_grad for parameter in self.actor.parameters()):
            raise ValueError("frozen evaluation actor parameters must not require grad")

    @classmethod
    def capture(
        cls,
        actor: GoalConditionedActor,
        *,
        update_count: int,
        lock: AbstractContextManager[object] | None = None,
    ) -> "FrozenActorSnapshot":
        if not isinstance(actor, GoalConditionedActor):
            raise TypeError("actor must be GoalConditionedActor")
        update = _nonnegative(update_count, "update_count")
        if lock is None:
            clone = copy.deepcopy(actor)
        else:
            with lock:
                clone = copy.deepcopy(actor)
        clone = clone.to(device="cpu", dtype=torch.float32)
        clone.eval()
        clone.requires_grad_(False)
        state_payload = io.BytesIO()
        torch.save(clone.state_dict(), state_payload)
        digest = _sha256(state_payload.getvalue())
        return cls(
            policy_id=f"actor-update-{update}-sha256-{digest}",
            update_count=update,
            actor=clone,
        )


class FrozenPolicyProvider(Protocol):
    def __call__(self) -> FrozenActorSnapshot | None: ...


class FrozenReplayPolicyEvaluator:
    """Evaluate a frozen current actor against internal durable replay actions."""

    def __init__(
        self,
        replay: ReplayStore,
        snapshot: FrozenPolicyProvider,
        *,
        fixed_seed_shards: int = 64,
        inference_batch_size: int = 1024,
    ) -> None:
        if not isinstance(replay, ReplayStore):
            raise TypeError("replay must be ReplayStore")
        if not callable(snapshot):
            raise TypeError("snapshot must be callable")
        self.replay = replay
        self.snapshot = snapshot
        self.fixed_seed_shards = _positive(fixed_seed_shards, "fixed_seed_shards")
        self.inference_batch_size = _positive(
            inference_batch_size,
            "inference_batch_size",
        )

    def run_frozen_policy_evaluation(
        self,
        invocation: DayCycleInvocation,
    ) -> LiveDayCycleResult:
        if not isinstance(invocation, DayCycleInvocation):
            raise TypeError("invocation must be DayCycleInvocation")
        catalog = self.replay.list_shards()
        eligible = tuple(
            shard
            for shard in catalog
            if shard.episode_meta.source in _TRAINING_SOURCES
            and {
                SELF_IMITATION_LATENT_ARRAY,
                SELF_IMITATION_GOAL_ARRAY,
                SELF_IMITATION_ACTION_ARRAY,
            }
            <= set(shard.array_names)
            and SELF_IMITATION_RETURN_ARRAY not in shard.array_names
        )
        selected = tuple(
            sorted(
                eligible,
                key=lambda item: hashlib.sha256(
                    f"frozen-eval-v1:{item.shard_id}:{item.generation_id}".encode(
                        "utf-8"
                    )
                ).digest(),
            )[: self.fixed_seed_shards]
        )
        if not selected:
            return LiveDayCycleResult(
                component="frozen_actor_internal_replay_evaluator",
                status="skipped_no_eligible_inputs",
                counts={
                    "catalog_shards_scanned": len(catalog),
                    "eligible_inputs": 0,
                    "eligible_shards": 0,
                    "evaluated_shards": 0,
                    "evaluated_steps": 0,
                },
                high_water=_replay_catalog_high_water(catalog),
                details={
                    "zero_eligibility_reason": "no durable internal actor/seed replay with policy tensors"
                },
            )
        frozen = self.snapshot()
        if not isinstance(frozen, FrozenActorSnapshot):
            raise RuntimeDayCycleIntegrityError(
                "eligible replay exists but no frozen current-policy snapshot is available"
            )
        squared_error = 0.0
        entropy_sum = 0.0
        steps = 0
        actor = frozen.actor
        with torch.inference_mode():
            for shard in selected:
                with self.replay.open_sample(shard) as opened:
                    latents = np.array(opened[SELF_IMITATION_LATENT_ARRAY], copy=True)
                    goals = np.array(opened[SELF_IMITATION_GOAL_ARRAY], copy=True)
                    actions = np.array(opened[SELF_IMITATION_ACTION_ARRAY], copy=True)
                if (
                    latents.shape != (shard.step_count, actor.latent_dim)
                    or goals.shape != (shard.step_count, actor.goal_dim)
                    or actions.ndim != 2
                    or actions.shape[0] != shard.step_count
                ):
                    raise RuntimeDayCycleIntegrityError(
                        "frozen-policy replay tensors do not match the current actor ABI"
                    )
                for start in range(0, shard.step_count, self.inference_batch_size):
                    stop = min(shard.step_count, start + self.inference_batch_size)
                    latent_tensor = torch.from_numpy(latents[start:stop]).float()
                    goal_tensor = torch.from_numpy(goals[start:stop]).float()
                    action_tensor = torch.from_numpy(actions[start:stop]).float()
                    distribution = actor(latent_tensor, goal_tensor)
                    mode = distribution.mode.float()
                    squared_error += float((mode - action_tensor).square().sum().item())
                    entropy_sum += float(distribution.entropy_value().sum().item())
                    steps += stop - start
        if steps <= 0:
            raise RuntimeDayCycleIntegrityError(
                "eligible frozen-policy replay produced zero evaluation steps"
            )
        action_width = int(actions.shape[1])
        action_mse = squared_error / (steps * action_width)
        mean_entropy = entropy_sum / steps
        if not math.isfinite(action_mse) or not math.isfinite(mean_entropy):
            raise RuntimeDayCycleIntegrityError(
                "frozen-policy evaluation produced non-finite metrics"
            )
        return LiveDayCycleResult(
            component="frozen_actor_internal_replay_evaluator",
            status="completed",
            counts={
                "catalog_shards_scanned": len(catalog),
                "eligible_inputs": len(eligible),
                "eligible_shards": len(eligible),
                "evaluated_shards": len(selected),
                "evaluated_steps": steps,
                "policy_update": frozen.update_count,
            },
            high_water=(
                f"{_replay_catalog_high_water(catalog)};policy:{frozen.policy_id}"
            ),
            details={
                "action_mse": action_mse,
                "actor_entropy_mean": mean_entropy,
                "policy_id": frozen.policy_id,
                "selection": "fixed sha256-ordered internal replay seed set",
            },
        )


__all__ = [
    "DurableEvidenceAuditor",
    "DurableEvidenceScan",
    "DurableOutcomeEvidence",
    "DurableOutcomeRejudge",
    "DurableOutcomeScanner",
    "DurableRMLabelRefresher",
    "DurableRMLabelStore",
    "FrozenActorSnapshot",
    "FrozenGoalEmbeddingProvider",
    "FrozenReplayPolicyEvaluator",
    "IntrinsicReplayReference",
    "LiveCurriculumUpdater",
    "ReplayVerdictDurationProvider",
    "Sm64KnownCourseResolver",
    "VLMReplayOutcomeRejudge",
]
