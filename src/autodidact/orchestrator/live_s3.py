"""Live S3 capture and scheduling over agent-earned Tier-A anchors.

The durable authority remains the frontier archive plus the goal, seed-session,
and verdict ledger receipts.  Reset references deliberately remain opaque,
process-local capabilities owned by :class:`ReverseCurriculum`; this module
never serializes or reconstructs one.  A published start can therefore be
consumed only by its issuing live device generation, exactly as the accepted
S3 contract requires.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import RLock
from typing import Protocol

import numpy as np

from autodidact.actor import ACTION_CHUNK_LEN
from autodidact.contracts import (
    Action,
    EpisodeMeta,
    GoalSpec,
    Observation,
    Verdict,
)
from autodidact.culture.judges import PixelClip, VLMJudgment
from autodidact.memory import Ledger, LedgerRecord
from autodidact.selfplay import (
    CurriculumStart,
    EarnedState,
    FrontierArchive,
    ReachabilityLineage,
    ReverseCurriculum,
    ReverseCurriculumLadder,
    SeedSessionResult,
    SuccessfulTrajectory,
    TierAAnchorReference,
    TrajectoryRecorder,
)

from .live_day_cycle import LiveCurriculumUpdater


class LiveS3IntegrityError(RuntimeError):
    """Live S3 ownership or durable evidence changed unexpectedly."""


class ActiveTrajectoryJudge(Protocol):
    """Judge pixels while the trajectory's exact lineage remains active."""

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: PixelClip,
    ) -> VLMJudgment: ...


@dataclass(frozen=True, slots=True)
class LiveS3Outcome:
    """One durably reopened active-session verdict and optional S3 issue."""

    episode_id: str
    verdict: Verdict
    verdict_receipt: LedgerRecord
    clip_digest: str
    trajectory: SuccessfulTrajectory | None
    trajectory_rejection: str | None


@dataclass(frozen=True, slots=True)
class LiveS3Snapshot:
    """Small health surface for runtime evidence and focused tests."""

    active_recorders: int
    completed_trajectories: int
    outcomes: int
    pending_starts: int
    published_ladders: int
    restored_starts: int


@dataclass(slots=True)
class _ActiveTrajectory:
    device: object
    lineage: ReachabilityLineage
    root: EarnedState
    recorder: TrajectoryRecorder


@dataclass(frozen=True, slots=True)
class _IssuingDevice:
    device: object
    generation: int


@dataclass(slots=True)
class _DeviceSchedule:
    device: object
    generation: int
    starts: deque[CurriculumStart]


def _device_generation(device: object) -> int:
    value = getattr(device, "generation", None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LiveS3IntegrityError(
            "S3 checkpoint device generation must be a non-negative integer"
        )
    return value


def _read_observation(device: object) -> Observation:
    read = getattr(device, "read", None)
    if not callable(read):
        raise TypeError("S3 checkpoint device must provide read()")
    observation = read()
    if type(observation) is not Observation:
        raise TypeError("S3 checkpoint device returned a noncanonical observation")
    return observation


def _pixel_clip(before: Observation, after: Observation) -> PixelClip:
    frames = np.stack(
        (
            np.array(before.frame_u8, dtype=np.uint8, order="C", copy=True),
            np.array(after.frame_u8, dtype=np.uint8, order="C", copy=True),
        ),
        axis=0,
    )
    return PixelClip(frames, (before.t_game_ms, after.t_game_ms))


class LiveS3CurriculumCoordinator:
    """Own real S3 trajectories, day-cycle publication, and reset scheduling.

    The coordinator implements ``ActiveSeedSessionObserver`` structurally.  A
    caller passes it to ``S1SeedRunner`` and uses :meth:`updater` as the live
    curriculum day-cycle component.  Only S1 sessions already rooted in an
    archive-owned completed Tier-A anchor can create a recorder.
    """

    def __init__(
        self,
        archive: FrontierArchive,
        active_lineages: object,
        ledger: Ledger,
        judge: ActiveTrajectoryJudge,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be a FrontierArchive")
        if not callable(getattr(active_lineages, "require_active", None)):
            raise TypeError("active_lineages must provide require_active(device)")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be a Ledger")
        if not callable(getattr(judge, "evaluate", None)):
            raise TypeError("judge must provide evaluate()")
        self.archive = archive
        self.ledger = ledger
        self.reverse_curriculum = ReverseCurriculum(
            archive,
            active_lineages,
            ledger,
        )
        self._judge = judge
        self._lock = RLock()
        self._active: dict[int, _ActiveTrajectory] = {}
        self._trajectories: list[SuccessfulTrajectory] = []
        self._outcomes: dict[str, LiveS3Outcome] = {}
        self._issuing_devices: dict[str, _IssuingDevice] = {}
        self._schedules: dict[int, _DeviceSchedule] = {}
        self._published_start_ids: set[str] = set()
        self._published_ladders = 0
        self._restored_starts = 0

    def session_started(
        self,
        *,
        episode_meta: EpisodeMeta,
        lineage: ReachabilityLineage,
        goal: GoalSpec,
        start: EarnedState | None,
        device: object,
    ) -> None:
        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if type(lineage) is not ReachabilityLineage:
            raise TypeError("lineage must be the canonical ReachabilityLineage")
        if type(goal) is not GoalSpec:
            raise TypeError("goal must be the canonical GoalSpec")
        if start is None:
            return
        root = self.archive.require_completed_tier_a_capture(start)
        if not isinstance(root.return_reference, TierAAnchorReference):
            raise LiveS3IntegrityError("live S3 root is not a Tier-A anchor")
        if lineage.episode_meta != episode_meta:
            raise LiveS3IntegrityError(
                "active S3 lineage does not match its seed EpisodeMeta"
            )
        if lineage.root_entry_id != root.entry_id:
            raise LiveS3IntegrityError(
                "active S3 lineage does not descend from the selected root"
            )
        key = id(device)
        with self._lock:
            existing = self._active.get(key)
            if existing is not None:
                raise LiveS3IntegrityError(
                    "checkpoint device already has an active S3 recorder"
                )
            schedule = self._schedules.get(key)
            if schedule is not None and schedule.device is not device:
                raise LiveS3IntegrityError("S3 device identity was reused")
            started = _read_observation(device).t_game_ms
            recorder = self.reverse_curriculum.begin(
                root,
                lineage,
                device,
                goal,
                started_at_ms=started,
            )
            if schedule is not None and schedule.starts:
                candidate = schedule.starts[0]
                if candidate.root_entry_id == root.entry_id:
                    # Begin at the actually restored earned anchor, then apply
                    # the owner-private S3 reset.  Starting the recorder after
                    # this restore would falsely label the checkpoint state as
                    # the root manifest's time.
                    self.reverse_curriculum.restore_start(candidate, device)
                    schedule.starts.popleft()
                    self._restored_starts += 1
                    if not schedule.starts:
                        self._schedules.pop(key, None)
                    restored_at = _read_observation(device).t_game_ms
                    if restored_at > started:
                        recorder.capture(device, t_game_ms=restored_at)
            self._active[key] = _ActiveTrajectory(
                device=device,
                lineage=lineage,
                root=root,
                recorder=recorder,
            )
            self._issuing_devices[lineage.lineage_id] = _IssuingDevice(
                device=device,
                generation=_device_generation(device),
            )

    def session_completed(
        self,
        result: SeedSessionResult,
        device: object,
    ) -> None:
        if type(result) is not SeedSessionResult:
            raise TypeError("result must be issued by S1SeedRunner")
        key = id(device)
        with self._lock:
            active = self._active.get(key)
        if active is None:
            # Power-on S1 remains a real seed path but cannot mint S3.
            return
        if active.device is not device or active.lineage is not result.lineage:
            raise LiveS3IntegrityError(
                "completed seed does not match the active S3 device lineage"
            )
        try:
            checkpoint_observation = _read_observation(device)
            if (
                checkpoint_observation.t_game_ms
                <= active.recorder.checkpoints[-1].t_game_ms
            ):
                self._write_neutral(device)
                checkpoint_observation = _read_observation(device)
            checkpoint = active.recorder.capture(
                device,
                t_game_ms=checkpoint_observation.t_game_ms,
            )
            # Neither judged timestamp may equal the final checkpoint: the
            # accepted S3 contract requires every checkpoint to strictly
            # precede achieved evidence.  Two later neutral transitions also
            # make both allowed evidence frames durable replay rows: the first
            # is recorded by the second neutral and the second by S1's final
            # terminal neutral when CollectingSeedScope exits.
            self._write_neutral(device)
            before = _read_observation(device)
            self._write_neutral(device)
            after = _read_observation(device)
            if before.t_game_ms <= checkpoint.t_game_ms:
                raise LiveS3IntegrityError(
                    "first S3 evidence frame did not follow the checkpoint"
                )
            if after.t_game_ms <= before.t_game_ms:
                raise LiveS3IntegrityError(
                    "second S3 evidence frame did not advance game time"
                )
            clip = _pixel_clip(before, after)
            judgment = self._judge.evaluate(
                result.goal,
                result.episode_meta.episode_id,
                clip,
            )
            if type(judgment) is not VLMJudgment:
                raise TypeError("active S3 judge must return VLMJudgment")
            receipt = self._durable_verdict_receipt(
                judgment.verdict,
                after_sequence=result.session_receipt.sequence,
            )
            trajectory: SuccessfulTrajectory | None = None
            rejection: str | None = None
            if judgment.verdict.result == "achieved" and judgment.verdict.flips == 0:
                trajectory = self.reverse_curriculum.complete(
                    active.recorder,
                    receipt,
                )
                with self._lock:
                    self._trajectories.append(trajectory)
            else:
                rejection = "verdict was not a stable achieved outcome"
            outcome = LiveS3Outcome(
                episode_id=result.episode_meta.episode_id,
                verdict=judgment.verdict,
                verdict_receipt=receipt,
                clip_digest=judgment.clip_digest,
                trajectory=trajectory,
                trajectory_rejection=rejection,
            )
            with self._lock:
                previous = self._outcomes.get(outcome.episode_id)
                if previous is not None and previous != outcome:
                    raise LiveS3IntegrityError(
                        "seed episode produced conflicting active S3 outcomes"
                    )
                self._outcomes[outcome.episode_id] = outcome
        finally:
            with self._lock:
                current = self._active.get(key)
                if current is active:
                    self._active.pop(key, None)

    def session_aborted(
        self,
        *,
        episode_meta: EpisodeMeta,
        lineage: ReachabilityLineage,
        device: object,
    ) -> None:
        del episode_meta
        key = id(device)
        with self._lock:
            active = self._active.get(key)
            if (
                active is not None
                and active.device is device
                and active.lineage is lineage
            ):
                self._active.pop(key, None)

    @staticmethod
    def _write_neutral(device: object) -> None:
        write = getattr(device, "write", None)
        if not callable(write):
            raise TypeError("S3 checkpoint device must provide write()")
        write(
            Action(
                stick=(0.0, 0.0),
                buttons=0,
                chunk_len=ACTION_CHUNK_LEN,
            )
        )

    def _durable_verdict_receipt(
        self,
        verdict: Verdict,
        *,
        after_sequence: int,
    ) -> LedgerRecord:
        self.ledger.verify_integrity()
        matches = tuple(
            record
            for record in self.ledger.records(kind="verdict")
            if record.payload == verdict and record.sequence > after_sequence
        )
        if not matches:
            raise LiveS3IntegrityError(
                "active S3 verdict has no durable post-session ledger receipt"
            )
        return max(matches, key=lambda record: record.sequence)

    def trajectories(self) -> tuple[SuccessfulTrajectory, ...]:
        """Return owner-issued trajectories for ``LiveCurriculumUpdater``."""

        with self._lock:
            return tuple(self._trajectories)

    def publish(self, ladder: ReverseCurriculumLadder) -> LiveS3Snapshot:
        """Queue a near-to-far ladder for its exact issuing device."""

        owned = self.reverse_curriculum.require_owned_ladder(ladder)
        if not owned.starts:
            raise LiveS3IntegrityError("S3 ladder must contain at least one start")
        lineage_ids = {start.lineage_id for start in owned.starts}
        if len(lineage_ids) != 1:
            raise LiveS3IntegrityError("S3 ladder spans multiple lineages")
        lineage_id = next(iter(lineage_ids))
        with self._lock:
            issuing = self._issuing_devices.get(lineage_id)
            if issuing is None:
                raise LiveS3IntegrityError(
                    "S3 ladder has no live issuing-device binding"
                )
            if _device_generation(issuing.device) != issuing.generation:
                raise LiveS3IntegrityError(
                    "S3 issuing device generation expired before publication"
                )
            key = id(issuing.device)
            schedule = self._schedules.get(key)
            if schedule is None:
                schedule = _DeviceSchedule(
                    device=issuing.device,
                    generation=issuing.generation,
                    starts=deque(),
                )
                self._schedules[key] = schedule
            elif (
                schedule.device is not issuing.device
                or schedule.generation != issuing.generation
            ):
                raise LiveS3IntegrityError(
                    "S3 schedule changed device identity or generation"
                )
            added = 0
            for start in owned.starts:
                if start.start_id in self._published_start_ids:
                    continue
                schedule.starts.append(start)
                self._published_start_ids.add(start.start_id)
                added += 1
            if added:
                self._published_ladders += 1
            return self.snapshot()

    def preferred_root(self, device: object) -> EarnedState | None:
        """Return the earned root required by the next owner-bound start."""

        with self._lock:
            schedule = self._schedules.get(id(device))
            if (
                schedule is None
                or schedule.device is not device
                or not schedule.starts
            ):
                return None
            root_entry_id = schedule.starts[0].root_entry_id
        root = self.archive.get(root_entry_id)
        if root is None:
            raise LiveS3IntegrityError("scheduled S3 root is no longer archived")
        return self.archive.require_completed_tier_a_capture(root)

    def pending_starts(self, device: object) -> tuple[CurriculumStart, ...]:
        with self._lock:
            schedule = self._schedules.get(id(device))
            if schedule is None or schedule.device is not device:
                return ()
            return tuple(schedule.starts)

    def outcome_for(self, episode_id: str) -> LiveS3Outcome | None:
        with self._lock:
            return self._outcomes.get(episode_id)

    def updater(self) -> LiveCurriculumUpdater:
        """Build the concrete nightly component with all three live bindings."""

        return LiveCurriculumUpdater(
            self.archive,
            self.ledger,
            reverse_curriculum=self.reverse_curriculum,
            trajectories=self.trajectories,
            publish=self.publish,
        )

    def snapshot(self) -> LiveS3Snapshot:
        with self._lock:
            return LiveS3Snapshot(
                active_recorders=len(self._active),
                completed_trajectories=len(self._trajectories),
                outcomes=len(self._outcomes),
                pending_starts=sum(
                    len(schedule.starts) for schedule in self._schedules.values()
                ),
                published_ladders=self._published_ladders,
                restored_starts=self._restored_starts,
            )


__all__ = [
    "ActiveTrajectoryJudge",
    "LiveS3CurriculumCoordinator",
    "LiveS3IntegrityError",
    "LiveS3Outcome",
    "LiveS3Snapshot",
]
