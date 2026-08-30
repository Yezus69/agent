"""Reverse curriculum over states captured on verified successful trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from threading import Lock
from typing import Literal, Protocol
from uuid import uuid4

from autodidact.contracts import ContractModel, EpisodeMeta, GoalSpec, Verdict
from autodidact.memory import LedgerRecord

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


NEAR_SUCCESS_MAX_MS = 3_000
_RESET_AUTHORITY_SEAL = object()


class ReverseCurriculumError(RuntimeError):
    """A trajectory or ladder does not prove an earned successful lineage."""


class CheckpointCapture(Protocol):
    """Opaque in-process save-state capability used along one live trajectory."""

    @property
    def generation(self) -> int: ...

    def save_state(self) -> str: ...


class ActiveLineageAuthority(Protocol):
    """Runtime authority binding one exact live device to its lineage."""

    def require_active(self, device: object) -> ReachabilityLineage: ...


@dataclass(frozen=True, slots=True)
class _IssuedSnapshot:
    instance: object
    fields: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class _DeviceBinding:
    device: object
    generation: int


@dataclass(frozen=True, slots=True)
class _StartBinding:
    device: object
    generation: int
    reset_kind: Literal["anchor_manifest", "checkpoint"]
    reset_ref: str


def _require_nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_opaque(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty string without edge whitespace")
    return value


def _device_generation(device: object) -> int:
    return _require_nonnegative_int(
        getattr(device, "generation", None),
        "checkpoint device generation",
    )


def _require_exact_active_lineage(
    archive: FrontierArchive,
    authority: ActiveLineageAuthority,
    lineage: ReachabilityLineage,
    device: object,
) -> ReachabilityLineage:
    runtime_lineage = authority.require_active(device)
    if runtime_lineage is not lineage:
        raise ReverseCurriculumError(
            "checkpoint device is not bound to the exact trajectory lineage"
        )
    return archive.require_active_lineage(lineage, device=device)


@dataclass(frozen=True, slots=True)
class CapturedCheckpoint:
    reset_kind: Literal["anchor_manifest", "checkpoint"]
    reset_ref: str
    t_game_ms: int

    def __post_init__(self) -> None:
        if self.reset_kind not in {"anchor_manifest", "checkpoint"}:
            raise ValueError("reset_kind must be anchor_manifest or checkpoint")
        object.__setattr__(
            self, "reset_ref", _require_opaque(self.reset_ref, "reset_ref")
        )
        _require_nonnegative_int(self.t_game_ms, "t_game_ms")


@dataclass(frozen=True, slots=True, init=False)
class SuccessfulTrajectory:
    """Completed trajectory capability issued only after an achieved verdict."""

    root_entry_id: str
    root_anchor_id: str
    lineage_id: str
    episode_meta: EpisodeMeta
    goal: GoalSpec
    verdict: Verdict
    goal_receipt: LedgerRecord
    verdict_receipt: LedgerRecord
    ledger_head_sequence_at_begin: int
    checkpoints: tuple[CapturedCheckpoint, ...]
    success_t_game_ms: int
    _owner_token: object = field(repr=False, compare=False)

    @classmethod
    def _create(
        cls,
        *,
        root_entry_id: str,
        root_anchor_id: str,
        lineage_id: str,
        episode_meta: EpisodeMeta,
        goal: GoalSpec,
        verdict: Verdict,
        goal_receipt: LedgerRecord,
        verdict_receipt: LedgerRecord,
        ledger_head_sequence_at_begin: int,
        checkpoints: tuple[CapturedCheckpoint, ...],
        success_t_game_ms: int,
        owner_token: object,
    ) -> "SuccessfulTrajectory":
        value = object.__new__(cls)
        object.__setattr__(value, "root_entry_id", root_entry_id)
        object.__setattr__(value, "root_anchor_id", root_anchor_id)
        object.__setattr__(value, "lineage_id", lineage_id)
        object.__setattr__(value, "episode_meta", episode_meta)
        object.__setattr__(value, "goal", goal)
        object.__setattr__(value, "verdict", verdict)
        object.__setattr__(value, "goal_receipt", goal_receipt)
        object.__setattr__(value, "verdict_receipt", verdict_receipt)
        object.__setattr__(
            value,
            "ledger_head_sequence_at_begin",
            ledger_head_sequence_at_begin,
        )
        object.__setattr__(value, "checkpoints", checkpoints)
        object.__setattr__(value, "success_t_game_ms", success_t_game_ms)
        object.__setattr__(value, "_owner_token", owner_token)
        return value


@dataclass(frozen=True, slots=True, init=False)
class CurriculumStart:
    """One reset capability issued by its owning reverse curriculum."""

    start_id: str
    reset_kind: Literal["anchor_manifest", "checkpoint"]
    checkpoint_t_game_ms: int
    distance_to_success_ms: int
    root_entry_id: str
    root_anchor_id: str
    lineage_id: str
    episode_id: str
    goal_id: str
    goal_event_id: str
    verdict_event_id: str
    _owner_token: object = field(repr=False, compare=False)

    def __new__(
        cls,
        *,
        _seal: object | None = None,
    ) -> "CurriculumStart":
        if _seal is not _RESET_AUTHORITY_SEAL:
            raise TypeError("CurriculumStart values are issued by ReverseCurriculum")
        return object.__new__(cls)

    @classmethod
    def _create(
        cls,
        *,
        start_id: str,
        reset_kind: Literal["anchor_manifest", "checkpoint"],
        checkpoint_t_game_ms: int,
        distance_to_success_ms: int,
        root_entry_id: str,
        root_anchor_id: str,
        lineage_id: str,
        episode_id: str,
        goal_id: str,
        goal_event_id: str,
        verdict_event_id: str,
        owner_token: object,
    ) -> "CurriculumStart":
        if reset_kind not in {"anchor_manifest", "checkpoint"}:
            raise ValueError("reset_kind must be anchor_manifest or checkpoint")
        value = cls.__new__(cls, _seal=_RESET_AUTHORITY_SEAL)
        object.__setattr__(value, "start_id", _require_opaque(start_id, "start_id"))
        object.__setattr__(value, "reset_kind", reset_kind)
        object.__setattr__(
            value,
            "checkpoint_t_game_ms",
            _require_nonnegative_int(checkpoint_t_game_ms, "checkpoint_t_game_ms"),
        )
        object.__setattr__(
            value,
            "distance_to_success_ms",
            _require_nonnegative_int(
                distance_to_success_ms,
                "distance_to_success_ms",
            ),
        )
        object.__setattr__(
            value, "root_entry_id", _require_opaque(root_entry_id, "root_entry_id")
        )
        object.__setattr__(
            value,
            "root_anchor_id",
            _require_opaque(root_anchor_id, "root_anchor_id"),
        )
        object.__setattr__(
            value, "lineage_id", _require_opaque(lineage_id, "lineage_id")
        )
        object.__setattr__(
            value, "episode_id", _require_opaque(episode_id, "episode_id")
        )
        object.__setattr__(value, "goal_id", _require_opaque(goal_id, "goal_id"))
        object.__setattr__(
            value,
            "goal_event_id",
            _require_opaque(goal_event_id, "goal_event_id"),
        )
        object.__setattr__(
            value,
            "verdict_event_id",
            _require_opaque(verdict_event_id, "verdict_event_id"),
        )
        object.__setattr__(value, "_owner_token", owner_token)
        return value


@dataclass(frozen=True, slots=True, init=False)
class ReverseCurriculumLadder:
    """An ordered reset-authority bundle issued by one curriculum owner."""

    starts: tuple[CurriculumStart, ...]
    _owner_token: object = field(repr=False, compare=False)

    def __new__(
        cls,
        *,
        _seal: object | None = None,
    ) -> "ReverseCurriculumLadder":
        if _seal is not _RESET_AUTHORITY_SEAL:
            raise TypeError(
                "ReverseCurriculumLadder values are issued by ReverseCurriculum"
            )
        return object.__new__(cls)

    @classmethod
    def _create(
        cls,
        *,
        starts: tuple[CurriculumStart, ...],
        owner_token: object,
    ) -> "ReverseCurriculumLadder":
        if type(starts) is not tuple or any(
            type(item) is not CurriculumStart
            or getattr(item, "_owner_token", None) is not owner_token
            for item in starts
        ):
            raise ReverseCurriculumError(
                "every S3 start must be issued by this curriculum"
            )
        if len(starts) < 2:
            raise ValueError("an S3 ladder needs at least two reached starts")
        distances = tuple(item.distance_to_success_ms for item in starts)
        if any(
            current <= previous for previous, current in zip(distances, distances[1:])
        ):
            raise ValueError("S3 start distances must be strictly increasing")
        if distances[0] > NEAR_SUCCESS_MAX_MS:
            raise ValueError("the first S3 start must come from the last three seconds")
        if starts[-1].reset_kind != "anchor_manifest" or any(
            item.reset_kind != "checkpoint" for item in starts[:-1]
        ):
            raise ValueError(
                "an S3 ladder must end at one durable anchor-manifest root"
            )
        root_id = starts[0].root_entry_id
        root_anchor_id = starts[0].root_anchor_id
        lineage_id = starts[0].lineage_id
        episode_id = starts[0].episode_id
        goal_id = starts[0].goal_id
        goal_event_id = starts[0].goal_event_id
        verdict_event_id = starts[0].verdict_event_id
        if any(
            item.root_entry_id != root_id
            or item.root_anchor_id != root_anchor_id
            or item.lineage_id != lineage_id
            or item.episode_id != episode_id
            or item.goal_id != goal_id
            or item.goal_event_id != goal_event_id
            or item.verdict_event_id != verdict_event_id
            for item in starts
        ):
            raise ValueError(
                "every S3 start must share one root, lineage, goal, and verdict"
            )
        value = cls.__new__(cls, _seal=_RESET_AUTHORITY_SEAL)
        object.__setattr__(value, "starts", starts)
        object.__setattr__(value, "_owner_token", owner_token)
        return value


def _contract_snapshot(
    value: object,
    expected_type: type[ContractModel],
) -> str:
    if type(value) is not expected_type:
        raise TypeError(f"expected canonical {expected_type.__name__}")
    assert isinstance(value, ContractModel)
    return json.dumps(
        value.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _scalar_snapshot(value: object) -> tuple[type[object], object]:
    return (type(value), value)


def _ledger_record_snapshot(
    value: object,
    payload_type: type[ContractModel],
) -> tuple[object, ...]:
    if type(value) is not LedgerRecord:
        raise TypeError("expected canonical LedgerRecord")
    assert isinstance(value, LedgerRecord)
    return (
        _scalar_snapshot(value.sequence),
        _scalar_snapshot(value.event_id),
        _scalar_snapshot(value.kind),
        _scalar_snapshot(value.recorded_at),
        _contract_snapshot(value.payload, payload_type),
        _scalar_snapshot(value.previous_hash),
        _scalar_snapshot(value.record_hash),
    )


def _checkpoint_snapshot(value: object) -> tuple[object, ...]:
    if type(value) is not CapturedCheckpoint:
        raise TypeError("expected canonical CapturedCheckpoint")
    assert isinstance(value, CapturedCheckpoint)
    return (
        _scalar_snapshot(value.reset_kind),
        _scalar_snapshot(value.reset_ref),
        _scalar_snapshot(value.t_game_ms),
    )


def _trajectory_snapshot(value: object) -> tuple[object, ...]:
    if type(value) is not SuccessfulTrajectory:
        raise TypeError("expected canonical SuccessfulTrajectory")
    assert isinstance(value, SuccessfulTrajectory)
    if type(value.checkpoints) is not tuple:
        raise TypeError("trajectory checkpoints must remain a tuple")
    return (
        _scalar_snapshot(value.root_entry_id),
        _scalar_snapshot(value.root_anchor_id),
        _scalar_snapshot(value.lineage_id),
        _contract_snapshot(value.episode_meta, EpisodeMeta),
        _contract_snapshot(value.goal, GoalSpec),
        _contract_snapshot(value.verdict, Verdict),
        _ledger_record_snapshot(value.goal_receipt, GoalSpec),
        _ledger_record_snapshot(value.verdict_receipt, Verdict),
        _scalar_snapshot(value.ledger_head_sequence_at_begin),
        tuple(_checkpoint_snapshot(item) for item in value.checkpoints),
        _scalar_snapshot(value.success_t_game_ms),
    )


def _start_snapshot(value: object) -> tuple[object, ...]:
    if type(value) is not CurriculumStart:
        raise TypeError("expected canonical CurriculumStart")
    assert isinstance(value, CurriculumStart)
    return (
        _scalar_snapshot(value.start_id),
        _scalar_snapshot(value.reset_kind),
        _scalar_snapshot(value.checkpoint_t_game_ms),
        _scalar_snapshot(value.distance_to_success_ms),
        _scalar_snapshot(value.root_entry_id),
        _scalar_snapshot(value.root_anchor_id),
        _scalar_snapshot(value.lineage_id),
        _scalar_snapshot(value.episode_id),
        _scalar_snapshot(value.goal_id),
        _scalar_snapshot(value.goal_event_id),
        _scalar_snapshot(value.verdict_event_id),
    )


def _ladder_snapshot(value: object) -> tuple[object, ...]:
    if type(value) is not ReverseCurriculumLadder:
        raise TypeError("expected canonical ReverseCurriculumLadder")
    assert isinstance(value, ReverseCurriculumLadder)
    if type(value.starts) is not tuple:
        raise TypeError("curriculum ladder starts must remain a tuple")
    return (
        tuple,
        tuple((id(start), _start_snapshot(start)) for start in value.starts),
    )


class TrajectoryRecorder:
    """Mutable capture session; only ReverseCurriculum can issue one."""

    __slots__ = (
        "_active_lineages",
        "_archive",
        "_busy",
        "_checkpoints",
        "_completed",
        "_device",
        "_device_generation",
        "_episode_meta",
        "_goal",
        "_goal_receipt",
        "_lineage",
        "_ledger_head_sequence_at_begin",
        "_lock",
        "_owner_token",
        "_root",
    )

    def __init__(
        self,
        *,
        active_lineages: ActiveLineageAuthority,
        archive: FrontierArchive,
        root: EarnedState,
        lineage: ReachabilityLineage,
        device: CheckpointCapture,
        goal: GoalSpec,
        goal_receipt: LedgerRecord,
        ledger_head_sequence_at_begin: int,
        started_at_ms: int,
        owner_token: object,
    ) -> None:
        reference = root.return_reference
        if not isinstance(reference, TierAAnchorReference):
            raise ValueError("S3 requires a Tier-A earned anchor root")
        self._active_lineages = active_lineages
        self._archive = archive
        self._root = root
        self._lineage = lineage
        self._device = device
        self._device_generation = _device_generation(device)
        self._episode_meta = lineage.episode_meta
        self._goal = goal
        self._goal_receipt = goal_receipt
        self._ledger_head_sequence_at_begin = _require_nonnegative_int(
            ledger_head_sequence_at_begin,
            "ledger_head_sequence_at_begin",
        )
        self._lock = Lock()
        self._busy = False
        self._owner_token = owner_token
        self._checkpoints = [
            CapturedCheckpoint(
                reset_kind="anchor_manifest",
                reset_ref=reference.manifest_ref,
                t_game_ms=_require_nonnegative_int(started_at_ms, "started_at_ms"),
            )
        ]
        self._completed = False

    @property
    def root(self) -> EarnedState:
        return self._root

    @property
    def checkpoints(self) -> tuple[CapturedCheckpoint, ...]:
        with self._lock:
            return tuple(self._checkpoints)

    @property
    def lineage(self) -> ReachabilityLineage:
        return self._lineage

    @property
    def goal_receipt(self) -> LedgerRecord:
        return self._goal_receipt

    def _require_active(self) -> ReachabilityLineage:
        if _device_generation(self._device) != self._device_generation:
            raise ReverseCurriculumError(
                "checkpoint device generation changed during trajectory capture"
            )
        return _require_exact_active_lineage(
            self._archive,
            self._active_lineages,
            self._lineage,
            self._device,
        )

    def capture(
        self,
        device: CheckpointCapture,
        *,
        t_game_ms: int,
    ) -> CapturedCheckpoint:
        """Capture only from this active lineage's exact bound device."""

        with self._lock:
            if self._completed:
                raise ReverseCurriculumError("trajectory recorder is already completed")
            if self._busy:
                raise ReverseCurriculumError(
                    "trajectory checkpoint operation is already in progress"
                )
            self._require_active()
            if device is not self._device:
                raise ReverseCurriculumError(
                    "checkpoint capture requires the trajectory's exact device"
                )
            timestamp = _require_nonnegative_int(t_game_ms, "t_game_ms")
            if timestamp <= self._checkpoints[-1].t_game_ms:
                raise ValueError("checkpoint times must be strictly increasing")
            save_state = getattr(self._device, "save_state", None)
            if not callable(save_state):
                raise TypeError("checkpoint device must provide save_state()")
            self._busy = True
        try:
            opaque_ref = _require_opaque(save_state(), "captured state reference")
            with self._lock:
                self._require_active()
                if any(item.reset_ref == opaque_ref for item in self._checkpoints):
                    raise ValueError(
                        "checkpoint capture reused an opaque state reference"
                    )
                checkpoint = CapturedCheckpoint(
                    reset_kind="checkpoint",
                    reset_ref=opaque_ref,
                    t_game_ms=timestamp,
                )
                self._checkpoints.append(checkpoint)
                return checkpoint
        finally:
            with self._lock:
                self._busy = False

    def _complete(
        self,
        verdict: Verdict,
        *,
        goal_receipt: LedgerRecord,
        verdict_receipt: LedgerRecord,
    ) -> SuccessfulTrajectory:
        with self._lock:
            if self._completed:
                raise ReverseCurriculumError("trajectory recorder is already completed")
            if self._busy:
                raise ReverseCurriculumError(
                    "cannot complete a trajectory during checkpoint capture"
                )
            self._require_active()
            if type(verdict) is not Verdict:
                raise TypeError("verdict must be the canonical Verdict")
            if verdict.goal_id != self._goal.goal_id:
                raise ReverseCurriculumError(
                    "verdict does not name the trajectory goal"
                )
            if verdict.episode_id != self._episode_meta.episode_id:
                raise ReverseCurriculumError(
                    "verdict does not name the trajectory episode"
                )
            if verdict.result != "achieved":
                raise ReverseCurriculumError("S3 requires an achieved trajectory")
            if verdict.flips != 0:
                raise ReverseCurriculumError("flip-unstable successes cannot seed S3")
            success_ms = max(item.t_ms for item in verdict.evidence)
            if len(self._checkpoints) < 2:
                raise ReverseCurriculumError(
                    "capture at least one post-anchor checkpoint before success"
                )
            if any(item.t_game_ms >= success_ms for item in self._checkpoints):
                raise ReverseCurriculumError(
                    "every curriculum checkpoint must precede achieved evidence"
                )
            nearest = success_ms - self._checkpoints[-1].t_game_ms
            if nearest > NEAR_SUCCESS_MAX_MS:
                raise ReverseCurriculumError(
                    "the final checkpoint must be within three seconds of success"
                )
            self._require_active()
            self._completed = True
            return SuccessfulTrajectory._create(
                root_entry_id=self._root.entry_id,
                root_anchor_id=self._root.return_reference.anchor_id,
                lineage_id=self._lineage.lineage_id,
                episode_meta=self._episode_meta,
                goal=self._goal,
                verdict=verdict,
                goal_receipt=goal_receipt,
                verdict_receipt=verdict_receipt,
                ledger_head_sequence_at_begin=self._ledger_head_sequence_at_begin,
                checkpoints=tuple(self._checkpoints),
                success_t_game_ms=success_ms,
                owner_token=self._owner_token,
            )


class ReverseCurriculum:
    """Own trajectory capabilities and derive nearest-to-farthest S3 ladders."""

    def __init__(
        self,
        archive: FrontierArchive,
        active_lineages: ActiveLineageAuthority,
        ledger: LedgerReceiptSource,
    ) -> None:
        if not isinstance(archive, FrontierArchive):
            raise TypeError("archive must be a FrontierArchive")
        if not callable(getattr(active_lineages, "require_active", None)):
            raise TypeError("active_lineages must provide require_active(device)")
        self._archive = archive
        self._active_lineages = active_lineages
        self._ledger = require_receipt_source(ledger)
        self._claimed_lineage_ids: set[str] = set()
        self._issued_ladders: dict[int, _IssuedSnapshot] = {}
        self._issued_start_bindings: dict[int, _StartBinding] = {}
        self._issued_starts: dict[int, _IssuedSnapshot] = {}
        self._issued_trajectory_bindings: dict[int, _DeviceBinding] = {}
        self._issued_trajectories: dict[int, _IssuedSnapshot] = {}
        self._lock = Lock()
        self._owner_token = object()

    def begin(
        self,
        root: EarnedState,
        lineage: ReachabilityLineage,
        device: CheckpointCapture,
        goal: GoalSpec,
        *,
        started_at_ms: int,
    ) -> TrajectoryRecorder:
        root = self._archive.require_completed_tier_a_capture(root)
        if not isinstance(root.return_reference, TierAAnchorReference):
            raise ValueError("S3 requires a Tier-A earned anchor root")
        lineage = _require_exact_active_lineage(
            self._archive,
            self._active_lineages,
            lineage,
            device,
        )
        if lineage.root_entry_id != root.entry_id:
            raise ReverseCurriculumError(
                "trajectory lineage must descend from the exact Tier-A root"
            )
        episode_meta = lineage.episode_meta
        if episode_meta.source == "eval":
            raise ValueError("evaluation episodes cannot generate curricula")
        if episode_meta.save_slot_origin != root.anchor_ref:
            raise ValueError(
                "trajectory provenance must name its durable root anchor_id"
            )
        save_state = getattr(device, "save_state", None)
        if not callable(save_state):
            raise TypeError("checkpoint device must provide save_state()")
        if type(goal) is not GoalSpec:
            raise TypeError("goal must be the canonical GoalSpec")
        if goal.context.place_node != root.place_node.node_id:
            raise ValueError("trajectory goal context must name the root place")
        if goal.context.save_slot != root.goal_save_slot:
            raise ValueError("trajectory goal must use the root's archive return ref")
        with open_verified_ledger(self._ledger) as reader:
            goal_receipt, _ = require_durable_event(
                reader,
                f"goal:{goal.goal_id}",
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=goal,
            )
            ledger_records = reader.records()
            ledger_head_sequence = ledger_records[-1].sequence
        started = _require_nonnegative_int(started_at_ms, "started_at_ms")
        with self._lock:
            if lineage.lineage_id in self._claimed_lineage_ids:
                raise ReverseCurriculumError(
                    "active trajectory lineage is already bound to a device"
                )
            recorder = TrajectoryRecorder(
                active_lineages=self._active_lineages,
                archive=self._archive,
                root=root,
                lineage=lineage,
                device=device,
                goal=goal,
                goal_receipt=goal_receipt,
                ledger_head_sequence_at_begin=ledger_head_sequence,
                started_at_ms=started,
                owner_token=self._owner_token,
            )
            self._claimed_lineage_ids.add(lineage.lineage_id)
        return recorder

    def complete(
        self,
        recorder: TrajectoryRecorder,
        verdict_receipt: LedgerRecord,
    ) -> SuccessfulTrajectory:
        if type(recorder) is not TrajectoryRecorder:
            raise TypeError("recorder must be a TrajectoryRecorder")
        if recorder._owner_token is not self._owner_token:
            raise ReverseCurriculumError(
                "trajectory recorder belongs to a different curriculum"
            )
        self._archive.require_completed_tier_a_capture(recorder.root)
        with open_verified_ledger(self._ledger) as reader:
            goal_receipt, _ = require_durable_receipt(
                reader,
                recorder.goal_receipt,
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=recorder._goal,
            )
            durable_verdict_receipt, verdict = require_durable_receipt(
                reader,
                verdict_receipt,
                kind="verdict",
                payload_type=Verdict,
            )
        if durable_verdict_receipt.sequence <= max(
            goal_receipt.sequence,
            recorder._ledger_head_sequence_at_begin,
        ):
            raise ReverseCurriculumError(
                "trajectory verdict must be recorded after the trajectory began"
            )
        trajectory = recorder._complete(
            verdict,
            goal_receipt=goal_receipt,
            verdict_receipt=durable_verdict_receipt,
        )
        snapshot = _IssuedSnapshot(
            instance=trajectory,
            fields=_trajectory_snapshot(trajectory),
        )
        with self._lock:
            self._issued_trajectories[id(trajectory)] = snapshot
            self._issued_trajectory_bindings[id(trajectory)] = _DeviceBinding(
                device=recorder._device,
                generation=recorder._device_generation,
            )
        return trajectory

    def _require_issued_trajectory(
        self,
        trajectory: SuccessfulTrajectory,
    ) -> SuccessfulTrajectory:
        if (
            type(trajectory) is not SuccessfulTrajectory
            or getattr(trajectory, "_owner_token", None) is not self._owner_token
        ):
            raise ReverseCurriculumError(
                "successful trajectory was not issued by this curriculum"
            )
        with self._lock:
            issued = self._issued_trajectories.get(id(trajectory))
        if issued is None or issued.instance is not trajectory:
            raise ReverseCurriculumError(
                "successful trajectory was not issued by this curriculum"
            )
        try:
            current_fields = _trajectory_snapshot(trajectory)
        except Exception as error:
            raise ReverseCurriculumError(
                "successful trajectory was mutated after issuance"
            ) from error
        if current_fields != issued.fields:
            raise ReverseCurriculumError(
                "successful trajectory was mutated after issuance"
            )
        return trajectory

    def _require_issued_start(self, start: CurriculumStart) -> CurriculumStart:
        if (
            type(start) is not CurriculumStart
            or getattr(start, "_owner_token", None) is not self._owner_token
        ):
            raise ReverseCurriculumError(
                "curriculum start was not issued by this curriculum"
            )
        with self._lock:
            issued = self._issued_starts.get(id(start))
        if issued is None or issued.instance is not start:
            raise ReverseCurriculumError(
                "curriculum start was not issued by this curriculum"
            )
        try:
            current_fields = _start_snapshot(start)
        except Exception as error:
            raise ReverseCurriculumError(
                "curriculum start was mutated after issuance"
            ) from error
        if current_fields != issued.fields:
            raise ReverseCurriculumError("curriculum start was mutated after issuance")
        return start

    def require_owned_start(self, start: CurriculumStart) -> CurriculumStart:
        """Validate a schedule descriptor without exposing reset authority."""

        return self._require_issued_start(start)

    def restore_start(
        self,
        start: CurriculumStart,
        device: object,
    ) -> ReachabilityLineage:
        """Apply one issued start only to its live issuing device generation."""

        start = self._require_issued_start(start)
        with self._lock:
            binding = self._issued_start_bindings.get(id(start))
        if binding is None or binding.device is not device:
            raise ReverseCurriculumError(
                "curriculum start does not belong to this exact device"
            )
        if _device_generation(device) != binding.generation:
            raise ReverseCurriculumError(
                "curriculum start belongs to an expired device generation"
            )

        active = self._active_lineages.require_active(device)
        active = self._archive.require_active_lineage(active, device=device)
        if (
            active.root_entry_id != start.root_entry_id
            or active.episode_meta.save_slot_origin != start.root_anchor_id
        ):
            raise ReverseCurriculumError(
                "curriculum reset episode does not descend from the exact root"
            )

        root = self._archive.get(start.root_entry_id)
        if root is None:
            raise ReverseCurriculumError("curriculum root is no longer archived")
        root = self._archive.require_completed_tier_a_capture(root)
        reference = root.return_reference
        if (
            not isinstance(reference, TierAAnchorReference)
            or reference.anchor_id != start.root_anchor_id
        ):
            raise ReverseCurriculumError(
                "curriculum start root does not match the durable anchor"
            )

        with open_verified_ledger(self._ledger) as reader:
            _goal_receipt, goal = require_durable_event(
                reader,
                start.goal_event_id,
                kind="goal",
                payload_type=GoalSpec,
            )
            _verdict_receipt, verdict = require_durable_event(
                reader,
                start.verdict_event_id,
                kind="verdict",
                payload_type=Verdict,
            )
        if (
            goal.goal_id != start.goal_id
            or verdict.goal_id != start.goal_id
            or verdict.episode_id != start.episode_id
            or verdict.result != "achieved"
            or verdict.flips != 0
        ):
            raise ReverseCurriculumError(
                "curriculum start no longer matches durable success evidence"
            )

        if binding.reset_kind == "anchor_manifest":
            if binding.reset_ref != reference.manifest_ref:
                raise ReverseCurriculumError(
                    "curriculum root reset does not name its durable manifest"
                )
            restore = getattr(device, "restore_anchor", None)
            if not callable(restore):
                raise TypeError("curriculum device must provide restore_anchor()")
            restore(binding.reset_ref)
        else:
            reset = getattr(device, "reset", None)
            if not callable(reset):
                raise TypeError("curriculum device must provide reset()")
            reset("A", binding.reset_ref)

        if _device_generation(device) != binding.generation:
            raise ReverseCurriculumError(
                "device generation changed while applying curriculum start"
            )
        after = self._active_lineages.require_active(device)
        after = self._archive.require_active_lineage(after, device=device)
        if after is not active:
            raise ReverseCurriculumError(
                "active lineage changed while applying curriculum start"
            )
        return after

    def require_owned_ladder(
        self,
        ladder: ReverseCurriculumLadder,
    ) -> ReverseCurriculumLadder:
        """Validate an entire reset-authority ladder before scheduling it."""

        if (
            type(ladder) is not ReverseCurriculumLadder
            or getattr(ladder, "_owner_token", None) is not self._owner_token
        ):
            raise ReverseCurriculumError(
                "curriculum ladder was not issued by this curriculum"
            )
        with self._lock:
            issued = self._issued_ladders.get(id(ladder))
        if issued is None or issued.instance is not ladder:
            raise ReverseCurriculumError(
                "curriculum ladder was not issued by this curriculum"
            )
        try:
            current_fields = _ladder_snapshot(ladder)
        except Exception as error:
            raise ReverseCurriculumError(
                "curriculum ladder was mutated after issuance"
            ) from error
        if current_fields != issued.fields:
            raise ReverseCurriculumError("curriculum ladder was mutated after issuance")
        for start in ladder.starts:
            self.require_owned_start(start)
        return ladder

    def build_ladder(
        self,
        trajectory: SuccessfulTrajectory,
    ) -> ReverseCurriculumLadder:
        trajectory = self._require_issued_trajectory(trajectory)
        with self._lock:
            device_binding = self._issued_trajectory_bindings.get(id(trajectory))
        if device_binding is None:
            raise ReverseCurriculumError(
                "successful trajectory has no issuing device binding"
            )
        root = self._archive.get(trajectory.root_entry_id)
        if root is None:
            raise ReverseCurriculumError("trajectory root is no longer archived")
        root = self._archive.require_completed_tier_a_capture(root)
        with open_verified_ledger(self._ledger) as reader:
            goal_receipt, _ = require_durable_receipt(
                reader,
                trajectory.goal_receipt,
                kind="goal",
                payload_type=GoalSpec,
                expected_payload=trajectory.goal,
            )
            verdict_receipt, _ = require_durable_receipt(
                reader,
                trajectory.verdict_receipt,
                kind="verdict",
                payload_type=Verdict,
                expected_payload=trajectory.verdict,
            )
        if verdict_receipt.sequence <= max(
            goal_receipt.sequence,
            trajectory.ledger_head_sequence_at_begin,
        ):
            raise ReverseCurriculumError(
                "trajectory verdict must be recorded after the trajectory began"
            )
        reference = root.return_reference
        if (
            not isinstance(reference, TierAAnchorReference)
            or reference.anchor_id != trajectory.root_anchor_id
            or trajectory.checkpoints[0].reset_kind != "anchor_manifest"
            or trajectory.checkpoints[0].reset_ref != reference.manifest_ref
        ):
            raise ReverseCurriculumError(
                "trajectory root no longer matches its durable anchor manifest"
            )
        starts = tuple(
            CurriculumStart._create(
                start_id=f"s3_start_{uuid4().hex}",
                reset_kind=checkpoint.reset_kind,
                checkpoint_t_game_ms=checkpoint.t_game_ms,
                distance_to_success_ms=(
                    trajectory.success_t_game_ms - checkpoint.t_game_ms
                ),
                root_entry_id=trajectory.root_entry_id,
                root_anchor_id=trajectory.root_anchor_id,
                lineage_id=trajectory.lineage_id,
                episode_id=trajectory.episode_meta.episode_id,
                goal_id=trajectory.goal.goal_id,
                goal_event_id=goal_receipt.event_id,
                verdict_event_id=verdict_receipt.event_id,
                owner_token=self._owner_token,
            )
            for checkpoint in reversed(trajectory.checkpoints)
        )
        ladder = ReverseCurriculumLadder._create(
            starts=starts,
            owner_token=self._owner_token,
        )
        snapshots = tuple(
            (
                id(start),
                _IssuedSnapshot(instance=start, fields=_start_snapshot(start)),
            )
            for start in starts
        )
        with self._lock:
            self._issued_starts.update(snapshots)
            self._issued_start_bindings.update(
                (
                    id(start),
                    _StartBinding(
                        device=device_binding.device,
                        generation=device_binding.generation,
                        reset_kind=checkpoint.reset_kind,
                        reset_ref=checkpoint.reset_ref,
                    ),
                )
                for start, checkpoint in zip(
                    starts,
                    reversed(trajectory.checkpoints),
                )
            )
            self._issued_ladders[id(ladder)] = _IssuedSnapshot(
                instance=ladder,
                fields=_ladder_snapshot(ladder),
            )
        return ladder


__all__ = [
    "ActiveLineageAuthority",
    "CapturedCheckpoint",
    "CheckpointCapture",
    "CurriculumStart",
    "NEAR_SUCCESS_MAX_MS",
    "ReverseCurriculum",
    "ReverseCurriculumError",
    "ReverseCurriculumLadder",
    "SuccessfulTrajectory",
    "TrajectoryRecorder",
]
