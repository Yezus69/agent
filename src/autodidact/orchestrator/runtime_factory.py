"""Concrete Session-C runtime wiring for the accepted AUTODIDACT components.

This module is deliberately boring about authority: construction is cheap and
side-effect free, while :meth:`IntegratedRuntime.start` owns every native or
model process it starts and records each cleanup boundary immediately.  The
runtime never synthesizes rewards, verdicts, anchors, evaluation successes, or
flow counters.  All five smoke counters advance only at their real durable or
optimizer boundaries.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
from threading import Condition, Event, Lock, RLock, Thread, current_thread
import time
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from autodidact.actor import (
    ACTION_CHUNK_LEN,
    EGOCENTRIC_PARAMS_DIM,
    PActPipeline,
    PActRequest,
    PActService,
    PActTrace,
    SKILL_EMBEDDING_DIM,
    STYLE_DIM,
    TEXT_EMBEDDING_DIM,
    WorldModelActStepper,
    build_actor,
    build_critic,
    build_imagination_trainer,
    load_actor_config,
)
from autodidact.actor.imitation import (
    SELF_IMITATION_RETURN_ARRAY,
    VerifiedSelfImitationBatch,
)
from autodidact.contracts import (
    Action,
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Observation,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture import (
    ContinuousDirector,
    CultureClient,
    CultureInputError,
    CultureModelSpec,
    CultureTransportError,
    FrozenHashTextEncoder,
    LearnableDisagreementIntrinsic,
    LlamaCppLaunchOptions,
    LocalLlamaCppServer,
    NoveltyBudgetScope,
    OwnedPixelFrame,
    Sm64BootTerminalVerifier,
    build_sm64_seed_player,
    load_culture_model_spec,
    resolve_local_llama_cpp_artifacts,
)
from autodidact.culture.reward_registry import CheckerSource, RewardRegistry
from autodidact.culture.scene_anchor import (
    MAX_ANCHOR_SCENE_PNG_BYTES,
    LoadedSceneAnchor,
    SceneAnchorCandidateRejected,
)
from autodidact.culture.scene_gate import SceneGateResult, verify_in_course_scene
from autodidact.culture.judges import PixelClip, VLMClipJudge
from autodidact.device import EpisodeAbortedError
from autodidact.device.sm64 import SM64_NATIVE_HZ, Sm64Device, Sm64Fleet
from autodidact.device.sm64.adapter import _act_frame as _sm64_act_frame
from autodidact.evalx import EvaluationStore
from autodidact.memory import (
    AuditRecord,
    ConfigHashRecord,
    EvidenceRef,
    Ledger,
    LedgerRecord,
)
from autodidact.orchestrator.boot import BootRecordReplayer, BootReplayCancelled
from autodidact.selfplay import (
    EarnedState,
    FrontierArchive,
    HintBiasMixer,
    ReachabilityLineage,
    S1SeedRunner,
    SeedSessionResult,
    TierAAnchorReference,
)
from autodidact.substrate import (
    AsyncSemanticStamper,
    FrameStack,
    ReplayFeatureStamper,
    SemanticEncoder,
    build_act_encoder,
    build_audio_encoder,
)
from autodidact.worldmodel import (
    ReplaySequenceLoader,
    WorldModel,
    WorldModelTrainer,
    load_world_model_config,
    select_cuda_device_by_name,
)
from autodidact.worldmodel.replay import ReplayStore
from autodidact.worldmodel.sequences import (
    AUDIT_FRAME_ARRAY,
    GAME_TIME_MS_ARRAY,
)

from .anchors import RuntimeAnchorCoordinator
from .actor_success import (
    ActorSuccessAdmissionError,
    ActorSuccessAdmissionService,
    SelfImitationDelivery,
    _goal_receipt_before,
    _is_complete_stable_episode_snapshot,
    _is_derived_shard,
    _seed_receipts_before,
    actor_success_batch_idempotency_key,
)
from .config import RuntimeConfig
from .day_cycle import DayCycleError, DayCycleJobs
from .day_cycle_jobs import (
    ProductionDayCycleJobs,
    RuntimeDayCycleCapabilityError,
    RuntimeDayCycleIntegrityError,
)
from .discovery_diagnostic import (
    DiscoveryStallDiagnosticAction,
    snapshot_discovery_runtime_health,
)
from .director_cadence import DirectorCadenceMonitor, DirectorCadenceSnapshot
from .durable_day_cycle import (
    DurableDayCycleError,
    DurableDayCycleIntegrityError,
    DurableDayCycleScheduler,
)
from .hint_bias import S2HintBiasService
from .hud_measurement import RuntimeHudMeasurementService
from .lifecycle import CancellationToken, RuntimeCounters
from .live_day_cycle import (
    DurableEvidenceAuditor,
    DurableOutcomeScanner,
    DurableRMLabelRefresher,
    DurableRMLabelStore,
    FrozenGoalEmbeddingProvider,
    IntrinsicReplayReference,
    ReplayVerdictDurationProvider,
    Sm64KnownCourseResolver,
    VLMReplayOutcomeRejudge,
)
from .live_s3 import LiveS3CurriculumCoordinator
from .native_sm64_evaluation import (
    LedgerCriticalAlarmCounter,
    LivePActSnapshotProvider,
    NativeSm64EvaluationBounds,
    NativeSm64EvaluationGoal,
    NativeSm64EvaluationSuiteCompatibility,
    NativeSm64FrozenPolicyEvaluator,
    NativeSm64ObservationTrackerFactory,
    SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID,
    Sm64HudOcrVlmEvaluationJudge,
)
from .p_learn import (
    InferenceWeightSnapshot,
    PLearnBatchContext,
    PLearnIntrinsicEvidence,
    PLearnMetrics,
    PLearnSelfImitationDeferredError,
    PLearnSelfImitationTimeoutError,
    PLearnSelfImitationUnavailableError,
    PLearnService,
    PLearnState,
)
from .replay_collector import (
    EpisodeEndReason,
    ReplayCollector,
    ReplayEpisodeReceipt,
)
from .replay_retention import ReplayRetentionService
from .runtime_evidence import RuntimeEvidenceStore
from .seeding import RuntimeSeedLineageScope, RuntimeSeedStartController
from .speed_transitions import (
    ActiveSpeedBoundaryError,
    ActorEpisodeSpeedCoordinator,
    ActorEpisodeSpeedLease,
    SeedSessionSpeedCoordinator,
    SeedSessionSpeedLease,
    SpeedTransitionError,
    SpeedTransitionSnapshot,
)
from .supervision import RestartPolicy, RestartSupervisor
from .tripwire_lifetime import DurableTripwireLifetime
from .tripwire_store import SQLiteTripwireStateStore
from .tripwire_telemetry import (
    BufferedLearnerTelemetrySink,
    RollingTripwireTelemetry,
)
from .tripwires import (
    TripwireAction,
    TripwireController,
    TripwireDecision,
    TripwireState,
)


_MODEL_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "models.yaml"
_DIRECTOR_OWNER = "sm64-runtime-primary-frame"
_FIRST_COURSE_MILESTONE = "first_course"
_FIRST_COURSE_GOAL_ID = "sm64.frontier.first_course.v1"
_FIRST_COURSE_NODE_PREFIX = "sm64.first_course."
_FIRST_COURSE_NAME = "First agent-reached playable course"
_AGENT_AREA_NODE_PREFIX = "sm64.agent_area."
_AGENT_AREA_NAME = "Agent-reached playable area"
_AGENT_ANCHOR_SOURCES = frozenset({"actor", "director_seed", "hint_biased"})
_AGENT_AREA_LOOP_CLOSURE_COSINE = 0.94
_EVIDENCE_INTERVAL_SECONDS = 10.0
_DAY_TICK_MAX_SECONDS = 30.0
_SCENE_GATE_INTERVAL_SECONDS = 12.0
_SEED_SCENE_GATE_INTERVAL_SECONDS = 12.0
_SEED_INSTANCE_COUNT = 2
_ACTOR_SUCCESS_REPLAY_TIMEOUT_SECONDS = 120.0
_SEED_SCENE_REPLAY_AUDITOR = "autodidact.seed_scene_replay.v1"
_SEED_SCENE_REPLAY_TIMEOUT_SECONDS = 120.0
_NATIVE_EVALUATION_ACTION_TIMEOUT_SECONDS = 30.0
_NATIVE_EVALUATION_MINIMUM_OVERHEAD_SECONDS = 300.0
_LEGACY_NATIVE_EVALUATION_VLM_WALL_SECONDS = 5.0
_SPEED_PENDING_MINIMUM_SECONDS = 3_600.0
_SPEED_PENDING_RECOVERY_SECONDS = 600.0
_NATIVE_EVALUATION_SUITE_COMPATIBILITY_AUTHORITY = (
    "native-sm64-evaluation:culture-wall-budget-5s-to-model-seat-v1"
)


def _culture_completion_wall_seconds(culture_spec: CultureModelSpec) -> float:
    """Return the full configured bound for all schema-correction attempts."""

    if not isinstance(culture_spec, CultureModelSpec):
        raise TypeError("culture_spec must be the bound CultureModelSpec")
    return culture_spec.request_timeout_seconds * culture_spec.max_attempts


def _native_evaluation_seed_wall_seconds(
    config: RuntimeConfig,
    culture_spec: CultureModelSpec,
) -> float:
    """Enclose paced play, one action boundary, and the bound VLM request."""

    if not isinstance(config, RuntimeConfig):
        raise TypeError("config must be the resolved RuntimeConfig")
    if not isinstance(culture_spec, CultureModelSpec):
        raise TypeError("culture_spec must be the bound CultureModelSpec")
    play_wall_seconds = (
        config.acceptance.m1.max_play_seconds / config.device.minimum_speed_x
    )
    judgment_reserve_seconds = (
        _culture_completion_wall_seconds(culture_spec)
        + _NATIVE_EVALUATION_ACTION_TIMEOUT_SECONDS
    )
    return play_wall_seconds + max(
        _NATIVE_EVALUATION_MINIMUM_OVERHEAD_SECONDS,
        judgment_reserve_seconds,
    )


def _native_evaluation_suite_compatibility(
    config: RuntimeConfig,
    client: CultureClient,
) -> NativeSm64EvaluationSuiteCompatibility:
    """Reconstruct only the accepted pre-model-seat-budget suite identity."""

    if not isinstance(config, RuntimeConfig):
        raise TypeError("config must be the resolved RuntimeConfig")
    if not isinstance(client, CultureClient):
        raise TypeError("client must be the configured CultureClient")
    legacy_judge = Sm64HudOcrVlmEvaluationJudge(
        client,
        max_vlm_wall_seconds=_LEGACY_NATIVE_EVALUATION_VLM_WALL_SECONDS,
    )
    return NativeSm64EvaluationSuiteCompatibility(
        authority_id=_NATIVE_EVALUATION_SUITE_COMPATIBILITY_AUTHORITY,
        superseded_goal_authority_ids=(legacy_judge.authority_id,),
        superseded_max_wall_seconds=(
            config.acceptance.m1.max_play_seconds / config.device.minimum_speed_x
            + _NATIVE_EVALUATION_MINIMUM_OVERHEAD_SECONDS
        ),
    )


class RuntimeIntegrationError(RuntimeError):
    """A required live component failed outside a recoverable policy boundary."""


@dataclass(frozen=True, slots=True)
class _CultureClientLanes:
    """Keep continuous shared work off the paused Director/control lane."""

    shared: CultureClient
    control: CultureClient

    def __post_init__(self) -> None:
        if not isinstance(self.shared, CultureClient) or not isinstance(
            self.control,
            CultureClient,
        ):
            raise TypeError("Culture client lanes require configured clients")
        if self.shared is self.control:
            raise ValueError("shared and control Culture lanes must be independent")
        if self.shared.max_in_flight_requests is None:
            raise ValueError("shared Culture lane must have bounded capacity")
        if self.control.max_in_flight_requests is not None:
            raise ValueError(
                "Director/control Culture lane must be independently admitted"
            )

    def evaluation_judge(self) -> Sm64HudOcrVlmEvaluationJudge:
        """Build nightly judgment with the bound model-seat request budget."""

        return Sm64HudOcrVlmEvaluationJudge(
            self.control,
            max_vlm_wall_seconds=_culture_completion_wall_seconds(
                self.control.spec,
            ),
        )


class _SeedSceneFinalizationError(RuntimeIntegrationError):
    """A published seed scene could not cross its durable replay boundary."""


class RuntimeShutdownError(RuntimeIntegrationError):
    def __init__(self, errors: tuple[tuple[str, BaseException], ...]) -> None:
        self.errors = errors
        super().__init__(
            "runtime cleanup failed for: "
            + "; ".join(
                f"{name} ({type(error).__name__}: {error})" for name, error in errors
            )
        )


def _await_first_director_publication(
    monitor: DirectorCadenceMonitor,
    cancellation: CancellationToken,
    *,
    waiter: Callable[[float], bool] | None = None,
) -> DirectorCadenceSnapshot:
    """Hold heavy Culture consumers until one post-start revision is real.

    Collection and P-LEARN may already be running while this gate observes the
    Director.  The gate consumes the monitor's existing bounded startup grace;
    it neither resets the cadence epoch nor manufactures a warmup revision.
    """

    if not isinstance(monitor, DirectorCadenceMonitor):
        raise TypeError("monitor must be a DirectorCadenceMonitor")
    if not isinstance(cancellation, CancellationToken):
        raise TypeError("cancellation must be a CancellationToken")
    wait = cancellation.wait if waiter is None else waiter
    if not callable(wait):
        raise TypeError("waiter must be callable")

    while True:
        snapshot = monitor.raise_if_failed()
        if snapshot.last_success_monotonic is not None:
            return snapshot
        if cancellation.cancelled:
            raise RuntimeIntegrationError(
                "runtime startup cancelled before the first Director publication"
            )
        remaining = snapshot.startup_grace_remaining_seconds
        if remaining <= 0.0:
            # raise_if_failed() above normally owns this boundary.  Retain an
            # explicit fail-closed branch for an incoherent custom clock.
            detail = (
                ""
                if snapshot.last_error is None
                else f"; latest Director error: {snapshot.last_error}"
            )
            raise RuntimeIntegrationError(
                "Director startup grace expired without a real publication" + detail
            )
        if wait(min(0.05, remaining)):
            raise RuntimeIntegrationError(
                "runtime startup cancelled before the first Director publication"
            )


def _copy_inference_world_model(
    training_world_model: WorldModel,
    registry: RewardRegistry,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> WorldModel:
    """Clone model parameters while retaining the canonical reward authority."""

    if not isinstance(training_world_model, WorldModel):
        raise TypeError("training_world_model must be WorldModel")
    if not isinstance(registry, RewardRegistry):
        raise TypeError("registry must be RewardRegistry")
    if getattr(training_world_model, "_registry", None) is not registry:
        raise RuntimeIntegrationError(
            "training world model is not bound to the runtime reward registry"
        )

    # RewardRegistry owns an RLock and is the immutable authority behind every
    # registered channel.  Reuse only that authority: deepcopy still creates
    # independent storage for every tensor-bearing model component.
    inference_world_model = copy.deepcopy(
        training_world_model,
        {id(registry): registry},
    )
    if getattr(inference_world_model, "_registry", None) is not registry:
        raise RuntimeIntegrationError(
            "inference world model lost the runtime reward registry authority"
        )
    return inference_world_model.to(device=device, dtype=dtype)


class _SeedCancelled(RuntimeError):
    pass


def _terminal_day_cycle_error(error: BaseException) -> bool:
    if isinstance(
        error,
        (
            DurableDayCycleIntegrityError,
            RuntimeDayCycleCapabilityError,
            RuntimeDayCycleIntegrityError,
        ),
    ):
        return True
    if isinstance(error, DayCycleError):
        return any(
            _terminal_day_cycle_error(failure) for _name, failure in error.failures
        )
    return type(error).__name__.endswith("IntegrityError")


def _retryable_scene_error(error: BaseException) -> bool:
    if isinstance(error, CultureInputError):
        return False
    if isinstance(error, (CultureTransportError, TimeoutError)):
        return True
    return isinstance(error, RuntimeIntegrationError) and str(error) in {
        "actor scene candidate is stale",
        "actor scene lease is no longer active",
        "actor device did not emit a scene keyframe",
    }


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _is_first_course_anchor(entry: EarnedState) -> bool:
    """Recognize only the exact Tier-A product minted by the live scene gate."""

    reference = entry.return_reference
    node_id = entry.place_node.node_id
    if not isinstance(reference, TierAAnchorReference):
        return False
    if not node_id.startswith(_FIRST_COURSE_NODE_PREFIX):
        return False
    suffix = node_id.removeprefix(_FIRST_COURSE_NODE_PREFIX)
    return (
        len(suffix) == 24
        and all(character in "0123456789abcdef" for character in suffix)
        and entry.place_node.name == _FIRST_COURSE_NAME
        and reference.runtime_lineage.episode_meta.source in _AGENT_ANCHOR_SOURCES
    )


def _is_agent_scene_anchor(entry: EarnedState) -> bool:
    """Recognize every Tier-A area emitted by the live pixel scene gate."""

    if _is_first_course_anchor(entry):
        return True
    reference = entry.return_reference
    node_id = entry.place_node.node_id
    if not isinstance(reference, TierAAnchorReference):
        return False
    if not node_id.startswith(_AGENT_AREA_NODE_PREFIX):
        return False
    suffix = node_id.removeprefix(_AGENT_AREA_NODE_PREFIX)
    return (
        len(suffix) == 24
        and all(character in "0123456789abcdef" for character in suffix)
        and entry.place_node.name == _AGENT_AREA_NAME
        and reference.runtime_lineage.episode_meta.source in _AGENT_ANCHOR_SOURCES
    )


def _is_anchor_from_run_generation(
    entry: EarnedState,
    run_generation_id: str,
) -> bool:
    reference = entry.return_reference
    return (
        isinstance(reference, TierAAnchorReference)
        and reference.runtime_lineage.run_id == run_generation_id
    )


def _discovery_reach_event_prefix(run_generation_id: str) -> str:
    digest = hashlib.sha256(run_generation_id.encode("utf-8")).hexdigest()
    return f"discovery_reach:{digest}:"


def _discovery_reach_records(
    ledger: Ledger,
    run_generation_id: str,
    *,
    episode_id: str | None = None,
) -> tuple[LedgerRecord, ...]:
    """Return generation-bound receipt identities without hiding ID conflicts."""

    prefix = _discovery_reach_event_prefix(run_generation_id)
    if episode_id is not None:
        expected_event_id = (
            prefix + hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
        )
        return tuple(
            record
            for record in ledger.records(kind="verdict")
            if record.event_id == expected_event_id
        )
    selected: list[LedgerRecord] = []
    for record in ledger.records(kind="verdict"):
        verdict = record.payload
        if not isinstance(verdict, Verdict):
            continue
        expected_event_id = (
            prefix + hashlib.sha256(verdict.episode_id.encode("utf-8")).hexdigest()
        )
        if record.event_id == expected_event_id:
            selected.append(record)
    return tuple(selected)


def _is_stable_achieved_verdict_history(
    records: tuple[LedgerRecord, ...],
    verdict: Verdict,
) -> bool:
    history = tuple(
        record.payload
        for record in records
        if isinstance(record.payload, Verdict)
        and record.payload.episode_id == verdict.episode_id
        and record.payload.goal_id == verdict.goal_id
    )
    if not history:
        return False
    return all(item.result == "achieved" and item.flips == 0 for item in history)


def _is_authorized_discovery_reach_record(
    record: LedgerRecord,
    records: tuple[LedgerRecord, ...],
    *,
    evidence_root: Path | None,
) -> bool:
    verdict = record.payload
    return (
        isinstance(verdict, Verdict)
        and _is_exact_scene_success_verdict(
            verdict,
            evidence_root=evidence_root,
        )
        and _is_stable_achieved_verdict_history(records, verdict)
    )


def _retract_discovery_reach_record(
    ledger: Ledger,
    record: LedgerRecord,
    *,
    run_generation_id: str,
    evidence_root: Path,
    reasons: tuple[str, ...],
) -> bool:
    """Append one immutable auditor retraction for an impossible reach receipt."""

    verdict = record.payload
    if not isinstance(verdict, Verdict):
        raise RuntimeIntegrationError(
            "discovery reach retraction requires a canonical verdict record"
        )
    selected_reasons = tuple(sorted(set(reasons)))
    if not selected_reasons or any(
        not reason or reason.strip() != reason for reason in selected_reasons
    ):
        raise RuntimeIntegrationError(
            "discovery reach retraction requires stable reason codes"
        )
    artifact_payload = _canonical_bytes(
        {
            "kind": "discovery_reach_authority_retraction",
            "original": {
                "event_id": record.event_id,
                "record_hash": record.record_hash,
                "sequence": record.sequence,
                "verdict": verdict.model_dump(mode="json"),
            },
            "reasons": selected_reasons,
            "run_generation_id": run_generation_id,
            "schema_version": 1,
        }
    )
    artifact_path, artifact_digest = _write_new_content_addressed(
        evidence_root,
        payload=artifact_payload,
        suffix=".discovery-retraction.json",
    )
    event_digest = hashlib.sha256(
        _canonical_bytes(
            {
                "artifact_sha256": artifact_digest,
                "original_record_hash": record.record_hash,
                "run_generation_id": run_generation_id,
            }
        )
    ).hexdigest()
    event_id = f"discovery_reach_retraction:{event_digest}"
    retraction = Verdict(
        goal_id=verdict.goal_id,
        episode_id=verdict.episode_id,
        result="undecided",
        confidence=1.0,
        source="auditor",
        evidence=(
            VerdictEvidence(
                t_ms=max(item.t_ms for item in verdict.evidence),
                note=(
                    "startup discovery authority retraction; "
                    f"original={record.event_id}; "
                    f"reasons={','.join(selected_reasons)}; "
                    f"artifact=sha256:{artifact_digest}; "
                    f"uri={artifact_path.as_uri()}"
                ),
            ),
        ),
        flips=1,
    )
    existing = tuple(
        candidate
        for candidate in ledger.records(kind="verdict")
        if candidate.event_id == event_id
    )
    if existing:
        if len(existing) != 1 or existing[0].payload != retraction:
            raise RuntimeIntegrationError(
                "discovery reach retraction identity is already bound differently"
            )
        return False
    committed = ledger.append_verdict(retraction, event_id=event_id)
    if committed.event_id != event_id or committed.payload != retraction:
        raise RuntimeIntegrationError(
            "discovery reach retraction did not commit exact ledger content"
        )
    return True


def _is_exact_scene_success_verdict(
    verdict: object,
    *,
    evidence_root: Path | None = None,
) -> bool:
    if not isinstance(verdict, Verdict):
        return False
    if (
        verdict.goal_id != _FIRST_COURSE_GOAL_ID
        or verdict.result != "achieved"
        or verdict.source != "vlm"
        or verdict.flips != 0
        or len(verdict.evidence) != 1
    ):
        return False
    parts = verdict.evidence[0].note.split("; ")
    if (
        len(parts) != 4
        or not parts[0].startswith("scene-gate quorum ")
        or not parts[1].startswith("frame=sha256:")
        or not parts[2].startswith("gate=sha256:")
        or not parts[3].startswith("uri=")
    ):
        return False
    quorum = parts[0].removeprefix("scene-gate quorum ").split("/")
    if len(quorum) != 2 or not all(value.isdigit() for value in quorum):
        return False
    positives, samples = (int(value) for value in quorum)
    if samples != 3 or positives not in {2, 3}:
        return False
    if not math.isclose(
        verdict.confidence,
        positives / samples,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        return False
    frame_digest = parts[1].removeprefix("frame=sha256:")
    gate_digest = parts[2].removeprefix("gate=sha256:")
    if not all(
        len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
        for digest in (frame_digest, gate_digest)
    ):
        return False
    gate_uri = parts[3].removeprefix("uri=")
    if not gate_uri.startswith("file:") or not gate_uri.endswith(
        f"/{gate_digest}.scene-gate.json"
    ):
        return False
    if evidence_root is None:
        return True
    root = evidence_root.expanduser().resolve(strict=False)
    frame_path = root / f"{frame_digest}.rgb"
    gate_path = root / f"{gate_digest}.scene-gate.json"
    if gate_uri != gate_path.as_uri():
        return False
    try:
        return (
            frame_path.is_file()
            and gate_path.is_file()
            and _file_sha256(frame_path) == frame_digest
            and _file_sha256(gate_path) == gate_digest
        )
    except OSError:
        return False


def _has_discovery_reach_record(
    ledger: Ledger,
    run_generation_id: str,
    *,
    evidence_root: Path | None = None,
) -> bool:
    records = ledger.records(kind="verdict")
    for record in _discovery_reach_records(ledger, run_generation_id):
        if _is_authorized_discovery_reach_record(
            record,
            records,
            evidence_root=evidence_root,
        ):
            return True
    return False


def _has_generic_scene_success_record(
    ledger: Ledger,
    episode_id: str,
    *,
    evidence_root: Path | None = None,
) -> bool:
    records = ledger.records(kind="verdict")
    for record in records:
        verdict = record.payload
        if (
            not isinstance(verdict, Verdict)
            or verdict.episode_id != episode_id
            or not _is_exact_scene_success_verdict(
                verdict,
                evidence_root=evidence_root,
            )
        ):
            continue
        stable_id = (
            "verdict:"
            + hashlib.sha256(
                _canonical_bytes(verdict.model_dump(mode="json"))
            ).hexdigest()
        )
        if record.event_id == stable_id and _is_stable_achieved_verdict_history(
            records,
            verdict,
        ):
            return True
    return False


def _load_checked_anchor_scene_frame(loaded: LoadedSceneAnchor) -> np.ndarray:
    """Recheck and decode the exact canonical RGB frame bound by an anchor."""

    if not isinstance(loaded, LoadedSceneAnchor):
        raise RuntimeIntegrationError(
            "scene verdict recovery requires a checked LoadedSceneAnchor"
        )
    manifest = loaded.manifest
    try:
        declared_scene = (loaded.manifest_path.parent / manifest.scene_image).resolve(
            strict=True
        )
        loaded_scene = loaded.scene_image_path.resolve(strict=True)
        encoded = loaded_scene.read_bytes()
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeIntegrationError(
            "checked scene anchor image cannot be resolved"
        ) from error
    if declared_scene != loaded_scene:
        raise RuntimeIntegrationError(
            "checked scene anchor image does not match its manifest member"
        )
    if not encoded or len(encoded) > MAX_ANCHOR_SCENE_PNG_BYTES:
        raise RuntimeIntegrationError(
            "checked scene anchor image has an invalid encoded size"
        )
    if hashlib.sha256(encoded).hexdigest() != manifest.scene_image_sha256:
        raise RuntimeIntegrationError(
            "checked scene anchor image changed after manifest validation"
        )
    try:
        with Image.open(BytesIO(encoded)) as image:
            if (
                image.format != "PNG"
                or getattr(image, "n_frames", 1) != 1
                or image.mode != "RGB"
                or image.size != (640, 360)
            ):
                raise RuntimeIntegrationError(
                    "checked scene anchor cannot reproduce canonical raw-RGB evidence"
                )
            image.load()
            frame = np.ascontiguousarray(
                np.asarray(image, dtype=np.uint8),
            ).copy()
    except RuntimeIntegrationError:
        raise
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise RuntimeIntegrationError(
            "checked scene anchor image cannot be decoded"
        ) from error
    frame.setflags(write=False)
    return frame


def _publish_loaded_anchor_scene_frame(
    loaded: LoadedSceneAnchor,
    evidence_root: Path,
) -> tuple[Path, str]:
    """Republish one checked anchor PNG as the normal raw-RGB artifact."""

    frame = _load_checked_anchor_scene_frame(loaded)
    return _write_new_content_addressed(
        evidence_root,
        payload=frame.tobytes(order="C"),
        suffix=".rgb",
    )


@dataclass(frozen=True, slots=True)
class _ReplayTerminalProof:
    episode_id: str
    goal_id: str
    terminal_t_game_ms: int
    terminal_audit_sha256: str
    source_identity: tuple[tuple[str, str, str], ...]


def _complete_terminal_replay_proof(
    replay: ReplayStore,
    episode: EpisodeMeta,
    goal_id: str,
    *,
    expected_t_game_ms: int,
    expected_audit_frame: np.ndarray,
    catalog: tuple | None = None,
) -> _ReplayTerminalProof | None:
    """Reopen one exact reset-to-terminal source episode and freeze its identity."""

    if catalog is None:
        catalog = replay.list_shards()
    sources = tuple(
        sorted(
            (
                info
                for info in catalog
                if info.episode_meta.episode_id == episode.episode_id
                and info.episode_meta.source in _AGENT_ANCHOR_SOURCES
                and not _is_derived_shard(info)
                and SELF_IMITATION_RETURN_ARRAY not in info.array_names
            ),
            key=lambda item: (item.created_ns, item.shard_id),
        )
    )
    if any(info.episode_meta != episode for info in sources):
        raise RuntimeIntegrationError(
            "anchor episode resolves conflicting durable replay provenance"
        )
    source_goals = {info.goal_id for info in sources}
    if len(source_goals) > 1:
        raise RuntimeIntegrationError(
            "anchor episode resolves multiple durable replay goals"
        )
    if source_goals != {goal_id}:
        return None
    try:
        complete = _is_complete_stable_episode_snapshot(replay, sources)
    except ActorSuccessAdmissionError:
        # An episode spanning a restart boundary fails shape validation; a
        # proof function answers "no proof", it does not kill its caller -
        # the ninth soak died on this raise reaching boot reconciliation.
        return None
    if not complete:
        return None
    final_source = sources[-1]
    required = {AUDIT_FRAME_ARRAY, GAME_TIME_MS_ARRAY}
    if not required <= set(final_source.immutable_array_names):
        return None
    with replay.open_sample(final_source) as opened:
        game_times = np.array(opened[GAME_TIME_MS_ARRAY], copy=True)
        audit_frames = np.array(opened[AUDIT_FRAME_ARRAY], copy=True)
    if (
        game_times.dtype != np.dtype(np.int64)
        or game_times.shape != (final_source.step_count,)
        or audit_frames.dtype != np.dtype(np.uint8)
        or audit_frames.shape != (final_source.step_count, *expected_audit_frame.shape)
    ):
        raise RuntimeIntegrationError(
            "anchor replay audit/time arrays have invalid dtype or shape"
        )
    if int(game_times[-1]) != expected_t_game_ms or not np.array_equal(
        audit_frames[-1], expected_audit_frame
    ):
        return None
    source_identity = tuple(
        (info.shard_id, info.generation_id, info.manifest_sha256) for info in sources
    )
    current = tuple(
        sorted(
            (
                info
                for info in replay.list_shards()
                if info.episode_meta == episode
                and info.goal_id == goal_id
                and info.episode_meta.source in _AGENT_ANCHOR_SOURCES
                and not _is_derived_shard(info)
                and SELF_IMITATION_RETURN_ARRAY not in info.array_names
            ),
            key=lambda item: (item.created_ns, item.shard_id),
        )
    )
    current_identity = tuple(
        (info.shard_id, info.generation_id, info.manifest_sha256) for info in current
    )
    if current_identity != source_identity:
        return None
    return _ReplayTerminalProof(
        episode_id=episode.episode_id,
        goal_id=goal_id,
        terminal_t_game_ms=expected_t_game_ms,
        terminal_audit_sha256=hashlib.sha256(
            expected_audit_frame.tobytes(order="C")
        ).hexdigest(),
        source_identity=source_identity,
    )


def _seed_goal_session_chain(
    ledger: Ledger,
    episode_id: str,
    goal_id: str,
    *,
    before_sequence: int | None = None,
) -> tuple[LedgerRecord, LedgerRecord, LedgerRecord] | None:
    """Resolve one exact durable goal -> seed start -> seed completion chain."""

    ledger.verify_integrity()
    records = ledger.records()
    upper = (
        (records[-1].sequence + 1)
        if before_sequence is None and records
        else (1 if before_sequence is None else before_sequence)
    )
    goals = tuple(
        record
        for record in records
        if record.kind == "goal"
        and isinstance(record.payload, GoalSpec)
        and record.payload.goal_id == goal_id
        and record.event_id == f"goal:{goal_id}"
        and record.sequence < upper
    )
    if len(goals) != 1:
        return None
    goal_receipt = _goal_receipt_before(
        records,
        goal_id=goal_id,
        before_sequence=upper,
    )
    if goal_receipt != goals[0]:
        return None
    seed_receipts = _seed_receipts_before(
        records,
        episode_id=episode_id,
        goal_id=goal_id,
        after_sequence=goal_receipt.sequence,
        before_sequence=upper,
    )
    if seed_receipts is None:
        return None
    started, completed = seed_receipts
    return goal_receipt, started, completed


def _seed_scene_replay_event_id(episode_id: str) -> str:
    digest = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
    return f"audit:seed-scene-replay:{digest}"


def _seed_scene_replay_payload(proof: _ReplayTerminalProof) -> bytes:
    return _canonical_bytes(
        {
            "episode_id": proof.episode_id,
            "goal_id": proof.goal_id,
            "schema_version": 1,
            "source_identity": [list(item) for item in proof.source_identity],
            "terminal_audit_sha256": proof.terminal_audit_sha256,
            "terminal_t_game_ms": proof.terminal_t_game_ms,
        }
    )


def _expected_seed_scene_replay_audit(
    proof: _ReplayTerminalProof,
    evidence_root: Path,
) -> tuple[bytes, Path, str, AuditRecord]:
    payload = _seed_scene_replay_payload(proof)
    digest = hashlib.sha256(payload).hexdigest()
    path = evidence_root.expanduser().resolve(strict=False) / (
        f"{digest}.seed-scene-replay.json"
    )
    audit = AuditRecord(
        audit_id=f"seed_scene_replay_{digest}",
        subject_id=proof.episode_id,
        auditor=_SEED_SCENE_REPLAY_AUDITOR,
        finding="Completed and stamped exact terminal seed replay before scene success.",
        evidence=(
            EvidenceRef(
                uri=path.as_uri(),
                sha256=f"sha256:{digest}",
                note="Exact terminal seed replay catalog identity and audit frame",
                t_ms=proof.terminal_t_game_ms,
            ),
        ),
    )
    return payload, path, digest, audit


def _append_seed_scene_replay_audit(
    ledger: Ledger,
    proof: _ReplayTerminalProof,
    *,
    evidence_root: Path,
    after_sequence: int,
) -> LedgerRecord:
    """Commit the durable completed-replay boundary before a seed scene verdict."""

    payload, expected_path, expected_digest, audit = _expected_seed_scene_replay_audit(
        proof, evidence_root
    )
    path, digest = _write_new_content_addressed(
        evidence_root,
        payload=payload,
        suffix=".seed-scene-replay.json",
    )
    if path != expected_path or digest != expected_digest:
        raise _SeedSceneFinalizationError(
            "seed scene replay evidence publication changed its identity"
        )
    event_id = _seed_scene_replay_event_id(proof.episode_id)
    existing = ledger.get(event_id)
    if existing is not None:
        if existing.kind != "audit" or existing.payload != audit:
            raise _SeedSceneFinalizationError(
                "seed scene replay audit identity is already bound differently"
            )
        receipt = existing
    else:
        receipt = ledger.append_audit(audit, event_id=event_id)
    if receipt.sequence <= after_sequence:
        raise _SeedSceneFinalizationError(
            "seed scene replay audit did not follow seed-session completion"
        )
    return receipt


def _has_seed_scene_replay_audit(
    ledger: Ledger,
    proof: _ReplayTerminalProof,
    *,
    evidence_root: Path,
    after_sequence: int,
) -> bool:
    record = ledger.get(_seed_scene_replay_event_id(proof.episode_id))
    if (
        record is None
        or record.kind != "audit"
        or record.sequence <= after_sequence
        or not isinstance(record.payload, AuditRecord)
    ):
        return False
    payload, path, _expected_digest, expected_audit = _expected_seed_scene_replay_audit(
        proof, evidence_root
    )
    if record.payload != expected_audit:
        return False
    try:
        return path.read_bytes() == payload
    except OSError:
        return False


def _has_complete_anchor_episode_replay(
    replay: ReplayStore,
    entry: EarnedState,
    loaded: LoadedSceneAnchor,
    ledger: Ledger,
    *,
    evidence_root: Path,
    catalog: tuple | None = None,
) -> bool:
    """Bind terminal replay to the exact restored scene behind the anchor."""

    # RuntimeAnchorCoordinator already loaded the complete artifact. Recheck
    # its image bytes here as a separate anchor-authority boundary before any
    # replay row is considered.
    restored_frame = _load_checked_anchor_scene_frame(loaded)
    reference = entry.return_reference
    if not isinstance(reference, TierAAnchorReference):
        raise RuntimeIntegrationError("scene replay binding requires a Tier-A anchor")
    manifest = loaded.manifest
    if (
        manifest.anchor_id != reference.anchor_id
        or manifest.lineage != reference.runtime_lineage
        or manifest.lineage.place_node != entry.place_node.node_id
    ):
        raise RuntimeIntegrationError(
            "checked scene anchor does not match replay recovery lineage"
        )
    root = evidence_root.expanduser().resolve(strict=False)
    root_uri = root.as_uri().rstrip("/") + "/"
    thumb_ref = entry.place_node.thumb_ref
    if not thumb_ref.startswith(root_uri):
        raise RuntimeIntegrationError(
            "anchor trigger frame URI escapes scene-gate evidence root"
        )
    leaf = thumb_ref.removeprefix(root_uri)
    if (
        len(leaf) != 68
        or not leaf.endswith(".rgb")
        or any(character not in "0123456789abcdef" for character in leaf[:-4])
    ):
        raise RuntimeIntegrationError(
            "anchor trigger frame URI is not content addressed"
        )
    frame_digest = leaf[:-4]
    frame_path = root / leaf
    if frame_path.as_uri() != thumb_ref:
        raise RuntimeIntegrationError("anchor trigger frame URI is not canonical")
    node_prefix = (
        _FIRST_COURSE_NODE_PREFIX
        if _is_first_course_anchor(entry)
        else _AGENT_AREA_NODE_PREFIX
    )
    if entry.place_node.node_id.removeprefix(node_prefix) != frame_digest[:24]:
        raise RuntimeIntegrationError(
            "anchor place-node identity does not bind its trigger frame"
        )
    try:
        frame_payload = frame_path.read_bytes()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise RuntimeIntegrationError("anchor trigger frame cannot be read") from error
    if (
        len(frame_payload) != 360 * 640 * 3
        or hashlib.sha256(frame_payload).hexdigest() != frame_digest
    ):
        raise RuntimeIntegrationError(
            "anchor trigger frame content does not match its identity"
        )
    episode = reference.runtime_lineage.episode_meta
    goals = {
        info.goal_id
        for info in (replay.list_shards() if catalog is None else catalog)
        if info.episode_meta.episode_id == episode.episode_id
        and info.episode_meta.source in _AGENT_ANCHOR_SOURCES
        and not _is_derived_shard(info)
        and SELF_IMITATION_RETURN_ARRAY not in info.array_names
    }
    if len(goals) > 1:
        raise RuntimeIntegrationError(
            "anchor episode resolves multiple durable replay goals"
        )
    if len(goals) != 1:
        return False
    goal_id = next(iter(goals))
    if goal_id is None:
        return False
    if episode.source != "director_seed" and goal_id != _FIRST_COURSE_GOAL_ID:
        return False
    proof = _complete_terminal_replay_proof(
        replay,
        episode,
        goal_id,
        expected_t_game_ms=manifest.t_game_ms,
        expected_audit_frame=_sm64_act_frame(restored_frame),
        catalog=catalog,
    )
    if proof is None:
        return False
    if episode.source != "director_seed":
        return True
    chain = _seed_goal_session_chain(ledger, episode.episode_id, goal_id)
    if chain is None:
        return False
    _goal_receipt, _start_receipt, completion_receipt = chain
    return _has_seed_scene_replay_audit(
        ledger,
        proof,
        evidence_root=evidence_root,
        after_sequence=completion_receipt.sequence,
    )


def _append_anchor_backed_scene_verdict(
    entry: EarnedState,
    loaded: LoadedSceneAnchor,
    ledger: Ledger,
    *,
    run_generation_id: str,
    evidence_root: Path,
    first_course: bool,
) -> None:
    """Close a scene-verdict write interrupted after a Tier-A anchor commit.

    The checked anchor manifest carries three independent accepted 2-of-3 VLM
    gates, the restored scene, and the exact runtime episode lineage. Recovery
    decodes that PNG and republishes the same raw-RGB artifact format used by
    the live path, alongside the restored gate. It then uses the normal
    idempotency key (generation-scoped for the first-course discovery receipt,
    content-scoped for later area successes).
    """

    if not _is_agent_scene_anchor(entry) or not _is_anchor_from_run_generation(
        entry,
        run_generation_id,
    ):
        raise RuntimeIntegrationError(
            "scene verdict recovery requires a current-generation agent anchor"
        )
    reference = entry.return_reference
    assert isinstance(reference, TierAAnchorReference)
    manifest = loaded.manifest
    if (
        manifest.anchor_id != reference.anchor_id
        or manifest.lineage != reference.runtime_lineage
        or manifest.lineage.place_node != entry.place_node.node_id
    ):
        raise RuntimeIntegrationError(
            "checked scene anchor does not match its archive lineage"
        )
    gate_record = manifest.gates[-1]
    gate = SceneGateResult(
        accepted=gate_record.accepted,
        samples=gate_record.samples,
        required=gate_record.required,
        votes=gate_record.votes,
        invalid_samples=gate_record.invalid_samples,
    )
    if not gate.accepted:
        raise RuntimeIntegrationError(
            "checked scene anchor lacks an accepted restored-scene gate"
        )
    _frame_path, frame_digest = _publish_loaded_anchor_scene_frame(
        loaded,
        evidence_root,
    )
    gate_path, gate_digest = _write_new_content_addressed(
        evidence_root,
        payload=_canonical_bytes(gate.as_json()),
        suffix=".scene-gate.json",
    )
    positives = sum(vote.in_course for vote in gate.votes)
    episode = manifest.lineage.episode_meta
    verdict = Verdict(
        goal_id=_FIRST_COURSE_GOAL_ID,
        episode_id=episode.episode_id,
        result="achieved",
        confidence=positives / gate.samples,
        source="vlm",
        evidence=(
            VerdictEvidence(
                t_ms=manifest.t_game_ms,
                note=(
                    f"scene-gate quorum {positives}/{gate.samples}; "
                    f"frame=sha256:{frame_digest}; "
                    f"gate=sha256:{gate_digest}; uri={gate_path.as_uri()}"
                ),
            ),
        ),
        flips=0,
    )
    if type(first_course) is not bool:
        raise TypeError("first_course must be a bool")
    event_id = None
    if first_course:
        episode_digest = hashlib.sha256(episode.episode_id.encode("utf-8")).hexdigest()
        event_id = _discovery_reach_event_prefix(run_generation_id) + episode_digest
    ledger.append_verdict(verdict, event_id=event_id)
    recovered = (
        _has_discovery_reach_record(
            ledger,
            run_generation_id,
            evidence_root=evidence_root,
        )
        if first_course
        else _has_generic_scene_success_record(
            ledger,
            episode.episode_id,
            evidence_root=evidence_root,
        )
    )
    if not recovered:
        raise RuntimeIntegrationError(
            "anchor-backed scene verdict failed exact receipt validation"
        )


def _reconcile_current_generation_anchor_verdicts(
    anchors: RuntimeAnchorCoordinator,
    archive: FrontierArchive,
    ledger: Ledger,
    replay: ReplayStore,
    *,
    run_generation_id: str,
    evidence_root: Path,
) -> int:
    """Recover exact current-generation agent anchors missing success receipts."""

    candidates = tuple(
        entry
        for entry in archive.entries()
        if _is_agent_scene_anchor(entry)
        and _is_anchor_from_run_generation(entry, run_generation_id)
    )
    reconcile_catalog = replay.list_shards()
    recovered = 0
    for entry in candidates:
        reference = entry.return_reference
        assert isinstance(reference, TierAAnchorReference)
        episode_id = reference.runtime_lineage.episode_meta.episode_id
        reach_records = _discovery_reach_records(
            ledger,
            run_generation_id,
            episode_id=episode_id,
        )
        if len(reach_records) > 1:
            raise RuntimeIntegrationError(
                "one anchor episode has multiple discovery reach receipts"
            )
        if (
            not reach_records
            and _has_discovery_reach_record(
                ledger,
                run_generation_id,
                evidence_root=evidence_root,
            )
            and _has_generic_scene_success_record(
                ledger,
                episode_id,
                evidence_root=evidence_root,
            )
        ):
            continue
        # Resolve and recheck the coordinator-owned anchor before consulting
        # replay. A terminal row has no success authority unless its exact
        # time and canonical audit pixels bind back to this artifact.
        loaded = anchors.load_earned(entry)
        replay_authorized = _has_complete_anchor_episode_replay(
            replay,
            entry,
            loaded,
            ledger,
            evidence_root=evidence_root,
            catalog=reconcile_catalog,
        )
        if reach_records:
            receipt = reach_records[0]
            verdict = receipt.payload
            if not isinstance(verdict, Verdict):
                raise RuntimeIntegrationError(
                    "discovery reach receipt identity contains a non-verdict payload"
                )
            expected_event_id = (
                _discovery_reach_event_prefix(run_generation_id)
                + hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
            )
            receipt_identity_valid = (
                receipt.event_id == expected_event_id
                and verdict.episode_id == episode_id
                and verdict.goal_id == _FIRST_COURSE_GOAL_ID
            )
            all_verdicts = ledger.records(kind="verdict")
            stable_achieved = _is_stable_achieved_verdict_history(
                all_verdicts,
                verdict,
            )
            exact_evidence = _is_exact_scene_success_verdict(
                verdict,
                evidence_root=evidence_root,
            )
            reasons: list[str] = []
            if not receipt_identity_valid:
                reasons.append("discovery_receipt_identity_mismatch")
            if not exact_evidence:
                reasons.append("exact_scene_evidence_invalid")
            if not replay_authorized:
                reasons.append("anchor_replay_not_sealed_or_bound")
            if not stable_achieved:
                history = tuple(
                    candidate.payload
                    for candidate in all_verdicts
                    if isinstance(candidate.payload, Verdict)
                    and candidate.payload.episode_id == verdict.episode_id
                    and candidate.payload.goal_id == verdict.goal_id
                )
                already_quarantined = bool(history) and any(
                    item.result != "achieved" or item.flips != 0 for item in history
                )
                if already_quarantined:
                    # If this startup independently proves the original reach
                    # impossible, require the exact deterministic retraction
                    # too.  This verifies an existing same-ID payload instead
                    # of letting an arbitrary flipped verdict bypass the
                    # content-addressed reconciliation contract.
                    if reasons:
                        _retract_discovery_reach_record(
                            ledger,
                            receipt,
                            run_generation_id=run_generation_id,
                            evidence_root=evidence_root,
                            reasons=tuple(reasons),
                        )
                    continue
                raise RuntimeIntegrationError(
                    "discovery reach receipt is not an achieved authority"
                )
            if receipt_identity_valid and exact_evidence and replay_authorized:
                continue
            _retract_discovery_reach_record(
                ledger,
                receipt,
                run_generation_id=run_generation_id,
                evidence_root=evidence_root,
                reasons=tuple(reasons),
            )
            continue
        if not replay_authorized:
            # An anchor can commit before the collector's terminal tail. The
            # next startup retries; no success authority is invented from the
            # image/state artifact alone.
            continue
        try:
            _append_anchor_backed_scene_verdict(
                entry,
                loaded,
                ledger,
                run_generation_id=run_generation_id,
                evidence_root=evidence_root,
                first_course=not _has_discovery_reach_record(
                    ledger,
                    run_generation_id,
                    evidence_root=evidence_root,
                ),
            )
        except RuntimeIntegrationError:
            # A crashed run can leave one anchor's evidence chain beyond exact
            # recovery (the fourth soak died mid-nightly and this validation
            # then refused to boot at all). The anchor itself stays usable and
            # re-earnable; only its historical success credit is forfeited.
            continue
        recovered += 1
    return recovered


def _reconcile_discovery_clock_authority(
    ledger: Ledger,
    scheduler: DurableDayCycleScheduler,
    *,
    evidence_root: Path,
) -> bool:
    """Make the discovery clock reflect exact current-generation authority.

    The SQLite reached bit is not independent success authority.  A valid
    generation-scoped verdict with intact content-addressed evidence can
    complete an armed clock (or preserve its original completion receipt).
    Without that proof, a reached clock is durably re-armed at the generation's
    original opening instant so a process restart cannot reset the four-hour
    deadline.
    """

    authorized = _has_discovery_reach_record(
        ledger,
        scheduler.run_generation_id,
        evidence_root=evidence_root,
    )
    clock = scheduler.discovery_stall
    if authorized:
        scheduler.mark_discovery_reached(_FIRST_COURSE_MILESTONE)
        return True
    if clock.reached_at_utc is not None:
        scheduler.rearm_discovery_stall(_FIRST_COURSE_MILESTONE)
    return False


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configuration_sha256(config: RuntimeConfig) -> str:
    files = {
        "runtime": config.source_path,
        "acceptance": config.acceptance_path,
        "boot": config.boot_record_path,
        "models": _MODEL_CONFIG,
    }
    if config.boot_record.evidence_path is not None:
        files["boot_evidence"] = config.boot_record.evidence_path
    payload = {
        "schema": "autodidact-runtime-configuration-v1",
        "files": {
            name: {
                "path": str(path.resolve()),
                "sha256": _file_sha256(path.resolve()),
            }
            for name, path in sorted(files.items())
        },
        "boot_executable_sha256": config.boot_record.executable_sha256,
    }
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _standing_goal() -> GoalSpec:
    return GoalSpec(
        goal_id=_FIRST_COURSE_GOAL_ID,
        text=(
            "Explore from the visible castle grounds, enter the castle, and "
            "discover a first playable course."
        ),
        predicate=GoalPredicate(
            checker_id="sm64/in_course_scene_gate@v1",
            params={"required_votes": 2, "samples": 3},
        ),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="sm64.castle_grounds", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=3.0,
            clip_post_s=5.0,
            vlm_spotcheck_p=1.0,
        ),
    )


def _native_star_evaluation_goal() -> GoalSpec:
    return GoalSpec(
        goal_id="sm64.eval.collect_one_star.v1",
        text="Collect one visible SM64 star from the certified boot state.",
        predicate=GoalPredicate(
            checker_id=SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID,
            params={"minimum_delta": 1},
        ),
        difficulty_est=1.0,
        proposer="auditor",
        context=GoalContext(place_node="sm64.castle_grounds", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=3.0,
            clip_post_s=5.0,
            vlm_spotcheck_p=1.0,
        ),
    )


def _director_compatible_goal_token(text: str) -> np.ndarray:
    """Encode a frozen-eval goal with the exact live Director token authority."""

    skill = FrozenHashTextEncoder(
        SKILL_EMBEDDING_DIM,
        namespace="autodidact-director-skill-v1",
    ).encode(text)
    text_embedding = FrozenHashTextEncoder(
        TEXT_EMBEDDING_DIM,
        namespace="autodidact-director-text-v1",
    ).encode(text)
    return (
        torch.cat(
            (
                skill,
                torch.zeros(EGOCENTRIC_PARAMS_DIM, dtype=torch.float32),
                torch.zeros(STYLE_DIM, dtype=torch.float32),
                text_embedding,
            )
        )
        .numpy()
        .astype(np.float32, copy=False)
    )


class _StandingGoalTokenProvider:
    """Bind Director state/style modulation to one durable GoalSpec text."""

    def __init__(self, text: str) -> None:
        self._skill = FrozenHashTextEncoder(
            SKILL_EMBEDDING_DIM,
            namespace="autodidact-director-skill-v1",
        ).encode(text)
        self._text = FrozenHashTextEncoder(
            TEXT_EMBEDDING_DIM,
            namespace="autodidact-director-text-v1",
        ).encode(text)

    def tensor(self, director: ContinuousDirector) -> torch.Tensor:
        if not isinstance(director, ContinuousDirector):
            raise TypeError("director must be ContinuousDirector")
        modulation = director.latest().goal_token
        value = torch.cat(
            (
                self._skill,
                modulation.egocentric_params,
                modulation.style,
                self._text,
            )
        )
        if value.shape != (344,) or value.dtype != torch.float32:
            raise RuntimeIntegrationError("standing goal token has invalid shape")
        return value


def _write_new_content_addressed(
    root: Path,
    *,
    payload: bytes,
    suffix: str,
) -> tuple[Path, str]:
    digest = hashlib.sha256(payload).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{digest}{suffix}"
    if path.exists():
        if _file_sha256(path) != digest:
            raise RuntimeIntegrationError(
                f"content-addressed evidence changed at {path}"
            )
        return path, digest
    temporary = root / f".{digest}.{uuid4().hex}.partial"
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if _file_sha256(path) != digest:
                raise RuntimeIntegrationError(
                    f"content-addressed evidence collision at {path}"
                )
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path, digest


def _deliver_verified_self_imitation(
    learner: PLearnService,
    batch: VerifiedSelfImitationBatch,
    *,
    timeout_seconds: float,
) -> SelfImitationDelivery:
    """Apply one sealed batch or leave its durable outbox row pending."""

    try:
        learner.submit_self_imitation(
            batch,
            idempotency_key=actor_success_batch_idempotency_key(batch),
            timeout=timeout_seconds,
        )
    except (
        PLearnSelfImitationDeferredError,
        PLearnSelfImitationTimeoutError,
        PLearnSelfImitationUnavailableError,
    ):
        # The FULL/WAL row remains pending.  A collapse halt is an expected
        # safety disposition; shutdown unavailability likewise leaves the
        # durable tail for the next process generation.  A keyed timeout has
        # no ambiguous duplicate side effect when the outbox retries.
        return SelfImitationDelivery.DEFERRED
    return SelfImitationDelivery.APPLIED


class _FailureBus:
    def __init__(self, cancellation: CancellationToken) -> None:
        self._cancellation = cancellation
        self._lock = RLock()
        self._failure: BaseException | None = None

    def fail(self, error: BaseException) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = error
        self._cancellation.cancel()

    @property
    def failure(self) -> BaseException | None:
        with self._lock:
            return self._failure

    def raise_if_failed(self) -> None:
        failure = self.failure
        if failure is not None:
            raise RuntimeIntegrationError(failure) from failure


class _LedgerCounter:
    def __init__(self, ledger: Ledger, counters: RuntimeCounters) -> None:
        self._ledger = ledger
        self._counters = counters
        self._lock = RLock()
        self._seen = ledger.verify_integrity().record_count

    def synchronize(self) -> int:
        with self._lock:
            count = self._ledger.verify_integrity().record_count
            if count < self._seen:
                raise RuntimeIntegrationError("append-only ledger count regressed")
            delta = count - self._seen
            if delta:
                self._counters.increment("ledger_events", delta)
                self._seen = count
            return delta


class _LatestFrameHub:
    def __init__(self) -> None:
        self._lock = RLock()
        self._sequence = 0
        self._frame: np.ndarray | None = None

    def update(self, observation: Observation) -> None:
        if type(observation) is not Observation:
            raise TypeError("frame hub accepts canonical Observation values")
        frame = np.array(observation.frame_u8, dtype=np.uint8, order="C", copy=True)
        frame.setflags(write=False)
        with self._lock:
            self._sequence += 1
            self._frame = frame

    def latest(self) -> OwnedPixelFrame | None:
        with self._lock:
            if self._frame is None:
                return None
            return OwnedPixelFrame(
                owner_id=_DIRECTOR_OWNER,
                sequence=self._sequence,
                frame_u8=self._frame,
            )


class _DeferredDayCycleBindings:
    """Hold the durable clock from power-on until live callbacks exist."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._bound_jobs: DayCycleJobs | None = None
        self._bound_director: object | None = None
        self.jobs = DayCycleJobs(
            consolidate_skill_stats=lambda: self._run_job("consolidate_skill_stats"),
            consolidate_place_graph=lambda: self._run_job("consolidate_place_graph"),
            run_auditor=lambda: self._run_job("run_auditor"),
            refresh_rm_labels=lambda: self._run_job("refresh_rm_labels"),
            update_curriculum=lambda: self._run_job("update_curriculum"),
            run_evaluation=lambda: self._run_job("run_evaluation"),
            render_dashboard=lambda: self._run_job("render_dashboard"),
        )

    def bind(self, jobs: DayCycleJobs, director: object) -> None:
        if not isinstance(jobs, DayCycleJobs):
            raise TypeError("jobs must be DayCycleJobs")
        if not callable(getattr(director, "pause", None)) or not callable(
            getattr(director, "resume", None)
        ):
            raise TypeError("director must expose pause() and resume()")
        with self._lock:
            if self._bound_jobs is not None or self._bound_director is not None:
                raise RuntimeIntegrationError(
                    "durable day-cycle callbacks are already bound"
                )
            self._bound_jobs = jobs
            self._bound_director = director

    def _run_job(self, name: str) -> None:
        with self._lock:
            jobs = self._bound_jobs
        if jobs is None:
            raise RuntimeIntegrationError(
                "durable day-cycle callback ran before live bindings"
            )
        callback = getattr(jobs, name)
        callback()

    def pause(self) -> None:
        self._run_director("pause")

    def resume(self) -> None:
        self._run_director("resume")

    def _run_director(self, name: str) -> None:
        with self._lock:
            director = self._bound_director
        if director is None:
            raise RuntimeIntegrationError(
                "durable day-cycle Director ran before live bindings"
            )
        callback = getattr(director, name)
        callback()


class _DirectorControl:
    """Scheduler pause stops the Director; family pauses never do.

    An audit-drift family pause is goal-scoped and bounded: the family is
    withheld from goal-consuming paths until its cooldown expires, while the
    Director keeps streaming hints, judgments, and cadence revisions. Stopping
    the whole Director for one drifting family is the failure mode that
    degenerated the first soak's goal stream.
    """

    def __init__(
        self,
        director: ContinuousDirector,
        cadence: DirectorCadenceMonitor,
        *,
        family_pause_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            not isinstance(family_pause_seconds, (int, float))
            or isinstance(family_pause_seconds, bool)
            or not math.isfinite(family_pause_seconds)
            or family_pause_seconds <= 0.0
        ):
            raise ValueError("family_pause_seconds must be finite and positive")
        self._director = director
        self._cadence = cadence
        self._lock = RLock()
        self._scheduler_paused = False
        self._family_pause_seconds = float(family_pause_seconds)
        self._clock = clock
        self._family_deadlines: dict[str, float] = {}

    def pause(self) -> None:
        with self._lock:
            if self._scheduler_paused:
                return
            self._cadence.set_expected_running(False)
            self._director.stop(timeout_seconds=3.0)
            self._scheduler_paused = True

    def resume(self) -> None:
        with self._lock:
            if not self._scheduler_paused:
                return
            self._director.start()
            self._cadence.set_expected_running(True)
            self._scheduler_paused = False

    def pause_goal_family(self, family: str) -> None:
        if not isinstance(family, str) or not family or family != family.strip():
            raise ValueError("goal family must be a nonblank trimmed string")
        with self._lock:
            self._family_deadlines[family] = (
                self._clock() + self._family_pause_seconds
            )

    def paused_families(self) -> tuple[str, ...]:
        with self._lock:
            now = self._clock()
            expired = [
                family
                for family, deadline in self._family_deadlines.items()
                if deadline <= now
            ]
            for family in expired:
                del self._family_deadlines[family]
            return tuple(sorted(self._family_deadlines))


class _CultureServerSupervisorService:
    """Restart the one owned Culture process without stopping the actor path."""

    def __init__(
        self,
        server: LocalLlamaCppServer,
        *,
        supervisor: RestartSupervisor,
        cancellation: CancellationToken,
        failure_bus: _FailureBus,
        ledger_counter: _LedgerCounter,
    ) -> None:
        self._server = server
        self._supervisor = supervisor
        self._cancellation = cancellation
        self._failure_bus = failure_bus
        self._ledger_counter = ledger_counter
        self._stop = Event()
        self._thread: Thread | None = None

    @property
    def active(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop.is_set()

    def start(self) -> None:
        self._thread = Thread(
            target=self._run,
            name="autodidact-culture-supervisor",
            daemon=False,
        )
        self._thread.start()

    def _run(self) -> None:
        current_error: Exception | None = None
        try:
            while not self._stop.is_set() and not self._cancellation.cancelled:
                if self._server.running:
                    current_error = None
                    self._stop.wait(1.0)
                    continue
                current_error = current_error or RuntimeIntegrationError(
                    "owned Culture process exited unexpectedly"
                )
                outcome = self._supervisor.handle_failure(
                    current_error,
                    self._restart,
                )
                self._ledger_counter.synchronize()
                if outcome.cancelled:
                    return
                if outcome.restart_error is None:
                    self._supervisor.record_success()
                    current_error = None
                else:
                    current_error = outcome.restart_error
        except BaseException as error:
            if not self._cancellation.cancelled:
                self._failure_bus.fail(error)

    def _restart(self) -> None:
        self._server.stop()
        self._server.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join(30.0)
            if thread.is_alive():
                raise TimeoutError("Culture supervisor did not stop")


@dataclass(frozen=True, slots=True)
class _ActorSceneCandidate:
    env_id: str
    device: Sm64Device
    observation: Observation
    episode_meta: EpisodeMeta


@dataclass(frozen=True, slots=True)
class _ActorSceneLease:
    env_id: str
    device: Sm64Device
    observation: Observation
    episode_meta: EpisodeMeta
    _owner: object


@dataclass(frozen=True, slots=True)
class _RetiredActorSuccess:
    """One durably terminal actor episode authorized for exactly one restart."""

    env_id: str
    device: Sm64Device
    episode_meta: EpisodeMeta
    _owner: object


class _ActorCollection:
    def __init__(
        self,
        *,
        devices: tuple[Sm64Device, ...],
        pipeline: PActPipeline,
        pact: PActService,
        collector: ReplayCollector,
        archive: FrontierArchive,
        lineage_scope: RuntimeSeedLineageScope,
        starts: RuntimeSeedStartController,
        hints: S2HintBiasService,
        hint_mixer: HintBiasMixer,
        director: ContinuousDirector,
        frame_hub: _LatestFrameHub,
        counters: RuntimeCounters,
        failure_bus: _FailureBus,
        cancellation: CancellationToken,
        ledger: Ledger,
        restart_policy: RestartPolicy,
        session_id: str,
        run_id: str,
        config_hash: str,
        speed_x: float,
        goal_id: str,
        goal: GoalSpec,
        goal_tokens: _StandingGoalTokenProvider,
    ) -> None:
        self.devices = devices
        self.pipeline = pipeline
        self.pact = pact
        self.collector = collector
        self.archive = archive
        self.lineage_scope = lineage_scope
        self.starts = starts
        self.hints = hints
        self.hint_mixer = hint_mixer
        self.director = director
        self.frame_hub = frame_hub
        self.counters = counters
        self.failure_bus = failure_bus
        self.cancellation = cancellation
        self.ledger = ledger
        self.restart_policy = restart_policy
        self.session_id = session_id
        self.run_id = run_id
        self._run_generation_bound = False
        self.config_hash = config_hash
        if any(device.speed_x != float(speed_x) for device in devices):
            raise RuntimeIntegrationError(
                "actor device speed does not match configured initial speed"
            )
        self._evaluation_speed_x = float(speed_x)
        self._speed_transitions = ActorEpisodeSpeedCoordinator(tuple(devices))
        self.goal_id = goal_id
        self.goal = goal
        self.goal_tokens = goal_tokens
        self._thread: Thread | None = None
        self._stop = Event()
        self._lock = RLock()
        self._condition = Condition(self._lock)
        self._scene_owner = object()
        self._retired_success_owner = object()
        self._next_evaluation_index = 0
        self._next_speed_rotation_index = 0
        self._observations: dict[str, Observation] = {}
        self._stacks: dict[str, FrameStack] = {}
        self._episode_meta: dict[str, EpisodeMeta] = {}
        self._speed_leases: dict[str, ActorEpisodeSpeedLease] = {}
        self._lineage_contexts: dict[str, Any] = {}
        self._devices_by_env: dict[str, Sm64Device] = {}
        self._is_first: dict[str, bool] = {}
        self._paused_envs: set[str] = set()
        self._inflight_envs: set[str] = set()
        self._evaluation_envs: set[str] = set()
        self._rotation_futures: dict[str, Any] = {}
        self._retired_successes: dict[str, _RetiredActorSuccess] = {}
        self._active_envs: list[str] = []
        self._latencies: deque[float] = deque(maxlen=4096)
        self._restart_supervisors = {
            f"actor-env-{device.instance_id:02d}": RestartSupervisor(
                f"sm64-actor-{device.instance_id:02d}",
                incident_namespace=(
                    f"{self.session_id}:sm64-actor-{device.instance_id:02d}"
                ),
                ledger=self.ledger,
                policy=self.restart_policy,
                cancellation=self.cancellation,
            )
            for device in devices
        }

    def bind_run_generation(self, run_generation_id: str) -> None:
        if (
            not isinstance(run_generation_id, str)
            or not run_generation_id
            or run_generation_id.strip() != run_generation_id
        ):
            raise ValueError("run_generation_id must be nonblank and trimmed")
        with self._lock:
            if self._thread is not None or self._active_envs:
                raise RuntimeError("cannot rebind a started actor collection")
            self.run_id = run_generation_id
            self._run_generation_bound = True

    def start(self) -> None:
        if not self.devices:
            raise RuntimeIntegrationError("at least one actor device is required")
        if not self._run_generation_bound:
            raise RuntimeIntegrationError(
                "actor collection has no durable run-generation binding"
            )
        try:
            for device in self.devices:
                env_id = f"actor-env-{device.instance_id:02d}"
                self._active_envs.append(env_id)
                self._devices_by_env[env_id] = device
                self._begin_power_on_episode(env_id, device)
            self.frame_hub.update(self._observations[self._active_envs[0]])
            self._thread = Thread(
                target=self._run,
                name="autodidact-actor-collection",
                daemon=False,
            )
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def _new_episode_meta(self, device: Sm64Device) -> EpisodeMeta:
        return self.hint_mixer.prepare_episode_meta(
            episode_id=f"actor-{uuid4().hex}",
            config_hash=f"sha256:{self.config_hash}",
            adapter="sm64",
            speed_x=self._speed_transitions.applied_speed_x(device),
            save_slot_origin=None,
        )

    def _begin_power_on_episode(self, env_id: str, device: Sm64Device) -> None:
        meta = self._new_episode_meta(device)
        speed_lease = self._speed_transitions.begin_episode(device, meta)
        context: Any | None = None
        try:
            lineage = self.archive.begin_power_on_episode(meta, run_id=self.run_id)
            context = self.lineage_scope.activate(lineage, device)
            context.__enter__()
            self.collector.begin_episode(env_id, meta, self.goal_id)
            self.pipeline.reset(env_id)
            observation = device.read()
            stack = FrameStack()
            stack.push(observation)
            self.hints.begin_episode(env_id, meta.episode_id)
        except BaseException as primary_error:
            cleanup_errors: list[BaseException] = []
            try:
                self.collector.end_episode(env_id, reason=EpisodeEndReason.ABORTED)
            except (KeyError, RuntimeError):
                pass
            except BaseException as error:
                cleanup_errors.append(error)
            if context is not None:
                try:
                    context.__exit__(None, None, None)
                except BaseException as error:
                    cleanup_errors.append(error)
            try:
                self._speed_transitions.end_episode(speed_lease)
            except BaseException as error:
                cleanup_errors.append(error)
            if cleanup_errors:
                raise RuntimeShutdownError(
                    tuple(
                        (f"{env_id}:begin-cleanup", error) for error in cleanup_errors
                    )
                ) from primary_error
            raise
        assert context is not None
        with self._condition:
            self._episode_meta[env_id] = meta
            self._speed_leases[env_id] = speed_lease
            self._lineage_contexts[env_id] = context
            self._observations[env_id] = observation
            self._stacks[env_id] = stack
            self._is_first[env_id] = True
            self._condition.notify_all()

    def _run(self) -> None:
        executor = ThreadPoolExecutor(
            max_workers=len(self.devices),
            thread_name_prefix="sm64-actor-step",
        )
        rotation_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sm64-actor-speed-boundary",
        )
        try:
            while not self._stop.is_set() and not self.cancellation.cancelled:
                self.hints.raise_if_failed()
                self._rotate_pending_speed_episodes(rotation_executor)
                goal = self.goal_tokens.tensor(self.director)
                requests: list[PActRequest] = []
                current_observations: dict[str, Observation] = {}
                with self._condition:
                    selected_envs = tuple(
                        env_id
                        for env_id in self._active_envs
                        if env_id not in self._paused_envs
                        and env_id in self._observations
                    )
                    if not selected_envs:
                        self._condition.wait(0.05)
                        continue
                    self._inflight_envs.update(selected_envs)
                    for env_id in selected_envs:
                        observation = self._observations[env_id]
                        stack = self._stacks[env_id]
                        current_observations[env_id] = observation
                        requests.append(
                            PActRequest(
                                env_id=env_id,
                                frames_u8=torch.from_numpy(stack.frames.copy()),
                                goal=goal,
                                audio_i16=(
                                    None
                                    if observation.audio_i16 is None
                                    else torch.from_numpy(
                                        np.array(observation.audio_i16, copy=True)
                                    )
                                ),
                                is_first=self._is_first[env_id],
                                deterministic=False,
                            )
                        )
                try:
                    for env_id in selected_envs:
                        meta = self._episode_meta[env_id]
                        self.hints.request(
                            env_id,
                            meta.episode_id,
                            current_observations[env_id],
                            current_place_node=self.goal.context.place_node,
                            current_save_slot=self.goal.context.save_slot,
                        )
                    self.counters.increment("observations", len(requests))
                    responses = self.pact.act_many(requests, timeout=30.0)
                    execution_actions: dict[str, tuple[Action, ...]] = {}
                    first_traces: dict[str, PActTrace] = {}
                    for response in responses:
                        env_id = response.env_id
                        meta = self._episode_meta[env_id]
                        decision = self.hints.mix(
                            env_id,
                            meta.episode_id,
                            response.action,
                            self.hint_mixer,
                            current_place_node=self.goal.context.place_node,
                            current_save_slot=self.goal.context.save_slot,
                            current_t_game_ms=current_observations[env_id].t_game_ms,
                        )
                        if decision is not None and decision.used_hint:
                            actions = self._quantize_hint_actions(decision.actions)
                            first_traces[env_id] = (
                                self.pipeline.take_trace_for_external_action(
                                    env_id,
                                    actions[0],
                                )
                            )
                        else:
                            actions = (response.action,)
                            first_traces[env_id] = self.pipeline.take_trace(env_id)
                        execution_actions[env_id] = actions
                    with self._condition:
                        self._latencies.extend(
                            response.latency_ms for response in responses
                        )

                    def advance(env_id: str) -> tuple[str, Observation, FrameStack]:
                        device = self._devices_by_env[env_id]
                        current = current_observations[env_id]
                        stack = self._stacks[env_id]
                        for index, action in enumerate(execution_actions[env_id]):
                            if index == 0:
                                trace = first_traces[env_id]
                            else:
                                request = PActRequest(
                                    env_id=env_id,
                                    frames_u8=torch.from_numpy(stack.frames.copy()),
                                    goal=goal,
                                    audio_i16=(
                                        None
                                        if current.audio_i16 is None
                                        else torch.from_numpy(
                                            np.array(current.audio_i16, copy=True)
                                        )
                                    ),
                                    is_first=False,
                                    deterministic=True,
                                )
                                self.counters.increment("observations")
                                trace = self.pipeline.trace_external_action(
                                    request,
                                    action,
                                )
                            device.write(action)
                            next_observation = device.read()
                            self.counters.increment("actions")
                            self.collector.record_transition(
                                env_id,
                                current,
                                action,
                                trace,
                                continue_target=True,
                            )
                            current = next_observation
                            stack.push(current)
                        return env_id, current, stack

                    futures = {
                        executor.submit(advance, env_id): env_id
                        for env_id in selected_envs
                    }
                    next_observations: dict[str, Observation] = {}
                    aborted: dict[str, EpisodeAbortedError] = {}
                    first_unexpected: BaseException | None = None
                    for future, submitted_env_id in futures.items():
                        try:
                            env_id, next_observation, stack = future.result()
                        except EpisodeAbortedError as error:
                            aborted[submitted_env_id] = error
                        except BaseException as error:
                            first_unexpected = first_unexpected or error
                        else:
                            next_observations[env_id] = next_observation
                            self._stacks[env_id] = stack
                    with self._condition:
                        for env_id, observation in next_observations.items():
                            self._observations[env_id] = observation
                            self._is_first[env_id] = False
                    if first_unexpected is not None:
                        raise first_unexpected
                    for env_id, error in aborted.items():
                        self._recover_aborted_episode(env_id, error)
                    first_available = next(iter(next_observations.values()), None)
                    if first_available is not None:
                        self.frame_hub.update(first_available)
                finally:
                    with self._condition:
                        self._inflight_envs.difference_update(selected_envs)
                        self._condition.notify_all()
        except BaseException as error:
            if not self.cancellation.cancelled:
                self.failure_bus.fail(error)
        finally:
            rotation_executor.shutdown(wait=True, cancel_futures=True)
            executor.shutdown(wait=True, cancel_futures=True)

    def request_speed(self, speed_x: float) -> None:
        """Queue a provenance-safe speed change for every actor device."""

        self._speed_transitions.request_speed(speed_x)
        with self._condition:
            self._condition.notify_all()

    def speed_transition_snapshot(self) -> SpeedTransitionSnapshot:
        return self._speed_transitions.snapshot()

    def _rotate_pending_speed_episodes(
        self,
        executor: ThreadPoolExecutor,
    ) -> None:
        completed: list[tuple[str, Any]] = []
        with self._condition:
            for env_id, future in tuple(self._rotation_futures.items()):
                if future.done():
                    completed.append((env_id, future))
                    self._rotation_futures.pop(env_id, None)
        for _env_id, future in completed:
            # A failed boundary is terminal and must reach the actor loop's
            # failure bus. It must never be mistaken for a slow/no-op change.
            future.result()

        pending = {id(device) for device in self._speed_transitions.pending_devices()}
        if not pending:
            return
        with self._condition:
            # Rotate one device at a time on a boundary worker. The actor loop
            # continues batching every unaffected environment during certified
            # boot replay, avoiding a fleet-wide collection outage.
            if self._rotation_futures:
                return
            env_id = None
            active_count = len(self._active_envs)
            for offset in range(active_count):
                index = (self._next_speed_rotation_index + offset) % active_count
                candidate = self._active_envs[index]
                if (
                    id(self._devices_by_env[candidate]) in pending
                    and candidate not in self._paused_envs
                    and candidate not in self._inflight_envs
                    and candidate in self._episode_meta
                ):
                    env_id = candidate
                    self._next_speed_rotation_index = (index + 1) % active_count
                    break
            if env_id is None:
                return
            self._paused_envs.add(env_id)
            try:
                self._rotation_futures[env_id] = executor.submit(
                    self._rotate_one_speed_episode,
                    env_id,
                )
            except BaseException:
                self._paused_envs.discard(env_id)
                self._condition.notify_all()
                raise

    def _rotate_one_speed_episode(self, env_id: str) -> None:
        device = self._devices_by_env[env_id]
        try:
            self._end_actor_episode(env_id, EpisodeEndReason.STOPPED)
            try:
                if not self._certified_reboot_and_begin(
                    env_id,
                    device,
                    allow_cancelled=True,
                ):
                    return
            except EpisodeAbortedError as error:
                self._recover_idle_actor_boundary(env_id, device, error)
        except BootReplayCancelled as error:
            if self._stop.is_set() or self.cancellation.cancelled:
                return
            self.failure_bus.fail(error)
            raise
        except BaseException as error:
            # Publish the concrete boundary cause from the worker itself.  A
            # health probe can otherwise observe the coordinator's failure
            # count before the actor loop gets another chance to consume this
            # Future, replacing useful evidence with a generic count.
            self.failure_bus.fail(error)
            raise
        finally:
            with self._condition:
                self._paused_envs.discard(env_id)
                self._condition.notify_all()

    def _recover_idle_actor_boundary(
        self,
        env_id: str,
        device: Sm64Device,
        error: EpisodeAbortedError,
    ) -> None:
        """Supervise a native abort after the old episode already ended."""

        supervisor = self._restart_supervisors[env_id]
        current_error: EpisodeAbortedError = error
        while not self._stop.is_set() and not self.cancellation.cancelled:
            outcome = supervisor.handle_failure(
                current_error,
                lambda: self._certified_reboot_and_begin(
                    env_id,
                    device,
                    allow_cancelled=True,
                ),
            )
            if outcome.cancelled:
                return
            if outcome.restart_error is None:
                if self._stop.is_set() or self.cancellation.cancelled:
                    return
                supervisor.record_success()
                return
            if not isinstance(outcome.restart_error, EpisodeAbortedError):
                raise outcome.restart_error
            current_error = outcome.restart_error

    def _certified_reboot_and_begin(
        self,
        env_id: str,
        device: Sm64Device,
        *,
        allow_cancelled: bool = False,
    ) -> bool:
        # A newer tripwire request can arrive between reboot completion and
        # episode lease acquisition. Repeat the certified boundary in that
        # narrow race instead of starting with stale speed provenance.
        while not self._stop.is_set() and not self.cancellation.cancelled:
            try:
                self._speed_transitions.certified_reboot_boundary(device, self.starts)
            except BootReplayCancelled:
                if allow_cancelled and (
                    self._stop.is_set() or self.cancellation.cancelled
                ):
                    return False
                raise
            if self._stop.is_set() or self.cancellation.cancelled:
                if allow_cancelled:
                    return False
                break
            try:
                self._begin_power_on_episode(env_id, device)
            except ActiveSpeedBoundaryError:
                continue
            return True
        if allow_cancelled:
            return False
        raise RuntimeIntegrationError("actor reboot was cancelled before restart")

    def _end_actor_episode(
        self,
        env_id: str,
        reason: EpisodeEndReason,
        *,
        require_collector_boundary: bool = False,
    ) -> ReplayEpisodeReceipt | None:
        errors: list[BaseException] = []
        meta = self._episode_meta.get(env_id)
        replay_receipt: ReplayEpisodeReceipt | None = None
        try:
            replay_receipt = self.collector.end_episode(env_id, reason=reason)
        except (KeyError, RuntimeError) as error:
            if require_collector_boundary:
                errors.append(error)
        except BaseException as error:
            errors.append(error)
        if meta is not None:
            try:
                self.hints.end_episode(env_id, meta.episode_id)
            except (RuntimeError, ValueError):
                pass
            except BaseException as error:
                errors.append(error)
        context = self._lineage_contexts.get(env_id)
        if context is not None:
            try:
                context.__exit__(None, None, None)
            except BaseException as error:
                errors.append(error)
            else:
                self._lineage_contexts.pop(env_id, None)
        speed_lease = self._speed_leases.get(env_id)
        if speed_lease is not None:
            try:
                self._speed_transitions.end_episode(speed_lease)
            except BaseException as error:
                errors.append(error)
            else:
                self._speed_leases.pop(env_id, None)
        with self._condition:
            self._episode_meta.pop(env_id, None)
            self._observations.pop(env_id, None)
            self._stacks.pop(env_id, None)
            self._is_first.pop(env_id, None)
        self.pipeline.reset(env_id)
        if errors:
            raise RuntimeShutdownError(
                tuple((f"{env_id}:episode-boundary", error) for error in errors)
            )
        return replay_receipt

    def _recover_aborted_episode(
        self,
        env_id: str,
        error: EpisodeAbortedError,
    ) -> None:
        """Discard a crashed lineage and re-enter only through certified boot."""

        self._end_actor_episode(env_id, EpisodeEndReason.ABORTED)

        device = self._devices_by_env[env_id]
        supervisor = self._restart_supervisors[env_id]
        current_error: Exception = error
        while not self._stop.is_set() and not self.cancellation.cancelled:
            outcome = supervisor.handle_failure(
                current_error,
                lambda: self._restart_actor_episode(env_id, device),
            )
            if outcome.cancelled:
                return
            if outcome.restart_error is None:
                supervisor.record_success()
                return
            current_error = outcome.restart_error

    def _restart_actor_episode(self, env_id: str, device: Sm64Device) -> None:
        self._certified_reboot_and_begin(env_id, device)

    @staticmethod
    def _quantize_hint_actions(actions: tuple[Action, ...]) -> tuple[Action, ...]:
        executed: list[Action] = []
        for action in actions:
            if type(action) is not Action:
                raise TypeError("S2 hint produced a noncanonical action")
            executed.extend(
                Action(
                    stick=action.stick,
                    buttons=action.buttons,
                    chunk_len=ACTION_CHUNK_LEN,
                )
                for _ in range(max(1, math.ceil(action.chunk_len / ACTION_CHUNK_LEN)))
            )
        if not executed:
            raise RuntimeIntegrationError("S2 selected an empty hint macro")
        return tuple(executed)

    def latency_p99_ms(self) -> float | None:
        with self._lock:
            if not self._latencies:
                return None
            ordered = sorted(self._latencies)
        index = max(0, math.ceil(0.99 * len(ordered)) - 1)
        return float(ordered[index])

    def workers(self) -> tuple[Thread, ...]:
        thread = self._thread
        return () if thread is None else (thread,)

    def scene_candidates(self) -> tuple[_ActorSceneCandidate, ...]:
        with self._condition:
            return tuple(
                _ActorSceneCandidate(
                    env_id=env_id,
                    device=self._devices_by_env[env_id],
                    observation=self._observations[env_id],
                    episode_meta=self._episode_meta[env_id],
                )
                for env_id in self._active_envs
                if env_id in self._observations and env_id not in self._paused_envs
            )

    @contextmanager
    def lease_evaluation_device(
        self,
        *,
        timeout_seconds: float = 60.0,
    ) -> Iterator[Sm64Device]:
        """Rotate one actor out at a safe boundary for frozen native eval."""

        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            available = tuple(
                env_id
                for env_id in self._active_envs
                if env_id in self._episode_meta and env_id not in self._paused_envs
            )
            if not available:
                raise RuntimeIntegrationError("no actor device is available for eval")
            env_id = available[self._next_evaluation_index % len(available)]
            self._next_evaluation_index += 1
            self._paused_envs.add(env_id)
            try:
                while env_id in self._inflight_envs:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            "actor did not reach an evaluation-safe boundary"
                        )
                    if self._stop.is_set() or self.cancellation.cancelled:
                        raise RuntimeIntegrationError(
                            "actor evaluation lease was cancelled"
                        )
                    self._condition.wait(remaining)
            except BaseException:
                self._paused_envs.discard(env_id)
                self._condition.notify_all()
                raise
            self._evaluation_envs.add(env_id)
        device = self._devices_by_env[env_id]
        ended = False
        evaluation_speed_lease: ActorEpisodeSpeedLease | None = None
        try:
            ended = True
            self._end_actor_episode(env_id, EpisodeEndReason.STOPPED)
            # Evaluation is an explicit immutable-speed boundary and always
            # starts from declarative certified boot, even without a request.
            self._speed_transitions.certified_reboot_boundary(device, self.starts)
            evaluation_meta = EpisodeMeta(
                episode_id=f"eval-{uuid4().hex}",
                source="eval",
                config_hash=f"sha256:{self.config_hash}",
                adapter="sm64",
                speed_x=self._evaluation_speed_x,
                save_slot_origin=None,
            )
            evaluation_speed_lease = self._speed_transitions.begin_evaluation_episode(
                device,
                evaluation_meta,
            )
            yield device
        finally:
            errors: list[BaseException] = []
            if evaluation_speed_lease is not None:
                try:
                    self._speed_transitions.end_evaluation_episode(
                        evaluation_speed_lease
                    )
                except BaseException as error:
                    errors.append(error)
            try:
                if (
                    ended
                    and not errors
                    and not self._stop.is_set()
                    and not self.cancellation.cancelled
                ):
                    self._certified_reboot_and_begin(
                        env_id,
                        device,
                        allow_cancelled=True,
                    )
            except BaseException as error:
                errors.append(error)
            finally:
                with self._condition:
                    self._evaluation_envs.discard(env_id)
                    self._paused_envs.discard(env_id)
                    self._condition.notify_all()
            if errors:
                failure = RuntimeShutdownError(
                    tuple((f"{env_id}:evaluation-boundary", error) for error in errors)
                )
                self.failure_bus.fail(failure)
                raise failure

    @contextmanager
    def lease_scene(
        self,
        candidate: _ActorSceneCandidate,
        *,
        timeout_seconds: float = 30.0,
    ) -> Iterator[_ActorSceneLease]:
        if type(candidate) is not _ActorSceneCandidate:
            raise TypeError("candidate must be issued by actor collection")
        deadline = time.monotonic() + timeout_seconds
        env_id = candidate.env_id
        with self._condition:
            if (
                self._devices_by_env.get(env_id) is not candidate.device
                or self._episode_meta.get(env_id) != candidate.episode_meta
                or env_id in self._paused_envs
            ):
                raise RuntimeIntegrationError("actor scene candidate is stale")
            self._paused_envs.add(env_id)
            try:
                while env_id in self._inflight_envs:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError("actor did not reach a scene-safe boundary")
                    if self._stop.is_set() or self.cancellation.cancelled:
                        raise RuntimeIntegrationError("actor scene lease was cancelled")
                    self._condition.wait(remaining)
                lease = _ActorSceneLease(
                    env_id=env_id,
                    device=candidate.device,
                    observation=self._observations[env_id],
                    episode_meta=self._episode_meta[env_id],
                    _owner=self._scene_owner,
                )
            except BaseException:
                self._paused_envs.discard(env_id)
                self._condition.notify_all()
                raise
        try:
            yield lease
        finally:
            with self._condition:
                self._paused_envs.discard(env_id)
                self._condition.notify_all()

    def _require_scene_lease(self, lease: _ActorSceneLease) -> str:
        if type(lease) is not _ActorSceneLease or lease._owner is not self._scene_owner:
            raise TypeError("scene lease was not issued by this actor collection")
        with self._condition:
            if (
                lease.env_id not in self._paused_envs
                or lease.env_id in self._inflight_envs
                or self._devices_by_env.get(lease.env_id) is not lease.device
                or self._episode_meta.get(lease.env_id) != lease.episode_meta
            ):
                raise RuntimeIntegrationError("actor scene lease is no longer active")
        return lease.env_id

    def _record_external_transition(
        self,
        env_id: str,
        action: Action,
        *,
        continue_target: bool,
    ) -> Observation:
        with self._condition:
            current = self._observations[env_id]
            stack = self._stacks[env_id]
            request = PActRequest(
                env_id=env_id,
                frames_u8=torch.from_numpy(stack.frames.copy()),
                goal=self.goal_tokens.tensor(self.director),
                audio_i16=(
                    None
                    if current.audio_i16 is None
                    else torch.from_numpy(np.array(current.audio_i16, copy=True))
                ),
                is_first=self._is_first[env_id],
                deterministic=True,
            )
        self.counters.increment("observations")
        trace = self.pipeline.trace_external_action(request, action)
        device = self._devices_by_env[env_id]
        device.write(action)
        next_observation = device.read()
        self.counters.increment("actions")
        self.collector.record_transition(
            env_id,
            current,
            action,
            trace,
            continue_target=continue_target,
        )
        with self._condition:
            self._observations[env_id] = next_observation
            self._stacks[env_id].push(next_observation)
            self._is_first[env_id] = False
        self.frame_hub.update(next_observation)
        return next_observation

    def refresh_scene_keyframe(self, lease: _ActorSceneLease) -> _ActorSceneLease:
        env_id = self._require_scene_lease(lease)
        maximum = math.ceil(SM64_NATIVE_HZ / ACTION_CHUNK_LEN) + 2
        observation = self._observations[env_id]
        for _ in range(maximum):
            if observation.frame_hi_u8 is not None:
                return _ActorSceneLease(
                    env_id=env_id,
                    device=lease.device,
                    observation=observation,
                    episode_meta=lease.episode_meta,
                    _owner=self._scene_owner,
                )
            observation = self._record_external_transition(
                env_id,
                Action(stick=(0.0, 0.0), buttons=0, chunk_len=ACTION_CHUNK_LEN),
                continue_target=True,
            )
        raise RuntimeIntegrationError("actor device did not emit a scene keyframe")

    def reconcile_anchor_capture(
        self,
        lease: _ActorSceneLease,
        restored: Observation,
    ) -> _ActorSceneLease:
        """Record the real neutral render performed by durable anchor restore."""

        env_id = self._require_scene_lease(lease)
        if type(restored) is not Observation:
            raise TypeError("restored must be the canonical Observation")
        with self._condition:
            current = self._observations[env_id]
            stack = self._stacks[env_id]
            is_first = self._is_first[env_id]
        if not _same_visual_observation(current, lease.observation):
            raise RuntimeIntegrationError(
                "actor scene lease changed during anchor capture"
            )
        if _same_visual_observation(current, restored):
            return _ActorSceneLease(
                env_id=env_id,
                device=lease.device,
                observation=restored,
                episode_meta=lease.episode_meta,
                _owner=self._scene_owner,
            )
        _restored_neutral_ticks(current, restored)
        action = Action(
            stick=(0.0, 0.0),
            buttons=0,
            chunk_len=ACTION_CHUNK_LEN,
        )
        request = PActRequest(
            env_id=env_id,
            frames_u8=torch.from_numpy(stack.frames.copy()),
            goal=self.goal_tokens.tensor(self.director),
            audio_i16=(
                None
                if current.audio_i16 is None
                else torch.from_numpy(np.array(current.audio_i16, copy=True))
            ),
            is_first=is_first,
            deterministic=True,
        )
        self.counters.increment("observations")
        trace = self.pipeline.trace_external_action(request, action)
        self.counters.increment("actions")
        self.collector.record_transition(
            env_id,
            current,
            action,
            trace,
            continue_target=True,
        )
        with self._condition:
            self._observations[env_id] = restored
            self._stacks[env_id].push(restored)
            self._is_first[env_id] = False
        self.frame_hub.update(restored)
        return _ActorSceneLease(
            env_id=env_id,
            device=lease.device,
            observation=restored,
            episode_meta=lease.episode_meta,
            _owner=self._scene_owner,
        )

    def recover_aborted_scene(
        self,
        lease: _ActorSceneLease,
        error: EpisodeAbortedError,
    ) -> None:
        """Recover a leased scene device only through the certified boot path."""

        env_id = self._require_scene_lease(lease)
        if not isinstance(error, EpisodeAbortedError):
            raise TypeError("error must be EpisodeAbortedError")
        self._recover_aborted_episode(env_id, error)

    def retire_success(
        self,
        lease: _ActorSceneLease,
    ) -> _RetiredActorSuccess | None:
        """Seal and durably drain a successful episode without rebooting it."""

        env_id = self._require_scene_lease(lease)
        self._record_external_transition(
            env_id,
            Action(stick=(0.0, 0.0), buttons=0, chunk_len=ACTION_CHUNK_LEN),
            continue_target=False,
        )
        replay_receipt = self._end_actor_episode(
            env_id,
            EpisodeEndReason.COMPLETED,
            require_collector_boundary=True,
        )
        if replay_receipt is None:
            raise RuntimeIntegrationError(
                "successful actor episode produced no replay completion receipt"
            )
        deadline = time.monotonic() + _ACTOR_SUCCESS_REPLAY_TIMEOUT_SECONDS
        while True:
            if self._stop.is_set() or self.cancellation.cancelled:
                # The terminal job is already admitted. ReplayCollector.stop()
                # owns draining it; a later startup may recover the missing
                # verdict only after independently proving that stable snapshot.
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                # A loaded collector flushing late is lateness, not corruption:
                # the admitted terminal job still drains, and startup recovery
                # can prove the snapshot and credit it afterwards. Forfeiting
                # one immediate success credit beats forfeiting the run - the
                # fifth soak died here waiting out a 120 s flush backlog.
                return None
            if self.collector.wait_episode(
                replay_receipt,
                timeout_seconds=min(0.25, remaining),
            ):
                break
        retired = _RetiredActorSuccess(
            env_id=env_id,
            device=lease.device,
            episode_meta=lease.episode_meta,
            _owner=self._retired_success_owner,
        )
        with self._condition:
            if env_id in self._retired_successes:
                raise RuntimeIntegrationError(
                    "actor already has an unconsumed success retirement"
                )
            self._retired_successes[env_id] = retired
        return retired

    def restart_after_success(self, retired: _RetiredActorSuccess) -> bool:
        """Consume a retired success and start its next certified episode.

        Cancellation is expected only at this post-verdict boundary. Earlier
        anchor, replay, and receipt errors remain terminal scene-gate failures.
        """

        if (
            type(retired) is not _RetiredActorSuccess
            or retired._owner is not self._retired_success_owner
        ):
            raise TypeError("success retirement was not issued by this collection")
        with self._condition:
            if (
                self._retired_successes.get(retired.env_id) is not retired
                or retired.env_id not in self._paused_envs
                or self._devices_by_env.get(retired.env_id) is not retired.device
                or retired.env_id in self._episode_meta
            ):
                raise RuntimeIntegrationError(
                    "actor success retirement is no longer restartable"
                )
            self._retired_successes.pop(retired.env_id)
        return self._certified_reboot_and_begin(
            retired.env_id,
            retired.device,
            allow_cancelled=True,
        )

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join(60.0)
            if thread.is_alive():
                raise RuntimeShutdownError(
                    (("actor_collection_thread", TimeoutError("did not stop")),)
                )
        deadline = time.monotonic() + 180.0
        with self._condition:
            while self._evaluation_envs:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeShutdownError(
                        (
                            (
                                "actor_evaluation_contexts",
                                TimeoutError("did not return owned devices"),
                            ),
                        )
                    )
                self._condition.wait(remaining)
        errors: list[tuple[str, BaseException]] = []
        for env_id in reversed(self._active_envs):
            try:
                self._end_actor_episode(env_id, EpisodeEndReason.STOPPED)
            except BaseException as error:
                errors.append((env_id, error))
        self._active_envs.clear()
        for env_id, context in reversed(tuple(self._lineage_contexts.items())):
            try:
                context.__exit__(None, None, None)
            except BaseException as error:
                errors.append((f"{env_id}:actor-lineage", error))
        self._lineage_contexts.clear()
        for env_id, speed_lease in reversed(tuple(self._speed_leases.items())):
            try:
                self._speed_transitions.end_episode(speed_lease)
            except BaseException as error:
                errors.append((f"{env_id}:speed-boundary", error))
        self._speed_leases.clear()
        if errors:
            raise RuntimeShutdownError(tuple(errors))


class _SeedEvidenceCollector:
    def __init__(self, root: Path) -> None:
        self._root = root

    def capture(self, request: object, device: object) -> tuple[EvidenceRef, ...]:
        observation = device.read()
        if type(observation) is not Observation:
            raise TypeError("seed evidence device returned a noncanonical observation")
        frame = (
            observation.frame_hi_u8
            if observation.frame_hi_u8 is not None
            else observation.frame_u8
        )
        owned = np.array(frame, dtype=np.uint8, order="C", copy=True)
        header = _canonical_bytes(
            {
                "dtype": "uint8",
                "shape": list(owned.shape),
                "t_game_ms": observation.t_game_ms,
            }
        )
        payload = len(header).to_bytes(4, "big") + header + owned.tobytes(order="C")
        path, digest = _write_new_content_addressed(
            self._root,
            payload=payload,
            suffix=".frame",
        )
        return (
            EvidenceRef(
                uri=path.as_uri(),
                sha256=f"sha256:{digest}",
                note="actual final seed framebuffer with canonical shape header",
            ),
        )


@dataclass(frozen=True, slots=True)
class _PendingSeedSceneSuccess:
    episode_meta: EpisodeMeta
    goal_id: str
    observation: Observation
    finalize: Callable[[], None]


def _same_visual_observation(left: Observation, right: Observation) -> bool:
    return (
        left.t_game_ms == right.t_game_ms
        and np.array_equal(left.frame_u8, right.frame_u8)
        and (
            (left.frame_hi_u8 is None and right.frame_hi_u8 is None)
            or (
                left.frame_hi_u8 is not None
                and right.frame_hi_u8 is not None
                and np.array_equal(left.frame_hi_u8, right.frame_hi_u8)
            )
        )
    )


def _restored_neutral_ticks(before: Observation, after: Observation) -> int:
    delta_ms = after.t_game_ms - before.t_game_ms
    if delta_ms <= 0:
        raise RuntimeIntegrationError(
            "anchor restore did not advance from its saved observation"
        )
    ticks = round(delta_ms * SM64_NATIVE_HZ / 1_000)
    if ticks <= 0 or abs(delta_ms - ticks * 1_000 / SM64_NATIVE_HZ) >= 1.0:
        raise RuntimeIntegrationError(
            "anchor restore advanced by a non-native game-time interval"
        )
    if ticks != ACTION_CHUNK_LEN:
        raise RuntimeIntegrationError(
            "anchor restore did not execute one canonical actor action"
        )
    return ticks


class _SeedReplayDevice:
    """Quantize direct macro play into exact actor-time replay transitions."""

    def __init__(
        self,
        device: Sm64Device,
        *,
        env_id: str,
        pipeline: PActPipeline,
        collector: ReplayCollector,
        director: ContinuousDirector,
        goal_tokens: _StandingGoalTokenProvider,
        counters: RuntimeCounters,
        cancellation: CancellationToken,
        frame_hub: _LatestFrameHub,
    ) -> None:
        self._device = device
        self._env_id = env_id
        self._pipeline = pipeline
        self._collector = collector
        self._director = director
        self._goal_tokens = goal_tokens
        self._counters = counters
        self._cancellation = cancellation
        self._frame_hub = frame_hub
        self._stack = FrameStack()
        self._current: Observation | None = None
        self._is_first = True
        self._collecting = False
        self._audit_frames: deque[tuple[np.ndarray, int]] = deque(maxlen=16)
        self._last_clip: PixelClip | None = None
        self._episode_meta: EpisodeMeta | None = None
        self._goal_id: str | None = None
        self._last_receipt: ReplayEpisodeReceipt | None = None
        self._pending_scene_success: _PendingSeedSceneSuccess | None = None
        self._anchor_capture_active = False
        self._unfinalized_anchor_publication = False

    @property
    def instance_id(self) -> int:
        return self._device.instance_id

    def begin_episode(self, meta: EpisodeMeta, goal_id: str) -> None:
        if self._collecting:
            raise RuntimeError("seed replay episode is already active")
        if self._pending_scene_success is not None or self._last_receipt is not None:
            raise RuntimeIntegrationError(
                "seed replay device retained an unfinalized scene boundary"
            )
        self._pipeline.reset(self._env_id)
        self._stack.reset()
        self._current = self._device.read()
        self._is_first = True
        self._stack.push(self._current)
        self._audit_frames.clear()
        self._remember(self._current)
        self._last_clip = None
        self._collector.begin_episode(self._env_id, meta, goal_id)
        self._episode_meta = meta
        self._goal_id = goal_id
        self._collecting = True

    def end_episode(self, reason: EpisodeEndReason) -> ReplayEpisodeReceipt | None:
        if not self._collecting:
            return None
        self._collecting = False
        if self._audit_frames:
            selected_frames = tuple(self._audit_frames)
            if reason is EpisodeEndReason.COMPLETED and len(selected_frames) > 1:
                # The final neutral action exists only to seal continuation.
                # Its post-action frame is not a replay row; omit it so every
                # possible VLM evidence timestamp reopens from durable replay.
                selected_frames = selected_frames[:-1]
            self._last_clip = PixelClip(
                np.stack(tuple(frame for frame, _ in selected_frames), axis=0),
                tuple(timestamp for _, timestamp in selected_frames),
            )
        receipt: ReplayEpisodeReceipt | None = None
        try:
            receipt = self._collector.end_episode(self._env_id, reason=reason)
            self._last_receipt = (
                receipt if reason is EpisodeEndReason.COMPLETED else None
            )
            if reason is not EpisodeEndReason.COMPLETED:
                self._pending_scene_success = None
        finally:
            self._episode_meta = None
            self._goal_id = None
            self._current = None
            self._stack.reset()
            self._pipeline.reset(self._env_id)
        return receipt

    def completed_clip(self) -> PixelClip:
        clip = self._last_clip
        if clip is None:
            raise RuntimeIntegrationError("seed episode has no completed pixel clip")
        return clip

    def _remember(self, observation: Observation) -> None:
        frame = np.array(
            observation.frame_u8,
            dtype=np.uint8,
            order="C",
            copy=True,
        )
        frame.setflags(write=False)
        self._audit_frames.append((frame, observation.t_game_ms))

    def read(self) -> Observation:
        if self._cancellation.cancelled:
            raise _SeedCancelled("seed device read cancelled")
        return self._device.read()

    @contextmanager
    def exclusive_anchor_capture(self) -> Iterator[None]:
        """Keep validation actions out of replay, then record their net restore."""

        if self._anchor_capture_active:
            raise RuntimeIntegrationError("seed anchor capture is re-entrant")
        exclusive = getattr(self._device, "exclusive_anchor_capture", None)
        if not callable(exclusive):
            raise TypeError("seed device must provide exclusive_anchor_capture()")
        before = self._current
        candidate_rejected = False
        with exclusive():
            self._anchor_capture_active = True
            try:
                yield
            except SceneAnchorCandidateRejected:
                candidate_rejected = True
                raise
            finally:
                self._anchor_capture_active = False
                if self._collecting and before is not None:
                    # The SM64 durable restore renders with a real neutral
                    # native transition. Record that already-executed net
                    # action exactly; temporal probe actions were rolled back.
                    after = self._device.read()
                    if not _same_visual_observation(before, after):
                        try:
                            self._record_observed_transition(before, after)
                        except BaseException:
                            if candidate_rejected:
                                # Exact replay synchronization is stronger than
                                # a retryable semantic rejection.
                                raise
                            raise

    def write(self, action: Action) -> None:
        if type(action) is not Action:
            raise TypeError("seed device requires canonical Action values")
        if self._cancellation.cancelled:
            raise _SeedCancelled("seed device write cancelled")
        if not self._collecting or self._anchor_capture_active:
            self._device.write(action)
            return
        self._write_collected(action, continue_target=True)

    def refresh_scene_keyframe(self) -> Observation:
        if not self._collecting:
            raise RuntimeIntegrationError("seed scene refresh requires an episode")
        maximum = math.ceil(SM64_NATIVE_HZ / ACTION_CHUNK_LEN) + 2
        observation = self._current
        for _ in range(maximum):
            if observation is None:
                raise RuntimeIntegrationError(
                    "seed replay episode has no current observation"
                )
            if observation.frame_hi_u8 is not None:
                return observation
            self._write_collected(
                Action(
                    stick=(0.0, 0.0),
                    buttons=0,
                    chunk_len=ACTION_CHUNK_LEN,
                ),
                continue_target=True,
            )
            observation = self._current
        raise RuntimeIntegrationError("seed device did not emit a scene keyframe")

    def mark_scene_anchor_published(self) -> None:
        if not self._collecting:
            raise RuntimeIntegrationError(
                "seed anchor publication requires an active replay episode"
            )
        self._unfinalized_anchor_publication = True

    def prepare_scene_success(
        self,
        observation: Observation,
        episode_meta: EpisodeMeta,
        finalize: Callable[[], None],
    ) -> None:
        if not callable(finalize):
            raise TypeError("seed scene finalizer must be callable")
        current = self._current
        goal_id = self._goal_id
        if (
            not self._collecting
            or current is None
            or self._episode_meta != episode_meta
            or goal_id is None
        ):
            raise RuntimeIntegrationError(
                "seed scene success does not match the active replay episode"
            )
        if not _same_visual_observation(current, observation):
            raise RuntimeIntegrationError(
                "seed scene success is not the current replay observation"
            )
        if self._pending_scene_success is not None:
            raise RuntimeIntegrationError(
                "seed replay episode already has a pending scene success"
            )
        self._pending_scene_success = _PendingSeedSceneSuccess(
            episode_meta=episode_meta,
            goal_id=goal_id,
            observation=observation,
            finalize=finalize,
        )

    @property
    def has_unfinalized_scene_boundary(self) -> bool:
        return (
            self._unfinalized_anchor_publication
            or self._pending_scene_success is not None
        )

    def finish_episode(self) -> None:
        if not self._collecting:
            raise RuntimeError("seed replay episode is not active")
        self._write_collected(
            Action(stick=(0.0, 0.0), buttons=0, chunk_len=ACTION_CHUNK_LEN),
            continue_target=False,
        )

    def finalize_scene_success(
        self,
        seed: SeedSessionResult,
        *,
        ledger: Ledger,
        evidence_root: Path,
    ) -> None:
        pending = self._pending_scene_success
        if pending is None:
            self._last_receipt = None
            return
        receipt = self._last_receipt
        if (
            receipt is None
            or pending.episode_meta != seed.episode_meta
            or receipt.episode_id != seed.episode_meta.episode_id
            or receipt.goal_id != pending.goal_id
            or seed.goal.goal_id != pending.goal_id
        ):
            raise _SeedSceneFinalizationError(
                "seed scene boundary does not match its terminal replay receipt"
            )
        deadline = time.monotonic() + _SEED_SCENE_REPLAY_TIMEOUT_SECONDS
        while True:
            if self._cancellation.cancelled:
                raise _SeedCancelled("seed scene replay finalization cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise _SeedSceneFinalizationError(
                    "seed scene replay did not become durable before its verdict"
                )
            if self._collector.wait_episode(
                receipt,
                timeout_seconds=min(0.25, remaining),
            ):
                break
        frame = pending.observation.frame_hi_u8
        if frame is None:
            raise _SeedSceneFinalizationError(
                "seed scene terminal observation lost its keyframe"
            )
        proof = _complete_terminal_replay_proof(
            self._collector.store,
            pending.episode_meta,
            pending.goal_id,
            expected_t_game_ms=pending.observation.t_game_ms,
            expected_audit_frame=_sm64_act_frame(frame),
        )
        if proof is None:
            raise _SeedSceneFinalizationError(
                "seed scene terminal replay does not bind the staged observation"
            )
        chain = _seed_goal_session_chain(
            ledger,
            pending.episode_meta.episode_id,
            pending.goal_id,
        )
        if chain is None:
            raise _SeedSceneFinalizationError(
                "seed scene has no exact durable goal/session chain"
            )
        _goal_receipt, start_receipt, completion_receipt = chain
        if (
            start_receipt != seed.start_receipt
            or completion_receipt != seed.session_receipt
        ):
            raise _SeedSceneFinalizationError(
                "seed scene result does not own its durable session chain"
            )
        _append_seed_scene_replay_audit(
            ledger,
            proof,
            evidence_root=evidence_root,
            after_sequence=completion_receipt.sequence,
        )
        pending.finalize()
        self._pending_scene_success = None
        self._last_receipt = None
        self._unfinalized_anchor_publication = False

    def _write_collected(self, action: Action, *, continue_target: bool) -> None:
        # Macro durations are approximate control hints.  The actual device
        # actions are rounded upward to the fixed four-tick student transition,
        # and replay records exactly those executed actions (never the request).
        transitions = max(1, math.ceil(action.chunk_len / ACTION_CHUNK_LEN))
        for index in range(transitions):
            if self._cancellation.cancelled:
                raise _SeedCancelled("seed transition cancelled")
            current = self._current
            if current is None:
                raise RuntimeError("seed replay episode has no current observation")
            executed = Action(
                stick=action.stick,
                buttons=action.buttons,
                chunk_len=ACTION_CHUNK_LEN,
            )
            request = PActRequest(
                env_id=self._env_id,
                frames_u8=torch.from_numpy(self._stack.frames.copy()),
                goal=self._goal_tokens.tensor(self._director),
                audio_i16=(
                    None
                    if current.audio_i16 is None
                    else torch.from_numpy(np.array(current.audio_i16, copy=True))
                ),
                is_first=self._is_first,
                deterministic=True,
            )
            self._counters.increment("observations")
            trace = self._pipeline.trace_external_action(request, executed)
            self._device.write(executed)
            next_observation = self._device.read()
            self._counters.increment("actions")
            self._collector.record_transition(
                self._env_id,
                current,
                executed,
                trace,
                continue_target=(continue_target or index + 1 < transitions),
            )
            self._current = next_observation
            self._is_first = False
            self._stack.push(next_observation)
            self._remember(next_observation)
            self._frame_hub.update(next_observation)

    def _record_observed_transition(
        self,
        before: Observation,
        after: Observation,
    ) -> None:
        current = self._current
        if current is None or not _same_visual_observation(current, before):
            raise RuntimeIntegrationError(
                "seed anchor restore no longer matches replay state"
            )
        _restored_neutral_ticks(before, after)
        action = Action(
            stick=(0.0, 0.0),
            buttons=0,
            chunk_len=ACTION_CHUNK_LEN,
        )
        request = PActRequest(
            env_id=self._env_id,
            frames_u8=torch.from_numpy(self._stack.frames.copy()),
            goal=self._goal_tokens.tensor(self._director),
            audio_i16=(
                None
                if before.audio_i16 is None
                else torch.from_numpy(np.array(before.audio_i16, copy=True))
            ),
            is_first=self._is_first,
            deterministic=True,
        )
        self._counters.increment("observations")
        trace = self._pipeline.trace_external_action(request, action)
        self._counters.increment("actions")
        self._collector.record_transition(
            self._env_id,
            before,
            action,
            trace,
            continue_target=True,
        )
        self._current = after
        self._is_first = False
        self._stack.push(after)
        self._remember(after)
        self._frame_hub.update(after)

    def __getattr__(self, name: str) -> object:
        return getattr(self._device, name)


class _CollectingSeedScope:
    def __init__(
        self,
        base: RuntimeSeedLineageScope,
        replay_device: _SeedReplayDevice,
        goal_id: str,
    ) -> None:
        self._base = base
        self._device = replay_device
        self._goal_id = goal_id

    @contextmanager
    def activate(
        self,
        lineage: ReachabilityLineage,
        device: object,
    ) -> Iterator[None]:
        if device is not self._device:
            raise ValueError("seed scope received a foreign replay device")
        reason = EpisodeEndReason.COMPLETED
        with self._base.activate(lineage, device):
            self._device.begin_episode(lineage.episode_meta, self._goal_id)
            try:
                yield
            except BaseException:
                reason = EpisodeEndReason.ABORTED
                raise
            else:
                try:
                    self._device.finish_episode()
                except BaseException:
                    reason = EpisodeEndReason.ABORTED
                    raise
            finally:
                self._device.end_episode(reason)


class _SeedSessionObserver:
    """Order S3 completion before the one terminal seed scene admission probe."""

    def __init__(self, s3: LiveS3CurriculumCoordinator) -> None:
        self._s3 = s3
        self._scene_completion: (
            Callable[["_SeedReplayDevice", SeedSessionResult], object] | None
        ) = None

    def set_scene_completion(
        self,
        callback: Callable[["_SeedReplayDevice", SeedSessionResult], object],
    ) -> None:
        if not callable(callback):
            raise TypeError("seed scene completion observer must be callable")
        if (
            self._scene_completion is not None
            and self._scene_completion is not callback
        ):
            raise RuntimeIntegrationError(
                "seed scene completion observer is already installed"
            )
        self._scene_completion = callback

    def session_started(self, **kwargs: object) -> None:
        self._s3.session_started(**kwargs)  # type: ignore[arg-type]

    def session_completed(
        self,
        result: SeedSessionResult,
        device: object,
    ) -> None:
        self._s3.session_completed(result, device)
        callback = self._scene_completion
        if callback is not None:
            if not isinstance(device, _SeedReplayDevice):
                raise TypeError("seed scene completion received a foreign device")
            callback(device, result)

    def session_aborted(self, **kwargs: object) -> None:
        self._s3.session_aborted(**kwargs)  # type: ignore[arg-type]


class _SeedCoordinator:
    def __init__(
        self,
        *,
        devices: tuple[Sm64Device, ...],
        pipeline: PActPipeline,
        collector: ReplayCollector,
        starts: RuntimeSeedStartController,
        lineage_scope: RuntimeSeedLineageScope,
        archive: FrontierArchive,
        evidence: _SeedEvidenceCollector,
        scene_evidence_root: Path,
        ledger: Ledger,
        client: CultureClient,
        director: ContinuousDirector,
        goal_tokens: _StandingGoalTokenProvider,
        frame_hub: _LatestFrameHub,
        counters: RuntimeCounters,
        cancellation: CancellationToken,
        goal: GoalSpec,
        run_id: str,
        config_hash: str,
        speed_x: float,
        max_simulated_ms: int,
        restart_policy: RestartPolicy,
        session_id: str,
        failure_bus: _FailureBus,
        s3: LiveS3CurriculumCoordinator,
    ) -> None:
        self._devices = tuple(
            _SeedReplayDevice(
                device,
                env_id=f"seed-env-{device.instance_id:02d}",
                pipeline=pipeline,
                collector=collector,
                director=director,
                goal_tokens=goal_tokens,
                counters=counters,
                cancellation=cancellation,
                frame_hub=frame_hub,
            )
            for device in devices
        )
        self._starts = starts
        self._collector = collector
        self._lineage_scope = lineage_scope
        self._archive = archive
        self._evidence = evidence
        self._scene_evidence_root = scene_evidence_root.expanduser().resolve(
            strict=False
        )
        self._ledger = ledger
        self._client = client
        self._cancellation = cancellation
        self._goal = goal
        self._run_id = run_id
        self._run_generation_bound = False
        self._config_hash = config_hash
        if any(device.speed_x != float(speed_x) for device in self._devices):
            raise RuntimeIntegrationError(
                "seed device speed does not match configured initial speed"
            )
        self._speed_transitions = SeedSessionSpeedCoordinator(self._devices)
        self._max_simulated_ms = max_simulated_ms
        self._judge = VLMClipJudge(client, ledger=ledger)
        self._restart_supervisors = {
            replay_device.instance_id: RestartSupervisor(
                f"sm64-seed-{replay_device.instance_id:02d}",
                incident_namespace=(
                    f"{session_id}:sm64-seed-{replay_device.instance_id:02d}"
                ),
                ledger=ledger,
                policy=restart_policy,
                cancellation=cancellation,
            )
            for replay_device in self._devices
        }
        self._threads: list[Thread] = []
        self._errors: deque[str] = deque(maxlen=32)
        self._error_lock = RLock()
        self._stall_region: str | None = None
        self._stall_lock = RLock()
        self._speed_leases: dict[int, SeedSessionSpeedLease] = {}
        self._speed_lease_lock = RLock()
        self._failure_bus = failure_bus
        self._s3 = s3
        self._session_observer = _SeedSessionObserver(s3)

    def bind_run_generation(self, run_generation_id: str) -> None:
        if (
            not isinstance(run_generation_id, str)
            or not run_generation_id
            or run_generation_id.strip() != run_generation_id
        ):
            raise ValueError("run_generation_id must be nonblank and trimmed")
        if self._threads:
            raise RuntimeError("cannot rebind a started seed coordinator")
        self._run_id = run_generation_id
        self._run_generation_bound = True

    def start(self) -> None:
        if not self._run_generation_bound:
            raise RuntimeIntegrationError(
                "seed coordinator has no durable run-generation binding"
            )
        for replay_device in self._devices:
            thread = Thread(
                target=self._run_one,
                args=(replay_device,),
                name=f"autodidact-s1-{replay_device.instance_id:02d}",
                daemon=False,
            )
            self._threads.append(thread)
            thread.start()

    def _run_one(self, replay_device: _SeedReplayDevice) -> None:
        supervisor = self._restart_supervisors[replay_device.instance_id]
        current_error: Exception | None = None
        while not self._cancellation.cancelled:
            if current_error is not None:
                outcome = supervisor.handle_failure(
                    current_error,
                    lambda: self._run_session(replay_device),
                )
                if outcome.cancelled:
                    return
                if outcome.restart_error is None:
                    supervisor.record_success()
                    current_error = None
                else:
                    current_error = outcome.restart_error
                    self._record_error(current_error)
                    if isinstance(current_error, SpeedTransitionError):
                        self._failure_bus.fail(current_error)
                        return
                continue
            try:
                self._run_session(replay_device)
            except _SeedCancelled:
                return
            except SpeedTransitionError as error:
                # A failed immutable-speed boundary retains its exact lease.
                # Retrying would spin on an active boundary and hide the
                # provenance failure from runtime health.
                self._record_error(error)
                self._failure_bus.fail(error)
                return
            except _SeedSceneFinalizationError as error:
                self._record_error(error)
                self._failure_bus.fail(error)
                return
            except Exception as error:
                if self._cancellation.cancelled:
                    return
                if replay_device.has_unfinalized_scene_boundary:
                    self._record_error(error)
                    self._failure_bus.fail(error)
                    return
                current_error = error
                self._record_error(error)
            else:
                supervisor.record_success()

    def _run_session(self, replay_device: _SeedReplayDevice) -> None:
        with self._speed_lease_lock:
            if replay_device.instance_id in self._speed_leases:
                raise ActiveSpeedBoundaryError(
                    "seed device retained an unreleased speed lease"
                )
        speed_lease = self._speed_transitions.begin_session(replay_device)
        with self._speed_lease_lock:
            self._speed_leases[replay_device.instance_id] = speed_lease
        result: SeedSessionResult | None = None
        clip: PixelClip | None = None
        try:
            goal, start = self._next_goal_and_start(replay_device)
            scope = _CollectingSeedScope(
                self._lineage_scope,
                replay_device,
                goal.goal_id,
            )
            runner = S1SeedRunner(
                self._archive,
                self._starts,
                scope,
                self._evidence,
                self._ledger,
                run_id=self._run_id,
                config_hash=f"sha256:{self._config_hash}",
                adapter="sm64",
                speed_x=speed_lease.speed_x,
                max_simulated_ms=self._max_simulated_ms,
                max_decisions=512,
                id_factory=lambda prefix: (
                    f"{prefix}-{replay_device.instance_id:02d}-{uuid4().hex}"
                ),
                active_session_observer=self._session_observer,
            )
            pilot = build_sm64_seed_player(self._client, goal.text)
            result = runner.run(pilot, replay_device, goal, start=start)
            clip = replay_device.completed_clip()
        finally:
            try:
                self._speed_transitions.end_session(
                    speed_lease,
                    None if result is None else result.episode_meta,
                )
            except SpeedTransitionError:
                # Keep the handle so stop can retry this exact release; never
                # start a second session over an unresolved boundary.
                raise
            except BaseException as error:
                raise SpeedTransitionError(
                    "seed speed boundary release failed"
                ) from error
            else:
                with self._speed_lease_lock:
                    retained = self._speed_leases.get(replay_device.instance_id)
                    if retained is not speed_lease:
                        raise ActiveSpeedBoundaryError(
                            "seed speed lease ownership changed during release"
                        )
                    self._speed_leases.pop(replay_device.instance_id, None)
        assert result is not None and clip is not None
        # Judgment, replay durability, and SI are downstream consumers, not
        # part of the native session. A queued speed can apply while admitting.
        replay_device.finalize_scene_success(
            result,
            ledger=self._ledger,
            evidence_root=self._scene_evidence_root,
        )
        self._admit_if_verified(result, clip)

    def _record_error(self, error: BaseException) -> None:
        with self._error_lock:
            self._errors.append(f"{type(error).__name__}: {error}")

    def _next_goal_and_start(
        self,
        replay_device: _SeedReplayDevice,
    ) -> tuple[GoalSpec, object | None]:
        with self._stall_lock:
            stall_region = self._stall_region
        anchors = tuple(
            entry for entry in self._archive.entries() if entry.anchor_ref is not None
        )
        scheduled_root = self._s3.preferred_root(replay_device)
        if scheduled_root is None and not anchors and stall_region is None:
            return self._goal, None
        start = (
            scheduled_root
            if scheduled_root is not None
            else (None if not anchors else anchors[-1])
        )
        anchor_id = None if start is None else start.anchor_ref
        goal_id = (
            f"{self._goal.goal_id}.seed."
            f"{hashlib.sha256(f'{anchor_id}:{stall_region}'.encode('utf-8')).hexdigest()[:16]}"
        )
        payload = self._goal.model_dump(mode="python")
        payload.update(
            {
                "goal_id": goal_id,
                "text": (
                    "Explore outward"
                    + (
                        ""
                        if start is None
                        else f" from {start.place_node.node_id}"
                    )
                    + " using only visible SM64 scenes and find "
                    "useful frontier progress"
                    + (
                        "."
                        if stall_region is None
                        else f" in the stalled region {stall_region}."
                    )
                ),
                "context": GoalContext(
                    place_node=(
                        self._goal.context.place_node
                        if start is None
                        else start.place_node.node_id
                    ),
                    save_slot=anchor_id,
                ),
            }
        )
        goal = GoalSpec.model_validate(payload)
        self._ledger.append_goal(goal, event_id=f"goal:{goal_id}")
        return goal, start

    def trigger(self, stall_region: str) -> None:
        if (
            not isinstance(stall_region, str)
            or not stall_region
            or stall_region != stall_region.strip()
        ):
            raise ValueError("stall_region must be a nonblank trimmed string")
        with self._stall_lock:
            self._stall_region = stall_region

    def request_speed(self, speed_x: float) -> None:
        """Queue a seed speed change for each next session boundary."""

        self._speed_transitions.request_speed(speed_x)

    def speed_transition_snapshot(self) -> SpeedTransitionSnapshot:
        return self._speed_transitions.snapshot()

    def set_scene_observer(
        self,
        observer: Callable[[_SeedReplayDevice, SeedSessionResult], object],
    ) -> None:
        """Expose completed S1 sessions to the earned-anchor scene gate."""

        self._session_observer.set_scene_completion(observer)

    def _admit_if_verified(self, seed: SeedSessionResult, clip: PixelClip) -> None:
        active_outcome = self._s3.outcome_for(seed.episode_meta.episode_id)
        if active_outcome is None:
            judgment = self._judge.evaluate(
                seed.goal,
                seed.episode_meta.episode_id,
                clip,
            )
            verdict = judgment.verdict
            verdict_receipt = None
        else:
            verdict = active_outcome.verdict
            verdict_receipt = active_outcome.verdict_receipt
            durable_clip_times = frozenset(clip.t_game_ms)
            if any(item.t_ms not in durable_clip_times for item in verdict.evidence):
                raise RuntimeIntegrationError(
                    "active S3 verdict cites a frame outside durable seed replay"
                )
        if verdict.result != "achieved" or verdict.flips != 0:
            return
        deadline = time.monotonic() + 120.0
        while True:
            if self._cancellation.cancelled:
                raise _SeedCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    "seed replay did not become durable before SI admission"
                )
            if self._collector.wait(timeout_seconds=min(1.0, remaining)):
                break
        if verdict_receipt is None:
            receipts = tuple(
                record
                for record in self._ledger.records(kind="verdict")
                if record.payload == verdict
            )
            if not receipts:
                raise RuntimeIntegrationError("VLM seed verdict has no durable receipt")
            verdict_receipt = max(receipts, key=lambda record: record.sequence)
        # The generic FULL/WAL self-imitation admission service discovers this
        # exact ordered goal/session/verdict chain and derives immutable return
        # arrays.  Keeping delivery out of the seed worker means a collapse
        # halt leaves a replayable pending row instead of failing S1/S3.
        return

    def errors(self) -> tuple[str, ...]:
        with self._error_lock:
            return tuple(self._errors)

    def workers(self) -> tuple[Thread, ...]:
        return tuple(self._threads)

    @property
    def devices(self) -> tuple[_SeedReplayDevice, ...]:
        return tuple(self._devices)

    def stop(self) -> None:
        errors: list[tuple[str, BaseException]] = []
        for thread in self._threads:
            thread.join(180.0)
            if thread.is_alive():
                errors.append(
                    (
                        thread.name,
                        TimeoutError("S1 request did not stop after server shutdown"),
                    )
                )
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeShutdownError(tuple(errors))
        with self._speed_lease_lock:
            retained_leases = tuple(self._speed_leases.items())
        for instance_id, speed_lease in retained_leases:
            try:
                self._speed_transitions.end_session(speed_lease, None)
            except BaseException as error:
                errors.append((f"seed-{instance_id:02d}:speed-boundary", error))
            else:
                with self._speed_lease_lock:
                    if self._speed_leases.get(instance_id) is speed_lease:
                        self._speed_leases.pop(instance_id, None)
        if errors:
            raise RuntimeShutdownError(tuple(errors))


class _DayCycleService:
    def __init__(
        self,
        scheduler: DurableDayCycleScheduler,
        *,
        cancellation: CancellationToken,
        failure_bus: _FailureBus,
    ) -> None:
        self.scheduler = scheduler
        self._cancellation = cancellation
        self._failure_bus = failure_bus
        self._stop = Event()
        self._thread: Thread | None = None
        self.last_recoverable_error: str | None = None

    def start(self) -> None:
        self._thread = Thread(
            target=self._run,
            name="autodidact-durable-day-cycle",
            daemon=False,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set() and not self._cancellation.cancelled:
            try:
                self.scheduler.tick()
                self.last_recoverable_error = None
            except (DayCycleError, DurableDayCycleError) as error:
                if _terminal_day_cycle_error(error):
                    self._failure_bus.fail(error)
                    return
                self.last_recoverable_error = f"{type(error).__name__}: {error}"
            except BaseException as error:
                self._failure_bus.fail(error)
                return
            delay = min(
                _DAY_TICK_MAX_SECONDS,
                max(0.05, self.scheduler.seconds_until_next_tick()),
            )
            self._stop.wait(delay)

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(180.0)
            if thread.is_alive():
                raise TimeoutError("durable day-cycle thread did not stop")


class _TripwireService:
    def __init__(
        self,
        *,
        controller: TripwireController,
        state_store: SQLiteTripwireStateStore,
        lifetime: DurableTripwireLifetime,
        telemetry: RollingTripwireTelemetry,
        cancellation: CancellationToken,
        failure_bus: _FailureBus,
        ledger_counter: _LedgerCounter,
    ) -> None:
        self._controller = controller
        self._store = state_store
        self._lifetime = lifetime
        self._telemetry = telemetry
        self._cancellation = cancellation
        self._failure_bus = failure_bus
        self._ledger_counter = ledger_counter
        self._stop = Event()
        self._thread: Thread | None = None
        self._closed = False
        self._terminal_stop_error: BaseException | None = None

    def start(self) -> None:
        self._thread = Thread(
            target=self._run,
            name="autodidact-tripwires",
            daemon=False,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set() and not self._cancellation.cancelled:
            try:
                snapshot = self._telemetry.snapshot()
                self._controller.observe(snapshot.inputs)
                self._ledger_counter.synchronize()
            except BaseException as error:
                self._failure_bus.fail(error)
                return
            self._stop.wait(_EVIDENCE_INTERVAL_SECONDS)

    def stop(self) -> None:
        if self._terminal_stop_error is not None:
            raise self._terminal_stop_error
        if self._closed:
            return
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(10.0)
            if thread.is_alive():
                raise TimeoutError("tripwire thread did not stop")
        try:
            checkpoint = self._store.verify_integrity()
            clean = checkpoint.pending is None
            self._store.close()
            if clean:
                self._lifetime.mark_clean()
        except BaseException as error:
            try:
                self._store.close()
            finally:
                self._lifetime.close()
                self._closed = True
                self._terminal_stop_error = error
            raise
        self._lifetime.close()
        self._closed = True


@dataclass(frozen=True, slots=True)
class _PublishedAnchorScene:
    observation: Observation
    gate: SceneGateResult
    frame_digest: str
    gate_digest: str
    gate_path: Path
    first_course: bool


class _SceneGateService:
    def __init__(
        self,
        *,
        client: CultureClient,
        actors: _ActorCollection,
        semantic: SemanticEncoder,
        anchors: RuntimeAnchorCoordinator,
        archive: FrontierArchive,
        ledger: Ledger,
        goal: GoalSpec,
        scheduler: DurableDayCycleScheduler,
        evidence_root: Path,
        ledger_counter: _LedgerCounter,
        cancellation: CancellationToken,
        failure_bus: _FailureBus,
    ) -> None:
        self._client = client
        self._actors = actors
        self._semantic = semantic
        self._anchors = anchors
        self._archive = archive
        self._ledger = ledger
        self._goal = goal
        self._scheduler = scheduler
        self._evidence_root = evidence_root
        self._ledger_counter = ledger_counter
        self._cancellation = cancellation
        self._failure_bus = failure_bus
        self._stop = Event()
        self._thread: Thread | None = None
        self._errors: deque[str] = deque(maxlen=16)
        self._next_candidate_index = 0
        # Capture is a linear authority boundary, never a re-entrant operation.
        # Seed anchor minting advances the wrapped device for a stability check;
        # that write synchronously invokes consider_seed again.  A re-entrant
        # lock lets the callback reserve another Tier-A intent before the outer
        # capture can complete, recursively starving publication.  Nonblocking
        # acquisition on a plain Lock makes that observer callback a bounded
        # no-op while preserving exclusion across actor and seed producers.
        self._capture_lock = Lock()
        self._seed_probe_lock = RLock()
        self._last_seed_probe: dict[int, float] = {}
        existing_areas = tuple(
            entry for entry in self._archive.entries() if _is_agent_scene_anchor(entry)
        )
        self._area_embeddings = [
            np.asarray(entry.place_node.embedding, dtype=np.float32).copy()
            for entry in existing_areas
        ]
        self._first_course_embeddings = [
            np.asarray(entry.place_node.embedding, dtype=np.float32).copy()
            for entry in existing_areas
            if _is_first_course_anchor(entry)
        ]
        self._has_first_course_anchor = any(
            _is_first_course_anchor(entry)
            and _is_anchor_from_run_generation(
                entry,
                self._scheduler.run_generation_id,
            )
            for entry in existing_areas
        )
        # An anchor is novelty/reset evidence, not success authority. Only a
        # reconciled durable reach receipt may disarm the wall-clock tripwire.
        self._has_first_course = (
            self._scheduler.discovery_stall.reached_at_utc is not None
        )

    def start(self) -> None:
        if self._has_first_course:
            self._scheduler.mark_discovery_reached(_FIRST_COURSE_MILESTONE)
        self._thread = Thread(
            target=self._run,
            name="autodidact-agent-area-scene-gate",
            daemon=False,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set() and not self._cancellation.cancelled:
            candidates = self._actors.scene_candidates()
            candidate = None
            if candidates:
                # Every active actor gets a bounded turn. A high-resolution
                # frame is obtained under the scene-safe lease below.
                candidate = candidates[self._next_candidate_index % len(candidates)]
                self._next_candidate_index += 1
            if candidate is not None and self._capture_lock.acquire(blocking=False):
                accepted = False
                initial_lease: _ActorSceneLease | None = None
                try:
                    with self._actors.lease_scene(candidate) as initial_lease:
                        lease = self._actors.refresh_scene_keyframe(initial_lease)
                        embedding = self._place_embedding(lease.observation)
                        novel = self._is_novel_area(embedding)
                        known_first_course = (
                            not self._has_first_course
                            and self._matches_first_course(embedding)
                        )
                        if novel or known_first_course:
                            result = verify_in_course_scene(
                                self._client,
                                lease.observation,
                            )
                            accepted = result.accepted
                            if accepted:
                                if novel:
                                    self._capture_actor(lease, result, embedding)
                                else:
                                    self._record_known_first_course_actor(lease, result)
                except SceneAnchorCandidateRejected as error:
                    # Temporal/restored scene disagreement is a truthful
                    # admission rejection. The coordinator has durably closed
                    # its intent, so collection can continue and try a later
                    # observation even though the trigger quorum was positive.
                    self._errors.append(f"{type(error).__name__}: {error}")
                except EpisodeAbortedError as error:
                    if initial_lease is None:
                        self._failure_bus.fail(error)
                        return
                    try:
                        self._actors.recover_aborted_scene(initial_lease, error)
                    except BaseException as recovery_error:
                        self._failure_bus.fail(recovery_error)
                        return
                    if accepted:
                        # Repair the process, then fail closed because positive
                        # authorization may have partially published evidence.
                        self._failure_bus.fail(error)
                        return
                    if self._cancellation.cancelled:
                        return
                    self._errors.append(f"{type(error).__name__}: {error}")
                except BaseException as error:
                    # Invalid/transient VLM judgments remain a retryable quorum
                    # miss.  Once a positive quorum authorizes capture, any
                    # anchor/episode/verdict failure is fail-closed.
                    if accepted:
                        self._failure_bus.fail(error)
                        return
                    if self._cancellation.cancelled:
                        return
                    if _retryable_scene_error(error):
                        self._errors.append(f"{type(error).__name__}: {error}")
                    else:
                        self._failure_bus.fail(error)
                        return
                finally:
                    self._capture_lock.release()
            self._stop.wait(_SCENE_GATE_INTERVAL_SECONDS)

    def consider_seed(
        self,
        replay_device: _SeedReplayDevice,
        observation: Observation,
        episode_meta: EpisodeMeta,
    ) -> None:
        """Admit an S1-reached course using the same durable anchor authority."""

        if (
            self._stop.is_set()
            or self._cancellation.cancelled
            or observation.frame_hi_u8 is None
        ):
            return
        now = time.monotonic()
        with self._seed_probe_lock:
            previous = self._last_seed_probe.get(replay_device.instance_id)
            if (
                previous is not None
                and now - previous < _SEED_SCENE_GATE_INTERVAL_SECONDS
            ):
                return
            self._last_seed_probe[replay_device.instance_id] = now
        if not self._capture_lock.acquire(blocking=False):
            return
        accepted = False
        try:
            embedding = self._place_embedding(observation)
            novel = self._is_novel_area(embedding)
            known_first_course = (
                not self._has_first_course and self._matches_first_course(embedding)
            )
            if not novel and not known_first_course:
                return
            result = verify_in_course_scene(self._client, observation)
            accepted = result.accepted
            if not accepted:
                return
            if novel:
                self._capture_seed(
                    replay_device,
                    observation,
                    episode_meta,
                    result,
                    embedding,
                )
            else:
                self._record_known_first_course_seed(
                    replay_device,
                    observation,
                    episode_meta,
                    result,
                )
        except SceneAnchorCandidateRejected as error:
            # The coordinator closed the rejected intent before propagating
            # this typed non-admission outcome. It is safe to keep S1 live.
            self._errors.append(f"{type(error).__name__}: {error}")
            return
        except EpisodeAbortedError:
            # Let the S1 restart supervisor repair the exact native owner. A
            # positive quorum followed by an aborted capture remains terminal.
            if accepted:
                error = RuntimeIntegrationError(
                    "seed device aborted after positive scene authorization"
                )
                self._failure_bus.fail(error)
                return
            raise
        except BaseException as error:
            if accepted:
                self._failure_bus.fail(error)
                return
            if self._cancellation.cancelled or self._stop.is_set():
                return
            if _retryable_scene_error(error):
                self._errors.append(f"{type(error).__name__}: {error}")
                return
            self._failure_bus.fail(error)
        finally:
            self._capture_lock.release()

    def consider_seed_session(
        self,
        replay_device: _SeedReplayDevice,
        result: SeedSessionResult,
    ) -> None:
        """Probe once at the natural S1 completion boundary, after S3 writes."""

        observation = replay_device.refresh_scene_keyframe()
        self.consider_seed(
            replay_device,
            observation,
            result.episode_meta,
        )

    def _capture_actor(
        self,
        lease: _ActorSceneLease,
        result: SceneGateResult,
        embedding: np.ndarray,
    ) -> None:
        observation = lease.observation
        try:
            published = self._publish_anchor(
                lease.device,
                observation,
                result,
                embedding,
            )
        except SceneAnchorCandidateRejected:
            # A rollback restore can itself execute one native render tick.
            # Keep actor replay aligned even though no anchor was admitted.
            self._actors.reconcile_anchor_capture(lease, lease.device.read())
            raise
        lease = self._actors.reconcile_anchor_capture(
            lease,
            published.observation,
        )
        # A verdict is training authority. It may follow only a terminal replay
        # row that has drained durably, never merely an observed success frame.
        retired = self._actors.retire_success(lease)
        if retired is None:
            return
        self._append_scene_verdict(
            retired.episode_meta,
            published.observation,
            published.gate,
            frame_digest=published.frame_digest,
            gate_digest=published.gate_digest,
            gate_path=published.gate_path,
            first_course=published.first_course,
        )
        self._actors.restart_after_success(retired)

    def _capture_seed(
        self,
        replay_device: _SeedReplayDevice,
        observation: Observation,
        episode_meta: EpisodeMeta,
        result: SceneGateResult,
        embedding: np.ndarray,
    ) -> None:
        published = self._publish_anchor(
            replay_device,
            observation,
            result,
            embedding,
        )
        replay_device.mark_scene_anchor_published()
        replay_device.prepare_scene_success(
            published.observation,
            episode_meta,
            lambda: self._append_scene_verdict(
                episode_meta,
                published.observation,
                published.gate,
                frame_digest=published.frame_digest,
                gate_digest=published.gate_digest,
                gate_path=published.gate_path,
                first_course=published.first_course,
            ),
        )

    def _record_known_first_course_actor(
        self,
        lease: _ActorSceneLease,
        result: SceneGateResult,
    ) -> None:
        observation = lease.observation
        _frame_path, frame_digest, gate_path, gate_digest = (
            self._publish_scene_evidence(
                observation,
                result,
            )
        )
        # This historical-area path does not mint a new Tier-A anchor, but it
        # still needs the same terminal replay boundary before its receipt can
        # authorize generic actor self-imitation.
        retired = self._actors.retire_success(lease)
        if retired is None:
            return
        self._append_scene_verdict(
            retired.episode_meta,
            observation,
            result,
            frame_digest=frame_digest,
            gate_digest=gate_digest,
            gate_path=gate_path,
            first_course=True,
        )
        self._actors.restart_after_success(retired)
        self._has_first_course = True

    def _record_known_first_course_seed(
        self,
        replay_device: _SeedReplayDevice,
        observation: Observation,
        episode_meta: EpisodeMeta,
        result: SceneGateResult,
    ) -> None:
        _frame_path, frame_digest, gate_path, gate_digest = (
            self._publish_scene_evidence(
                observation,
                result,
            )
        )
        replay_device.prepare_scene_success(
            observation,
            episode_meta,
            lambda: self._append_scene_verdict(
                episode_meta,
                observation,
                result,
                frame_digest=frame_digest,
                gate_digest=gate_digest,
                gate_path=gate_path,
                first_course=True,
            ),
        )

    def _publish_scene_evidence(
        self,
        observation: Observation,
        result: SceneGateResult,
    ) -> tuple[Path, str, Path, str]:
        frame = observation.frame_hi_u8
        if frame is None:
            raise RuntimeIntegrationError("course evidence requires a keyframe")
        frame_payload = np.ascontiguousarray(frame, dtype=np.uint8).tobytes(order="C")
        frame_path, frame_digest = _write_new_content_addressed(
            self._evidence_root,
            payload=frame_payload,
            suffix=".rgb",
        )
        gate_path, gate_digest = _write_new_content_addressed(
            self._evidence_root,
            payload=_canonical_bytes(result.as_json()),
            suffix=".scene-gate.json",
        )
        return frame_path, frame_digest, gate_path, gate_digest

    def _publish_anchor(
        self,
        device: object,
        observation: Observation,
        result: SceneGateResult,
        embedding: np.ndarray,
    ) -> _PublishedAnchorScene:
        frame_path, frame_digest, gate_path, gate_digest = self._publish_scene_evidence(
            observation,
            result,
        )
        # Recheck under the exclusive publication lock so every actor and S1
        # callback linearizes against the same in-memory view of reconciled
        # archive anchors plus captures completed in this lifetime.
        if not self._is_novel_area(embedding):
            raise RuntimeIntegrationError("scene candidate is no longer novel")
        first_course = not self._has_first_course
        # The node identity is the crash-stable record of this capture's role.
        # A previous first-course artifact without valid reach authority must
        # not force a later, still-pending discovery capture into the generic
        # agent-area namespace. More than one candidate may exist after a
        # crash; startup promotes the earliest replay-authorized one and treats
        # later candidates as generic successes.
        mint_first_anchor = first_course
        node_prefix = (
            _FIRST_COURSE_NODE_PREFIX if mint_first_anchor else _AGENT_AREA_NODE_PREFIX
        )
        place = PlaceNode(
            node_id=f"{node_prefix}{frame_digest[:24]}",
            embedding=np.asarray(embedding, dtype=np.float32),
            thumb_ref=frame_path.as_uri(),
            name=_FIRST_COURSE_NAME if mint_first_anchor else _AGENT_AREA_NAME,
            visits=1,
        )
        entry = self._anchors.capture_first(
            place,
            device,
            observed_t_game_ms=observation.t_game_ms,
        )
        loaded = self._anchors.load_earned(entry)
        restored_frame = _load_checked_anchor_scene_frame(loaded)
        read = getattr(device, "read", None)
        if not callable(read):
            raise TypeError("scene anchor device must provide read()")
        restored = read()
        if type(restored) is not Observation:
            raise TypeError("scene anchor device returned a noncanonical observation")
        if (
            restored.frame_hi_u8 is None
            or restored.t_game_ms != loaded.manifest.t_game_ms
            or not np.array_equal(restored.frame_hi_u8, restored_frame)
            or not np.array_equal(restored.frame_u8, _sm64_act_frame(restored_frame))
        ):
            raise RuntimeIntegrationError(
                "live device does not match the checked restored anchor scene"
            )
        gate_record = loaded.manifest.gates[-1]
        restored_gate = SceneGateResult(
            accepted=gate_record.accepted,
            samples=gate_record.samples,
            required=gate_record.required,
            votes=gate_record.votes,
            invalid_samples=gate_record.invalid_samples,
        )
        if not restored_gate.accepted:
            raise RuntimeIntegrationError(
                "checked restored anchor scene lacks an accepted gate"
            )
        _restored_path, restored_digest = _publish_loaded_anchor_scene_frame(
            loaded,
            self._evidence_root,
        )
        restored_gate_path, restored_gate_digest = _write_new_content_addressed(
            self._evidence_root,
            payload=_canonical_bytes(restored_gate.as_json()),
            suffix=".scene-gate.json",
        )
        # The trigger artifacts remain the immutable place-node identity. The
        # restored artifacts above are the success/replay authority.
        if not gate_path.is_file():
            raise RuntimeIntegrationError("scene-gate evidence publication vanished")
        if mint_first_anchor:
            self._has_first_course_anchor = True
            self._first_course_embeddings.append(
                np.asarray(embedding, dtype=np.float32).copy()
            )
        self._area_embeddings.append(np.asarray(embedding, dtype=np.float32).copy())
        return _PublishedAnchorScene(
            observation=restored,
            gate=restored_gate,
            frame_digest=restored_digest,
            gate_digest=restored_gate_digest,
            gate_path=restored_gate_path,
            first_course=first_course,
        )

    def _place_embedding(self, observation: Observation) -> np.ndarray:
        frame = observation.frame_hi_u8
        if frame is None:
            raise RuntimeIntegrationError("course anchor requires a keyframe")
        encoded = self._semantic.encode_places(np.expand_dims(frame, axis=0))
        embedding = np.asarray(encoded[0], dtype=np.float32)
        if embedding.shape != (384,) or not np.isfinite(embedding).all():
            raise RuntimeIntegrationError("scene place embedding is invalid")
        return embedding

    def _is_novel_area(self, embedding: np.ndarray) -> bool:
        return not self._matches_known_embedding(embedding, self._area_embeddings)

    def _matches_first_course(self, embedding: np.ndarray) -> bool:
        return self._matches_known_embedding(
            embedding,
            self._first_course_embeddings,
        )

    @staticmethod
    def _matches_known_embedding(
        embedding: np.ndarray,
        known_embeddings: list[np.ndarray],
    ) -> bool:
        left = embedding.astype(np.float64, copy=False)
        left_norm = float(np.linalg.norm(left))
        if left_norm == 0.0:
            # The production semantic encoder never emits a zero vector. Treat
            # one as novel here so the canonical PlaceNode validation remains
            # the fail-closed authority and lightweight contract tests stay
            # independent of model weights.
            return False
        for known in known_embeddings:
            right = known.astype(np.float64, copy=False)
            denominator = left_norm * float(np.linalg.norm(right))
            if denominator == 0.0:
                continue
            similarity = float(np.dot(left, right) / denominator)
            if similarity >= _AGENT_AREA_LOOP_CLOSURE_COSINE:
                return True
        return False

    def _append_scene_verdict(
        self,
        episode_meta: EpisodeMeta,
        observation: Observation,
        result: SceneGateResult,
        *,
        frame_digest: str,
        gate_digest: str,
        gate_path: Path,
        first_course: bool,
    ) -> None:
        positives = sum(vote.in_course for vote in result.votes)
        verdict = Verdict(
            goal_id=self._goal.goal_id,
            episode_id=episode_meta.episode_id,
            result="achieved",
            confidence=positives / result.samples,
            source="vlm",
            evidence=(
                VerdictEvidence(
                    t_ms=observation.t_game_ms,
                    note=(
                        f"scene-gate quorum {positives}/{result.samples}; "
                        f"frame=sha256:{frame_digest}; "
                        f"gate=sha256:{gate_digest}; uri={gate_path.as_uri()}"
                    ),
                ),
            ),
            flips=0,
        )
        event_id = None
        if first_course:
            episode_digest = hashlib.sha256(
                verdict.episode_id.encode("utf-8")
            ).hexdigest()
            event_id = (
                _discovery_reach_event_prefix(
                    self._scheduler.run_generation_id,
                )
                + episode_digest
            )
        self._ledger.append_verdict(verdict, event_id=event_id)
        if first_course:
            self._scheduler.mark_discovery_reached(_FIRST_COURSE_MILESTONE)
            self._has_first_course = True
        self._ledger_counter.synchronize()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(30.0)
            if thread.is_alive():
                raise TimeoutError(
                    "scene-gate request did not stop after server shutdown"
                )


@dataclass(slots=True)
class _Cleanup:
    name: str
    callback: Callable[[], object]


class IntegratedRuntime:
    """Own the real native fleet, collection, learner, culture, and evidence graph."""

    def __init__(
        self,
        config: RuntimeConfig,
        cancellation: CancellationToken,
        counters: RuntimeCounters,
    ) -> None:
        if not isinstance(config, RuntimeConfig):
            raise TypeError("config must be RuntimeConfig")
        if not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be CancellationToken")
        if not isinstance(counters, RuntimeCounters):
            raise TypeError("counters must be RuntimeCounters")
        self.config = config
        self.cancellation = cancellation
        self.counters = counters
        self._state_lock = RLock()
        self._state = "new"
        self._cleanup: list[_Cleanup] = []
        self._failure_bus = _FailureBus(cancellation)
        self._operational_failure: BaseException | None = None
        self._server: LocalLlamaCppServer | None = None
        self._culture_supervisor: _CultureServerSupervisorService | None = None
        self._fleet: Sm64Fleet | None = None
        self._learner: PLearnService | None = None
        self._collector: ReplayCollector | None = None
        self._replay_retention: ReplayRetentionService | None = None
        self._director_cadence: DirectorCadenceMonitor | None = None
        self._hud_measurement: RuntimeHudMeasurementService | None = None
        self._actor_success: ActorSuccessAdmissionService | None = None
        self._hints: S2HintBiasService | None = None
        self._observability: object | None = None
        self._actors: _ActorCollection | None = None
        self._seed_coordinator: _SeedCoordinator | None = None
        self._day_cycle_scheduler: DurableDayCycleScheduler | None = None
        # A native M1 suite may legitimately hold one actor through every fixed
        # seed, while an S1 session may finish its full simulated-time bound.
        # Anything pending beyond both accepted bounds plus ten minutes is a
        # stuck transition, not a normal episode boundary.
        seed_session_wall_bound = (
            config.acceptance.selfplay.seed_session_max_sim_seconds
            / config.device.minimum_speed_x
        )
        evaluation_seed_wall_bound = _native_evaluation_seed_wall_seconds(
            config,
            load_culture_model_spec(_MODEL_CONFIG),
        )
        self._speed_pending_timeout_seconds = max(
            _SPEED_PENDING_MINIMUM_SECONDS,
            seed_session_wall_bound + _SPEED_PENDING_RECOVERY_SECONDS,
            config.acceptance.m1.eval_runs * evaluation_seed_wall_bound
            + _SPEED_PENDING_RECOVERY_SECONDS,
        )

    def _own(self, name: str, callback: Callable[[], object]) -> None:
        self._cleanup.append(_Cleanup(name, callback))

    def _latch_operational_failure(self, error: BaseException) -> None:
        with self._state_lock:
            if self._operational_failure is None:
                self._operational_failure = error

    def start(self) -> "IntegratedRuntime":
        with self._state_lock:
            if self._state != "new":
                raise RuntimeError(f"cannot start runtime from {self._state!r}")
            self._state = "starting"
        try:
            self._start_graph()
            self._failure_bus.raise_if_failed()
        except BaseException as startup_error:
            self._latch_operational_failure(startup_error)
            self.cancellation.cancel()
            try:
                if self._stop_owned():
                    # A process teardown later in the ownership stack may have
                    # released a timed-out worker. Retry every retained owner.
                    self._stop_owned()
            finally:
                for owner, error in self._close_day_cycle_generation(clean=False):
                    startup_error.add_note(
                        f"startup cleanup failed for {owner}: "
                        f"{type(error).__name__}: {error}"
                    )
                with self._state_lock:
                    self._state = "failed"
            raise
        with self._state_lock:
            self._state = "running"
        return self

    def _start_graph(self) -> None:
        if not self.config.boot_record.is_certified:
            raise RuntimeIntegrationError("runtime requires loader-certified boot")
        power_on_monotonic = time.monotonic()
        power_on_utc = datetime.now(timezone.utc)
        session_id = f"{self.config.run_id}-{uuid4().hex}"
        deferred_day_cycle = _DeferredDayCycleBindings()
        scheduler = DurableDayCycleScheduler(
            self.config.day_cycle,
            deferred_day_cycle.jobs,
            deferred_day_cycle,
            state_path=self.config.paths.runtime_root / "day_cycle.sqlite",
            process_session_id=session_id,
            run_opened_at=power_on_utc,
            timezone_name="America/Chicago",
            nightly_local_time="00:00",
            cancellation=self.cancellation,
        )
        self._day_cycle_scheduler = scheduler
        discovery = scheduler.discovery_stall
        if not discovery.armed:
            scheduler.arm_discovery_stall(
                _FIRST_COURSE_MILESTONE,
                origin=scheduler.run_generation_opened_at,
            )
        elif discovery.milestone != _FIRST_COURSE_MILESTONE:
            raise RuntimeIntegrationError(
                "durable discovery tripwire is armed for a foreign milestone"
            )
        session_root = self.config.paths.runtime_root / "sessions" / session_id
        session_root.mkdir(parents=True, exist_ok=False)
        config_sha256 = _configuration_sha256(self.config)
        goal = _standing_goal()
        goal_tokens = _StandingGoalTokenProvider(goal.text)

        ledger = Ledger(self.config.paths.ledger)
        self._own("ledger", ledger.close)
        ledger_counter = _LedgerCounter(ledger, self.counters)
        replay = ReplayStore(self.config.paths.replay)
        replay_retention = ReplayRetentionService(
            replay=replay,
            capacity_bytes=self.config.replay.capacity_bytes,
            cadence_seconds=self.config.replay.retention_interval_seconds,
            on_failure=self._failure_bus.fail,
            cancellation=self.cancellation,
        )
        self._replay_retention = replay_retention
        # Register retention before every replay producer. Reverse-order
        # cleanup therefore drains producers before the final retention owner
        # is stopped, while the synchronous first pass bounds an old catalog
        # before any native process starts collecting again.
        self._own(
            "replay_retention",
            lambda: replay_retention.stop(timeout=120.0),
        )
        replay_retention.start()
        evaluation = EvaluationStore(self.config.paths.evaluation_history)
        evidence_store = RuntimeEvidenceStore(
            self.config.paths.runtime_root / "runtime_evidence.sqlite"
        )
        evidence_store.start_session(
            session_id=session_id,
            run_id=self.config.run_id,
            started_at=power_on_utc,
            config_sha256=config_sha256,
            boot_executable_sha256=self.config.boot_record.executable_sha256,
        )
        self._own("runtime_evidence_store", evidence_store.close)
        archive = FrontierArchive(self.config.paths.runtime_root / "frontier.sqlite")
        self._own("frontier_archive", archive.close)
        ledger.append_config_hash(
            ConfigHashRecord(
                config_id=self.config.run_id,
                config_ref=str(self.config.source_path),
                config_hash=f"sha256:{config_sha256}",
            )
        )
        ledger.append_goal(goal)
        ledger_counter.synchronize()

        culture_spec = load_culture_model_spec(_MODEL_CONFIG)
        server = LocalLlamaCppServer(
            culture_spec,
            artifacts=resolve_local_llama_cpp_artifacts(culture_spec),
            gpu_name=self.config.placement.culture.name_contains,
            gpu_occurrence=self.config.placement.culture.occurrence,
            log_directory=session_root / "culture-server",
            options=LlamaCppLaunchOptions(
                context_size=self.config.culture.context_size,
                parallel_slots=self.config.culture.parallel_slots,
            ),
        )
        self._server = server
        self._own("culture_server", server.stop)
        server.start()
        culture_supervisor = _CultureServerSupervisorService(
            server,
            supervisor=RestartSupervisor(
                "culture-server",
                incident_namespace=f"{session_id}:culture-server",
                ledger=ledger,
                policy=self.config.restart_policy,
                cancellation=self.cancellation,
            ),
            cancellation=self.cancellation,
            failure_bus=self._failure_bus,
            ledger_counter=ledger_counter,
        )
        self._culture_supervisor = culture_supervisor
        self._own("culture_server_supervisor", culture_supervisor.stop)
        culture_supervisor.start()
        # Every live Culture consumer except the Director shares this bounded
        # client.  Keeping their total below llama.cpp's slot count makes the
        # declarative Director reservation real instead of merely validating
        # that enough slots were requested from the server.
        culture_lanes = _CultureClientLanes(
            shared=CultureClient(
                culture_spec,
                max_in_flight_requests=(
                    self.config.culture.max_non_director_in_flight_requests
                ),
            ),
            control=CultureClient(culture_spec),
        )
        culture_client = culture_lanes.shared
        director_client = culture_lanes.control
        terminal_verifier = Sm64BootTerminalVerifier(culture_client)
        boot = BootRecordReplayer(
            self.config.boot_record,
            terminal_verifier,
            pacing_speed_x=self.config.device.initial_speed_x,
        )

        fleet = Sm64Fleet(
            session_root / "devices",
            repo_root=Path(__file__).resolve().parents[3],
            instances=self.config.device.instances,
            speed_x=self.config.device.initial_speed_x,
        )
        self._fleet = fleet
        self._own("sm64_fleet", fleet.close)
        fleet.start()
        with ThreadPoolExecutor(
            max_workers=len(fleet.devices),
            thread_name_prefix="certified-sm64-boot",
        ) as executor:
            results = tuple(
                executor.map(
                    lambda device: boot.replay(
                        device,
                        cancellation=self.cancellation,
                    ),
                    fleet.devices,
                )
            )
        if len(results) != self.config.device.instances:
            raise RuntimeIntegrationError("certified boot did not cover every device")
        seed_count = min(_SEED_INSTANCE_COUNT, max(1, len(fleet.devices) - 1))
        actor_devices = fleet.devices[:-seed_count]
        seed_devices = fleet.devices[-seed_count:]
        lineage_scope = RuntimeSeedLineageScope(archive)
        anchors = RuntimeAnchorCoordinator(
            archive,
            ledger,
            culture_client,
            self.config.paths.runtime_root / "anchors",
            lineage_scope=lineage_scope,
        )
        anchors.reconcile()
        _reconcile_current_generation_anchor_verdicts(
            anchors,
            archive,
            ledger,
            replay,
            run_generation_id=scheduler.run_generation_id,
            evidence_root=self.config.paths.runtime_root / "scene-gate-evidence",
        )
        _reconcile_discovery_clock_authority(
            ledger,
            scheduler,
            evidence_root=self.config.paths.runtime_root / "scene-gate-evidence",
        )
        ledger_counter.synchronize()
        starts = RuntimeSeedStartController(
            boot,
            anchors,
            cancellation=self.cancellation,
        )

        learning_device = select_cuda_device_by_name(
            self.config.placement.learning.name_contains,
            occurrence=self.config.placement.learning.occurrence,
        )
        acting_placement = self.config.placement.acting
        if acting_placement is None:
            acting_device = learning_device
            acting_dtype = torch.bfloat16
        else:
            acting_device = select_cuda_device_by_name(
                acting_placement.name_contains,
                occurrence=acting_placement.occurrence,
            )
            acting_dtype = getattr(torch, acting_placement.dtype)
        world_config = load_world_model_config(_MODEL_CONFIG)
        actor_config = load_actor_config(_MODEL_CONFIG)
        day_cycle_root = self.config.paths.runtime_root / "day-cycle"
        rm_label_store = DurableRMLabelStore(day_cycle_root / "rm_labels.sqlite")
        self._own("durable_rm_label_store", rm_label_store.close)
        registry = RewardRegistry()
        intrinsic = LearnableDisagreementIntrinsic(
            registry,
            device=learning_device,
            act_embedding_dim=world_config.act_embedding_dim,
            semantic_target_dim=world_config.dino_target_dim,
        )
        world_model = WorldModel(world_config, registry)
        world_trainer = WorldModelTrainer(
            world_model,
            registry,
            device=learning_device,
        )
        training_actor = build_actor(actor_config).to(
            device=learning_device,
            dtype=torch.float32,
        )
        training_critic = build_critic(actor_config).to(
            device=learning_device,
            dtype=torch.float32,
        )
        imagination = build_imagination_trainer(
            actor_config,
            training_actor,
            training_critic,
        )

        inference_world = _copy_inference_world_model(
            world_trainer.model,
            registry,
            device=acting_device,
            dtype=acting_dtype,
        )
        inference_actor = copy.deepcopy(training_actor).to(
            device=acting_device,
            dtype=acting_dtype,
        )
        pipeline = PActPipeline(
            build_act_encoder(device=acting_device, config_path=_MODEL_CONFIG),
            inference_actor,
            WorldModelActStepper(inference_world),
            device=acting_device,
            audio_encoder=build_audio_encoder(
                device=acting_device,
                config_path=_MODEL_CONFIG,
            ),
        )
        pact = PActService(
            pipeline,
            batch_window_ms=actor_config.pact_batch_window_ms,
            max_batch_size=actor_config.pact_max_batch_size,
        )
        self._own("p_act", lambda: pact.close(wait=True))
        pact.start()

        stamping_placement = self.config.placement.stamping
        if stamping_placement is None:
            stamping_device = acting_device
        else:
            stamping_device = select_cuda_device_by_name(
                stamping_placement.name_contains,
                occurrence=stamping_placement.occurrence,
            )
        semantic = SemanticEncoder(
            device=stamping_device,
            config_path=_MODEL_CONFIG,
        )
        # Small microbatches keep individual stamping kernels short enough that
        # P-ACT requests on the shared acting GPU never queue behind them for
        # more than a few milliseconds; stream priority cannot preempt a kernel
        # already running. Collection runs ~50 obs/s, so 32-frame batches keep
        # >20x throughput headroom.
        async_semantic = AsyncSemanticStamper(
            semantic,
            device=stamping_device,
            max_batch_frames=32,
        )
        feature_stamper = ReplayFeatureStamper(
            replay,
            async_semantic,
            close_encoder=True,
        )
        self._own("semantic_stamper", feature_stamper.close)

        def stamped(info: object) -> None:
            steps = getattr(info, "step_count", None)
            if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
                raise RuntimeIntegrationError("stamped replay callback lacks steps")
            self.counters.increment("replay_steps", steps)

        collector = ReplayCollector(
            replay,
            feature_stamper,
            on_stamped=stamped,
        )
        self._collector = collector
        self._own("replay_collector", lambda: collector.stop(timeout_seconds=120.0))

        frame_hub = _LatestFrameHub()
        for result in results:
            frame_hub.update(result.terminal_observation)
        director = ContinuousDirector(
            director_client,
            frame_hub.latest,
            frame_owner_id=_DIRECTOR_OWNER,
            initial_goal_text=goal.text,
            revision_interval_seconds=1.0,
        )
        self._own("continuous_director", lambda: director.stop(timeout_seconds=5.0))
        director_cadence = DirectorCadenceMonitor(director)
        self._director_cadence = director_cadence
        director.start()
        director_control = _DirectorControl(
            director,
            director_cadence,
            family_pause_seconds=(
                self.config.acceptance.tripwires.audit_drift_pause_seconds
            ),
        )

        loader = ReplaySequenceLoader(replay, world_config)

        def context_provider(loaded: object) -> PLearnBatchContext:
            batch = loaded.batch
            windows = loaded.windows
            batch_size, length = batch.shape
            modulation = director.latest()
            salience = modulation.intrinsic_salience
            return PLearnBatchContext(
                goals=goal_tokens.tensor(director).repeat(batch_size, 1),
                salience=torch.full(
                    (batch_size, length),
                    float(salience),
                    dtype=torch.float32,
                ),
                novelty_scopes=tuple(
                    NoveltyBudgetScope(
                        window.shard.episode_meta.episode_id,
                        "sm64.castle_grounds",
                    )
                    for window in windows
                ),
            )

        def publish(snapshot: InferenceWeightSnapshot) -> None:
            pipeline.synchronize_weights(
                world_model=snapshot.world_model,
                actor=snapshot.actor,
            )

        def record_intrinsic_evidence(
            evidence: PLearnIntrinsicEvidence,
        ) -> None:
            references = tuple(
                IntrinsicReplayReference(
                    shard_id=window.shard.shard_id,
                    generation_id=window.shard.generation_id,
                    manifest_sha256=window.shard.manifest_sha256,
                    start=window.start,
                    stop=window.stop,
                )
                for window in evidence.windows
            )
            identity = {
                "channels": evidence.reward.channels,
                "references": [
                    {
                        "generation_id": reference.generation_id,
                        "manifest_sha256": reference.manifest_sha256,
                        "shard_id": reference.shard_id,
                        "start": reference.start,
                        "stop": reference.stop,
                    }
                    for reference in references
                ],
                "reward_step": evidence.reward_step,
                "session_id": session_id,
                "update_count": evidence.update_count,
                "version": 1,
            }
            digest = hashlib.sha256(_canonical_bytes(identity)).hexdigest()
            rm_label_store.record_intrinsic(
                f"intrinsic:{session_id}:{digest}",
                evidence.reward,
                registry=registry,
                replay=replay,
                references=references,
            )

        learner_telemetry = BufferedLearnerTelemetrySink()

        def record_learner_update(metrics: PLearnMetrics) -> None:
            self.counters.increment("learner_updates")
            learner_telemetry.publish(metrics)

        learner = PLearnService(
            loader,
            world_trainer,
            imagination,
            intrinsic,
            registry,
            context_provider,
            device=learning_device,
            publication_callback=publish,
            intrinsic_evidence_callback=record_intrinsic_evidence,
            publication_interval_updates=100,
            update_callback=record_learner_update,
        )
        self._learner = learner
        self._own("p_learn", lambda: learner.stop(timeout=180.0))
        learner.start()

        def submit_verified_success(
            batch: VerifiedSelfImitationBatch,
        ) -> SelfImitationDelivery:
            return _deliver_verified_self_imitation(
                learner,
                batch,
                timeout_seconds=120.0,
            )

        actor_success = ActorSuccessAdmissionService(
            ledger,
            archive,
            replay,
            # Acknowledgements apply only to this learner generation.  Fresh
            # random weights receive a fresh outbox and rediscover every
            # durable success from the shared ledger/replay authority.
            state_path=session_root / "self_imitation_admissions.sqlite",
            publish=submit_verified_success,
            consumer_ready=lambda: learner.state is PLearnState.RUNNING,
            device=learning_device,
        )
        self._actor_success = actor_success

        def stop_actor_success() -> None:
            # Do not close the durable outbox underneath a timed-out worker;
            # close() retains it for retry until the thread is reaped, but
            # closes a joined terminal worker before surfacing its evidence.
            actor_success.close(timeout_seconds=180.0)

        self._own("actor_success", stop_actor_success)
        actor_success.start()

        s3 = LiveS3CurriculumCoordinator(
            archive,
            lineage_scope,
            ledger,
            VLMClipJudge(culture_client, ledger=ledger),
        )

        environment_goals = {
            f"actor-env-{device.instance_id:02d}": goal for device in actor_devices
        }
        hints = S2HintBiasService(
            culture_client,
            environment_goals,
            max_concurrent_decisions=(self.config.culture.s2_max_concurrent_decisions),
        )
        self._hints = hints
        self._own("s2_hint_bias", lambda: hints.stop(timeout_seconds=60.0))
        hints.start()
        hint_mixer = HintBiasMixer(self.config.selfplay.hint_bias_epsilon)
        actors = _ActorCollection(
            devices=actor_devices,
            pipeline=pipeline,
            pact=pact,
            collector=collector,
            archive=archive,
            lineage_scope=lineage_scope,
            starts=starts,
            hints=hints,
            hint_mixer=hint_mixer,
            director=director,
            frame_hub=frame_hub,
            counters=self.counters,
            failure_bus=self._failure_bus,
            cancellation=self.cancellation,
            ledger=ledger,
            restart_policy=self.config.restart_policy,
            session_id=session_id,
            run_id=self.config.run_id,
            config_hash=config_sha256,
            speed_x=self.config.device.initial_speed_x,
            goal_id=goal.goal_id,
            goal=goal,
            goal_tokens=goal_tokens,
        )
        self._actors = actors
        self._own("actor_collection", actors.stop)

        seed_coordinator = _SeedCoordinator(
            devices=seed_devices,
            pipeline=pipeline,
            collector=collector,
            starts=starts,
            lineage_scope=lineage_scope,
            archive=archive,
            evidence=_SeedEvidenceCollector(session_root / "seed-evidence"),
            scene_evidence_root=(
                self.config.paths.runtime_root / "scene-gate-evidence"
            ),
            ledger=ledger,
            client=culture_client,
            director=director,
            goal_tokens=goal_tokens,
            frame_hub=frame_hub,
            counters=self.counters,
            cancellation=self.cancellation,
            goal=goal,
            run_id=self.config.run_id,
            config_hash=config_sha256,
            speed_x=self.config.device.initial_speed_x,
            max_simulated_ms=(
                self.config.acceptance.selfplay.seed_session_max_sim_seconds * 1000
            ),
            restart_policy=self.config.restart_policy,
            session_id=session_id,
            failure_bus=self._failure_bus,
            s3=s3,
        )
        self._seed_coordinator = seed_coordinator
        self._own("s1_seed_coordinator", seed_coordinator.stop)

        # The observability implementation is imported here so factory import
        # remains side-effect free and hardware-free tests do not load reports.
        from .runtime_observability import RuntimeObservabilityService

        observability = RuntimeObservabilityService(
            session_id=session_id,
            counters=self.counters,
            fleet=fleet,
            evidence_store=evidence_store,
            ledger=ledger,
            evaluation_store=evaluation,
            thresholds=self.config.acceptance.m0_5,
            evidence_root=session_root / "runtime-evidence",
            dashboard_path=self.config.paths.dashboard,
            receipt_path=session_root / "m0_5_receipt.json",
            elapsed_seconds=lambda: time.monotonic() - power_on_monotonic,
            pact_latency_p99_ms=actors.latency_p99_ms,
            actor_entropy=lambda: learner.entropy,
            actor_speed_transitions=actors.speed_transition_snapshot,
            seed_speed_transitions=seed_coordinator.speed_transition_snapshot,
            ledger_event_sync=ledger_counter.synchronize,
            cadence_seconds=_EVIDENCE_INTERVAL_SECONDS,
        )
        self._observability = observability

        outcome_scanner = DurableOutcomeScanner(ledger, archive, replay)
        evaluation_goal = _native_star_evaluation_goal()
        evaluation_bounds = NativeSm64EvaluationBounds.from_m1_thresholds(
            self.config.acceptance.m1,
            max_wall_seconds=_native_evaluation_seed_wall_seconds(
                self.config,
                culture_spec,
            ),
            action_timeout_seconds=_NATIVE_EVALUATION_ACTION_TIMEOUT_SECONDS,
            clip_max_frames=64,
        )
        evaluation_judge = culture_lanes.evaluation_judge()
        cycle_jobs_holder: dict[str, ProductionDayCycleJobs] = {}
        native_evaluator = NativeSm64FrozenPolicyEvaluator(
            boot=boot,
            device_lease=actors.lease_evaluation_device,
            snapshot_provider=LivePActSnapshotProvider(
                pipeline,
                lambda: learner.update_count,
                gpu_name=self.config.placement.learning.name_contains,
                gpu_occurrence=self.config.placement.learning.occurrence,
                max_batch_size=1,
            ),
            observation_tracker=NativeSm64ObservationTrackerFactory(
                semantic,
                lambda: cycle_jobs_holder["jobs"].place_graph,
            ),
            goals=(
                NativeSm64EvaluationGoal(
                    family="star",
                    goal=evaluation_goal,
                    goal_token=_director_compatible_goal_token(evaluation_goal.text),
                    judge=evaluation_judge,
                ),
            ),
            bounds=evaluation_bounds,
            store=evaluation,
            config_hash=config_sha256,
            unresolved_critical_alarms=LedgerCriticalAlarmCounter(ledger),
            suite_migration_compatibility=_native_evaluation_suite_compatibility(
                self.config,
                culture_lanes.control,
            ),
            cancellation=self.cancellation,
        )
        cycle_jobs = ProductionDayCycleJobs(
            root=day_cycle_root,
            ledger=ledger,
            archive=archive,
            goal_embeddings=FrozenGoalEmbeddingProvider(),
            verdict_durations=ReplayVerdictDurationProvider(replay),
            place_courses=Sm64KnownCourseResolver(),
            auditor=DurableEvidenceAuditor(
                outcome_scanner,
                VLMReplayOutcomeRejudge(culture_client, ledger, replay),
            ),
            rm_labels=DurableRMLabelRefresher(
                outcome_scanner,
                rm_label_store,
            ),
            curriculum=s3.updater(),
            evaluator=native_evaluator,
            dashboard_callback=observability.render_dashboard_now,
            ledger_event_sync=ledger_counter.synchronize,
        )
        cycle_jobs_holder["jobs"] = cycle_jobs
        self._own("production_day_cycle_jobs", cycle_jobs.close)
        deferred_day_cycle.bind(cycle_jobs.bindings(), director_control)
        actors.bind_run_generation(scheduler.run_generation_id)
        seed_coordinator.bind_run_generation(scheduler.run_generation_id)
        day_cycle = _DayCycleService(
            scheduler,
            cancellation=self.cancellation,
            failure_bus=self._failure_bus,
        )
        self._own("durable_day_cycle", day_cycle.stop)
        actors.start()
        _await_first_director_publication(
            director_cadence,
            self.cancellation,
        )
        day_cycle.start()

        telemetry = RollingTripwireTelemetry(
            ledger=ledger,
            archive=archive,
            learner_metrics=lambda: learner.metrics,
            discovery=lambda: scheduler.discovery_stall,
            act_latency_p99_ms=actors.latency_p99_ms,
            intrinsic_reward_channel=intrinsic.channel,
            initial_stall_region=goal.context.place_node,
            run_started_at=power_on_utc,
        )
        learner_telemetry.bind(telemetry)
        discovery_diagnostic = DiscoveryStallDiagnosticAction(
            ledger=ledger,
            evidence_root=(self.config.paths.runtime_root / "discovery-stall-evidence"),
            runtime_health=lambda: snapshot_discovery_runtime_health(
                s1_workers=seed_coordinator.workers(),
                actor_workers=actors.workers(),
                s1_devices=seed_devices,
                actor_devices=actor_devices,
                s1_recent_errors=seed_coordinator.errors(),
            ),
            s2_health=hints.snapshot,
            telemetry=telemetry.snapshot,
            discovery_clock=lambda: scheduler.discovery_stall,
        )

        def snapshot_tripwire(decision: TripwireDecision) -> None:
            alarm = decision.alarm
            if alarm is None:
                raise RuntimeIntegrationError(
                    "evidence snapshot requires an audited tripwire decision"
                )
            event_id = f"audit:tripwire-snapshot:{alarm.alarm_id}"
            if ledger.get(event_id) is not None:
                return
            payload = _canonical_bytes(
                {
                    "action": decision.action.value,
                    "alarm": alarm.model_dump(mode="json"),
                    "schema_version": 1,
                    "subject": decision.subject,
                    "tripwire": decision.tripwire.value,
                }
            )
            path, digest = _write_new_content_addressed(
                self.config.paths.runtime_root / "tripwire-evidence",
                payload=payload,
                suffix=".json",
            )
            ledger.append_audit(
                AuditRecord(
                    audit_id=f"tripwire_snapshot_{digest}",
                    subject_id=alarm.alarm_id,
                    auditor="autodidact.tripwire_controller.v1",
                    finding=(
                        f"Captured immutable evidence before executing "
                        f"{decision.action.value} for {decision.subject}."
                    ),
                    evidence=(
                        EvidenceRef(
                            uri=path.as_uri(),
                            sha256=f"sha256:{digest}",
                            note="Exact staged tripwire alarm and action",
                        ),
                    ),
                ),
                event_id=event_id,
            )

        def tripwire_action(decision: TripwireDecision) -> None:
            if decision.action is TripwireAction.REDUCE_EMULATOR_SPEED:
                if decision.new_speed_x is None:
                    raise RuntimeIntegrationError("latency action lacks speed")
                actors.request_speed(decision.new_speed_x)
                seed_coordinator.request_speed(decision.new_speed_x)
            elif decision.action is TripwireAction.SUSPEND_CHECKER_CHANNEL:
                matches = tuple(
                    channel
                    for channel in registry.registrations()
                    if isinstance(channel.source, CheckerSource)
                    and channel.source.checker_id == decision.subject
                )
                if len(matches) != 1:
                    raise RuntimeIntegrationError(
                        "judge-drift subject does not resolve one reward channel"
                    )
                registry.suspend(matches[0])
            elif decision.action is TripwireAction.PAUSE_GOAL_FAMILY:
                director_control.pause_goal_family(decision.subject)
            elif decision.action is TripwireAction.PAUSE_REWARD_AND_SNAPSHOT:
                snapshot_tripwire(decision)
                registry.suspend(decision.subject)
            elif decision.action is TripwireAction.TRIGGER_SEED_SESSIONS:
                seed_coordinator.trigger(decision.subject)
            elif decision.action is TripwireAction.HALT_TRAINING:
                snapshot_tripwire(decision)
                learner.halt_training(timeout=180.0)
            elif decision.action is TripwireAction.NOTIFY_DISCOVERY_STALL:
                discovery_diagnostic(decision)

        scene_gate = _SceneGateService(
            client=culture_client,
            actors=actors,
            semantic=semantic,
            anchors=anchors,
            archive=archive,
            ledger=ledger,
            goal=goal,
            scheduler=scheduler,
            evidence_root=self.config.paths.runtime_root / "scene-gate-evidence",
            ledger_counter=ledger_counter,
            cancellation=self.cancellation,
            failure_bus=self._failure_bus,
        )
        self._own("agent_anchor_coordinator", scene_gate.stop)
        seed_coordinator.set_scene_observer(scene_gate.consider_seed_session)
        scene_gate.start()

        hud_measurement = RuntimeHudMeasurementService(
            archive,
            ledger,
            output_root=self.config.paths.runtime_root / "wp04-hud-fixtures",
            eligible=_is_first_course_anchor,
            client=culture_client,
            boot_replayer=boot,
            speed_x=self.config.device.initial_speed_x,
            runtime_cancelled=lambda: self.cancellation.cancelled,
            ledger_event_sync=ledger_counter.synchronize,
        )
        self._hud_measurement = hud_measurement
        self._own(
            "wp04_live_measurement",
            lambda: hud_measurement.stop(timeout_seconds=180.0),
        )
        hud_measurement.start()
        seed_coordinator.start()

        self._own("runtime_observability", observability.stop)
        observability.start()

        # Protective actions may synchronously stop the Director, change every
        # actor/S1 speed boundary, halt P-LEARN, or inspect live S1 health.
        # Constructing a controller can replay a pending durable transition,
        # so even construction belongs after every action target is running.
        tripwire_lifetime = DurableTripwireLifetime(
            self.config.paths.runtime_root / "tripwire-lifetimes.sqlite",
            proposed_incident_namespace=f"{session_id}:tripwires:v1",
        )
        tripwire_store: SQLiteTripwireStateStore | None = None
        try:
            tripwire_store = SQLiteTripwireStateStore(
                tripwire_lifetime.state_store_path
            )
            controller = TripwireController(
                state=TripwireState(
                    active_keys=frozenset(),
                    occurrences=(),
                    latency_breaches=0,
                    speed_x=self.config.device.initial_speed_x,
                ),
                thresholds=self.config.acceptance.tripwires,
                speed_policy=self.config.speed_policy,
                incident_namespace=tripwire_lifetime.incident_namespace,
                state_store=tripwire_store,
                ledger=ledger,
                action_sink=tripwire_action,
            )
        except BaseException:
            if tripwire_store is not None:
                tripwire_store.close()
            tripwire_lifetime.close()
            raise
        tripwires = _TripwireService(
            controller=controller,
            state_store=tripwire_store,
            lifetime=tripwire_lifetime,
            telemetry=telemetry,
            cancellation=self.cancellation,
            failure_bus=self._failure_bus,
            ledger_counter=ledger_counter,
        )
        # Own it last so reverse-order teardown stops protection before its
        # action targets.
        self._own("tripwires", tripwires.stop)
        tripwires.start()

    def wait(self) -> None:
        with self._state_lock:
            if self._state != "running":
                raise RuntimeError(f"cannot wait for runtime from {self._state!r}")
        while not self.cancellation.wait(0.25):
            self.raise_if_failed()
        self.raise_if_failed(allow_cancelled=True)

    def accept_keyboard_interrupt(self) -> None:
        """Accept manual soak termination only after durable M0.5 evidence."""

        try:
            self._accept_keyboard_interrupt()
        except BaseException as error:
            self._latch_operational_failure(error)
            raise

    def _accept_keyboard_interrupt(self) -> None:
        """Validate the durable M0.5 receipt before accepting an interrupt."""

        self.raise_if_failed()
        observability = self._observability
        if observability is None:
            raise RuntimeIntegrationError("M0.5 observability is unavailable")
        evidence = getattr(observability, "last_m0_5", None)
        receipt_digest = getattr(observability, "receipt_digest", None)
        receipt_path = getattr(observability, "receipt_path", None)
        if evidence is None or not evidence.accepted:
            reasons = () if evidence is None else evidence.reasons
            raise RuntimeIntegrationError(
                "refusing an early soak interrupt before M0.5 acceptance: "
                + "; ".join(reasons or ("no durable evaluation is available",))
            )
        if (
            not isinstance(receipt_digest, str)
            or not receipt_digest
            or not isinstance(receipt_path, Path)
            or not receipt_path.is_file()
        ):
            raise RuntimeIntegrationError(
                "M0.5 was evaluated but its durable receipt is unavailable"
            )
        actual_digest = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        if actual_digest != receipt_digest:
            raise RuntimeIntegrationError("M0.5 receipt digest mismatch")

    def raise_if_failed(self, *, allow_cancelled: bool = False) -> None:
        """Fail closed when any owned background component has terminated."""

        try:
            self._raise_if_failed(allow_cancelled=allow_cancelled)
        except BaseException as error:
            self._latch_operational_failure(error)
            raise

    def _raise_if_failed(self, *, allow_cancelled: bool = False) -> None:
        """Run health checks without losing their first terminal exception."""

        with self._state_lock:
            state = self._state
        if state == "failed":
            raise RuntimeIntegrationError("runtime is in the failed state")
        if state not in {"running", "stopping", "stopped"}:
            raise RuntimeError(f"runtime health is unavailable from {state!r}")
        self._failure_bus.raise_if_failed()
        # Fleet teardown is the terminal boundary after accepted cancellation:
        # there will be no replacement actor episode, so an otherwise healthy
        # pending target/restore is intentionally abandoned with the device.
        shutdown_cancelled = allow_cancelled and self.cancellation.cancelled
        if self._hud_measurement is not None:
            self._hud_measurement.raise_if_failed()
        for role, source, expected_devices in (
            (
                "actor",
                self._actors,
                0 if self._actors is None else len(self._actors.devices),
            ),
            (
                "seed",
                self._seed_coordinator,
                0
                if self._seed_coordinator is None
                else len(self._seed_coordinator.devices),
            ),
        ):
            if source is None:
                continue
            snapshot = source.speed_transition_snapshot()
            if type(snapshot) is not SpeedTransitionSnapshot:
                raise RuntimeIntegrationError(
                    f"{role} speed transition provider returned a foreign snapshot"
                )
            if snapshot.device_count != expected_devices:
                raise RuntimeIntegrationError(
                    f"{role} speed transition device partition changed"
                )
            if snapshot.failures:
                raise RuntimeIntegrationError(
                    f"{role} speed transition failures={snapshot.failures}"
                )
            if (
                not shutdown_cancelled
                and snapshot.pending_age_seconds is not None
                and snapshot.pending_age_seconds > self._speed_pending_timeout_seconds
            ):
                raise RuntimeIntegrationError(
                    f"{role} speed transition remained pending for "
                    f"{snapshot.pending_age_seconds:.3f}s"
                )
        observability = self._observability
        if observability is not None:
            failure = getattr(observability, "terminal_failure", None)
            if failure is not None:
                raise RuntimeIntegrationError(failure) from failure
        learner = self._learner
        if learner is not None:
            learner.raise_if_failed()
        collector = self._collector
        if collector is not None and collector.last_fatal_error is not None:
            raise RuntimeIntegrationError(collector.last_fatal_error)
        replay_retention = self._replay_retention
        if replay_retention is not None:
            replay_retention.raise_if_failed()
        actor_success = self._actor_success
        if actor_success is not None and actor_success.last_fatal_error is not None:
            raise RuntimeIntegrationError(actor_success.last_fatal_error)
        hints = self._hints
        if hints is not None:
            hints.raise_if_failed()
        director_cadence = self._director_cadence
        if director_cadence is not None:
            director_cadence.raise_if_failed()
        fleet = self._fleet
        if fleet is not None and state == "running" and not fleet.active:
            raise RuntimeIntegrationError("owned SM64 fleet is not active")
        culture_supervisor = self._culture_supervisor
        if (
            culture_supervisor is not None
            and state == "running"
            and not culture_supervisor.active
        ):
            raise RuntimeIntegrationError("Culture process supervisor is not active")
        if self.cancellation.cancelled and not allow_cancelled and state == "running":
            raise RuntimeIntegrationError(
                "runtime cancellation was raised unexpectedly"
            )

    def stop(self) -> None:
        self.cancellation.cancel()
        with self._state_lock:
            if self._state == "stopped":
                return
            if self._state == "new":
                self._state = "stopped"
                return
            self._state = "stopping"
        # Culture remains available until every client and native evaluator has
        # returned its device at a verifier-approved boot terminal. All culture
        # requests are wall-clock bounded; reverse ownership then stops the
        # server after those consumers have joined.
        errors = self._stop_owned()
        if errors:
            errors = self._stop_owned()
        with self._state_lock:
            operational_failure = self._operational_failure
        clean = (
            not errors
            and operational_failure is None
            and self._failure_bus.failure is None
        )
        errors = errors + self._close_day_cycle_generation(clean=clean)
        with self._state_lock:
            self._state = "stopped" if not errors else "failed"
        if errors:
            raise RuntimeShutdownError(errors)

    def _close_day_cycle_generation(
        self,
        *,
        clean: bool,
    ) -> tuple[tuple[str, BaseException], ...]:
        scheduler = self._day_cycle_scheduler
        if scheduler is None:
            return ()
        # Every remaining owner may still call into the scheduler (the scene
        # gate marks discovery, while tripwires and observability read it).
        # Keep both the SQLite lease and generation live until reverse-order
        # cleanup has actually reaped every consumer; a later stop() retries
        # the retained callbacks before reaching this boundary again.
        if self._cleanup:
            return ()
        errors: list[tuple[str, BaseException]] = []
        if clean:
            try:
                scheduler.finish_run_generation()
            except BaseException as error:
                errors.append(("day_cycle_run_generation", error))
                # The active generation is still authoritative. Keep its DB
                # lease and scheduler pointer so a later stop() can retry the
                # durable close instead of falsely reporting a clean teardown.
                return tuple(errors)
        first_close_error: BaseException | None = None
        for attempt in range(2):
            try:
                scheduler.close()
            except BaseException as error:
                if attempt == 0:
                    first_close_error = error
                    continue
                if first_close_error is not None:
                    error.add_note(
                        "first durable day-cycle close attempt failed with "
                        f"{type(first_close_error).__name__}: {first_close_error}"
                    )
                errors.append(("durable_day_cycle_store", error))
            else:
                self._day_cycle_scheduler = None
                break
        return tuple(errors)

    def _stop_owned(self) -> tuple[tuple[str, BaseException], ...]:
        errors: list[tuple[str, BaseException]] = []
        failed: list[_Cleanup] = []
        while self._cleanup:
            cleanup = self._cleanup.pop()
            try:
                cleanup.callback()
            except BaseException as error:
                errors.append((cleanup.name, error))
                failed.append(cleanup)
        # Preserve failures in declaration order. A caller may retry them after
        # process-level teardown has unblocked an otherwise stuck owner.
        self._cleanup.extend(reversed(failed))
        return tuple(errors)


def create_runtime(
    config: RuntimeConfig,
    cancellation: CancellationToken,
    counters: RuntimeCounters,
) -> IntegratedRuntime:
    """Return the concrete side-effect-free runtime handle used by run and smoke."""

    return IntegratedRuntime(config, cancellation, counters)


__all__ = [
    "IntegratedRuntime",
    "RuntimeIntegrationError",
    "RuntimeShutdownError",
    "create_runtime",
]
