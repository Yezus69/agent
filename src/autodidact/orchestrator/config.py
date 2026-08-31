"""Strict, versioned configuration for the WP-12 control plane."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from ._yaml import ControlYamlError, load_control_yaml
from .boot import LoadedBootRecord, load_boot_record
from .day_cycle import DayCycleSchedule
from .supervision import RestartPolicy
from .tripwires import (
    LatencySpeedPolicy,
    TripwireThresholds,
)

RUNTIME_CONFIG_SCHEMA_VERSION = 1
_FACTORY_REFERENCE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*\Z")

NonBlank = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]

CULTURE_NON_S2_RESERVED_SLOTS = 3
CULTURE_MIN_CONTEXT_TOKENS_PER_SLOT = 8_192


class RuntimeConfigurationError(RuntimeError):
    """A runtime document or one of its referenced configs is invalid."""


class _ClosedModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
    )


class RuntimePathSpec(_ClosedModel):
    runtime_root: NonBlank
    ledger: NonBlank
    replay: NonBlank
    evaluation_history: NonBlank
    dashboard: NonBlank


class DeviceRuntimeSpec(_ClosedModel):
    instances: Annotated[int, Field(strict=True, ge=1, le=12)]
    initial_speed_x: PositiveFloat
    minimum_speed_x: PositiveFloat
    latency_reduction_factor: Annotated[
        float,
        Field(gt=0.0, lt=1.0, allow_inf_nan=False),
    ]

    @model_validator(mode="after")
    def speed_floor_is_reachable(self) -> "DeviceRuntimeSpec":
        if self.minimum_speed_x > self.initial_speed_x:
            raise ValueError("minimum_speed_x cannot exceed initial_speed_x")
        return self


class GpuSelection(_ClosedModel):
    name_contains: NonBlank
    occurrence: NonNegativeInt


class ActingPlacement(_ClosedModel):
    name_contains: NonBlank
    occurrence: NonNegativeInt
    dtype: Literal["bfloat16", "float16"] = "bfloat16"


class PlacementSpec(_ClosedModel):
    learning: GpuSelection
    culture: GpuSelection
    acting: ActingPlacement | None = None
    stamping: ActingPlacement | None = None


class SupervisionSpec(_ClosedModel):
    alarm_after_failures: Literal[3]
    initial_backoff_seconds: PositiveFloat
    max_backoff_seconds: PositiveFloat

    @model_validator(mode="after")
    def backoff_is_ordered(self) -> "SupervisionSpec":
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError("max backoff cannot be below initial backoff")
        return self


class DayCycleSpec(_ClosedModel):
    hourly_interval_seconds: PositiveFloat
    nightly_interval_seconds: PositiveFloat
    retry_interval_seconds: PositiveFloat

    @model_validator(mode="after")
    def cadence_is_ordered(self) -> "DayCycleSpec":
        if self.nightly_interval_seconds < self.hourly_interval_seconds:
            raise ValueError("nightly interval cannot be shorter than hourly")
        if self.retry_interval_seconds >= self.hourly_interval_seconds:
            raise ValueError("day-cycle retry interval must be shorter than hourly")
        return self


class ReplayRuntimeSpec(_ClosedModel):
    capacity_bytes: PositiveInt
    retention_interval_seconds: PositiveFloat


class SelfplayRuntimeSpec(_ClosedModel):
    hint_bias_epsilon: Annotated[
        float,
        Field(gt=0.0, le=1.0, allow_inf_nan=False),
    ] = 0.10


class CultureRuntimeSpec(_ClosedModel):
    """Bounded capacity for the one shared local Culture server.

    Server slots cover the continuously running Director, the two S1 Seed
    Players, and bounded S2 work.  Decode admission is a separate measured
    hardware limit: all non-Director roles share one cap so the Director keeps
    enough compute to satisfy its wall-clock cadence even when an idle context
    slot remains.  llama.cpp divides ``context_size`` across its parallel
    slots, so the per-slot floor is validated here as part of the same
    capacity contract.
    """

    context_size: PositiveInt
    parallel_slots: PositiveInt
    s2_max_concurrent_decisions: PositiveInt
    max_non_director_in_flight_requests: PositiveInt

    @model_validator(mode="after")
    def director_and_seed_capacity_is_reserved(self) -> "CultureRuntimeSpec":
        required_slots = (
            CULTURE_NON_S2_RESERVED_SLOTS + self.s2_max_concurrent_decisions
        )
        if self.parallel_slots < required_slots:
            raise ValueError(
                "parallel_slots must reserve one Director slot, two S1 slots, "
                "and s2_max_concurrent_decisions"
            )
        if self.max_non_director_in_flight_requests >= self.parallel_slots:
            raise ValueError(
                "max_non_director_in_flight_requests must leave at least one "
                "server slot for the Director"
            )
        if self.s2_max_concurrent_decisions > self.max_non_director_in_flight_requests:
            raise ValueError(
                "s2_max_concurrent_decisions cannot exceed the shared "
                "non-Director request capacity"
            )
        if self.context_size % self.parallel_slots != 0:
            raise ValueError("context_size must divide evenly across parallel_slots")
        tokens_per_slot = self.context_size // self.parallel_slots
        if tokens_per_slot < CULTURE_MIN_CONTEXT_TOKENS_PER_SLOT:
            raise ValueError(
                "Culture context must provide at least "
                f"{CULTURE_MIN_CONTEXT_TOKENS_PER_SLOT} tokens per slot"
            )
        return self


class _RuntimeDocument(_ClosedModel):
    schema_version: Literal[RUNTIME_CONFIG_SCHEMA_VERSION]
    run_id: NonBlank
    game: Literal["sm64"]
    runtime_factory: str | None
    acceptance_config: NonBlank
    boot_record: NonBlank
    paths: RuntimePathSpec
    device: DeviceRuntimeSpec
    placement: PlacementSpec
    supervision: SupervisionSpec
    day_cycle: DayCycleSpec
    replay: ReplayRuntimeSpec
    selfplay: SelfplayRuntimeSpec = SelfplayRuntimeSpec()
    culture: CultureRuntimeSpec

    @field_validator("runtime_factory")
    @classmethod
    def valid_runtime_factory(cls, value: str | None) -> str | None:
        if value is not None and _FACTORY_REFERENCE.fullmatch(value) is None:
            raise ValueError("runtime_factory must use module:attribute syntax")
        return value


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    runtime_root: Path
    ledger: Path
    replay: Path
    evaluation_history: Path
    dashboard: Path


@dataclass(frozen=True, slots=True)
class M05Thresholds:
    soak_seconds: int
    min_collection_steps: int
    min_gradient_steps: int
    max_replay_progress_gap_seconds: int
    max_learner_progress_gap_seconds: int
    max_non_agent_anchors: int
    max_device_crashes: int = 0

    def __post_init__(self) -> None:
        for field_name in (
            "soak_seconds",
            "min_collection_steps",
            "min_gradient_steps",
            "max_replay_progress_gap_seconds",
            "max_learner_progress_gap_seconds",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")
            if value <= 0:
                raise ValueError(f"{field_name} must be positive")
        for field_name in ("max_non_agent_anchors", "max_device_crashes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} must be nonnegative")
        for field_name, maximum_gap in (
            (
                "max_replay_progress_gap_seconds",
                self.max_replay_progress_gap_seconds,
            ),
            (
                "max_learner_progress_gap_seconds",
                self.max_learner_progress_gap_seconds,
            ),
        ):
            if maximum_gap >= self.soak_seconds:
                raise ValueError(f"{field_name} must be shorter than soak_seconds")


@dataclass(frozen=True, slots=True)
class M1EvaluationThresholds:
    eval_runs: int
    min_successes: int
    target_stars: int
    max_play_seconds: int


@dataclass(frozen=True, slots=True)
class SelfplayThresholds:
    seed_session_max_sim_seconds: int


@dataclass(frozen=True, slots=True)
class AcceptanceThresholds:
    device_instances: int
    device_min_speed_x: float
    selfplay: SelfplayThresholds
    tripwires: TripwireThresholds
    m0_5: M05Thresholds
    m1: M1EvaluationThresholds


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    source_path: Path
    schema_version: int
    run_id: str
    game: str
    runtime_factory: str | None
    acceptance_path: Path
    boot_record_path: Path
    boot_record: LoadedBootRecord
    paths: RuntimePaths
    device: DeviceRuntimeSpec
    placement: PlacementSpec
    restart_policy: RestartPolicy
    day_cycle: DayCycleSchedule
    acceptance: AcceptanceThresholds
    replay: ReplayRuntimeSpec
    selfplay: SelfplayRuntimeSpec = SelfplayRuntimeSpec()
    culture: CultureRuntimeSpec = CultureRuntimeSpec(
        context_size=32_768,
        parallel_slots=4,
        s2_max_concurrent_decisions=1,
        max_non_director_in_flight_requests=1,
    )

    @property
    def speed_policy(self) -> LatencySpeedPolicy:
        return LatencySpeedPolicy(
            minimum_speed_x=self.device.minimum_speed_x,
            reduction_factor=self.device.latency_reduction_factor,
        )


def _read_yaml(path: Path, kind: str) -> dict[str, object]:
    try:
        loaded = load_control_yaml(path, label=kind)
    except ControlYamlError as error:
        raise RuntimeConfigurationError(
            f"cannot load {kind} {path}: {error}"
        ) from error
    if not isinstance(loaded, dict):
        raise RuntimeConfigurationError(f"{kind} {path} must contain a mapping")
    return loaded


def _external_path(base: Path, value: str, label: str) -> Path:
    selected = Path(value).expanduser()
    resolved = (
        (base / selected).resolve()
        if not selected.is_absolute()
        else selected.resolve()
    )
    if not resolved.is_file():
        raise RuntimeConfigurationError(f"{label} does not exist: {resolved}")
    return resolved


def _output_member(root: Path, value: str, label: str) -> Path:
    selected = Path(value)
    if selected.is_absolute() or any(
        part in {"", ".", ".."} for part in selected.parts
    ):
        raise RuntimeConfigurationError(
            f"{label} must be a relative path without traversal"
        )
    resolved = (root / selected).resolve()
    if not resolved.is_relative_to(root):
        raise RuntimeConfigurationError(f"{label} escapes runtime_root")
    return resolved


def _number(
    mapping: object,
    key: str,
    location: str,
    *,
    integer: bool = False,
    minimum: float | None = None,
) -> int | float:
    if not isinstance(mapping, dict) or key not in mapping:
        raise RuntimeConfigurationError(
            f"missing acceptance threshold {location}.{key}"
        )
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeConfigurationError(
            f"acceptance threshold {location}.{key} must be numeric"
        )
    if integer and not isinstance(value, int):
        raise RuntimeConfigurationError(
            f"acceptance threshold {location}.{key} must be an integer"
        )
    if not math.isfinite(float(value)) or (
        minimum is not None and float(value) < minimum
    ):
        raise RuntimeConfigurationError(
            f"acceptance threshold {location}.{key} is out of range"
        )
    return value


def _acceptance(path: Path) -> AcceptanceThresholds:
    payload = _read_yaml(path, "acceptance config")
    if payload.get("schema_version") != 1:
        raise RuntimeConfigurationError("unsupported acceptance schema_version")
    device = payload.get("device_sm64")
    selfplay = payload.get("selfplay")
    tripwires = payload.get("tripwires")
    milestones = payload.get("milestones")
    try:
        thresholds = TripwireThresholds(
            judge_drift_max_disagreement=float(
                _number(tripwires, "judge_drift_max_disagreement", "tripwires")
            ),
            audit_drift_max_disagreement=float(
                _number(tripwires, "audit_drift_max_disagreement", "tripwires")
            ),
            reward_spike_max_median_multiple=float(
                _number(
                    tripwires,
                    "reward_spike_max_median_multiple",
                    "tripwires",
                )
            ),
            stuck_max_seconds_without_frontier=float(
                _number(
                    tripwires,
                    "stuck_max_seconds_without_frontier",
                    "tripwires",
                )
            ),
            discovery_stall_max_seconds=float(
                _number(tripwires, "discovery_stall_max_seconds", "tripwires")
            ),
            latency_p99_max_ms=float(
                _number(tripwires, "latency_p99_max_ms", "tripwires")
            ),
            latency_persistence_samples=int(
                _number(
                    tripwires,
                    "latency_persistence_samples",
                    "tripwires",
                    integer=True,
                )
            ),
            collapse_actor_entropy_floor=float(
                _number(
                    tripwires,
                    "collapse_actor_entropy_floor",
                    "tripwires",
                )
            ),
            collapse_min_learner_updates=int(
                _number(
                    tripwires,
                    "collapse_min_learner_updates",
                    "tripwires",
                    integer=True,
                )
            ),
            audit_drift_pause_seconds=float(
                _number(
                    tripwires,
                    "audit_drift_pause_seconds",
                    "tripwires",
                )
            ),
        )
        m0_5 = M05Thresholds(
            soak_seconds=int(
                _number(
                    milestones,
                    "m0_5_soak_seconds",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            min_collection_steps=int(
                _number(
                    milestones,
                    "m0_5_min_collection_steps",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            min_gradient_steps=int(
                _number(
                    milestones,
                    "m0_5_min_gradient_steps",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            max_replay_progress_gap_seconds=int(
                _number(
                    milestones,
                    "m0_5_max_replay_progress_gap_seconds",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            max_learner_progress_gap_seconds=int(
                _number(
                    milestones,
                    "m0_5_max_learner_progress_gap_seconds",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            max_non_agent_anchors=int(
                _number(
                    milestones,
                    "m0_5_max_non_agent_anchors",
                    "milestones",
                    integer=True,
                    minimum=0,
                )
            ),
            max_device_crashes=int(
                _number(
                    milestones,
                    "m0_5_max_device_crashes",
                    "milestones",
                    integer=True,
                    minimum=0,
                )
            ),
        )
        m1 = M1EvaluationThresholds(
            eval_runs=int(
                _number(
                    milestones,
                    "m1_eval_runs",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            min_successes=int(
                _number(
                    milestones,
                    "m1_min_successes",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            target_stars=int(
                _number(
                    milestones,
                    "m1_target_stars",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
            max_play_seconds=int(
                _number(
                    milestones,
                    "m1_max_play_seconds",
                    "milestones",
                    integer=True,
                    minimum=1,
                )
            ),
        )
        if m1.min_successes > m1.eval_runs:
            raise RuntimeConfigurationError(
                "milestones.m1_min_successes cannot exceed milestones.m1_eval_runs"
            )
        return AcceptanceThresholds(
            device_instances=int(
                _number(
                    device,
                    "instances",
                    "device_sm64",
                    integer=True,
                    minimum=1,
                )
            ),
            device_min_speed_x=float(
                _number(device, "min_speed_x", "device_sm64", minimum=0.0)
            ),
            selfplay=SelfplayThresholds(
                seed_session_max_sim_seconds=int(
                    _number(
                        selfplay,
                        "seed_session_max_sim_seconds",
                        "selfplay",
                        integer=True,
                        minimum=1,
                    )
                )
            ),
            tripwires=thresholds,
            m0_5=m0_5,
            m1=m1,
        )
    except (TypeError, ValueError) as error:
        if isinstance(error, RuntimeConfigurationError):
            raise
        raise RuntimeConfigurationError(
            f"invalid acceptance thresholds in {path}: {error}"
        ) from error


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    """Load, close-validate, resolve, and cross-check one runtime document."""

    source = Path(path).expanduser().resolve()
    payload = _read_yaml(source, "runtime config")
    try:
        document = _RuntimeDocument.model_validate(payload)
    except (TypeError, ValueError) as error:
        raise RuntimeConfigurationError(
            f"invalid runtime config {source}: {error}"
        ) from error

    base = source.parent
    acceptance_path = _external_path(
        base,
        document.acceptance_config,
        "acceptance_config",
    )
    boot_path = _external_path(base, document.boot_record, "boot_record")
    acceptance = _acceptance(acceptance_path)
    try:
        boot_record = load_boot_record(boot_path)
    except Exception as error:
        raise RuntimeConfigurationError(str(error)) from error
    if boot_record.game != document.game:
        raise RuntimeConfigurationError("boot record game does not match runtime game")
    if document.device.instances != acceptance.device_instances:
        raise RuntimeConfigurationError(
            "runtime device instances must match acceptance.device_sm64.instances"
        )
    if document.device.initial_speed_x < acceptance.device_min_speed_x:
        raise RuntimeConfigurationError(
            "initial_speed_x is below the accepted device minimum"
        )

    runtime_root_value = Path(document.paths.runtime_root).expanduser()
    runtime_root = (
        (base / runtime_root_value).resolve()
        if not runtime_root_value.is_absolute()
        else runtime_root_value.resolve()
    )
    members = {
        "ledger": _output_member(runtime_root, document.paths.ledger, "paths.ledger"),
        "replay": _output_member(runtime_root, document.paths.replay, "paths.replay"),
        "evaluation_history": _output_member(
            runtime_root,
            document.paths.evaluation_history,
            "paths.evaluation_history",
        ),
        "dashboard": _output_member(
            runtime_root,
            document.paths.dashboard,
            "paths.dashboard",
        ),
    }
    if len(set(members.values())) != len(members):
        raise RuntimeConfigurationError("runtime output paths must be distinct")

    return RuntimeConfig(
        source_path=source,
        schema_version=document.schema_version,
        run_id=document.run_id,
        game=document.game,
        runtime_factory=document.runtime_factory,
        acceptance_path=acceptance_path,
        boot_record_path=boot_path,
        boot_record=boot_record,
        paths=RuntimePaths(runtime_root=runtime_root, **members),
        device=document.device,
        placement=document.placement,
        restart_policy=RestartPolicy(
            initial_backoff_seconds=document.supervision.initial_backoff_seconds,
            max_backoff_seconds=document.supervision.max_backoff_seconds,
            alarm_after_failures=document.supervision.alarm_after_failures,
        ),
        day_cycle=DayCycleSchedule(
            document.day_cycle.hourly_interval_seconds,
            document.day_cycle.nightly_interval_seconds,
            document.day_cycle.retry_interval_seconds,
        ),
        acceptance=acceptance,
        replay=document.replay,
        selfplay=document.selfplay,
        culture=document.culture,
    )


__all__ = [
    "AcceptanceThresholds",
    "ActingPlacement",
    "CULTURE_MIN_CONTEXT_TOKENS_PER_SLOT",
    "CULTURE_NON_S2_RESERVED_SLOTS",
    "CultureRuntimeSpec",
    "DeviceRuntimeSpec",
    "GpuSelection",
    "M05Thresholds",
    "M1EvaluationThresholds",
    "PlacementSpec",
    "ReplayRuntimeSpec",
    "RUNTIME_CONFIG_SCHEMA_VERSION",
    "RuntimeConfig",
    "RuntimeConfigurationError",
    "RuntimePaths",
    "SelfplayRuntimeSpec",
    "SelfplayThresholds",
    "load_runtime_config",
]
