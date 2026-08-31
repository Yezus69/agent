"""Hardware-free acceptance for the first honest WP-12 control-plane slice."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
from math import ceil, isclose, log2
from pathlib import Path
from threading import Event, Thread
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel
import pytest
import yaml

import autodidact.orchestrator.run as orchestrator_run_module
from autodidact.contracts import Action, Observation
from autodidact.culture import (
    CultureClient,
    HttpRequest,
    HttpResponse,
    Sm64BootTerminalVerifier,
    load_culture_model_spec,
)
from autodidact.device import ResetTier
from autodidact.orchestrator.boot import (
    BootCertification,
    BootEvidenceRef,
    BootRecord,
    BootRecordReplayer,
    BootReplayCancelled,
    BootStep,
    BootTerminalVerificationError,
    UncertifiedBootRecordError,
    boot_executable_sha256,
    device_manifest_sha256,
    load_boot_record,
)
from autodidact.orchestrator.config import (
    PlacementSpec,
    RuntimeConfigurationError,
    load_runtime_config,
)
from autodidact.orchestrator.day_cycle import (
    DayCycleError,
    DayCycleJobs,
    DayCycleScheduler,
)
from autodidact.orchestrator.lifecycle import (
    FLOW_COUNTER_NAMES,
    CancellationToken,
    LifecycleCancelled,
    LifecycleStartError,
    LifecycleState,
    RuntimeCounters,
    ServiceBinding,
    ServiceLifecycle,
)
from autodidact.orchestrator.run import (
    main as orchestrator_main,
    run_with_factory,
)
from autodidact.orchestrator.runtime_factory import (
    _CultureClientLanes,
    _DeferredDayCycleBindings,
    _NATIVE_EVALUATION_ACTION_TIMEOUT_SECONDS,
    _NATIVE_EVALUATION_MINIMUM_OVERHEAD_SECONDS,
    _SPEED_PENDING_MINIMUM_SECONDS,
    _SPEED_PENDING_RECOVERY_SECONDS,
    _native_evaluation_seed_wall_seconds,
    _native_evaluation_suite_compatibility,
    IntegratedRuntime,
    RuntimeIntegrationError,
    RuntimeShutdownError,
)
from autodidact.orchestrator.durable_day_cycle import DurableDayCycleScheduler
from autodidact.orchestrator.native_sm64_evaluation import (
    Sm64HudOcrVlmEvaluationJudge,
)
from autodidact.orchestrator.supervision import RestartSupervisor
from autodidact.orchestrator.speed_transitions import SpeedTransitionSnapshot
from autodidact.orchestrator.tripwires import (
    DisagreementRate,
    RewardRate,
    Tripwire,
    TripwireController,
    TripwireInputs,
    TripwireState,
    evaluate_tripwires,
)
from autodidact.orchestrator.tripwire_store import SQLiteTripwireStateStore
from ci_guards.acceptance import load_acceptance, threshold

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_CONFIG = REPO_ROOT / "configs" / "runs" / "sm64_m1.yaml"
BOOT_DEVICE_CAPS: dict[str, object] = {
    "adapter": "fixture",
    "reset_tier": "A",
    "offscreen": True,
    "observation_fields": ("frame_u8", "t_game_ms"),
}
BOOT_VERIFIER_ID = "fixture.menu-terminal/v1"
BOOT_VERIFIER_CONFIG_SHA256 = hashlib.sha256(b"fixture-verifier-v1").hexdigest()


class BootVerifier:
    verifier_id = BOOT_VERIFIER_ID
    config_sha256 = BOOT_VERIFIER_CONFIG_SHA256

    def __init__(self, predicate: Callable[[Observation], bool]) -> None:
        self._predicate = predicate

    def __call__(self, observation: Observation) -> bool:
        return self._predicate(observation)


def _runtime():
    return load_runtime_config(RUNTIME_CONFIG)


def test_nightly_evaluation_uses_independent_director_control_culture_lane() -> None:
    spec = load_culture_model_spec(REPO_ROOT / "configs" / "models.yaml")
    shared_entered = Event()
    release_shared = Event()
    boot_transport_calls = 0

    class LaneReply(BaseModel):
        answer: str

    def http(request: HttpRequest) -> HttpResponse:
        nonlocal boot_transport_calls
        payload = json.loads(request.body)
        prompt = payload["messages"][1]["content"][0]["text"]
        if prompt == "shared request":
            shared_entered.set()
            if not release_shared.wait(2.0):
                raise TimeoutError("shared Culture request was not released")
        if prompt not in {"shared request", "control request"}:
            boot_transport_calls += 1
            reply = {
                "objective_satisfied": True,
                "visible_evidence": "Mario, gameplay HUD, and world are visible",
            }
        else:
            reply = {"answer": prompt}
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(reply),
                    }
                }
            ]
        }
        return HttpResponse(
            status_code=200,
            body=json.dumps(response).encode("utf-8"),
        )

    shared = CultureClient(spec, http=http, max_in_flight_requests=1)
    control = CultureClient(spec, http=http)
    lanes = _CultureClientLanes(shared=shared, control=control)

    judge = lanes.evaluation_judge()
    boot_verifier = Sm64BootTerminalVerifier(shared)
    terminal = _observation(17)
    assert boot_verifier(terminal) is True
    assert boot_transport_calls == 3

    assert shared.max_in_flight_requests == 1
    assert control.max_in_flight_requests is None
    assert judge._client is control
    assert judge._client is not shared
    assert judge._max_vlm_wall_seconds == (
        spec.request_timeout_seconds * spec.max_attempts
    )
    compatibility = _native_evaluation_suite_compatibility(_runtime(), control)
    legacy_judge = Sm64HudOcrVlmEvaluationJudge(
        control,
        max_vlm_wall_seconds=5.0,
    )
    assert compatibility.superseded_goal_authority_ids == (legacy_judge.authority_id,)
    assert compatibility.superseded_max_wall_seconds == (
        _runtime().acceptance.m1.max_play_seconds / _runtime().device.minimum_speed_x
        + 300.0
    )

    shorter_spec = replace(
        spec,
        request_timeout_seconds=spec.request_timeout_seconds / 2.0,
    )
    shorter_judge = _CultureClientLanes(
        shared=CultureClient(
            shorter_spec,
            http=http,
            max_in_flight_requests=1,
        ),
        control=CultureClient(shorter_spec, http=http),
    ).evaluation_judge()
    assert shorter_judge.authority_id != judge.authority_id
    with pytest.raises(ValueError, match="must be independent"):
        _CultureClientLanes(shared=shared, control=shared)

    with ThreadPoolExecutor(max_workers=2) as executor:
        occupied = executor.submit(
            shared.complete_model,
            [],
            "shared request",
            LaneReply,
        )
        assert shared_entered.wait(1.0)
        try:
            # Power-on warmed this exact pixel digest. Evaluation acquisition,
            # per-seed boots, cleanup, and actor restore therefore stay on the
            # single certified replayer without touching the blocked transport.
            assert boot_verifier(terminal) is True
            assert boot_transport_calls == 3
            admitted = executor.submit(
                judge._client.complete_model,
                [],
                "control request",
                LaneReply,
            )
            assert admitted.result(timeout=1.0).answer == "control request"
            assert not occupied.done()
        finally:
            release_shared.set()
        assert occupied.result(timeout=1.0).answer == "shared request"


def test_cancelled_shutdown_accepts_pending_speed_restore_but_live_health_does_not() -> (
    None
):
    snapshot = SpeedTransitionSnapshot(
        device_count=1,
        active_boundaries=0,
        pending_devices=1,
        transitioning_devices=0,
        requests=0,
        applications=0,
        certified_reboots=1,
        failures=0,
        latest_request=None,
        pending_age_seconds=10.0,
    )

    class Actors:
        devices = (object(),)

        @staticmethod
        def speed_transition_snapshot() -> SpeedTransitionSnapshot:
            return snapshot

    live = IntegratedRuntime(_runtime(), CancellationToken(), RuntimeCounters())
    live._state = "running"
    live._actors = Actors()  # type: ignore[assignment]
    live._speed_pending_timeout_seconds = 1.0
    with pytest.raises(RuntimeIntegrationError, match="remained pending"):
        live.raise_if_failed()

    cancellation = CancellationToken()
    shutdown = IntegratedRuntime(_runtime(), cancellation, RuntimeCounters())
    shutdown._state = "running"
    shutdown._actors = Actors()  # type: ignore[assignment]
    shutdown._speed_pending_timeout_seconds = 1.0
    cancellation.cancel()
    shutdown.raise_if_failed(allow_cancelled=True)


def test_speed_health_budget_covers_the_entire_fixed_evaluation_lease() -> None:
    config = _runtime()
    runtime = IntegratedRuntime(config, CancellationToken(), RuntimeCounters())
    culture_spec = load_culture_model_spec(REPO_ROOT / "configs" / "models.yaml")
    per_seed_wall_bound = _native_evaluation_seed_wall_seconds(
        config,
        culture_spec,
    )

    expected_per_seed = (
        config.acceptance.m1.max_play_seconds / config.device.minimum_speed_x
        + max(
            _NATIVE_EVALUATION_MINIMUM_OVERHEAD_SECONDS,
            culture_spec.request_timeout_seconds * culture_spec.max_attempts
            + _NATIVE_EVALUATION_ACTION_TIMEOUT_SECONDS,
        )
    )
    assert isclose(per_seed_wall_bound, expected_per_seed)

    seed_session_wall_bound = (
        config.acceptance.selfplay.seed_session_max_sim_seconds
        / config.device.minimum_speed_x
    )
    expected_speed_pending = max(
        _SPEED_PENDING_MINIMUM_SECONDS,
        seed_session_wall_bound + _SPEED_PENDING_RECOVERY_SECONDS,
        config.acceptance.m1.eval_runs * per_seed_wall_bound
        + _SPEED_PENDING_RECOVERY_SECONDS,
    )
    assert isclose(runtime._speed_pending_timeout_seconds, expected_speed_pending)


def _observation(t_game_ms: int) -> Observation:
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    frame[0, 0] = (1, 2, 3)
    return Observation(
        frame_u8=frame,
        frame_hi_u8=None,
        audio_i16=None,
        t_game_ms=t_game_ms,
    )


def _certified_boot(*steps: BootStep) -> BootRecord:
    tick_hz = 30
    ticks = sum(step.action.chunk_len * step.repeat for step in steps)
    return BootRecord(
        schema_version=1,
        game="fixture",
        tick_hz=tick_hz,
        certification=BootCertification(
            status="certified",
            executable_sha256="a" * 64,
            evidence=BootEvidenceRef(path="terminal-pixels.json", sha256="b" * 64),
            device_manifest_sha256="c" * 64,
        ),
        max_actions=max(1, sum(step.repeat for step in steps)),
        max_simulated_ms=max(1, ticks * 1_000 // tick_hz + 1),
        max_wall_seconds=1.0,
        steps=steps,
    )


def _loaded_certified_boot(tmp_path: Path, *steps: BootStep):
    template = _certified_boot(*steps)
    evidence_dir = tmp_path / "evidence"
    frames_dir = evidence_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame = _observation(0).frame_u8
    references: list[dict[str, str]] = []
    for index in range(1 + sum(step.repeat for step in steps)):
        destination = BytesIO()
        Image.fromarray(frame).save(destination, format="PNG")
        frame_payload = destination.getvalue()
        frame_path = frames_dir / f"{index:03d}.png"
        frame_path.write_bytes(frame_payload)
        references.append(
            {
                "path": f"frames/{index:03d}.png",
                "sha256": hashlib.sha256(frame_payload).hexdigest(),
            }
        )
    report = {
        "schema_version": 1,
        "game": template.game,
        "boot_executable_sha256": boot_executable_sha256(template),
        "device_manifest_sha256": device_manifest_sha256(BOOT_DEVICE_CAPS),
        "terminal_verifier_id": BOOT_VERIFIER_ID,
        "terminal_verifier_config_sha256": BOOT_VERIFIER_CONFIG_SHA256,
        "frames": references,
    }
    evidence_payload = json.dumps(
        report,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    evidence_path = evidence_dir / "report.json"
    evidence_path.write_bytes(evidence_payload)
    certification = BootCertification(
        status="certified",
        executable_sha256=boot_executable_sha256(template),
        evidence=BootEvidenceRef(
            path="evidence/report.json",
            sha256=hashlib.sha256(evidence_payload).hexdigest(),
        ),
        device_manifest_sha256=device_manifest_sha256(BOOT_DEVICE_CAPS),
    )
    payload = template.model_dump(mode="json")
    payload["certification"] = certification.model_dump(mode="json")
    record = BootRecord.model_validate(payload)
    path = tmp_path / "boot.yaml"
    path.write_text(
        yaml.safe_dump(record.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return load_boot_record(path)


def _runtime_with_certified_boot(tmp_path: Path):
    boot_record = _loaded_certified_boot(
        tmp_path,
        BootStep(
            phase="menu",
            action=Action(stick=(0.0, 0.0), buttons=0, chunk_len=1),
        ),
    )
    return replace(
        _runtime(),
        boot_record_path=boot_record.source_path,
        boot_record=boot_record,
    )


def _runtime_with_uncertified_boot(tmp_path: Path):
    config = _runtime()
    payload = config.boot_record.record.model_dump(mode="json")
    payload["certification"] = BootCertification(status="uncertified").model_dump(
        mode="json"
    )
    path = tmp_path / "uncertified-boot.yaml"
    path.write_text(
        yaml.safe_dump(BootRecord.model_validate(payload).model_dump(mode="json")),
        encoding="utf-8",
    )
    boot_record = load_boot_record(path)
    return replace(
        config,
        boot_record_path=boot_record.source_path,
        boot_record=boot_record,
    )


class FakeBootDevice:
    def __init__(self, tick_hz: int = 30) -> None:
        self.tick_hz = tick_hz
        self.t_game_ms = 0
        self.actions: list[Action] = []
        self.reset_calls: list[tuple[ResetTier | str, str | None]] = []

    def caps(self):
        return BOOT_DEVICE_CAPS

    def read(self) -> Observation:
        return _observation(self.t_game_ms)

    def write(self, action: Action) -> None:
        self.actions.append(action)
        self.t_game_ms += action.chunk_len * 1_000 // self.tick_hz

    def reset(self, tier: ResetTier | str, slot: str | None = None) -> None:
        self.reset_calls.append((tier, slot))
        self.actions.clear()
        self.t_game_ms = 0


def test_checked_in_runtime_config_is_strict_resolved_and_threshold_sourced() -> None:
    config = _runtime()
    acceptance = load_acceptance(REPO_ROOT)

    assert config.source_path == RUNTIME_CONFIG.resolve()
    assert config.paths.runtime_root == (REPO_ROOT / "runs" / "sm64_m1").resolve()
    assert config.paths.ledger.is_relative_to(config.paths.runtime_root)
    assert (
        config.runtime_factory
        == "autodidact.orchestrator.runtime_factory:create_runtime"
    )
    assert config.boot_record.certification.status == "certified"
    assert config.boot_record.is_certified
    assert sum(step.repeat for step in config.boot_record.steps) == 15
    assert config.acceptance.tripwires.discovery_stall_max_seconds == threshold(
        "tripwires", "discovery_stall_max_seconds", root=REPO_ROOT
    )
    assert config.acceptance.tripwires.collapse_actor_entropy_floor == threshold(
        "tripwires", "collapse_actor_entropy_floor", root=REPO_ROOT
    )
    assert config.acceptance.m0_5.max_device_crashes == threshold(
        "milestones", "m0_5_max_device_crashes", root=REPO_ROOT
    )
    assert config.acceptance.m0_5.max_learner_progress_gap_seconds == threshold(
        "milestones",
        "m0_5_max_learner_progress_gap_seconds",
        root=REPO_ROOT,
    )
    assert config.acceptance.m0_5.max_replay_progress_gap_seconds == threshold(
        "milestones",
        "m0_5_max_replay_progress_gap_seconds",
        root=REPO_ROOT,
    )
    assert config.acceptance.m1.eval_runs == threshold(
        "milestones", "m1_eval_runs", root=REPO_ROOT
    )
    assert config.acceptance.m1.min_successes == threshold(
        "milestones", "m1_min_successes", root=REPO_ROOT
    )
    assert config.acceptance.m1.target_stars == threshold(
        "milestones", "m1_target_stars", root=REPO_ROOT
    )
    assert config.acceptance.m1.max_play_seconds == threshold(
        "milestones", "m1_max_play_seconds", root=REPO_ROOT
    )
    assert (
        config.acceptance.selfplay.seed_session_max_sim_seconds
        == acceptance["selfplay"]["seed_session_max_sim_seconds"]
    )
    assert set(acceptance["selfplay"]) == {"seed_session_max_sim_seconds"}
    assert config.culture.parallel_slots == 4
    assert config.culture.context_size == 32_768
    assert config.culture.context_size // config.culture.parallel_slots == 8_192
    assert config.culture.s2_max_concurrent_decisions == 1
    assert config.culture.max_non_director_in_flight_requests == 1


def test_runtime_config_reserves_director_and_s1_culture_capacity(
    tmp_path: Path,
) -> None:
    oversubscribed = _write_runtime_document(
        tmp_path / "oversubscribed",
        lambda payload: payload["culture"].__setitem__("parallel_slots", 3),
    )
    with pytest.raises(RuntimeConfigurationError, match="reserve one Director slot"):
        load_runtime_config(oversubscribed)

    undersized = _write_runtime_document(
        tmp_path / "undersized",
        lambda payload: payload["culture"].__setitem__("context_size", 16_384),
    )
    with pytest.raises(RuntimeConfigurationError, match="8192 tokens per slot"):
        load_runtime_config(undersized)

    director_starved = _write_runtime_document(
        tmp_path / "director-starved",
        lambda payload: payload["culture"].__setitem__(
            "max_non_director_in_flight_requests",
            4,
        ),
    )
    with pytest.raises(RuntimeConfigurationError, match="leave at least one"):
        load_runtime_config(director_starved)


def _write_runtime_document(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None],
) -> Path:
    payload = yaml.safe_load(RUNTIME_CONFIG.read_text(encoding="utf-8"))
    payload["acceptance_config"] = str(REPO_ROOT / "configs" / "acceptance.yaml")
    payload["boot_record"] = str(REPO_ROOT / "configs" / "boot" / "sm64_menu_v1.yaml")
    mutate(payload)
    tmp_path.mkdir(parents=True)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_runtime_config_rejects_unknown_keys_and_output_traversal(
    tmp_path: Path,
) -> None:
    unknown = _write_runtime_document(
        tmp_path / "unknown",
        lambda payload: payload.__setitem__("convenient_shortcut", True),
    )
    with pytest.raises(RuntimeConfigurationError, match="extra_forbidden"):
        load_runtime_config(unknown)

    escaping = _write_runtime_document(
        tmp_path / "escaping",
        lambda payload: payload["paths"].__setitem__("ledger", "../ledger.sqlite"),
    )
    with pytest.raises(RuntimeConfigurationError, match="without traversal"):
        load_runtime_config(escaping)


def test_runtime_thresholds_follow_the_referenced_acceptance_file(
    tmp_path: Path,
) -> None:
    acceptance = copy.deepcopy(load_acceptance(REPO_ROOT))
    original = acceptance["tripwires"]["discovery_stall_max_seconds"]
    selected = original / 2
    acceptance["tripwires"]["discovery_stall_max_seconds"] = selected
    acceptance["milestones"]["m0_5_max_device_crashes"] = 1
    acceptance["milestones"]["m0_5_max_replay_progress_gap_seconds"] = 122
    acceptance["milestones"]["m0_5_max_learner_progress_gap_seconds"] = 123
    acceptance_path = tmp_path / "acceptance.yaml"
    acceptance_path.write_text(
        yaml.safe_dump(acceptance, sort_keys=False),
        encoding="utf-8",
    )
    runtime_path = _write_runtime_document(
        tmp_path / "runtime",
        lambda payload: payload.__setitem__(
            "acceptance_config",
            str(acceptance_path),
        ),
    )

    loaded = load_runtime_config(runtime_path)
    assert loaded.acceptance.tripwires.discovery_stall_max_seconds == selected
    assert loaded.acceptance.m0_5.max_device_crashes == 1
    assert loaded.acceptance.m0_5.max_replay_progress_gap_seconds == 122
    assert loaded.acceptance.m0_5.max_learner_progress_gap_seconds == 123


@pytest.mark.parametrize(
    ("threshold_name", "value", "remove", "message"),
    (
        (
            "m0_5_max_replay_progress_gap_seconds",
            300,
            True,
            "missing acceptance threshold",
        ),
        (
            "m0_5_max_replay_progress_gap_seconds",
            0,
            False,
            "out of range",
        ),
        (
            "m0_5_max_learner_progress_gap_seconds",
            True,
            False,
            "must be numeric",
        ),
        (
            "m0_5_max_learner_progress_gap_seconds",
            1.5,
            False,
            "must be an integer",
        ),
        (
            "m0_5_max_replay_progress_gap_seconds",
            21_600,
            False,
            "must be shorter than soak_seconds",
        ),
    ),
)
def test_runtime_rejects_invalid_m0_5_progress_gap_thresholds(
    tmp_path: Path,
    threshold_name: str,
    value: object,
    remove: bool,
    message: str,
) -> None:
    acceptance = copy.deepcopy(load_acceptance(REPO_ROOT))
    if remove:
        del acceptance["milestones"][threshold_name]
    else:
        acceptance["milestones"][threshold_name] = value
    acceptance_path = tmp_path / "acceptance.yaml"
    acceptance_path.write_text(
        yaml.safe_dump(acceptance, sort_keys=False),
        encoding="utf-8",
    )
    runtime_path = _write_runtime_document(
        tmp_path / "runtime",
        lambda payload: payload.__setitem__(
            "acceptance_config",
            str(acceptance_path),
        ),
    )

    with pytest.raises(RuntimeConfigurationError, match=message):
        load_runtime_config(runtime_path)


def test_boot_schema_has_only_bounded_menu_intro_actions() -> None:
    action = Action(stick=(0.0, 0.0), buttons=0, chunk_len=1)
    with pytest.raises(ValueError, match="extra_forbidden"):
        BootStep.model_validate(
            {
                "phase": "menu",
                "action": action.model_dump(),
                "repeat": 1,
                "target": "a named world-space destination",
            }
        )
    with pytest.raises(ValueError, match="extra_forbidden"):
        BootRecord.model_validate(
            {
                **_certified_boot(BootStep(phase="menu", action=action)).model_dump(),
                "routes": [],
            }
        )
    with pytest.raises(ValueError, match="never reverse"):
        _certified_boot(
            BootStep(phase="intro", action=action),
            BootStep(phase="menu", action=action),
        )


def test_uncertified_boot_template_cannot_mutate_a_device(tmp_path: Path) -> None:
    device = FakeBootDevice()
    replayer = BootRecordReplayer(
        _runtime_with_uncertified_boot(tmp_path).boot_record,
        BootVerifier(lambda _observation: True),
    )
    with pytest.raises(UncertifiedBootRecordError, match="not mutated"):
        replayer.replay(device)
    assert device.actions == []
    assert device.reset_calls == []


def test_boot_replay_uses_canonical_actions_hard_bounds_and_pixel_terminal(
    tmp_path: Path,
) -> None:
    first = Action(stick=(0.0, 0.0), buttons=0, chunk_len=3)
    second = Action(stick=(0.0, 0.0), buttons=1, chunk_len=2)
    record = _loaded_certified_boot(
        tmp_path,
        BootStep(phase="menu", action=first, repeat=2),
        BootStep(phase="intro", action=second),
    )
    device = FakeBootDevice()
    seen: list[Observation] = []
    result = BootRecordReplayer(
        record,
        BootVerifier(lambda observation: not seen.append(observation)),
        clock=lambda: 0.0,
    ).replay(device)

    assert device.actions == [first, first, second]
    assert device.reset_calls == [(ResetTier.A, None)]
    assert result.actions_executed == record.record.max_actions
    assert result.simulated_ms == device.t_game_ms
    assert seen == [result.terminal_observation]

    rejected = FakeBootDevice()
    with pytest.raises(BootTerminalVerificationError, match="canonical pixels"):
        BootRecordReplayer(
            record,
            BootVerifier(lambda _observation: False),
            clock=lambda: 0.0,
        ).replay(rejected)
    assert rejected.actions == [first, first, second]


def test_boot_replay_honors_cancellation_at_action_boundaries(tmp_path: Path) -> None:
    action = Action(stick=(0.0, 0.0), buttons=0, chunk_len=1)
    token = CancellationToken()
    token.cancel()
    device = FakeBootDevice()
    with pytest.raises(BootReplayCancelled):
        BootRecordReplayer(
            _loaded_certified_boot(
                tmp_path,
                BootStep(phase="menu", action=action),
            ),
            BootVerifier(lambda _observation: True),
        ).replay(device, cancellation=token)
    assert device.actions == []
    assert device.reset_calls == []


class FakeService:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        fail_start: bool = False,
        fail_stop: bool = False,
    ) -> None:
        self.name = name
        self.events = events
        self.fail_start = fail_start
        self.fail_stop = fail_stop

    def start(self) -> None:
        self.events.append(f"start:{self.name}")
        if self.fail_start:
            raise RuntimeError(f"cannot start {self.name}")

    def stop(self) -> None:
        self.events.append(f"stop:{self.name}")
        if self.fail_stop:
            raise RuntimeError(f"cannot stop {self.name}")


def test_service_lifecycle_orders_rolls_back_and_stops_deterministically() -> None:
    events: list[str] = []
    names = ("stores", "device", "p_act", "p_learn", "culture")
    lifecycle = ServiceLifecycle(
        tuple(ServiceBinding(name, FakeService(name, events)) for name in names)
    )
    lifecycle.start()
    lifecycle.start()
    assert lifecycle.state is LifecycleState.RUNNING
    lifecycle.stop()
    lifecycle.stop()
    assert events == [
        *(f"start:{name}" for name in names),
        *(f"stop:{name}" for name in reversed(names)),
    ]
    assert lifecycle.state is LifecycleState.STOPPED

    rollback_events: list[str] = []
    rollback = ServiceLifecycle(
        (
            ServiceBinding("stores", FakeService("stores", rollback_events)),
            ServiceBinding(
                "device",
                FakeService("device", rollback_events, fail_start=True),
            ),
            ServiceBinding("p_act", FakeService("p_act", rollback_events)),
        )
    )
    with pytest.raises(LifecycleStartError) as failure:
        rollback.start()
    assert failure.value.service_name == "device"
    assert rollback_events == [
        "start:stores",
        "start:device",
        "stop:device",
        "stop:stores",
    ]
    assert rollback.state is LifecycleState.FAILED

    cancelled_events: list[str] = []
    cancellation = CancellationToken()
    cancellation.cancel()
    cancelled = ServiceLifecycle(
        (ServiceBinding("stores", FakeService("stores", cancelled_events)),),
        cancellation=cancellation,
    )
    with pytest.raises(LifecycleCancelled):
        cancelled.start()
    assert cancelled_events == []
    assert cancelled.state is LifecycleState.STOPPED


def test_runtime_counters_are_thread_safe_and_monotonic() -> None:
    counters = RuntimeCounters()
    workers = len(FLOW_COUNTER_NAMES)
    increments = 100

    def advance(name: str) -> None:
        for _ in range(increments):
            counters.increment(name)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tuple(pool.map(advance, FLOW_COUNTER_NAMES))
    assert counters.snapshot() == {name: increments for name in FLOW_COUNTER_NAMES}
    with pytest.raises(ValueError, match="positive"):
        counters.increment(FLOW_COUNTER_NAMES[0], 0)


class FakeLedger:
    def __init__(
        self, events: list[object] | None = None, *, fail: bool = False
    ) -> None:
        self.events = events if events is not None else []
        self.fail = fail
        self.alarms = []

    def append_alarm(self, alarm, *, event_id=None):
        del event_id
        self.events.append(("ledger", alarm.tripwire, alarm.alarm_id))
        if self.fail:
            raise RuntimeError("ledger unavailable")
        self.alarms.append(alarm)
        return alarm


def test_restart_supervisor_caps_backoff_and_alarms_once_before_restart() -> None:
    config = _runtime()
    events: list[object] = []
    waits: list[float] = []
    ledger = FakeLedger(events)

    def wait(seconds: float) -> bool:
        waits.append(seconds)
        return False

    supervisor = RestartSupervisor(
        "culture",
        incident_namespace=f"{config.run_id}:culture_process_1",
        ledger=ledger,
        policy=config.restart_policy,
        wait=wait,
    )
    failures_until_cap = (
        ceil(
            log2(
                config.restart_policy.max_backoff_seconds
                / config.restart_policy.initial_backoff_seconds
            )
        )
        + 1
    )
    for failure_number in range(1, failures_until_cap + 1):
        outcome = supervisor.handle_failure(
            RuntimeError(f"failure {failure_number}"),
            lambda: events.append(("restart", failure_number)),
        )
        assert outcome.restart_attempted

    assert len(ledger.alarms) == 1
    ledger_index = next(
        index for index, event in enumerate(events) if event[0] == "ledger"
    )
    third_restart_index = events.index(
        ("restart", config.restart_policy.alarm_after_failures)
    )
    assert ledger_index < third_restart_index
    assert waits[-1] == config.restart_policy.max_backoff_seconds
    first_alarm_id = ledger.alarms[0].alarm_id

    supervisor.record_success()
    for failure_number in range(config.restart_policy.alarm_after_failures):
        supervisor.handle_failure(RuntimeError("again"), lambda: None)
    assert len(ledger.alarms) == 2
    assert ledger.alarms[1].alarm_id != first_alarm_id


def test_restart_supervisor_does_not_restart_when_alarm_persistence_fails() -> None:
    restarted: list[bool] = []
    supervisor = RestartSupervisor(
        "learner",
        incident_namespace=f"{_runtime().run_id}:learner_process_1",
        ledger=FakeLedger(fail=True),
        policy=_runtime().restart_policy,
        wait=lambda _seconds: False,
    )
    # The first failures do not need an alarm; the threshold failure must stop.
    for _ in range(supervisor.policy.alarm_after_failures - 1):
        supervisor.handle_failure(RuntimeError("fail"), lambda: None)
    previous = supervisor.state
    with pytest.raises(RuntimeError, match="ledger unavailable"):
        supervisor.handle_failure(
            RuntimeError("threshold"),
            lambda: restarted.append(True),
        )
    assert supervisor.state == previous
    assert restarted == []


def _safe_inputs(**changes: object) -> TripwireInputs:
    values: dict[str, object] = {
        "judge_channels": {},
        "audit_goal_families": {},
        "reward_channels": {},
    }
    values.update(changes)
    return TripwireInputs(**values)  # type: ignore[arg-type]


def test_pure_tripwire_evaluation_covers_all_seven_rows_and_latches() -> None:
    config = _runtime()
    thresholds = config.acceptance.tripwires
    state = TripwireState.initial(config.device.initial_speed_x)
    namespace = "test_run:pure_tripwire_evaluation"
    alarming = _safe_inputs(
        judge_channels={"checker": DisagreementRate(1, 1)},
        audit_goal_families={"navigation": DisagreementRate(1, 1)},
        reward_channels={"intrinsic": RewardRate(6.0, 1.0)},
        seconds_without_frontier=thresholds.stuck_max_seconds_without_frontier,
        stall_region="current-frontier",
        discovery_target="next-milestone",
        discovery_elapsed_seconds=thresholds.discovery_stall_max_seconds,
        discovery_reached=False,
        act_latency_p99_ms=thresholds.latency_p99_max_ms + 1.0,
        actor_entropy=thresholds.collapse_actor_entropy_floor / 2,
        learner_updates=thresholds.collapse_min_learner_updates,
    )

    first = evaluate_tripwires(
        state,
        alarming,
        thresholds,
        config.speed_policy,
        incident_namespace=namespace,
    )
    first_kinds = {decision.tripwire for decision in first.decisions}
    assert first_kinds == set(Tripwire)
    immediate_latency = next(
        decision
        for decision in first.decisions
        if decision.tripwire is Tripwire.LATENCY
    )
    assert immediate_latency.alarm is None
    assert immediate_latency.new_speed_x == pytest.approx(
        config.device.initial_speed_x * config.device.latency_reduction_factor
    )
    second = evaluate_tripwires(
        first.state,
        alarming,
        thresholds,
        config.speed_policy,
        incident_namespace=namespace,
    )
    third = evaluate_tripwires(
        second.state,
        alarming,
        thresholds,
        config.speed_policy,
        incident_namespace=namespace,
    )
    assert second.decisions == ()
    assert [decision.tripwire for decision in third.decisions] == [Tripwire.LATENCY]
    latency = third.decisions[0]
    assert latency.alarm is not None
    assert latency.new_speed_x == pytest.approx(
        config.device.initial_speed_x * config.device.latency_reduction_factor**2
    )
    fourth = evaluate_tripwires(
        third.state,
        alarming,
        thresholds,
        config.speed_policy,
        incident_namespace=namespace,
    )
    assert fourth.decisions == ()

    cleared = evaluate_tripwires(
        fourth.state,
        _safe_inputs(),
        thresholds,
        config.speed_policy,
        incident_namespace=namespace,
    )
    rearmed = evaluate_tripwires(
        cleared.state,
        _safe_inputs(judge_channels={"checker": DisagreementRate(1, 1)}),
        thresholds,
        config.speed_policy,
        incident_namespace=namespace,
    )
    assert len(rearmed.decisions) == 1
    assert rearmed.decisions[0].alarm.alarm_id != next(
        decision.alarm.alarm_id
        for decision in first.decisions
        if decision.tripwire is Tripwire.JUDGE_DRIFT
    )


def test_tripwire_controller_persists_alarm_before_action_and_fails_closed(
    tmp_path: Path,
) -> None:
    config = _runtime()
    events: list[object] = []
    ledger = FakeLedger(events)

    def sink(decision) -> None:
        events.append(("action", decision.tripwire.value, decision.alarm.alarm_id))

    initial = TripwireState.initial(config.device.initial_speed_x)
    with (
        SQLiteTripwireStateStore(tmp_path / "first.sqlite") as first_store,
        SQLiteTripwireStateStore(tmp_path / "second.sqlite") as second_store,
    ):
        controller = TripwireController(
            state=initial,
            thresholds=config.acceptance.tripwires,
            speed_policy=config.speed_policy,
            incident_namespace="test_run:tripwire_process_1",
            state_store=first_store,
            ledger=ledger,
            action_sink=sink,
        )
        controller.observe(
            _safe_inputs(judge_channels={"checker": DisagreementRate(1, 1)})
        )
        assert [event[0] for event in events] == ["ledger", "action"]

        closed = TripwireController(
            state=initial,
            thresholds=config.acceptance.tripwires,
            speed_policy=config.speed_policy,
            incident_namespace="test_run:tripwire_process_2",
            state_store=second_store,
            ledger=FakeLedger(fail=True),
            action_sink=lambda _decision: pytest.fail(
                "action ran before durable alarm"
            ),
        )
        with pytest.raises(RuntimeError, match="ledger unavailable"):
            closed.observe(
                _safe_inputs(judge_channels={"checker": DisagreementRate(1, 1)})
            )
        assert closed.state == initial


class FakeDirector:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.running = True

    def pause(self) -> None:
        self.running = False
        self.events.append("pause_director")

    def resume(self) -> None:
        self.running = True
        self.events.append("resume_director")


def _day_jobs(events: list[str], *, fail_auditor: bool = False) -> DayCycleJobs:
    def named(name: str) -> Callable[[], None]:
        def run() -> None:
            events.append(name)
            if name == "run_auditor" and fail_auditor:
                raise RuntimeError("auditor failed")

        return run

    return DayCycleJobs(
        consolidate_skill_stats=named("consolidate_skill_stats"),
        consolidate_place_graph=named("consolidate_place_graph"),
        run_auditor=named("run_auditor"),
        refresh_rm_labels=named("refresh_rm_labels"),
        update_curriculum=named("update_curriculum"),
        run_evaluation=named("run_evaluation"),
        render_dashboard=named("render_dashboard"),
    )


def test_day_cycle_orders_jobs_and_never_owns_collection_or_training() -> None:
    config = _runtime()
    events: list[str] = []
    director = FakeDirector(events)
    collection_running = True
    training_running = True
    scheduler = DayCycleScheduler(
        config.day_cycle,
        _day_jobs(events),
        director,
        clock=lambda: 0.0,
    )

    result = scheduler.tick(config.day_cycle.nightly_interval_seconds)
    assert result.hourly_attempted and result.nightly_attempted
    assert events == [
        "consolidate_skill_stats",
        "consolidate_place_graph",
        "pause_director",
        "run_auditor",
        "refresh_rm_labels",
        "update_curriculum",
        "run_evaluation",
        "render_dashboard",
        "resume_director",
    ]
    assert director.running
    assert collection_running and training_running


def test_day_cycle_resumes_director_after_nightly_failure_without_retry_loop() -> None:
    config = _runtime()
    events: list[str] = []
    director = FakeDirector(events)
    scheduler = DayCycleScheduler(
        config.day_cycle,
        _day_jobs(events, fail_auditor=True),
        director,
        clock=lambda: 0.0,
    )
    due = config.day_cycle.nightly_interval_seconds
    with pytest.raises(DayCycleError, match="run_auditor"):
        scheduler.tick(due)
    assert events[-1] == "resume_director"
    assert director.running

    before = list(events)
    result = scheduler.tick(due)
    assert not result.hourly_attempted and not result.nightly_attempted
    assert events == before


def test_run_entrypoint_validates_and_loads_factory_without_starting_runtime(
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert orchestrator_main(["--config", str(RUNTIME_CONFIG), "--validate-only"]) == 0
    assert "runtime config valid" in capsys.readouterr().out
    loaded: list[tuple[object, object]] = []

    def capture_factory(config, factory, **kwargs) -> None:
        loaded.append((config, factory, kwargs))

    monkeypatch.setattr(
        orchestrator_run_module,
        "run_with_factory",
        capture_factory,
    )
    assert orchestrator_main(["--config", str(RUNTIME_CONFIG)]) == 0
    assert len(loaded) == 1
    config, factory, kwargs = loaded[0]
    assert config == _runtime()
    assert callable(factory)
    assert kwargs == {"install_interrupt_handler": True}


def test_windows_console_events_use_the_keyboard_interrupt_cleanup_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    break_signal = object()
    calls: list[tuple[object, object]] = []
    resets: list[bool] = []
    monkeypatch.setattr(
        orchestrator_run_module,
        "_WINDOWS_CTRL_C_RESET",
        lambda: resets.append(True) or True,
    )
    monkeypatch.setattr(
        orchestrator_run_module,
        "_WINDOWS_BREAK_SIGNAL",
        break_signal,
    )
    monkeypatch.setattr(
        orchestrator_run_module.signal,
        "signal",
        lambda selected, handler: calls.append((selected, handler)),
    )

    orchestrator_run_module._install_platform_interrupt_handler()

    assert resets == [True]
    assert calls == [
        (
            orchestrator_run_module.signal.SIGINT,
            orchestrator_run_module.signal.default_int_handler,
        ),
        (break_signal, orchestrator_run_module.signal.default_int_handler),
    ]


def test_uncertified_boot_refuses_runtime_before_factory_invocation(
    tmp_path: Path,
) -> None:
    invoked = False

    def factory(*_args):
        nonlocal invoked
        invoked = True
        raise AssertionError("uncertified boot reached the runtime factory")

    with pytest.raises(UncertifiedBootRecordError, match="factory was not invoked"):
        run_with_factory(_runtime_with_uncertified_boot(tmp_path), factory)
    assert not invoked


def test_injected_runtime_is_stopped_when_wait_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    selected_config = _runtime_with_certified_boot(tmp_path)

    class Runtime:
        def start(self) -> None:
            events.append("start")

        def wait(self) -> None:
            events.append("wait")
            raise RuntimeError("data plane failed")

        def stop(self) -> None:
            events.append("stop")

    def factory(config, cancellation, counters):
        assert config == selected_config
        assert not cancellation.cancelled
        assert counters.snapshot() == {name: 0 for name in FLOW_COUNTER_NAMES}
        return Runtime()

    monkeypatch.setattr(
        orchestrator_run_module,
        "_install_platform_interrupt_handler",
        lambda: events.append("install-interrupt-handler"),
    )
    with pytest.raises(RuntimeError, match="data plane failed"):
        run_with_factory(
            selected_config,
            factory,
            install_interrupt_handler=True,
        )
    assert events == ["start", "install-interrupt-handler", "wait", "stop"]


def test_production_interrupt_gate_fails_closed_and_still_stops(tmp_path: Path) -> None:
    events: list[str] = []
    selected_config = _runtime_with_certified_boot(tmp_path)

    class Runtime:
        def start(self) -> None:
            events.append("start")

        def wait(self) -> None:
            events.append("wait")
            raise KeyboardInterrupt

        def accept_keyboard_interrupt(self) -> None:
            events.append("accept")
            raise RuntimeError("M0.5 receipt is missing")

        def stop(self) -> None:
            events.append("stop")

    with pytest.raises(RuntimeError, match="receipt is missing"):
        run_with_factory(selected_config, lambda *_args: Runtime())
    assert events == ["start", "wait", "accept", "stop"]


def test_integrated_cleanup_continues_below_failure_and_retries_owner() -> None:
    runtime = object.__new__(IntegratedRuntime)
    runtime._cleanup = []
    events: list[str] = []
    attempts = 0

    def flaky_owner() -> None:
        nonlocal attempts
        attempts += 1
        events.append(f"flaky-{attempts}")
        if attempts == 1:
            raise RuntimeError("known terminal owner failure")

    runtime._own("oldest-process", lambda: events.append("oldest-process"))
    runtime._own("flaky-owner", flaky_owner)
    runtime._own("newest-worker", lambda: events.append("newest-worker"))

    errors = runtime._stop_owned()
    assert tuple(name for name, _error in errors) == ("flaky-owner",)
    assert events == ["newest-worker", "flaky-1", "oldest-process"]
    assert tuple(cleanup.name for cleanup in runtime._cleanup) == ("flaky-owner",)

    assert runtime._stop_owned() == ()
    assert events[-1] == "flaky-2"
    assert runtime._cleanup == []


def test_day_cycle_bindings_fail_closed_then_bind_exactly_once(
    tmp_path: Path,
) -> None:
    config = _runtime()
    power_on = datetime(2026, 8, 30, 0, 30, tzinfo=timezone.utc)
    first_due = power_on + timedelta(minutes=30)
    state_path = tmp_path / "day-cycle.sqlite"
    deferred = _DeferredDayCycleBindings()
    scheduler = DurableDayCycleScheduler(
        config.day_cycle,
        deferred.jobs,
        deferred,
        state_path=state_path,
        process_session_id="power-on-generation",
        run_opened_at=power_on,
        timezone_name="UTC",
        nightly_local_time="01:30",
        clock=lambda: power_on,
    )
    try:
        with pytest.raises(DayCycleError, match="consolidate_skill_stats"):
            scheduler.tick(first_due)

        events: list[str] = []
        director = FakeDirector(events)
        deferred.bind(_day_jobs(events), director)
        with pytest.raises(RuntimeIntegrationError, match="already bound"):
            deferred.bind(_day_jobs(events), director)

        retry = first_due + timedelta(seconds=config.day_cycle.retry_interval_seconds)
        result = scheduler.tick(retry)
        assert result.hourly_attempted
        assert events[:2] == [
            "consolidate_skill_stats",
            "consolidate_place_graph",
        ]
    finally:
        scheduler.close()

    # A hard exit anywhere in startup before binding leaves the generation
    # active. The next process resumes the original power-on identity/time.
    restart = power_on + timedelta(hours=1)
    deferred_restart = _DeferredDayCycleBindings()
    with DurableDayCycleScheduler(
        config.day_cycle,
        deferred_restart.jobs,
        deferred_restart,
        state_path=state_path,
        process_session_id="replacement-process",
        run_opened_at=restart,
        timezone_name="UTC",
        nightly_local_time="01:30",
        clock=lambda: restart,
    ) as resumed:
        assert resumed.run_generation_id == "power-on-generation"
        assert resumed.run_generation_opened_at == power_on


def test_scheduler_store_stays_open_until_retained_consumer_is_reaped() -> None:
    release = Event()
    consumer = Thread(target=release.wait, name="gated-day-cycle-consumer")
    consumer.start()
    runtime = object.__new__(IntegratedRuntime)
    runtime._cleanup = []

    class Scheduler:
        def __init__(self) -> None:
            self.finished = False
            self.closed = False

        def finish_run_generation(self) -> None:
            assert not consumer.is_alive()
            self.finished = True

        def close(self) -> None:
            assert not consumer.is_alive()
            self.closed = True

    scheduler = Scheduler()
    runtime._day_cycle_scheduler = scheduler

    def stop_consumer() -> None:
        consumer.join(0.01)
        if consumer.is_alive():
            raise TimeoutError("gated day-cycle consumer did not stop")

    runtime._own("durable_day_cycle", stop_consumer)
    try:
        for _attempt in range(2):
            errors = runtime._stop_owned()
            assert tuple(name for name, _error in errors) == ("durable_day_cycle",)
        assert runtime._close_day_cycle_generation(clean=False) == ()
        assert not scheduler.finished
        assert not scheduler.closed
        assert tuple(item.name for item in runtime._cleanup) == ("durable_day_cycle",)

        release.set()
        assert runtime._stop_owned() == ()
        assert not consumer.is_alive()
        assert runtime._close_day_cycle_generation(clean=True) == ()
        assert scheduler.finished
        assert scheduler.closed
        assert runtime._day_cycle_scheduler is None
    finally:
        release.set()
        consumer.join(1.0)


def test_scheduler_store_remains_owned_until_generation_finish_retries() -> None:
    runtime = IntegratedRuntime(
        _runtime(),
        CancellationToken(),
        RuntimeCounters(),
    )
    runtime._state = "running"

    class Scheduler:
        def __init__(self) -> None:
            self.finish_attempts = 0
            self.close_attempts = 0

        def finish_run_generation(self) -> None:
            self.finish_attempts += 1
            if self.finish_attempts == 1:
                raise RuntimeError("transient generation commit failure")

        def close(self) -> None:
            self.close_attempts += 1

    scheduler = Scheduler()
    runtime._day_cycle_scheduler = scheduler

    with pytest.raises(RuntimeShutdownError) as raised:
        runtime.stop()
    assert tuple(name for name, _error in raised.value.errors) == (
        "day_cycle_run_generation",
    )
    assert scheduler.finish_attempts == 1
    assert scheduler.close_attempts == 0
    assert runtime._day_cycle_scheduler is scheduler
    assert runtime._state == "failed"

    runtime.stop()
    assert scheduler.finish_attempts == 2
    assert scheduler.close_attempts == 1
    assert runtime._day_cycle_scheduler is None
    assert runtime._state == "stopped"


@pytest.mark.parametrize("failure_source", ("worker", "rejected_interrupt"))
def test_operational_failure_keeps_generation_active_on_successful_cleanup(
    failure_source: str,
) -> None:
    runtime = IntegratedRuntime(
        _runtime(),
        CancellationToken(),
        RuntimeCounters(),
    )
    runtime._state = "running"

    class Scheduler:
        def __init__(self) -> None:
            self.finish_attempts = 0
            self.close_attempts = 0

        def finish_run_generation(self) -> None:
            self.finish_attempts += 1

        def close(self) -> None:
            self.close_attempts += 1

    scheduler = Scheduler()
    runtime._day_cycle_scheduler = scheduler

    if failure_source == "worker":
        runtime._failure_bus.fail(RuntimeError("learner worker failed"))
        with pytest.raises(RuntimeIntegrationError, match="learner worker failed"):
            runtime.wait()
    else:
        with pytest.raises(RuntimeIntegrationError, match="M0.5.*unavailable"):
            runtime.accept_keyboard_interrupt()

    runtime.stop()
    assert runtime._operational_failure is not None
    assert scheduler.finish_attempts == 0
    assert scheduler.close_attempts == 1
    assert runtime._day_cycle_scheduler is None
    assert runtime._state == "stopped"


def test_startup_failure_latch_survives_retained_cleanup_retry() -> None:
    runtime = IntegratedRuntime(
        _runtime(),
        CancellationToken(),
        RuntimeCounters(),
    )
    cleanup_attempts = 0

    class Scheduler:
        def __init__(self) -> None:
            self.finish_attempts = 0
            self.close_attempts = 0

        def finish_run_generation(self) -> None:
            self.finish_attempts += 1

        def close(self) -> None:
            self.close_attempts += 1

    scheduler = Scheduler()

    def retained_cleanup() -> None:
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        if cleanup_attempts <= 2:
            raise TimeoutError("startup worker is still live")

    def fail_startup() -> None:
        runtime._day_cycle_scheduler = scheduler
        runtime._own("startup_worker", retained_cleanup)
        raise RuntimeError("startup graph failed")

    runtime._start_graph = fail_startup  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="startup graph failed"):
        runtime.start()
    assert runtime._state == "failed"
    assert runtime._operational_failure is not None
    assert runtime._day_cycle_scheduler is scheduler
    assert cleanup_attempts == 2

    runtime.stop()
    assert cleanup_attempts == 3
    assert scheduler.finish_attempts == 0
    assert scheduler.close_attempts == 1
    assert runtime._day_cycle_scheduler is None


def test_startup_surfaces_failure_bus_error_before_returning_running() -> None:
    runtime = IntegratedRuntime(
        _runtime(),
        CancellationToken(),
        RuntimeCounters(),
    )

    def fail_in_background_during_startup() -> None:
        runtime._failure_bus.fail(RuntimeError("day-cycle startup failed"))

    runtime._start_graph = fail_in_background_during_startup  # type: ignore[method-assign]
    with pytest.raises(
        RuntimeIntegrationError, match="day-cycle startup failed"
    ) as caught:
        runtime.start()
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert runtime._state == "failed"
    assert runtime.cancellation.cancelled


def test_runtime_shutdown_error_preserves_nested_cleanup_evidence() -> None:
    nested = TimeoutError("replay collector stamping did not drain")

    error = RuntimeShutdownError((("replay_collector", nested),))

    assert error.errors == (("replay_collector", nested),)
    assert str(error) == (
        "runtime cleanup failed for: replay_collector "
        "(TimeoutError: replay collector stamping did not drain)"
    )


def test_acting_placement_parses_and_defaults_to_learning_fallback() -> None:
    config = _runtime()
    acting = config.placement.acting
    assert acting is not None
    assert "2080" in acting.name_contains
    assert acting.dtype == "float16"
    fallback = PlacementSpec(
        learning=config.placement.learning,
        culture=config.placement.culture,
    )
    assert fallback.acting is None


def test_family_pause_is_bounded_and_never_stops_the_director() -> None:
    from autodidact.orchestrator.runtime_factory import _DirectorControl

    class FakeDirector:
        def __init__(self) -> None:
            self.stops = 0
            self.starts = 0

        def stop(self, timeout_seconds: float) -> None:
            self.stops += 1

        def start(self) -> None:
            self.starts += 1

    class FakeCadence:
        def __init__(self) -> None:
            self.expected: list[bool] = []

        def set_expected_running(self, value: bool) -> None:
            self.expected.append(value)

    now = [0.0]
    director = FakeDirector()
    cadence = FakeCadence()
    control = _DirectorControl(
        director,
        cadence,
        family_pause_seconds=100.0,
        clock=lambda: now[0],
    )

    control.pause_goal_family("sm64.castle")
    assert director.stops == 0
    assert cadence.expected == []
    assert control.paused_families() == ("sm64.castle",)

    control.pause_goal_family("sm64.star")
    now[0] = 50.0
    assert control.paused_families() == ("sm64.castle", "sm64.star")

    control.pause_goal_family("sm64.castle")
    now[0] = 120.0
    assert control.paused_families() == ("sm64.castle",)
    now[0] = 200.0
    assert control.paused_families() == ()

    control.pause()
    assert director.stops == 1
    control.resume()
    assert director.starts == 1
    assert cadence.expected == [False, True]
