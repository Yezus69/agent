"""Focused orchestration tests for the native frozen-policy evaluation suite."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
from typing import Iterator

import numpy as np
import pytest
import torch
from torch import nn

from autodidact.actor import (
    ACTION_CHUNK_LEN,
    GOAL_TOKEN_DIM,
    GoalConditionedActor,
    PActPipeline,
    WorldModelActStepper,
)
from autodidact.contracts import (
    Action,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Observation,
    PlaceNode,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture import CultureClient, load_culture_model_spec
from autodidact.culture.reward_registry import RewardRegistry
from autodidact.culture.transport import HttpResponse
from autodidact.device.sm64 import SM64_NATIVE_HZ
from autodidact.evalx import EvaluationResult, EvaluationStore
from autodidact.memory import PlaceGraph
from autodidact.orchestrator.boot import (
    BootCertification,
    BootEvidenceRef,
    BootRecord,
    BootRecordReplayer,
    BootReplayResult,
    BootStep,
    boot_executable_sha256,
)
from autodidact.orchestrator.day_cycle_jobs import RuntimeDayCycleIntegrityError
from autodidact.orchestrator.durable_day_cycle import DayCycleInvocation
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.config import load_runtime_config
from autodidact.orchestrator.native_sm64_evaluation import (
    CheckerVlmEvaluationOutcome,
    FrozenPActDecision,
    FrozenPActSnapshot,
    LivePActSnapshotProvider,
    NativeEvaluationRunBinding,
    NativeEvaluationRunStore,
    NativeSm64EvaluationBounds,
    NativeSm64EvaluationCancelled,
    NativeSm64EvaluationCleanupError,
    NativeSm64EvaluationError,
    NativeSm64EvaluationGoal,
    NativeSm64EvaluationSuiteCompatibility,
    NativeSm64FrozenPolicyEvaluator,
    NativeSm64ObservationTracker,
    NativeSm64ObservationTrackerFactory,
    SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID,
    Sm64HudOcrVlmEvaluationJudge,
    _module_state_digest,
    _SeededEvaluationActor,
)
from autodidact.worldmodel import WorldModel, WorldModelConfig
import autodidact.orchestrator.native_sm64_evaluation as native_evaluation_module


REPO_ROOT = Path(__file__).resolve().parents[1]


def _observation(t_game_ms: int, *, high: bool = False) -> Observation:
    return Observation(
        frame_u8=np.full((90, 160, 3), t_game_ms % 251, dtype=np.uint8),
        frame_hi_u8=(
            np.full((360, 640, 3), t_game_ms % 251, dtype=np.uint8) if high else None
        ),
        audio_i16=np.array([t_game_ms // 100], dtype=np.int16),
        t_game_ms=t_game_ms,
    )


def _goal(goal_id: str, checker_id: str = "sm64/test_eval@v1") -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text=f"Evaluate {goal_id}",
        predicate=GoalPredicate(checker_id=checker_id, params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="sm64.castle_grounds", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=1.0,
        ),
    )


def _certified_record(*, valid_digest: bool = True) -> BootRecord:
    values = {
        "schema_version": 1,
        "game": "sm64",
        "tick_hz": 30,
        "max_actions": 4,
        "max_simulated_ms": 2_000,
        "max_wall_seconds": 2.0,
        "steps": (
            BootStep(
                phase="menu",
                action=Action(stick=(0.0, 0.0), buttons=0, chunk_len=1),
            ),
        ),
    }
    template = BootRecord(
        **values,
        certification=BootCertification(status="uncertified"),
    )
    digest = boot_executable_sha256(template) if valid_digest else "f" * 64
    return BootRecord(
        **values,
        certification=BootCertification(
            status="certified",
            executable_sha256=digest,
            evidence=BootEvidenceRef(path="evidence.json", sha256="a" * 64),
            device_manifest_sha256="b" * 64,
        ),
    )


class _Device:
    def __init__(self) -> None:
        self.current = _observation(1_000)
        self.actions: list[Action] = []

    def boot_terminal(self) -> Observation:
        self.current = _observation(1_000)
        return self.current

    def write(self, action: Action) -> None:
        self.actions.append(action)
        self.current = _observation(self.current.t_game_ms + 200)

    def read(self) -> Observation:
        return self.current


class _Boot(BootRecordReplayer):
    def __init__(
        self,
        device: _Device,
        events: list[str],
        *,
        valid_digest: bool = True,
        fail_cleanup: bool = False,
    ) -> None:
        self._record = _certified_record(valid_digest=valid_digest)
        self._verifier_identity = ("test.sm64.boot-terminal", "d" * 64)
        self.device = device
        self.events = events
        self.fail_cleanup = fail_cleanup
        self.calls: list[CancellationToken | None] = []

    @property
    def record(self) -> BootRecord:
        return self._record

    def replay(
        self,
        device: object,
        *,
        cancellation: CancellationToken | None = None,
    ) -> BootReplayResult:
        assert device is self.device
        self.calls.append(cancellation)
        cleanup = cancellation is None
        self.events.append("boot-cleanup" if cleanup else "boot-trial")
        if cleanup and self.fail_cleanup:
            raise RuntimeError("cleanup boot failed")
        terminal = self.device.boot_terminal()
        return BootReplayResult(
            actions_executed=1,
            simulated_ms=300,
            wall_seconds=0.01,
            terminal_observation=terminal,
        )


class _LeaseFactory:
    def __init__(self, device: _Device, events: list[str]) -> None:
        self.device = device
        self.events = events
        self.entries = 0
        self.exits = 0

    @contextmanager
    def __call__(self) -> Iterator[_Device]:
        self.entries += 1
        self.events.append("lease-enter")
        try:
            yield self.device
        finally:
            self.exits += 1
            self.events.append("lease-exit")


class _Policy:
    def __init__(
        self,
        policy_id: str,
        *,
        on_act: object | None = None,
    ) -> None:
        self.policy_id = policy_id
        self.on_act = on_act
        self.resets: list[tuple[str, int]] = []
        self.audio: list[np.ndarray | None] = []
        self.current_seed: int | None = None
        self.calls = 0
        self.closed = False
        self.frozen_checks = 0

    def __enter__(self) -> "_Policy":
        return self

    def __exit__(self, *_: object) -> None:
        self.closed = True

    def reset(self, env_id: str, *, seed: int) -> None:
        self.resets.append((env_id, seed))
        self.current_seed = seed

    def act(
        self,
        *,
        env_id: str,
        frames_u8: np.ndarray,
        goal_token: np.ndarray,
        audio_i16: np.ndarray | None,
        is_first: bool,
        timeout_seconds: float,
    ) -> FrozenPActDecision:
        del env_id, frames_u8, goal_token, is_first, timeout_seconds
        if callable(self.on_act):
            self.on_act()
        self.calls += 1
        self.audio.append(None if audio_i16 is None else np.array(audio_i16, copy=True))
        assert self.current_seed is not None
        axis = float(self.current_seed % 10) / 10.0
        return FrozenPActDecision(
            Action(stick=(axis, -axis), buttons=0, chunk_len=4),
            latency_ms=float(self.calls),
            entropy=1.0 + self.current_seed / 100.0,
        )

    def assert_frozen(self) -> None:
        self.frozen_checks += 1


class _PolicyProvider:
    def __init__(self, policy_ids: tuple[str, ...], *, on_act: object | None = None):
        self.policy_ids = policy_ids
        self.on_act = on_act
        self.instances: list[_Policy] = []

    def __call__(self) -> _Policy:
        index = min(len(self.instances), len(self.policy_ids) - 1)
        policy = _Policy(self.policy_ids[index], on_act=self.on_act)
        self.instances.append(policy)
        return policy


class _RetainingPolicyProvider(_PolicyProvider):
    """Test provider that restores the policy named by a durable binding."""

    def __init__(self) -> None:
        super().__init__(("pact-sha256:" + "a" * 64, "pact-sha256:" + "b" * 64))
        self.bindings: list[NativeEvaluationRunBinding] = []

    def snapshot_for_evaluation(
        self,
        run_store: NativeEvaluationRunStore,
        binding: NativeEvaluationRunBinding | None,
    ) -> tuple[_Policy, str]:
        assert isinstance(run_store, NativeEvaluationRunStore)
        if binding is None:
            return self(), "e" * 64
        self.bindings.append(binding)
        policy = _Policy(binding.policy_id)
        self.instances.append(policy)
        assert binding.snapshot_sha256 is not None
        return policy, binding.snapshot_sha256


class _Tracker:
    authority_id = "test-tracker:v1"

    def reset_trial(self) -> None:
        return None

    def observe(self, observation: Observation) -> int:
        return int(observation.t_game_ms > 1_000)

    def place_graph_coverage(self) -> float:
        return 0.5


class _TrackerFactory:
    authority_id = _Tracker.authority_id

    def __init__(self) -> None:
        self.instances: list[_Tracker] = []

    def __call__(self) -> _Tracker:
        tracker = _Tracker()
        self.instances.append(tracker)
        return tracker


class _SemanticTrackerEncoder:
    def __init__(self, embedding: np.ndarray) -> None:
        self.embedding = embedding

    def encode_places(self, frames: np.ndarray) -> np.ndarray:
        assert frames.shape == (1, 360, 640, 3)
        return self.embedding[None, :]


class _ZeroStarReader:
    authority_id = "test-stars:v1"

    def read_star_count(self, observation: Observation) -> int:
        assert isinstance(observation, Observation)
        return 0


def _durable_tracker(
    path: Path,
) -> tuple[
    PlaceGraph,
    NativeSm64ObservationTrackerFactory,
    np.ndarray,
]:
    graph = PlaceGraph(path)
    first_embedding = np.zeros((384,), dtype=np.float32)
    first_embedding[0] = 1.0
    second_embedding = np.zeros((384,), dtype=np.float32)
    second_embedding[1] = 1.0
    graph.add_node(
        PlaceNode(
            node_id="castle",
            embedding=first_embedding,
            thumb_ref="artifact:castle",
            name="Castle grounds",
            visits=1,
        ),
        course_id="sm64.castle_grounds",
    )
    return (
        graph,
        NativeSm64ObservationTrackerFactory(
            _SemanticTrackerEncoder(first_embedding),
            lambda: graph,
            star_reader=_ZeroStarReader(),
            semantic_authority_id="test-semantic:v1",
        ),
        second_embedding,
    )


class _Judge:
    def __init__(
        self,
        authority_id: str,
        *,
        fail_calls: set[int] | None = None,
        clock: object | None = None,
    ) -> None:
        self.authority_id = authority_id
        self.fail_calls = set() if fail_calls is None else fail_calls
        self.clock = clock
        self.calls = 0
        self.clip_times: list[tuple[int, ...]] = []

    def evaluate(
        self,
        goal: GoalSpec,
        episode_id: str,
        clip: object,
        *,
        reward_step: int,
        timeout_seconds: float,
        cancellation: CancellationToken | None,
    ) -> CheckerVlmEvaluationOutcome:
        del reward_step, timeout_seconds, cancellation
        self.calls += 1
        self.clip_times.append(tuple(clip.t_game_ms))
        if self.calls in self.fail_calls:
            raise RuntimeError("injected judge failure")
        if self.clock is not None:
            self.clock.value = 100.0
        timestamp = clip.t_game_ms[-1]
        checker = Verdict(
            goal_id=goal.goal_id,
            episode_id=episode_id,
            result="achieved",
            confidence=1.0,
            source="checker",
            evidence=(VerdictEvidence(t_ms=timestamp, note="test checker"),),
            flips=0,
        )
        vlm = Verdict(
            goal_id=goal.goal_id,
            episode_id=episode_id,
            result="failed" if goal.goal_id.endswith("disagree") else "achieved",
            confidence=1.0,
            source="vlm",
            evidence=(VerdictEvidence(t_ms=timestamp, note="test VLM"),),
            flips=0,
        )
        return CheckerVlmEvaluationOutcome(checker, vlm)


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def _invocation() -> DayCycleInvocation:
    return DayCycleInvocation(
        cadence="nightly",
        cycle_key="2026-08-30",
        due_at_utc=datetime(2026, 8, 30, tzinfo=timezone.utc),
        callback="run_evaluation",
        attempt=1,
    )


def _legacy_result(
    evaluator: NativeSm64FrozenPolicyEvaluator,
    invocation: DayCycleInvocation,
    *,
    policy_id: str,
    seed: int,
    suite_sha256: str,
) -> EvaluationResult:
    return EvaluationResult(
        evaluation_id=evaluator._evaluation_id(
            invocation,
            policy_id,
            seed,
            suite_sha256,
        ),
        policy_id=policy_id,
        config_hash=evaluator.config_hash,
        seed=seed,
        started_at_ms=seed,
        duration_ms=1,
        boot_to_star_ms=None,
        stars_reached=0,
        goal_families=(),
        place_graph_coverage=0.0,
        verdict_agreement=0.0,
        act_latency_p99_ms=0.0,
        actor_entropy=0.0,
    )


def _cases(judge: _Judge, *, two: bool = True) -> tuple[NativeSm64EvaluationGoal, ...]:
    goals = [
        NativeSm64EvaluationGoal(
            family="star",
            goal=_goal("goal_star"),
            goal_token=np.zeros((GOAL_TOKEN_DIM,), dtype=np.float32),
            judge=judge,
        )
    ]
    if two:
        goals.append(
            NativeSm64EvaluationGoal(
                family="navigation",
                goal=_goal("goal_navigation_disagree"),
                goal_token=np.ones((GOAL_TOKEN_DIM,), dtype=np.float32),
                judge=judge,
            )
        )
    return tuple(goals)


def _evaluator(
    tmp_path: Path,
    *,
    judge: _Judge,
    policy_provider: _PolicyProvider | None = None,
    seeds: tuple[int, ...] = (7, 11),
    two_goals: bool = True,
    cancellation: CancellationToken | None = None,
    clock: _Clock | None = None,
    fail_cleanup: bool = False,
    clip_max_frames: int = 8,
) -> tuple[
    NativeSm64FrozenPolicyEvaluator,
    EvaluationStore,
    _Boot,
    _LeaseFactory,
    _PolicyProvider,
    _Device,
]:
    events: list[str] = []
    device = _Device()
    token = CancellationToken() if cancellation is None else cancellation
    boot = _Boot(device, events, fail_cleanup=fail_cleanup)
    lease = _LeaseFactory(device, events)
    policies = (
        _PolicyProvider(("pact-sha256:" + "c" * 64,))
        if policy_provider is None
        else policy_provider
    )
    tracker = _TrackerFactory()
    store = EvaluationStore(tmp_path / "evaluations.sqlite")
    selected_clock = _Clock() if clock is None else clock
    values = iter(range(1_000, 100_000, 1_000))
    evaluator = NativeSm64FrozenPolicyEvaluator(
        boot=boot,
        device_lease=lease,
        snapshot_provider=policies,
        observation_tracker=tracker,
        goals=_cases(judge, two=two_goals),
        bounds=NativeSm64EvaluationBounds(
            seeds=seeds,
            max_actions=4 if two_goals else 2,
            max_play_simulated_ms=800 if two_goals else 400,
            max_wall_seconds=30.0,
            action_timeout_seconds=1.0,
            clip_max_frames=clip_max_frames,
            expected_initial_stars=0,
            target_stars=1,
            minimum_successful_seeds=len(seeds),
        ),
        store=store,
        config_hash="sha256:test-config",
        unresolved_critical_alarms=lambda: 2,
        cancellation=token,
        monotonic=selected_clock,
        utc_ms=lambda: next(values),
    )
    return evaluator, store, boot, lease, policies, device


def test_native_suite_records_exact_metrics_seeds_audio_and_reuses_results(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1")
    evaluator, store, boot, lease, policies, device = _evaluator(
        tmp_path,
        judge=judge,
    )

    outcome = evaluator.run_frozen_policy_evaluation(_invocation())
    results = store.results()

    assert len(results) == 2
    assert tuple(result.seed for result in results) == (7, 11)
    assert tuple(result.duration_ms for result in results) == (1_400, 1_400)
    assert tuple(result.boot_to_star_ms for result in results) == (500, 500)
    assert tuple(result.stars_reached for result in results) == (1, 1)
    assert tuple(result.place_graph_coverage for result in results) == (0.5, 0.5)
    assert tuple(result.verdict_agreement for result in results) == (0.5, 0.5)
    assert tuple(result.act_latency_p99_ms for result in results) == (4.0, 8.0)
    assert tuple(result.actor_entropy for result in results) == (1.07, 1.11)
    assert all(result.unresolved_critical_alarms == 2 for result in results)
    assert all(
        tuple(
            (score.family, score.successes, score.attempts)
            for score in result.goal_families
        )
        == (("navigation", 1, 1), ("star", 1, 1))
        for result in results
    )
    assert outcome.counts["actions_executed"] == 8
    assert outcome.counts["evaluations_appended"] == 2
    assert outcome.counts["m1_target_star_successes"] == 2
    assert outcome.counts["m1_threshold_met"] == 1
    assert lease.entries == lease.exits == 1
    assert len(boot.calls) == 5
    assert boot.calls[-1] is None
    assert lease.events[-2:] == ["boot-cleanup", "lease-exit"]
    assert [seed for _env, seed in policies.instances[0].resets] == [7, 7, 11, 11]
    assert [
        int(item[0]) for item in policies.instances[0].audio if item is not None
    ] == [
        10,
        12,
        10,
        12,
        10,
        12,
        10,
        12,
    ]
    assert {action.stick[0] for action in device.actions} == {0.7, 0.1}
    assert policies.instances[0].closed

    reused = evaluator.run_frozen_policy_evaluation(_invocation())

    assert len(store.results()) == 2
    assert reused.counts["actions_executed"] == 0
    assert reused.counts["evaluations_appended"] == 0
    assert reused.counts["evaluations_reused"] == 2
    assert lease.entries == 1
    assert len(boot.calls) == 5
    assert policies.instances[1].closed


def test_configured_m1_play_budget_completes_under_wall_deadline_at_four_x(
    tmp_path: Path,
) -> None:
    config = load_runtime_config(REPO_ROOT / "configs" / "runs" / "sm64_m1.yaml")
    max_wall_seconds = (
        config.acceptance.m1.max_play_seconds / config.device.minimum_speed_x + 300.0
    )
    bounds = NativeSm64EvaluationBounds.from_m1_thresholds(
        config.acceptance.m1,
        max_wall_seconds=max_wall_seconds,
        action_timeout_seconds=30.0,
        clip_max_frames=64,
    )
    assert bounds.max_play_simulated_ms == 600_000
    assert bounds.max_actions == 4_500
    assert bounds.max_wall_seconds == 900.0

    clock = _Clock()

    class _FourXPacedDevice(_Device):
        simulated_ticks_per_chunk = 6
        speed_x = 4.0

        def __init__(self) -> None:
            super().__init__()
            self.trial_started: list[float] = []

        def boot_terminal(self) -> Observation:
            self.trial_started.append(clock.value)
            return super().boot_terminal()

        def write(self, action: Action) -> None:
            assert action.chunk_len == ACTION_CHUNK_LEN
            clock.value += self.simulated_ticks_per_chunk / (
                SM64_NATIVE_HZ * self.speed_x
            )
            super().write(action)

    device = _FourXPacedDevice()

    class _TimedJudge(_Judge):
        def __init__(self) -> None:
            super().__init__("test-judge:v1")
            self.seed_wall_seconds: list[float] = []

        def evaluate(
            self, *args: object, **kwargs: object
        ) -> CheckerVlmEvaluationOutcome:
            outcome = super().evaluate(*args, **kwargs)
            clock.value += 5.0
            self.seed_wall_seconds.append(clock.value - device.trial_started[-1])
            return outcome

    def inference_wall_time() -> None:
        clock.value += 0.1

    judge = _TimedJudge()
    events: list[str] = []
    boot = _Boot(device, events)
    lease = _LeaseFactory(device, events)
    policies = _PolicyProvider(
        ("pact-sha256:" + "c" * 64,),
        on_act=inference_wall_time,
    )
    store = EvaluationStore(tmp_path / "paced-evaluations.sqlite")
    utc_values = iter(range(1_000, 100_000, 1_000))
    evaluator = NativeSm64FrozenPolicyEvaluator(
        boot=boot,
        device_lease=lease,
        snapshot_provider=policies,
        observation_tracker=_TrackerFactory(),
        goals=_cases(judge, two=False),
        bounds=bounds,
        store=store,
        config_hash="sha256:test-config",
        unresolved_critical_alarms=lambda: 0,
        cancellation=CancellationToken(),
        monotonic=clock,
        utc_ms=lambda: next(utc_values),
    )

    outcome = evaluator.run_frozen_policy_evaluation(_invocation())

    actions_per_seed = bounds.max_play_simulated_ms // 200
    assert actions_per_seed == 3_000
    assert outcome.counts["actions_executed"] == actions_per_seed * len(bounds.seeds)
    assert len(store.results()) == len(bounds.seeds) == 5
    assert all(result.duration_ms == 600_300 for result in store.results())
    assert judge.seed_wall_seconds == pytest.approx([455.0] * len(bounds.seeds))
    assert all(value < bounds.max_wall_seconds for value in judge.seed_wall_seconds)


def test_partial_retry_resumes_only_missing_seed_for_same_pinned_policy(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1", fail_calls={2})
    evaluator, store, boot, lease, policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        two_goals=False,
    )

    with pytest.raises(RuntimeError, match="injected judge failure"):
        evaluator.run_frozen_policy_evaluation(_invocation())
    assert tuple(result.seed for result in store.results()) == (7,)

    outcome = evaluator.run_frozen_policy_evaluation(_invocation())

    assert tuple(result.seed for result in store.results()) == (7, 11)
    assert outcome.counts["evaluations_appended"] == 1
    assert outcome.counts["evaluations_reused"] == 1
    assert lease.entries == 2
    assert len(boot.calls) == 5
    assert [seed for policy in policies.instances for _env, seed in policy.resets] == [
        7,
        11,
        11,
    ]


def test_partial_retry_uses_manifest_config_after_current_config_changes(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1", fail_calls={2})
    evaluator, store, _boot, lease, _policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        two_goals=False,
    )
    invocation = _invocation()
    pinned_config_hash = evaluator.config_hash

    with pytest.raises(RuntimeError, match="injected judge failure"):
        evaluator.run_frozen_policy_evaluation(invocation)
    binding = evaluator.run_store.binding(
        invocation,
        config_hash=pinned_config_hash,
    )
    assert binding is not None
    assert binding.config_hash == pinned_config_hash
    assert tuple(result.seed for result in store.results()) == (7,)

    evaluator.config_hash = "sha256:current-non-evaluation-config"
    with pytest.raises(RuntimeDayCycleIntegrityError, match="foreign content"):
        evaluator.run_store.binding(
            invocation,
            config_hash=evaluator.config_hash,
        )
    recovered = evaluator.run_store.recovery_binding(invocation)
    assert recovered == binding

    outcome = evaluator.run_frozen_policy_evaluation(invocation)

    assert tuple(result.seed for result in store.results()) == (7, 11)
    assert {result.config_hash for result in store.results()} == {pinned_config_hash}
    assert outcome.counts["evaluations_appended"] == 1
    assert outcome.counts["evaluations_reused"] == 1
    assert outcome.details["run_manifest_sha256"] == binding.manifest_sha256
    assert lease.entries == 2


def test_partial_retry_rejects_evaluation_suite_drift_across_config_change(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1", fail_calls={2})
    evaluator, store, _boot, lease, _policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        two_goals=False,
    )
    invocation = _invocation()

    with pytest.raises(RuntimeError, match="injected judge failure"):
        evaluator.run_frozen_policy_evaluation(invocation)
    evaluator.config_hash = "sha256:current-evaluation-config"
    evaluator.bounds = NativeSm64EvaluationBounds(
        seeds=evaluator.bounds.seeds,
        max_actions=evaluator.bounds.max_actions + 1,
        max_play_simulated_ms=evaluator.bounds.max_play_simulated_ms,
        max_wall_seconds=evaluator.bounds.max_wall_seconds,
        action_timeout_seconds=evaluator.bounds.action_timeout_seconds,
        clip_max_frames=evaluator.bounds.clip_max_frames,
        expected_initial_stars=evaluator.bounds.expected_initial_stars,
        target_stars=evaluator.bounds.target_stars,
        minimum_successful_seeds=evaluator.bounds.minimum_successful_seeds,
    )

    with pytest.raises(
        RuntimeDayCycleIntegrityError,
        match="pinned native evaluation suite",
    ):
        evaluator.run_frozen_policy_evaluation(invocation)

    assert tuple(result.seed for result in store.results()) == (7,)
    assert lease.entries == 1


def test_bounded_clip_retains_certified_boot_baseline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="baseline and outcome"):
        NativeSm64EvaluationBounds(
            seeds=(1,),
            max_actions=1,
            max_play_simulated_ms=200,
            max_wall_seconds=1.0,
            action_timeout_seconds=0.5,
            clip_max_frames=1,
        )
    judge = _Judge("test-judge:v1")
    evaluator, _store, _boot, _lease, _policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        seeds=(7,),
        two_goals=False,
        clip_max_frames=2,
    )

    evaluator.run_frozen_policy_evaluation(_invocation())

    assert judge.clip_times == [(1_000, 1_400)]


def test_partial_retry_rejects_a_new_live_policy_for_same_invocation(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1", fail_calls={2})
    policies = _PolicyProvider(("pact-sha256:" + "a" * 64, "pact-sha256:" + "b" * 64))
    evaluator, store, boot, lease, policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        policy_provider=policies,
        two_goals=False,
    )
    with pytest.raises(RuntimeError, match="injected judge failure"):
        evaluator.run_frozen_policy_evaluation(_invocation())
    assert len(store.results()) == 1

    with pytest.raises(RuntimeDayCycleIntegrityError, match="pinned frozen policy"):
        evaluator.run_frozen_policy_evaluation(_invocation())

    assert len(store.results()) == 1
    assert len(boot.calls) == 3
    assert lease.entries == 1
    assert all(policy.closed for policy in policies.instances)


def test_partial_retry_asks_durable_provider_for_the_pinned_policy(
    tmp_path: Path,
) -> None:
    class _DurablePolicyProvider(_PolicyProvider):
        def __init__(self) -> None:
            super().__init__(("pact-sha256:" + "a" * 64, "pact-sha256:" + "b" * 64))
            self.bindings: list[NativeEvaluationRunBinding] = []

        def snapshot_for_evaluation(
            self,
            run_store: NativeEvaluationRunStore,
            binding: NativeEvaluationRunBinding | None,
        ) -> tuple[_Policy, str]:
            assert isinstance(run_store, NativeEvaluationRunStore)
            if binding is None:
                return self(), "e" * 64
            self.bindings.append(binding)
            policy = _Policy(binding.policy_id)
            self.instances.append(policy)
            assert binding.snapshot_sha256 is not None
            return policy, binding.snapshot_sha256

    judge = _Judge("test-judge:v1", fail_calls={2})
    policies = _DurablePolicyProvider()
    evaluator, store, _boot, _lease, _policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        policy_provider=policies,
        two_goals=False,
    )

    with pytest.raises(RuntimeError, match="injected judge failure"):
        evaluator.run_frozen_policy_evaluation(_invocation())
    outcome = evaluator.run_frozen_policy_evaluation(_invocation())

    assert tuple(result.seed for result in store.results()) == (7, 11)
    assert outcome.counts["evaluations_appended"] == 1
    assert len(policies.bindings) == 1
    assert policies.bindings[0].policy_id == "pact-sha256:" + "a" * 64
    assert policies.bindings[0].snapshot_sha256 == "e" * 64
    assert len(policies.instances) == 2
    assert all(
        policy.policy_id == "pact-sha256:" + "a" * 64 for policy in policies.instances
    )


def test_partial_retry_restores_policy_and_observation_suite_after_live_changes(
    tmp_path: Path,
) -> None:
    graph = PlaceGraph(tmp_path / "places.sqlite")
    first_embedding = np.zeros((384,), dtype=np.float32)
    first_embedding[0] = 1.0
    second_embedding = np.zeros((384,), dtype=np.float32)
    second_embedding[1] = 1.0
    graph.add_node(
        PlaceNode(
            node_id="castle",
            embedding=first_embedding,
            thumb_ref="artifact:castle",
            name="Castle grounds",
            visits=1,
        ),
        course_id="sm64.castle_grounds",
    )
    tracker_factory = NativeSm64ObservationTrackerFactory(
        _SemanticTrackerEncoder(first_embedding),
        lambda: graph,
        star_reader=_ZeroStarReader(),
        semantic_authority_id="test-semantic:v1",
    )
    judge = _Judge("test-judge:v1", fail_calls={2})
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, _lease, _policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        policy_provider=policies,
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()

    try:
        with pytest.raises(RuntimeError, match="injected judge failure"):
            evaluator.run_frozen_policy_evaluation(invocation)
        initial = evaluator.run_store.binding(
            invocation,
            config_hash=evaluator.config_hash,
        )
        assert initial is not None
        assert initial.observation_snapshot_sha256 is not None
        assert initial.manifest_sha256 == initial.original_manifest_sha256
        assert len(store.results()) == 1

        graph.add_node(
            PlaceNode(
                node_id="first-course",
                embedding=second_embedding,
                thumb_ref="artifact:first-course",
                name="First course",
                visits=1,
            ),
            course_id="sm64.bob_omb_battlefield",
        )
        assert (
            tracker_factory.authority_id
            != evaluator.run_store.restore_observation_snapshot(
                initial.observation_snapshot_sha256
            ).authority_id
        )

        outcome = evaluator.run_frozen_policy_evaluation(invocation)
        recovered = evaluator.run_store.binding(
            invocation,
            config_hash=evaluator.config_hash,
        )

        assert recovered == initial
        assert tuple(result.seed for result in store.results()) == (7, 11)
        assert outcome.counts["evaluations_appended"] == 1
        assert outcome.counts["evaluations_reused"] == 1
        assert outcome.details["suite_sha256"] == initial.suite_sha256
        assert outcome.details["observation_snapshot_sha256"] == (
            initial.observation_snapshot_sha256
        )
        assert policies.bindings[-1] == initial
        assert policies.instances[-1].policy_id == "pact-sha256:" + "a" * 64
    finally:
        graph.close()


def test_legacy_v2_zero_result_retry_appends_repair_after_graph_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = PlaceGraph(tmp_path / "legacy-places.sqlite")
    first_embedding = np.zeros((384,), dtype=np.float32)
    first_embedding[0] = 1.0
    second_embedding = np.zeros((384,), dtype=np.float32)
    second_embedding[1] = 1.0
    graph.add_node(
        PlaceNode(
            node_id="castle",
            embedding=first_embedding,
            thumb_ref="artifact:castle",
            name="Castle grounds",
            visits=1,
        ),
        course_id="sm64.castle_grounds",
    )
    tracker_factory = NativeSm64ObservationTrackerFactory(
        _SemanticTrackerEncoder(first_embedding),
        lambda: graph,
        star_reader=_ZeroStarReader(),
        semantic_authority_id="test-semantic:v1",
    )
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, _lease, _policies, _device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:v1"),
        policy_provider=policies,
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()
    legacy_suite = evaluator._compute_suite_digest(tracker_factory.authority_id)
    legacy_manifest = evaluator.run_store.bind(
        invocation,
        policy_id="pact-sha256:" + "a" * 64,
        suite_sha256=legacy_suite,
        config_hash=evaluator.config_hash,
        snapshot_sha256="e" * 64,
    )
    with sqlite3.connect(evaluator.run_store.path) as connection:
        immutable_before = connection.execute(
            """
            SELECT manifest_json, manifest_sha256
            FROM native_evaluation_runs WHERE invocation_key = ?
            """,
            (invocation.idempotency_key,),
        ).fetchone()
    assert immutable_before is not None
    assert json.loads(immutable_before[0])["version"] == 2
    assert immutable_before[1] == legacy_manifest

    graph.add_node(
        PlaceNode(
            node_id="first-course",
            embedding=second_embedding,
            thumb_ref="artifact:first-course",
            name="First course",
            visits=1,
        ),
        course_id="sm64.bob_omb_battlefield",
    )
    evaluator.run_store = NativeEvaluationRunStore(evaluator.run_store.path)
    legacy_binding = evaluator.run_store.binding(
        invocation,
        config_hash=evaluator.config_hash,
    )
    assert legacy_binding is not None
    pinned_trackers, observation_sha256 = tracker_factory.snapshot_for_evaluation(
        evaluator.run_store,
        None,
    )
    replacement_suite = evaluator._compute_suite_digest(pinned_trackers.authority_id)
    concurrent_errors: list[BaseException] = []
    original_repair = evaluator.run_store.repair_legacy_observation_binding

    def repair_after_concurrent_old_result(*args: object, **kwargs: object) -> object:
        def append_old_result() -> None:
            try:
                store.append(
                    _legacy_result(
                        evaluator,
                        invocation,
                        policy_id="pact-sha256:" + "a" * 64,
                        seed=evaluator.bounds.seeds[0],
                        suite_sha256=legacy_suite,
                    )
                )
            except BaseException as error:
                concurrent_errors.append(error)

        contender = threading.Thread(target=append_old_result)
        contender.start()
        contender.join(timeout=5.0)
        assert not contender.is_alive()
        return original_repair(*args, **kwargs)

    monkeypatch.setattr(
        evaluator.run_store,
        "repair_legacy_observation_binding",
        repair_after_concurrent_old_result,
    )
    outcome = evaluator.run_frozen_policy_evaluation(invocation)
    repaired = evaluator.run_store.binding(
        invocation,
        config_hash=evaluator.config_hash,
    )
    assert repaired is not None
    assert repaired.original_manifest_sha256 == legacy_manifest
    assert repaired.manifest_sha256 != legacy_manifest
    assert repaired.suite_sha256 == replacement_suite
    assert repaired.observation_snapshot_sha256 == observation_sha256
    assert outcome.details["suite_sha256"] == replacement_suite
    assert outcome.details["run_manifest_sha256"] == repaired.manifest_sha256
    assert tuple(result.seed for result in store.results()) == (7, 11)
    assert all(
        result.policy_id == "pact-sha256:" + "a" * 64 for result in store.results()
    )
    assert len(concurrent_errors) == 1
    assert isinstance(concurrent_errors[0], sqlite3.IntegrityError)
    assert "durable absence claim" in str(concurrent_errors[0])
    with sqlite3.connect(evaluator.run_store.path) as connection:
        immutable_after = connection.execute(
            """
            SELECT manifest_json, manifest_sha256
            FROM native_evaluation_runs WHERE invocation_key = ?
            """,
            (invocation.idempotency_key,),
        ).fetchone()
        repair_rows = connection.execute(
            """
            SELECT repair_json, repair_sha256
            FROM native_evaluation_run_repairs WHERE invocation_key = ?
            """,
            (invocation.idempotency_key,),
        ).fetchall()
    assert immutable_after == immutable_before
    assert len(repair_rows) == 1
    repair_payload = json.loads(repair_rows[0][0])
    assert repair_payload["base_manifest_sha256"] == legacy_manifest
    assert repair_payload["superseded_suite_sha256"] == legacy_suite
    assert repair_payload["replacement_suite_sha256"] == replacement_suite
    graph.close()


def test_repaired_legacy_v2_zero_result_retry_uses_pinned_config_after_drift(
    tmp_path: Path,
) -> None:
    graph, tracker_factory, second_embedding = _durable_tracker(
        tmp_path / "repaired-retry-places.sqlite"
    )
    judge = _Judge("test-judge:v1", fail_calls={1})
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, lease, _policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        policy_provider=policies,
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()
    pinned_config_hash = evaluator.config_hash
    legacy_suite = evaluator._compute_suite_digest(tracker_factory.authority_id)
    legacy_manifest = evaluator.run_store.bind(
        invocation,
        policy_id="pact-sha256:" + "a" * 64,
        suite_sha256=legacy_suite,
        config_hash=pinned_config_hash,
        snapshot_sha256="e" * 64,
    )
    graph.add_node(
        PlaceNode(
            node_id="first-course",
            embedding=second_embedding,
            thumb_ref="artifact:first-course",
            name="First course",
            visits=1,
        ),
        course_id="sm64.bob_omb_battlefield",
    )

    try:
        with pytest.raises(RuntimeError, match="injected judge failure"):
            evaluator.run_frozen_policy_evaluation(invocation)

        assert store.results() == ()
        repaired = evaluator.run_store.binding(
            invocation,
            config_hash=pinned_config_hash,
        )
        assert repaired is not None
        assert repaired.config_hash == pinned_config_hash
        assert repaired.original_manifest_sha256 == legacy_manifest
        assert repaired.manifest_sha256 != legacy_manifest
        assert repaired.evaluation_absence_claim_id is not None
        assert repaired.evaluation_absence_claim_sha256 is not None
        with sqlite3.connect(evaluator.run_store.path) as connection:
            base_before = connection.execute(
                """
                SELECT CAST(manifest_json AS BLOB),
                       CAST(manifest_sha256 AS BLOB)
                FROM native_evaluation_runs WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
            repair_before = connection.execute(
                """
                SELECT CAST(repair_json AS BLOB),
                       CAST(repair_sha256 AS BLOB)
                FROM native_evaluation_run_repairs WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
        with sqlite3.connect(store.path) as connection:
            absence_before = connection.execute(
                """
                SELECT claim_json, claim_sha256
                FROM evaluation_result_absence_claims WHERE claim_id = ?
                """,
                (repaired.evaluation_absence_claim_id,),
            ).fetchone()
        assert base_before is not None
        assert repair_before is not None
        assert absence_before is not None

        evaluator.config_hash = "sha256:current-after-repair"
        recovered = evaluator.run_store.recovery_binding(invocation)
        assert recovered == repaired

        outcome = evaluator.run_frozen_policy_evaluation(invocation)

        results = store.results()
        assert tuple(result.seed for result in results) == evaluator.bounds.seeds
        assert {result.config_hash for result in results} == {pinned_config_hash}
        assert outcome.counts["evaluations_appended"] == len(evaluator.bounds.seeds)
        assert outcome.counts["evaluations_reused"] == 0
        assert outcome.details["run_manifest_sha256"] == repaired.manifest_sha256
        assert lease.entries == 2
        with sqlite3.connect(evaluator.run_store.path) as connection:
            base_after = connection.execute(
                """
                SELECT CAST(manifest_json AS BLOB),
                       CAST(manifest_sha256 AS BLOB)
                FROM native_evaluation_runs WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
            repair_after = connection.execute(
                """
                SELECT CAST(repair_json AS BLOB),
                       CAST(repair_sha256 AS BLOB)
                FROM native_evaluation_run_repairs WHERE invocation_key = ?
                """,
                (invocation.idempotency_key,),
            ).fetchone()
        with sqlite3.connect(store.path) as connection:
            absence_after = connection.execute(
                """
                SELECT claim_json, claim_sha256
                FROM evaluation_result_absence_claims WHERE claim_id = ?
                """,
                (repaired.evaluation_absence_claim_id,),
            ).fetchone()
        assert base_after == base_before
        assert repair_after == repair_before
        assert absence_after == absence_before
    finally:
        graph.close()


def test_repaired_zero_result_suite_migrates_append_only_before_device_lease(
    tmp_path: Path,
) -> None:
    graph, tracker_factory, second_embedding = _durable_tracker(
        tmp_path / "suite-migration-places.sqlite"
    )
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, lease, _policies, _device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:five-second-authority"),
        policy_provider=policies,
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()
    policy_id = "pact-sha256:" + "a" * 64
    base_suite = evaluator._compute_suite_digest(tracker_factory.authority_id)
    base_manifest = evaluator.run_store.bind(
        invocation,
        policy_id=policy_id,
        suite_sha256=base_suite,
        config_hash=evaluator.config_hash,
        snapshot_sha256="e" * 64,
    )
    graph.add_node(
        PlaceNode(
            node_id="first-course",
            embedding=second_embedding,
            thumb_ref="artifact:first-course",
            name="First course",
            visits=1,
        ),
        course_id="sm64.bob_omb_battlefield",
    )
    pinned_trackers, observation_sha256 = tracker_factory.snapshot_for_evaluation(
        evaluator.run_store, None
    )
    repaired_suite = evaluator._compute_suite_digest(pinned_trackers.authority_id)
    legacy_evaluation_ids = tuple(
        sorted(
            evaluator._evaluation_id(
                invocation,
                policy_id,
                seed,
                base_suite,
            )
            for seed in evaluator.bounds.seeds
        )
    )
    legacy_claim_id = f"test-legacy-v2-repair:{base_manifest}"
    legacy_claim_sha256 = store.claim_results_absent(
        claim_id=legacy_claim_id,
        evaluation_ids=legacy_evaluation_ids,
        reason="legacy-v2-zero-result-suite-rebind",
    )
    base_binding = evaluator.run_store.recovery_binding(invocation)
    assert base_binding is not None
    repaired = evaluator.run_store.repair_legacy_observation_binding(
        invocation,
        binding=base_binding,
        replacement_suite_sha256=repaired_suite,
        observation_snapshot_sha256=observation_sha256,
        config_hash=evaluator.config_hash,
        evaluation_absence_claim_id=legacy_claim_id,
        evaluation_absence_claim_sha256=legacy_claim_sha256,
        legacy_evaluation_ids=legacy_evaluation_ids,
    )
    assert repaired.original_manifest_sha256 == base_manifest
    assert repaired.suite_sha256 == repaired_suite
    assert repaired.suite_migrations == ()
    assert store.results() == ()

    with sqlite3.connect(evaluator.run_store.path) as connection:
        immutable_before = (
            connection.execute(
                "SELECT CAST(manifest_json AS BLOB), "
                "CAST(manifest_sha256 AS BLOB) FROM native_evaluation_runs"
            ).fetchall(),
            connection.execute(
                "SELECT CAST(repair_json AS BLOB), "
                "CAST(repair_sha256 AS BLOB) "
                "FROM native_evaluation_run_repairs"
            ).fetchall(),
        )
    with sqlite3.connect(store.path) as connection:
        legacy_claim_before = connection.execute(
            "SELECT CAST(claim_json AS BLOB), CAST(claim_sha256 AS BLOB) "
            "FROM evaluation_result_absence_claims WHERE claim_id = ?",
            (legacy_claim_id,),
        ).fetchone()

    evaluator.suite_migration_compatibility = NativeSm64EvaluationSuiteCompatibility(
        authority_id="test:five-second-to-configured-budget-v1",
        superseded_goal_authority_ids=tuple(
            goal.judge.authority_id for goal in evaluator.goals
        ),
        superseded_max_wall_seconds=evaluator.bounds.max_wall_seconds,
    )
    evaluator.goals = _cases(_Judge("test-judge:configured-authority"), two=False)
    evaluator.bounds = replace(
        evaluator.bounds,
        max_wall_seconds=evaluator.bounds.max_wall_seconds + 90.0,
    )
    replacement_suite = evaluator._compute_suite_digest(pinned_trackers.authority_id)
    assert replacement_suite not in {base_suite, repaired_suite}
    with pytest.raises(
        RuntimeDayCycleIntegrityError,
        match="manifest names foreign content",
    ):
        evaluator.run_store.binding(
            invocation,
            config_hash=evaluator.config_hash,
            suite_sha256=replacement_suite,
        )

    outcome = evaluator.run_frozen_policy_evaluation(invocation)
    migrated = evaluator.run_store.binding(
        invocation,
        config_hash=evaluator.config_hash,
        suite_sha256=replacement_suite,
    )
    assert migrated is not None
    assert migrated.original_manifest_sha256 == base_manifest
    assert migrated.suite_sha256 == replacement_suite
    assert len(migrated.suite_migrations) == 1
    migration = migrated.suite_migrations[0]
    assert migration.predecessor_manifest_sha256 == repaired.manifest_sha256
    assert migration.superseded_suite_sha256 == repaired_suite
    assert migration.replacement_suite_sha256 == replacement_suite
    assert migration.compatibility_authority_id == (
        "test:five-second-to-configured-budget-v1"
    )
    assert migration.superseded_seeds == (7, 11)
    assert policies.bindings[-1] == migrated
    assert outcome.details["run_manifest_sha256"] == migrated.manifest_sha256
    assert outcome.details["suite_sha256"] == replacement_suite
    assert lease.entries == 1

    with sqlite3.connect(evaluator.run_store.path) as connection:
        immutable_after = (
            connection.execute(
                "SELECT CAST(manifest_json AS BLOB), "
                "CAST(manifest_sha256 AS BLOB) FROM native_evaluation_runs"
            ).fetchall(),
            connection.execute(
                "SELECT CAST(repair_json AS BLOB), "
                "CAST(repair_sha256 AS BLOB) "
                "FROM native_evaluation_run_repairs"
            ).fetchall(),
        )
        assert connection.execute(
            "SELECT count(*) FROM native_evaluation_suite_migrations"
        ).fetchone() == (1,)
    with sqlite3.connect(store.path) as connection:
        legacy_claim_after = connection.execute(
            "SELECT CAST(claim_json AS BLOB), CAST(claim_sha256 AS BLOB) "
            "FROM evaluation_result_absence_claims WHERE claim_id = ?",
            (legacy_claim_id,),
        ).fetchone()
    assert immutable_after == immutable_before
    assert legacy_claim_after == legacy_claim_before

    with pytest.raises(sqlite3.IntegrityError, match="durable absence claim"):
        store.append(
            _legacy_result(
                evaluator,
                invocation,
                policy_id=policy_id,
                seed=evaluator.bounds.seeds[0],
                suite_sha256=repaired_suite,
            )
        )
    reused = evaluator.run_frozen_policy_evaluation(invocation)
    assert reused.counts["evaluations_reused"] == len(evaluator.bounds.seeds)
    assert reused.counts["evaluations_appended"] == 0
    assert lease.entries == 1
    with sqlite3.connect(evaluator.run_store.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM native_evaluation_suite_migrations"
        ).fetchone() == (1,)
    graph.close()


def test_suite_migration_rejects_seed_shrink_before_fence_or_device_lease(
    tmp_path: Path,
) -> None:
    graph, tracker_factory, _second_embedding = _durable_tracker(
        tmp_path / "suite-migration-seed-shrink-places.sqlite"
    )
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, lease, _policies, _device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:five-second-authority"),
        policy_provider=policies,
        seeds=(7, 11),
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()
    policy_id = "pact-sha256:" + "a" * 64

    try:
        pinned_trackers, observation_sha256 = tracker_factory.snapshot_for_evaluation(
            evaluator.run_store, None
        )
        superseded_suite = evaluator._compute_suite_digest(pinned_trackers.authority_id)
        evaluator.run_store.bind(
            invocation,
            policy_id=policy_id,
            suite_sha256=superseded_suite,
            config_hash=evaluator.config_hash,
            snapshot_sha256="e" * 64,
            observation_snapshot_sha256=observation_sha256,
        )
        store.append(
            _legacy_result(
                evaluator,
                invocation,
                policy_id=policy_id,
                seed=11,
                suite_sha256=superseded_suite,
            )
        )
        evaluator.suite_migration_compatibility = (
            NativeSm64EvaluationSuiteCompatibility(
                authority_id="test:five-second-to-configured-budget-v1",
                superseded_goal_authority_ids=tuple(
                    goal.judge.authority_id for goal in evaluator.goals
                ),
                superseded_max_wall_seconds=evaluator.bounds.max_wall_seconds,
            )
        )
        evaluator.goals = _cases(
            _Judge("test-judge:configured-authority"),
            two=False,
        )
        evaluator.bounds = replace(
            evaluator.bounds,
            seeds=(7,),
            minimum_successful_seeds=1,
            max_wall_seconds=evaluator.bounds.max_wall_seconds + 90.0,
        )

        with pytest.raises(
            RuntimeDayCycleIntegrityError,
            match="predecessor suite payload does not match its digest",
        ):
            evaluator.run_frozen_policy_evaluation(invocation)

        assert lease.entries == 0
        assert tuple(result.seed for result in store.results()) == (11,)
        with sqlite3.connect(evaluator.run_store.path) as connection:
            assert connection.execute(
                "SELECT count(*) FROM native_evaluation_suite_migrations"
            ).fetchone() == (0,)
        with sqlite3.connect(store.path) as connection:
            assert connection.execute(
                "SELECT count(*) FROM evaluation_result_absence_claims"
            ).fetchone() == (0,)
    finally:
        graph.close()


def test_legacy_v2_repair_rejects_partial_results(tmp_path: Path) -> None:
    graph, tracker_factory, _second_embedding = _durable_tracker(
        tmp_path / "partial-places.sqlite"
    )
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, _lease, _policies, _device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:v1"),
        policy_provider=policies,
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()
    policy_id = "pact-sha256:" + "a" * 64
    legacy_suite = evaluator._compute_suite_digest(tracker_factory.authority_id)
    evaluator.run_store.bind(
        invocation,
        policy_id=policy_id,
        suite_sha256=legacy_suite,
        config_hash=evaluator.config_hash,
        snapshot_sha256="e" * 64,
    )
    store.append(
        _legacy_result(
            evaluator,
            invocation,
            policy_id=policy_id,
            seed=evaluator.bounds.seeds[0],
            suite_sha256=legacy_suite,
        )
    )
    with pytest.raises(RuntimeDayCycleIntegrityError, match="partial results exist"):
        evaluator.run_frozen_policy_evaluation(invocation)

    with sqlite3.connect(evaluator.run_store.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM native_evaluation_run_repairs"
        ).fetchone() == (0,)
    with sqlite3.connect(store.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM evaluation_result_absence_claims"
        ).fetchone() == (0,)
    graph.close()


def test_complete_legacy_v2_retry_reuses_results_without_suite_repair(
    tmp_path: Path,
) -> None:
    graph, tracker_factory, second_embedding = _durable_tracker(
        tmp_path / "complete-places.sqlite"
    )
    policies = _RetainingPolicyProvider()
    evaluator, store, _boot, lease, _policies, _device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:v1"),
        policy_provider=policies,
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    invocation = _invocation()
    policy_id = "pact-sha256:" + "a" * 64
    legacy_suite = evaluator._compute_suite_digest(tracker_factory.authority_id)
    legacy_manifest = evaluator.run_store.bind(
        invocation,
        policy_id=policy_id,
        suite_sha256=legacy_suite,
        config_hash=evaluator.config_hash,
        snapshot_sha256="e" * 64,
    )
    for seed in evaluator.bounds.seeds:
        store.append(
            _legacy_result(
                evaluator,
                invocation,
                policy_id=policy_id,
                seed=seed,
                suite_sha256=legacy_suite,
            )
        )
    graph.add_node(
        PlaceNode(
            node_id="first-course",
            embedding=second_embedding,
            thumb_ref="artifact:first-course",
            name="First course",
            visits=1,
        ),
        course_id="sm64.bob_omb_battlefield",
    )

    outcome = evaluator.run_frozen_policy_evaluation(invocation)

    assert outcome.counts["evaluations_reused"] == len(evaluator.bounds.seeds)
    assert outcome.counts["evaluations_appended"] == 0
    assert outcome.details["suite_sha256"] == legacy_suite
    assert outcome.details["observation_snapshot_sha256"] is None
    assert outcome.details["run_manifest_sha256"] == legacy_manifest
    assert lease.entries == 0
    with sqlite3.connect(evaluator.run_store.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM native_evaluation_run_repairs"
        ).fetchone() == (0,)
    with sqlite3.connect(store.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM evaluation_result_absence_claims"
        ).fetchone() == (0,)
    graph.close()


def test_observation_parent_flush_failure_precedes_manifest_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph, tracker_factory, _second_embedding = _durable_tracker(
        tmp_path / "flush-places.sqlite"
    )
    evaluator, store, _boot, _lease, _policies, _device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:v1"),
        policy_provider=_RetainingPolicyProvider(),
        two_goals=False,
    )
    evaluator.observation_tracker = tracker_factory
    flush_calls: list[Path] = []

    def fail_parent_flush(path: Path) -> None:
        flush_calls.append(path)
        assert tuple(path.glob("[0-9a-f]*.json"))
        assert not tuple(path.glob(".native-observation-*.json"))
        raise OSError("injected parent directory flush failure")

    monkeypatch.setattr(
        native_evaluation_module,
        "_fsync_directory",
        fail_parent_flush,
    )
    with pytest.raises(OSError, match="parent directory flush failure"):
        evaluator.run_frozen_policy_evaluation(_invocation())

    assert flush_calls == [evaluator.run_store.snapshot_directory]
    assert store.results() == ()
    with sqlite3.connect(evaluator.run_store.path) as connection:
        assert connection.execute(
            "SELECT count(*) FROM native_evaluation_runs"
        ).fetchone() == (0,)
        assert connection.execute(
            "SELECT count(*) FROM native_evaluation_run_repairs"
        ).fetchone() == (0,)
    graph.close()


def test_live_snapshot_retry_restores_durable_weights_after_learner_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "autodidact.orchestrator.native_sm64_evaluation.select_cuda_device_by_name",
        lambda _name, *, occurrence: torch.device("cpu"),
    )
    config = WorldModelConfig(
        act_embedding_dim=8,
        audio_embedding_dim=2,
        action_dim=18,
        dino_target_dim=6,
        deter_dim=16,
        stoch_groups=2,
        stoch_classes=4,
        hidden_dim=24,
        head_hidden_dim=24,
        head_layers=1,
        decoder_seed_channels=16,
        batch_size=2,
        sequence_length=4,
        precision="float32",
    )
    registry = RewardRegistry()
    pipeline = PActPipeline(
        nn.Linear(1, config.act_embedding_dim),
        GoalConditionedActor(
            config.latent_dim,
            hidden_dim=24,
            hidden_layers=1,
        ),
        WorldModelActStepper(WorldModel(config, registry)),
        device="cpu",
    )
    update_count = [17]
    provider = LivePActSnapshotProvider(
        pipeline,
        lambda: update_count[0],
        gpu_name="test named GPU",
        max_batch_size=1,
    )
    store = NativeEvaluationRunStore(tmp_path / "native-runs.sqlite")
    suite_sha256 = "9" * 64
    invocation = _invocation()

    first, artifact_sha256 = provider.snapshot_for_evaluation(store, None)
    original_policy_id = first.policy_id
    original_actor = {
        name: value.detach().clone()
        for name, value in first._modules["actor"].state_dict().items()
    }
    store.bind(
        invocation,
        policy_id=original_policy_id,
        suite_sha256=suite_sha256,
        config_hash="sha256:test-config",
        snapshot_sha256=artifact_sha256,
    )
    first.close()

    with torch.no_grad():
        for parameter in pipeline.actor.parameters():
            parameter.add_(3.0)
    update_count[0] = 99

    reopened = NativeEvaluationRunStore(store.path)
    binding = reopened.binding(
        invocation,
        suite_sha256=suite_sha256,
        config_hash="sha256:test-config",
    )
    assert binding is not None
    restored, restored_sha256 = provider.snapshot_for_evaluation(reopened, binding)
    try:
        assert restored_sha256 == artifact_sha256
        assert restored.policy_id == original_policy_id
        assert restored.update_count == 17
        assert reopened.snapshot_path(artifact_sha256).is_file()
        for name, value in restored._modules["actor"].state_dict().items():
            torch.testing.assert_close(value, original_actor[name], rtol=0.0, atol=0.0)
    finally:
        restored.close()

    artifact = reopened.snapshot_path(artifact_sha256)
    corrupted = bytearray(artifact.read_bytes())
    corrupted[-1] ^= 0x01
    artifact.write_bytes(corrupted)
    with pytest.raises(RuntimeDayCycleIntegrityError, match="failed its digest"):
        provider.snapshot_for_evaluation(reopened, binding)


def test_primary_failure_and_cleanup_failure_still_exit_lease_and_policy(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1")
    evaluator, store, _boot, lease, policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        seeds=(7,),
        two_goals=False,
        fail_cleanup=True,
    )

    with pytest.raises(NativeSm64EvaluationCleanupError, match="certified boot"):
        evaluator.run_frozen_policy_evaluation(_invocation())

    assert len(store.results()) == 1
    assert lease.entries == lease.exits == 1
    assert lease.events[-1] == "lease-exit"
    assert policies.instances[0].closed


def test_evaluation_cleanup_error_retains_primary_and_cleanup_failures(
    tmp_path: Path,
) -> None:
    judge = _Judge("test-judge:v1", fail_calls={1})
    evaluator, store, _boot, lease, policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        seeds=(7,),
        two_goals=False,
        fail_cleanup=True,
    )

    with pytest.raises(NativeSm64EvaluationCleanupError) as caught:
        evaluator.run_frozen_policy_evaluation(_invocation())

    error = caught.value
    assert isinstance(error.primary_failure, RuntimeError)
    assert str(error.primary_failure) == "injected judge failure"
    assert tuple(str(item) for item in error.cleanup_failures) == (
        "cleanup boot failed",
    )
    assert error.__cause__ is error.cleanup_failures[0]
    assert "injected judge failure" in str(error)
    assert "cleanup boot failed" in str(error)
    assert not store.results()
    assert lease.entries == lease.exits == 1
    assert policies.instances[0].closed


def test_frozen_snapshot_cleanup_error_retains_every_shutdown_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingService:
        def close(self, *, wait: bool) -> None:
            assert wait
            raise RuntimeError("service close failed")

    class _FailingModule:
        def to(self, *, device: str) -> None:
            assert device == "cpu"
            raise OSError("module transfer failed")

    snapshot = object.__new__(FrozenPActSnapshot)
    snapshot._closed = False
    snapshot._service = _FailingService()
    snapshot._modules = {"test": _FailingModule()}
    snapshot._env_ids = set()
    snapshot.pipeline = SimpleNamespace(actor=object())

    def fail_frozen_check() -> None:
        raise RuntimeDayCycleIntegrityError("frozen digest changed")

    monkeypatch.setattr(snapshot, "assert_frozen", fail_frozen_check)

    with pytest.raises(NativeSm64EvaluationCleanupError) as caught:
        snapshot.close()

    error = caught.value
    assert isinstance(error.primary_failure, RuntimeError)
    assert str(error.primary_failure) == "service close failed"
    assert tuple(str(item) for item in error.cleanup_failures) == (
        "frozen digest changed",
        "module transfer failed",
    )
    assert error.__cause__ is error.primary_failure
    assert "service close failed" in str(error)
    assert "frozen digest changed" in str(error)
    assert "module transfer failed" in str(error)


def test_shared_cancellation_is_observed_between_policy_and_device_action(
    tmp_path: Path,
) -> None:
    token = CancellationToken()
    policies = _PolicyProvider(
        ("pact-sha256:" + "d" * 64,),
        on_act=token.cancel,
    )
    evaluator, store, boot, lease, policies, device = _evaluator(
        tmp_path,
        judge=_Judge("test-judge:v1"),
        policy_provider=policies,
        seeds=(7,),
        two_goals=False,
        cancellation=token,
    )

    with pytest.raises(
        NativeSm64EvaluationCancelled, match="before native device action"
    ):
        evaluator.run_frozen_policy_evaluation(_invocation())

    assert not store.results()
    assert not device.actions
    assert len(boot.calls) == 2
    assert boot.calls[-1] is None
    assert lease.entries == lease.exits == 1
    assert policies.instances[0].closed


def test_wall_bound_is_checked_after_judgment_and_cleanup_still_runs(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    judge = _Judge("test-judge:v1", clock=clock)
    evaluator, store, boot, lease, policies, _device = _evaluator(
        tmp_path,
        judge=judge,
        seeds=(7,),
        two_goals=False,
        clock=clock,
    )

    with pytest.raises(NativeSm64EvaluationError, match="checker/VLM judgment"):
        evaluator.run_frozen_policy_evaluation(_invocation())

    assert not store.results()
    assert len(boot.calls) == 2
    assert lease.entries == lease.exits == 1
    assert policies.instances[0].closed


def test_boot_record_executable_identity_is_derived_not_caller_claimed(
    tmp_path: Path,
) -> None:
    device = _Device()
    boot = _Boot(device, [], valid_digest=False)
    tracker = _TrackerFactory()
    store = EvaluationStore(tmp_path / "evaluations.sqlite")

    with pytest.raises(RuntimeDayCycleIntegrityError, match="executable identity"):
        NativeSm64FrozenPolicyEvaluator(
            boot=boot,
            device_lease=_LeaseFactory(device, []),
            snapshot_provider=_PolicyProvider(("policy",)),
            observation_tracker=tracker,
            goals=_cases(_Judge("judge"), two=False),
            bounds=NativeSm64EvaluationBounds(
                seeds=(1,),
                max_actions=1,
                max_play_simulated_ms=200,
                max_wall_seconds=1.0,
                action_timeout_seconds=0.5,
            ),
            store=store,
            config_hash="config",
            unresolved_critical_alarms=lambda: 0,
        )


def test_state_digest_handles_scalar_buffers_and_seeded_actor_is_local() -> None:
    module = nn.Module()
    module.register_buffer("scalar", torch.tensor(3.0))
    assert len(_module_state_digest({"module": module})) == 64

    base = GoalConditionedActor(
        4,
        hidden_dim=8,
        hidden_layers=1,
    )
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.zero_()
    actor = _SeededEvaluationActor(base)
    latent = torch.zeros((1, 4), dtype=torch.float32)
    goal = torch.zeros((1, GOAL_TOKEN_DIM), dtype=torch.float32)
    global_state = torch.random.get_rng_state().clone()

    def draw(seed: int) -> torch.Tensor:
        actor.seed_env("eval", seed)
        actor.activate("eval")
        try:
            return (
                actor(latent, goal)
                .sample(straight_through=False)
                .action.detach()
                .clone()
            )
        finally:
            actor.deactivate()

    first = draw(7)
    repeated = draw(7)
    different = draw(8)

    torch.testing.assert_close(first, repeated, rtol=0.0, atol=0.0)
    assert not torch.equal(first, different)
    torch.testing.assert_close(torch.random.get_rng_state(), global_state)


def test_place_tracker_binds_semantic_ocr_and_graph_snapshot(tmp_path: Path) -> None:
    graph = PlaceGraph(tmp_path / "places.sqlite")
    embedding = np.zeros((384,), dtype=np.float32)
    embedding[0] = 1.0
    graph.add_node(
        PlaceNode(
            node_id="castle",
            embedding=embedding,
            thumb_ref="artifact:castle",
            name="Castle grounds",
            visits=1,
        ),
        course_id="sm64.castle_grounds",
    )

    class _Semantic:
        def encode_places(self, frames: np.ndarray) -> np.ndarray:
            assert frames.shape == (1, 360, 640, 3)
            return embedding[None, :]

    class _Stars:
        authority_id = "test-stars:v1"

        def read_star_count(self, observation: Observation) -> int:
            return 0

    try:
        tracker = NativeSm64ObservationTracker(
            _Semantic(),
            graph,
            star_reader=_Stars(),
            semantic_authority_id="test-semantic:v1",
        )
        assert tracker.observe(_observation(1_000, high=True)) == 0
        assert tracker.place_graph_coverage() == 1.0
        assert tracker.authority_id.startswith("sm64-observation-sha256:")
    finally:
        graph.close()


def test_hud_vlm_evaluation_judge_is_capture_only_and_fail_closed() -> None:
    goal = _goal(
        "goal_hud",
        checker_id=SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID,
    ).model_copy(
        update={
            "predicate": GoalPredicate(
                checker_id=SM64_HUD_STAR_DELTA_EVALUATION_CHECKER_ID,
                params={"minimum_delta": 1},
            )
        }
    )
    expected = Verdict(
        goal_id=goal.goal_id,
        episode_id="episode-eval",
        result="undecided",
        confidence=0.5,
        source="vlm",
        evidence=(VerdictEvidence(t_ms=200, note="blank clip is ambiguous"),),
        flips=0,
    )

    def http(_request: object) -> HttpResponse:
        envelope = {
            "choices": [
                {"message": {"content": json.dumps(expected.model_dump(mode="json"))}}
            ]
        }
        return HttpResponse(
            status_code=200,
            body=json.dumps(envelope).encode("utf-8"),
        )

    client = CultureClient(
        load_culture_model_spec(REPO_ROOT / "configs" / "models.yaml"),
        http=http,
    )
    judge = Sm64HudOcrVlmEvaluationJudge(client, monotonic=lambda: 0.0)
    frames = np.zeros((2, 90, 160, 3), dtype=np.uint8)
    from autodidact.culture.judges import PixelClip

    outcome = judge.evaluate(
        goal,
        "episode-eval",
        PixelClip(frames, (100, 200)),
        reward_step=2,
        timeout_seconds=2.0,
        cancellation=CancellationToken(),
    )

    assert outcome.checker.source == "checker"
    assert outcome.checker.result == "undecided"
    assert outcome.vlm == expected
    assert outcome.agrees
    assert tuple(item[0] for item in judge._capture.items) == (expected,)
