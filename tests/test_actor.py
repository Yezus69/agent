from __future__ import annotations

import gc
import hashlib
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from autodidact.actor import (
    ACTION_CHUNK_LEN,
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    ActorConfig,
    GoalConditionedActor,
    GoalToken,
    ImaginationTrainer,
    LatentBatch,
    PActPipeline,
    PActRequest,
    PActService,
    TwoHotCritic,
    VerifiedSelfImitationBatch,
    WorldModelActStepper,
    WorldModelImaginationDynamics,
    action_vectors_to_contracts,
    contracts_to_action_vectors,
    lambda_returns,
    latency_percentile_ms,
    load_actor_config,
    select_cuda_device_by_name,
    self_imitation_weight,
    symexp,
    symlog,
    twohot_decode,
    twohot_encode,
)
from autodidact.contracts import (
    Action,
    EpisodeMeta,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.reward_registry import (
    RewardRegistry,
    VLMVerdictSource,
)
from autodidact.substrate import build_act_encoder, build_audio_encoder
from autodidact.worldmodel import WorldModel, WorldModelConfig
from autodidact.worldmodel.replay import ReplayStore, TrainingSignals
from ci_guards.acceptance import threshold


def _episode_meta() -> EpisodeMeta:
    return EpisodeMeta(
        episode_id="ep_internal_success",
        source="director_seed",
        config_hash="fixture-config",
        adapter="offline-fixture",
        speed_x=1.0,
        save_slot_origin=None,
    )


def _verdict(result: str = "achieved") -> Verdict:
    return Verdict(
        goal_id="g_fixture",
        episode_id="ep_internal_success",
        result=result,
        confidence=1.0,
        source="checker",
        evidence=(VerdictEvidence(t_ms=100, note="offline checker evidence"),),
        flips=0,
    )


def _tiny_models(latent_dim: int = 12):
    actor = GoalConditionedActor(
        latent_dim,
        hidden_dim=48,
        hidden_layers=2,
    )
    critic = TwoHotCritic(
        latent_dim,
        hidden_dim=48,
        hidden_layers=2,
        bins=31,
        value_low=-8.0,
        value_high=8.0,
    )
    return actor, critic


def test_actor_config_and_production_actor_size() -> None:
    config = load_actor_config()
    assert config == ActorConfig()
    actor = GoalConditionedActor(config.latent_dim)
    assert 9_000_000 <= actor.parameter_count <= 11_000_000
    assert actor.chunk_len == ACTION_CHUNK_LEN


@pytest.mark.parametrize(
    ("field", "value", "exception", "message"),
    (
        ("critic_bins", 1, ValueError, "at least two"),
        ("critic_value_low", True, TypeError, "real number"),
        ("critic_value_high", False, TypeError, "real number"),
        ("critic_value_low", float("nan"), ValueError, "finite"),
        ("critic_value_high", float("inf"), ValueError, "finite"),
    ),
)
def test_actor_config_rejects_invalid_critic_support_at_construction(
    field: str,
    value: object,
    exception: type[Exception],
    message: str,
) -> None:
    with pytest.raises(exception, match=message):
        replace(ActorConfig(), **{field: value})


def test_goal_token_layout_and_goal_conditioning_probe() -> None:
    torch.manual_seed(7)
    token = GoalToken(
        skill_embedding=torch.zeros(2, 64),
        egocentric_params=torch.zeros(2, 16),
        style=torch.zeros(2, 8),
        text_embedding=torch.zeros(2, 256),
    ).tensor()
    assert token.shape == (2, GOAL_TOKEN_DIM)
    assert GoalToken.split(token).tensor().data_ptr() != token.data_ptr()

    actor = GoalConditionedActor(10, hidden_dim=64, hidden_layers=2)
    latent = torch.randn(1, 10).expand(2, -1)
    goals = token.clone()
    goals[1, :64] = 3.0
    output = actor(latent, goals).mean_action
    difference = torch.linalg.vector_norm(output[0] - output[1]).item()
    assert difference > 1e-4


def test_pad_action_distribution_emits_chunk_four_contracts() -> None:
    actor, _critic = _tiny_models()
    distribution = actor(torch.randn(3, 12), torch.randn(3, GOAL_TOKEN_DIM))
    sample = distribution.sample(straight_through=True)
    assert sample.action.shape == (3, PAD_ACTION_DIM)
    assert sample.log_probability.shape == (3,)
    assert torch.all(sample.action[:, :2].abs() <= 1.0)
    assert torch.all((sample.action[:, 2:] == 0.0) | (sample.action[:, 2:] == 1.0))
    contracts = action_vectors_to_contracts(sample.action)
    assert all(type(item) is Action and item.chunk_len == 4 for item in contracts)


def test_twohot_critic_and_lambda_return_math() -> None:
    target = torch.tensor([-100.0, -1.0, 0.0, 2.0, 100.0])
    bins = torch.linspace(-8.0, 8.0, 31)
    encoded = twohot_encode(target, bins)
    assert torch.allclose(encoded.sum(dim=-1), torch.ones_like(target))
    decoded = twohot_decode(torch.log(encoded.clamp_min(1e-8)), bins)
    assert torch.allclose(decoded[1:4], target[1:4], atol=0.12, rtol=0.05)
    assert torch.allclose(symexp(symlog(target)), target, atol=1e-4, rtol=1e-5)

    credit_values = torch.tensor([[1.0, 1.0, 1.0]])
    state_values = torch.zeros(1, 4)
    discounts = torch.ones(1, 3)
    returns = lambda_returns(
        credit_values,
        state_values,
        discounts,
        lambda_=1.0,
    )
    assert torch.equal(returns, torch.tensor([[3.0, 2.0, 1.0]]))


def test_imagination_batch_rejects_nonfinite_and_invalid_continuation() -> None:
    actor, critic = _tiny_models()
    trainer = ImaginationTrainer(actor, critic, horizon=15)
    latents = torch.zeros(2, 16, 12)
    goals = torch.zeros(2, GOAL_TOKEN_DIM)
    actions = torch.zeros(2, 15, PAD_ACTION_DIM)
    continuation = torch.ones(2, 15)
    registry = RewardRegistry()
    channel = registry.register(
        "finite-fixture",
        VLMVerdictSource("actor-finite-fixture"),
        cap=1.0,
        decay=1.0,
    )
    registered = registry.issuer(channel).issue(torch.zeros(2, 15), step=0)

    nonfinite = latents.clone()
    nonfinite[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        trainer.losses_from_registered(
            nonfinite,
            goals,
            actions,
            registered,
            continuation,
            registry,
        )

    invalid_continuation = continuation.clone()
    invalid_continuation[0, 0] = 1.5
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        trainer.losses_from_registered(
            latents,
            goals,
            actions,
            registered,
            invalid_continuation,
            registry,
        )


def test_imagination_training_loss_decreases_on_fixture_replay_shard(
    tmp_path: Path,
) -> None:
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    batch_size = 8
    horizon = 15
    latent_dim = 12
    actor, critic = _tiny_models(latent_dim)
    trainer = ImaginationTrainer(
        actor,
        critic,
        horizon=horizon,
        learning_rate=2e-3,
        entropy_scale=0.0,
        entropy_floor_scale=0.0,
        target_tau=1e-4,
    )

    # Publish then reopen a self-generated, provenance-valid replay fixture.
    # Each contiguous block contains H+1 posterior states and H transition rows.
    steps = batch_size * (horizon + 1)
    fixture_latents = rng.standard_normal((steps, latent_dim)).astype(np.float32)
    fixture_goals = rng.standard_normal((steps, GOAL_TOKEN_DIM)).astype(np.float32)
    fixture_actions = np.empty((steps, PAD_ACTION_DIM), dtype=np.float32)
    fixture_actions[:, :2] = rng.uniform(-1.0, 1.0, (steps, 2))
    fixture_actions[:, 2:] = rng.integers(0, 2, (steps, PAD_ACTION_DIM - 2)).astype(
        np.float32
    )
    fixture_channel_values = np.tile(
        np.linspace(-0.1, 1.0, horizon + 1, dtype=np.float32),
        batch_size,
    )
    fixture_continue = np.ones(steps, dtype=np.float32)
    store = ReplayStore(tmp_path / "actor-replay")
    info = store.write_shard(
        "offline-actor-imagination",
        {
            "posterior_latent": fixture_latents,
            "goal_token": fixture_goals,
            "action": fixture_actions,
            "registered_channel_value": fixture_channel_values,
            "continue_probability": fixture_continue,
        },
        EpisodeMeta(
            episode_id="ep_actor_fixture",
            source="actor",
            config_hash="actor-fixture-v1",
            adapter="offline-fixture",
            speed_x=1.0,
            save_slot_origin=None,
        ),
        training=TrainingSignals(verified=True, td_error=0.5),
    )
    assert info.training.verified
    with store.open_sample(info) as shard:
        latents = torch.from_numpy(
            np.array(shard["posterior_latent"], copy=True)
        ).reshape(batch_size, horizon + 1, latent_dim)
        goals = torch.from_numpy(np.array(shard["goal_token"], copy=True)).reshape(
            batch_size, horizon + 1, GOAL_TOKEN_DIM
        )[:, 0]
        actions = torch.from_numpy(np.array(shard["action"], copy=True)).reshape(
            batch_size, horizon + 1, PAD_ACTION_DIM
        )[:, :horizon]
        channel_values = torch.from_numpy(
            np.array(shard["registered_channel_value"], copy=True)
        ).reshape(batch_size, horizon + 1)[:, :horizon]
        continuation = torch.from_numpy(
            np.array(shard["continue_probability"], copy=True)
        ).reshape(batch_size, horizon + 1)[:, :horizon]

    registry = RewardRegistry()
    channel = registry.register(
        "goal-achieved",
        VLMVerdictSource("actor-test-goal"),
        cap=4.0,
        decay=1.0,
    )
    registered = registry.issuer(channel).issue(channel_values, step=0)

    initial = trainer.losses_from_registered(
        latents,
        goals,
        actions,
        registered,
        continuation,
        registry,
    ).total.item()
    for _ in range(30):
        trainer.train_from_registered(
            latents,
            goals,
            actions,
            registered,
            continuation,
            registry,
        )
    final = trainer.losses_from_registered(
        latents,
        goals,
        actions,
        registered,
        continuation,
        registry,
    ).total.item()
    assert final < initial


def test_closed_loop_world_model_imagination_uses_fifteen_actor_steps() -> None:
    torch.manual_seed(17)
    registry = RewardRegistry()
    channel = registry.register(
        "fixture-progress",
        VLMVerdictSource("fixture-family"),
        cap=2.0,
        decay=1.0,
    )
    issuer = registry.issuer(channel)
    config = WorldModelConfig(
        act_embedding_dim=8,
        audio_embedding_dim=4,
        action_dim=PAD_ACTION_DIM,
        dino_target_dim=6,
        deter_dim=12,
        stoch_groups=2,
        stoch_classes=3,
        hidden_dim=16,
        head_hidden_dim=12,
        head_layers=1,
        decoder_seed_channels=16,
        batch_size=2,
        sequence_length=4,
        precision="float32",
    )
    world_model = WorldModel(config, registry)

    class Binder:
        def __init__(self) -> None:
            self.calls = 0

        def bind(self, channel_values):
            self.calls += 1
            return issuer.issue(channel_values["fixture-progress"], step=0)

    binder = Binder()
    dynamics = WorldModelImaginationDynamics(world_model, binder)
    actor, critic = _tiny_models(config.latent_dim)
    trainer = ImaginationTrainer(actor, critic, horizon=15)
    goals = torch.randn(2, GOAL_TOKEN_DIM)
    rollout = trainer.collect(world_model.rssm.initial(2), goals, dynamics)
    assert rollout.latents.shape == (2, 16, config.latent_dim)
    assert rollout.actions.shape == (2, 15, PAD_ACTION_DIM)
    assert len(rollout.credits) == binder.calls == 15
    assert torch.isfinite(trainer.losses(rollout, goals, registry).total)


def test_self_imitation_requires_verified_handoff_and_anneals_exactly() -> None:
    latents = torch.randn(5, 12)
    goals = torch.randn(5, GOAL_TOKEN_DIM)
    actions = torch.zeros(5, PAD_ACTION_DIM)
    with pytest.raises(TypeError, match="verified handoff"):
        VerifiedSelfImitationBatch(
            latents=latents,
            goals=goals,
            actions=actions,
            episode_meta=_episode_meta(),
            verdict=_verdict(),
            si_return=10.0,
        )
    assert self_imitation_weight(2.0, 2.5, 10.0).item() == pytest.approx(1.5)
    assert self_imitation_weight(2.0, 10.0, 10.0).item() == 0.0


class _FixtureEncoder(nn.Module):
    def forward(self, frames_u8: torch.Tensor) -> torch.Tensor:
        assert frames_u8.shape[1:] == (4, 90, 160, 3)
        return torch.ones(frames_u8.shape[0], 512, device=frames_u8.device)


class _FixtureStepper:
    def __init__(self, latent_dim: int) -> None:
        self.latent_dim = latent_dim
        self.calls: list[
            tuple[torch.Tensor, torch.Tensor, tuple[object | None, ...]]
        ] = []

    def step(self, embeddings, previous_actions, is_first, states):
        self.calls.append(
            (
                is_first.detach().cpu(),
                previous_actions.detach().cpu(),
                tuple(states),
            )
        )
        assert torch.equal(embeddings[:, -64:], torch.zeros_like(embeddings[:, -64:]))
        assert previous_actions.shape[-1] == PAD_ACTION_DIM
        return LatentBatch(
            embeddings[:, : self.latent_dim],
            tuple(SimpleNamespace(index=index) for index in range(embeddings.shape[0])),
        )


def test_pact_pipeline_preserves_per_env_state_and_zero_missing_audio() -> None:
    actor = GoalConditionedActor(8, hidden_dim=32, hidden_layers=1)
    stepper = _FixtureStepper(8)
    pipeline = PActPipeline(
        _FixtureEncoder(),
        actor,
        stepper,
        device="cpu",
    )
    request = PActRequest(
        env_id="env-1",
        frames_u8=torch.zeros(4, 90, 160, 3, dtype=torch.uint8),
        goal=torch.zeros(GOAL_TOKEN_DIM),
        deterministic=True,
    )
    first = pipeline.act_batch((request,))[0]
    first_trace = pipeline.take_trace("env-1")
    second = pipeline.act_batch((request,))[0]
    reset = pipeline.act_batch((replace(request, is_first=True),))[0]
    assert type(first) is Action and type(second) is Action
    assert type(reset) is Action
    assert first.chunk_len == second.chunk_len == reset.chunk_len == ACTION_CHUNK_LEN
    assert first_trace.act_embedding.shape == (512,)
    assert first_trace.audio_embedding.shape == (64,)
    assert first_trace.latent.shape == (8,)
    assert first_trace.previous_action.shape == (PAD_ACTION_DIM,)
    assert first_trace.action_vector.shape == (PAD_ACTION_DIM,)
    assert first_trace.goal.shape == (GOAL_TOKEN_DIM,)
    assert first_trace.is_first
    assert (
        first_trace.newest_frame_sha256
        == hashlib.sha256(
            np.zeros((90, 160, 3), dtype=np.uint8).tobytes(order="C")
        ).hexdigest()
    )
    with pytest.raises(KeyError, match="no completed P-ACT trace"):
        pipeline.take_trace("missing")
    assert stepper.calls[0][0].tolist() == [True]
    assert torch.count_nonzero(stepper.calls[0][1]).item() == 0
    assert stepper.calls[0][2] == (None,)
    assert stepper.calls[1][0].tolist() == [False]
    assert stepper.calls[1][2][0] is not None
    assert stepper.calls[2][0].tolist() == [True]
    assert torch.count_nonzero(stepper.calls[2][1]).item() == 0


def test_pact_sample_trace_and_next_state_use_exact_executed_action() -> None:
    torch.manual_seed(713)
    actor = GoalConditionedActor(8, hidden_dim=32, hidden_layers=1)
    stepper = _FixtureStepper(8)
    pipeline = PActPipeline(
        _FixtureEncoder(),
        actor,
        stepper,
        device="cpu",
    )
    request = PActRequest(
        env_id="sampled-env",
        frames_u8=torch.full((4, 90, 160, 3), 23, dtype=torch.uint8),
        goal=torch.zeros(GOAL_TOKEN_DIM),
        deterministic=False,
    )

    executed = pipeline.act_batch((request,))[0]
    trace = pipeline.take_trace("sampled-env")
    expected = contracts_to_action_vectors((executed,))[0]
    assert torch.equal(trace.action_vector, expected)
    assert torch.all((trace.action_vector[2:] == 0) | (trace.action_vector[2:] == 1))

    pipeline.act_batch((request,))
    assert torch.equal(stepper.calls[1][1][0], expected)


def test_pact_s2_override_reuses_current_posterior_and_tracks_executed_action() -> None:
    actor = GoalConditionedActor(8, hidden_dim=32, hidden_layers=1)
    stepper = _FixtureStepper(8)
    pipeline = PActPipeline(_FixtureEncoder(), actor, stepper, device="cpu")
    request = PActRequest(
        env_id="hint-env",
        frames_u8=torch.full((4, 90, 160, 3), 29, dtype=torch.uint8),
        goal=torch.zeros(GOAL_TOKEN_DIM),
        deterministic=True,
    )
    hinted = Action(stick=(0.75, -0.25), buttons=1, chunk_len=ACTION_CHUNK_LEN)

    pipeline.act_batch((request,))
    trace = pipeline.take_trace_for_external_action("hint-env", hinted)
    expected = contracts_to_action_vectors((hinted,))[0]

    assert len(stepper.calls) == 1
    assert torch.equal(trace.action_vector, expected)
    pipeline.act_batch((request,))
    assert len(stepper.calls) == 2
    assert torch.equal(stepper.calls[1][1][0], expected)


def test_pact_service_batches_twelve_and_closes_its_worker() -> None:
    class Handler:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def act_batch(self, requests):
            self.batch_sizes.append(len(requests))
            vectors = torch.zeros(len(requests), PAD_ACTION_DIM)
            return action_vectors_to_contracts(vectors)

    handler = Handler()
    frame = torch.zeros(4, 90, 160, 3, dtype=torch.uint8)
    goal = torch.zeros(GOAL_TOKEN_DIM)
    requests = tuple(
        PActRequest(f"env-{index}", frame, goal, deterministic=True)
        for index in range(12)
    )
    service = PActService(handler, batch_window_ms=12.0, max_batch_size=12)
    with service:
        responses = service.act_many(requests, timeout=2.0)
        assert len(responses) == 12
    assert handler.batch_sizes == [12]
    assert not service.running
    with pytest.raises(RuntimeError, match="closed"):
        service.submit(requests[0])


def _select_acceptance_4090() -> torch.device:
    try:
        return select_cuda_device_by_name("4090", preferred_match=1)
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_pact_batch_twelve_latency_p99_acceptance() -> None:
    """Offline real-seat latency benchmark; no emulator or live service is used.

    The measurement runs in a fresh subprocess so preceding tests cannot alter
    allocator or CUDA-context state.  Each service dispatch completes twelve
    correlated responses, so the long window below measures 500 independent
    production batches instead of letting one transient batch define p99.  The
    production shape, service timing, wall clock, and threshold are unchanged.
    """

    if os.environ.get("AUTODIDACT_PACT_LATENCY_IN_SUBPROCESS") != "1":
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"{__file__}::test_pact_batch_twelve_latency_p99_acceptance",
                "-q",
            ],
            env={**os.environ, "AUTODIDACT_PACT_LATENCY_IN_SUBPROCESS": "1"},
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert result.returncode == 0, (
            f"isolated latency benchmark failed:\n{result.stdout}\n{result.stderr}"
        )
        return

    device = _select_acceptance_4090()
    registry = RewardRegistry()
    world_model = (
        WorldModel(WorldModelConfig(), registry)
        .to(
            device=device,
            dtype=torch.bfloat16,
        )
        .eval()
    )
    encoder = build_act_encoder(device=device).eval()
    audio_encoder = build_audio_encoder(device=device).eval()
    actor = (
        GoalConditionedActor(5_120)
        .to(
            device=device,
            dtype=torch.bfloat16,
        )
        .eval()
    )
    pipeline = PActPipeline(
        encoder,
        actor,
        WorldModelActStepper(world_model),
        device=device,
        audio_encoder=audio_encoder,
    )
    frame = torch.zeros(4, 90, 160, 3, dtype=torch.uint8)
    audio = torch.randint(
        -16_000,
        16_001,
        (3_200,),
        generator=torch.Generator().manual_seed(47),
        dtype=torch.int16,
    )
    goal = torch.zeros(GOAL_TOKEN_DIM)
    requests = tuple(
        PActRequest(
            f"latency-env-{index}",
            frame,
            goal,
            audio_i16=audio,
            deterministic=True,
        )
        for index in range(12)
    )
    measured = []
    try:
        with PActService(
            pipeline,
            batch_window_ms=12.0,
            max_batch_size=12,
        ) as service:
            warmup_started = time.monotonic()
            warmup_batches = 0
            while warmup_batches < 50 or time.monotonic() - warmup_started < 2.0:
                responses = service.act_many(requests, timeout=10.0)
                assert len(responses) == 12
                warmup_batches += 1
            torch.cuda.synchronize(device)
            for _ in range(500):
                responses = service.act_many(requests, timeout=10.0)
                assert len(responses) == 12
                measured.extend(responses)
        p99_ms = latency_percentile_ms(measured)
        print(
            f"P-ACT batch-12 wall-clock p99 on {torch.cuda.get_device_name(device)}: "
            f"p50={latency_percentile_ms(measured, 0.50):.3f} ms, "
            f"p95={latency_percentile_ms(measured, 0.95):.3f} ms, "
            f"p99={p99_ms:.3f} ms, "
            f"max={latency_percentile_ms(measured, 1.0):.3f} ms"
        )
        assert p99_ms < threshold("actor", "act_latency_p99_max_ms")
    finally:
        del pipeline, actor, audio_encoder, encoder, world_model, registry
        gc.collect()
        torch.cuda.empty_cache()
