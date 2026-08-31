from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from threading import Event
import time

import numpy as np
import pytest
import torch

from autodidact.actor import (
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    SELF_IMITATION_ACTION_ARRAY,
    SELF_IMITATION_GOAL_ARRAY,
    SELF_IMITATION_GOAL_ID_ARRAY,
    SELF_IMITATION_LATENT_ARRAY,
    SELF_IMITATION_RETURN_ARRAY,
    VerifiedSelfImitationBatch,
    self_imitation_goal_identity,
)
from autodidact.actor.critic import TwoHotCritic
from autodidact.actor.imagination import ImaginationTrainer
from autodidact.actor.policy import GoalConditionedActor
from autodidact.contracts import (
    EpisodeMeta,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Verdict,
    VerdictEvidence,
)
from autodidact.culture.intrinsic import (
    LearnableDisagreementIntrinsic,
    NoveltyBudgetScope,
)
from autodidact.culture.reward_registry import RegisteredReward, RewardRegistry
from autodidact.memory import Ledger
from autodidact.orchestrator.actor_success import (
    ACTOR_SI_DERIVED_PREFIX,
    ActorSuccessAdmissionService,
    actor_success_batch_idempotency_key,
)
from autodidact.orchestrator.config import load_runtime_config
from autodidact.orchestrator.lifecycle import CancellationToken, RuntimeCounters
from autodidact.orchestrator.p_learn import (
    PLearnBatchContext,
    PLearnIntrinsicEvidence,
    PLearnSelfImitationDeferredError,
    PLearnSelfImitationKeyConflictError,
    PLearnSelfImitationTimeoutError,
    PLearnSelfImitationUnavailableError,
    PLearnSelfImitationUpdateError,
    PLearnService,
    PLearnState,
    PLearnTerminalError,
)
from autodidact.orchestrator.runtime_factory import (
    IntegratedRuntime,
    _copy_inference_world_model,
    _deliver_verified_self_imitation,
)
from autodidact.selfplay import FrontierArchive, VerifiedActorSuccessHandoff
from autodidact.worldmodel.config import WorldModelConfig
from autodidact.worldmodel.model import WorldModel
from autodidact.worldmodel.replay import ReplayStore, RetentionPolicy
from autodidact.worldmodel.sequences import (
    CONTINUE_ARRAY,
    IS_FIRST_ARRAY,
    ReplaySequenceLoader,
    ReplayWindow,
    StampedReplayUnavailableError,
)
from autodidact.worldmodel.trainer import WorldModelTrainer


REPO_ROOT = Path(__file__).resolve().parents[1]


def tiny_config() -> WorldModelConfig:
    return WorldModelConfig(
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
        learning_rate=2e-3,
        weight_decay=0.0,
        adam_epsilon=1e-8,
        gradient_clip_norm=100.0,
        unimix_ratio=0.01,
        kl_free_nats=0.1,
        kl_dynamic_scale=0.5,
        kl_representation_scale=0.1,
        dino_cosine_scale=1.0,
        dino_mse_scale=1.0,
        channel_scale=1.0,
        continue_scale=1.0,
        audit_decoder_scale=0.0,
    )


def test_runtime_factory_copies_inference_world_with_registry_authority() -> None:
    device = torch.device("cpu")
    config = tiny_config()
    registry = RewardRegistry()
    intrinsic = LearnableDisagreementIntrinsic(
        registry,
        device=device,
        act_embedding_dim=config.act_embedding_dim,
        semantic_target_dim=config.dino_target_dim,
        head_count=2,
        hidden_dim=8,
    )
    training_world = WorldModel(config, registry).to(
        device=device,
        dtype=torch.float32,
    )

    inference_world = _copy_inference_world_model(
        training_world,
        registry,
        device=device,
        dtype=torch.float32,
    )

    assert inference_world is not training_world
    assert getattr(inference_world, "_registry") is registry
    assert inference_world.channel_names == (intrinsic.channel,)
    training_parameters = dict(training_world.named_parameters())
    inference_parameters = dict(inference_world.named_parameters())
    assert inference_parameters.keys() == training_parameters.keys()
    for name, training_parameter in training_parameters.items():
        inference_parameter = inference_parameters[name]
        assert torch.equal(inference_parameter, training_parameter)
        assert inference_parameter.data_ptr() != training_parameter.data_ptr()

    first_name = next(iter(training_parameters))
    before = training_parameters[first_name].detach().clone()
    with torch.no_grad():
        inference_parameters[first_name].add_(1.0)
    assert torch.equal(training_parameters[first_name], before)
    assert not torch.equal(inference_parameters[first_name], before)


def episode(episode_id: str) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="actor",
        config_hash="sha256:p-learn-test",
        adapter="fixture",
        speed_x=1.0,
        save_slot_origin=None,
    )


def write_unstamped(
    store: ReplayStore,
    config: WorldModelConfig,
    *,
    shard_id: str = "live-shard",
) -> tuple[object, np.ndarray]:
    rng = np.random.default_rng(41)
    count = config.sequence_length
    semantic = rng.normal(size=(count, config.dino_target_dim)).astype(np.float32)
    shard = store.write_shard(
        shard_id,
        {
            "act_embedding": rng.normal(size=(count, config.act_embedding_dim)).astype(
                np.float32
            ),
            "audio_embedding": rng.normal(
                size=(count, config.audio_embedding_dim)
            ).astype(np.float32),
            "previous_action": rng.uniform(
                -1.0,
                1.0,
                size=(count, config.action_dim),
            ).astype(np.float32),
            "continue": np.ones(count, dtype=np.uint8),
            "is_first": np.asarray([True] + [False] * (count - 1)),
        },
        episode(f"episode-{shard_id}"),
    )
    return shard, semantic


def build_service(
    tmp_path: Path,
    *,
    context_provider=None,
    publication_callback=None,
    update_callback=None,
    intrinsic_evidence_callback=None,
    self_imitation_queue_capacity: int = 64,
):
    torch.manual_seed(17)
    config = tiny_config()
    registry = RewardRegistry()
    intrinsic = LearnableDisagreementIntrinsic(
        registry,
        device=torch.device("cpu"),
        act_embedding_dim=config.act_embedding_dim,
        semantic_target_dim=config.dino_target_dim,
        head_count=3,
        hidden_dim=16,
        learning_rate=2e-3,
        cap=1.0,
        decay=0.999,
        episode_budget=32.0,
        place_budget=64.0,
    )
    world_model = WorldModel(config, registry)
    world_trainer = WorldModelTrainer(
        world_model,
        registry,
        device=torch.device("cpu"),
    )
    goal_dim = GOAL_TOKEN_DIM
    actor = GoalConditionedActor(
        config.latent_dim,
        goal_dim=goal_dim,
        hidden_dim=24,
        hidden_layers=1,
    )
    critic = TwoHotCritic(
        config.latent_dim,
        goal_dim=goal_dim,
        hidden_dim=24,
        hidden_layers=1,
        bins=31,
    )
    imagination = ImaginationTrainer(
        actor,
        critic,
        horizon=2,
        learning_rate=2e-3,
    )
    store = ReplayStore(tmp_path / "replay", shard_steps=config.sequence_length)
    loader = ReplaySequenceLoader(store, config)

    def live_context(loaded):
        size, length = loaded.batch.shape
        return PLearnBatchContext(
            goals=torch.zeros((size, goal_dim), dtype=torch.float32),
            salience=torch.ones((size, length), dtype=torch.float32),
            novelty_scopes=tuple(
                NoveltyBudgetScope(
                    window.shard.episode_meta.episode_id,
                    "place.castle_grounds",
                )
                for window in loaded.windows
            ),
        )

    service = PLearnService(
        loader,
        world_trainer,
        imagination,
        intrinsic,
        registry,
        live_context if context_provider is None else context_provider,
        device=torch.device("cpu"),
        replay_poll_seconds=0.01,
        publication_callback=publication_callback,
        publication_interval_updates=1,
        update_callback=update_callback,
        intrinsic_evidence_callback=intrinsic_evidence_callback,
        self_imitation_queue_capacity=self_imitation_queue_capacity,
    )
    return service, store, config, intrinsic, world_model, actor, critic


def _success_goal(goal_id: str) -> GoalSpec:
    return GoalSpec(
        goal_id=goal_id,
        text="Reach the visible objective",
        predicate=GoalPredicate(checker_id="sm64/reach@v1", params={}),
        difficulty_est=0.5,
        proposer="director",
        context=GoalContext(place_node="castle_grounds", save_slot=None),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=0.1,
        ),
    )


def _self_imitation_arrays(
    goal_id: str,
    latent_dim: int,
    *,
    include_return: bool,
) -> dict[str, np.ndarray]:
    steps = 3
    actions = np.zeros((steps, PAD_ACTION_DIM), dtype=np.float32)
    actions[:, 0] = np.linspace(-0.5, 0.5, steps, dtype=np.float32)
    arrays = {
        SELF_IMITATION_LATENT_ARRAY: np.linspace(
            -0.25,
            0.25,
            steps * latent_dim,
            dtype=np.float32,
        ).reshape(steps, latent_dim),
        SELF_IMITATION_GOAL_ARRAY: np.full(
            (steps, GOAL_TOKEN_DIM),
            0.125,
            dtype=np.float32,
        ),
        SELF_IMITATION_ACTION_ARRAY: actions,
        SELF_IMITATION_GOAL_ID_ARRAY: self_imitation_goal_identity(
            goal_id,
            steps,
        ),
        IS_FIRST_ARRAY: np.array([True, False, False], dtype=np.bool_),
        CONTINUE_ARRAY: np.array([1.0, 1.0, 0.0], dtype=np.float32),
    }
    if include_return:
        arrays[SELF_IMITATION_RETURN_ARRAY] = np.full(
            steps,
            10.0,
            dtype=np.float32,
        )
    return arrays


def _durable_actor_success(
    root: Path,
    replay: ReplayStore,
    *,
    latent_dim: int,
    include_return: bool,
):
    meta = EpisodeMeta(
        episode_id=f"episode-{root.name}",
        source="actor",
        config_hash="sha256:p-learn-self-imitation-test",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )
    goal = _success_goal(f"goal-{root.name}")
    archive = FrontierArchive(root / "frontier.sqlite")
    ledger = Ledger(root / "ledger.sqlite")
    archive.begin_power_on_episode(meta, run_id="p-learn-test")
    goal_receipt = ledger.append_goal(goal)
    shard = replay.write_shard(
        f"actor-success-{root.name}",
        _self_imitation_arrays(
            goal.goal_id,
            latent_dim,
            include_return=include_return,
        ),
        meta,
        goal_id=goal.goal_id,
    )
    verdict_receipt = ledger.append_verdict(
        Verdict(
            goal_id=goal.goal_id,
            episode_id=meta.episode_id,
            result="achieved",
            confidence=0.95,
            source="checker",
            evidence=(VerdictEvidence(t_ms=1_000, note="visible success"),),
            flips=0,
        )
    )
    return archive, ledger, meta, goal_receipt, verdict_receipt, shard


def _issued_self_imitation_batch(
    root: Path,
    *,
    latent_dim: int,
) -> VerifiedSelfImitationBatch:
    replay = ReplayStore(root / "replay", shard_steps=4)
    (
        archive,
        ledger,
        meta,
        goal_receipt,
        verdict_receipt,
        shard,
    ) = _durable_actor_success(
        root,
        replay,
        latent_dim=latent_dim,
        include_return=True,
    )
    try:
        handoff = VerifiedActorSuccessHandoff.admit(
            meta,
            goal_receipt,
            verdict_receipt,
            ledger=ledger,
            archive=archive,
            replay=replay,
        )
        return handoff.to_self_imitation_batch(shard_id=shard.shard_id)
    finally:
        ledger.close()
        archive.close()


def clone_parameters(module: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    return tuple(parameter.detach().clone() for parameter in module.parameters())


def parameters_changed(
    before: tuple[torch.Tensor, ...],
    module: torch.nn.Module,
) -> bool:
    return any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(before, module.parameters())
    )


def test_learnable_disagreement_is_registered_gated_decayed_and_budgeted() -> None:
    registry = RewardRegistry()
    producer = LearnableDisagreementIntrinsic(
        registry,
        device=torch.device("cpu"),
        act_embedding_dim=4,
        semantic_target_dim=3,
        head_count=3,
        hidden_dim=8,
        learning_rate=1e-2,
        cap=0.5,
        decay=0.5,
        episode_budget=0.2,
        place_budget=0.25,
    )
    # Deterministic diversity in real neural heads makes the expected budget
    # boundary independent of random initialization.
    with torch.no_grad():
        for index, head in enumerate(producer.heads):
            for parameter in head.parameters():
                parameter.zero_()
            head.network[-1].bias.fill_(float(index))
    before = clone_parameters(producer)
    inputs = torch.ones((1, 2, 4), dtype=torch.float32)
    targets = torch.zeros((1, 2, 3), dtype=torch.float32)
    scope = (NoveltyBudgetScope("episode-a", "place-a"),)
    first = producer.train_and_issue(
        inputs,
        targets,
        step=1,
        salience=torch.ones((1, 2)),
        scopes=scope,
    )
    values = registry.tensor(first.registered)
    # Raw admission is 0.2 from the episode budget; registry decay at step 1
    # halves the canonical learner-visible capability.
    assert torch.allclose(values, torch.tensor([[0.1, 0.0]]), atol=1e-6)
    assert first.registered.channels == (producer.channel,)
    assert producer.decay == 0.5
    assert parameters_changed(before, producer)
    snapshot = producer.budget_snapshot()
    assert snapshot.episode_spent["episode-a"] == pytest.approx(0.2)
    assert snapshot.place_spent["place-a"] == pytest.approx(0.2)

    exhausted = producer.train_and_issue(
        inputs,
        targets,
        step=2,
        salience=torch.ones((1, 2)),
        scopes=scope,
    )
    assert torch.count_nonzero(registry.tensor(exhausted.registered)) == 0

    silent = producer.train_and_issue(
        inputs,
        targets,
        step=0,
        salience=torch.zeros((1, 2)),
        scopes=(NoveltyBudgetScope("episode-b", "place-b"),),
    )
    assert torch.count_nonzero(registry.tensor(silent.registered)) == 0
    assert "episode-b" in producer.budget_snapshot().episode_spent
    assert producer.budget_snapshot().episode_spent["episode-b"] == 0.0

    binder = producer.binder(step=1, salience=torch.tensor([0.5]))
    imagined = binder.bind({producer.channel: torch.ones(1)})
    assert registry.tensor(imagined).item() == pytest.approx(0.25)


def test_p_learn_waits_for_stamp_then_runs_all_real_optimizers_and_publishes(
    tmp_path: Path,
) -> None:
    publications = []
    updates = []
    (
        service,
        store,
        config,
        intrinsic,
        world_model,
        actor,
        critic,
    ) = build_service(
        tmp_path,
        publication_callback=publications.append,
        update_callback=updates.append,
    )
    shard, semantic = write_unstamped(store, config)
    world_before = clone_parameters(world_model)
    actor_before = clone_parameters(actor)
    critic_before = clone_parameters(critic)
    intrinsic_before = clone_parameters(intrinsic)

    service.start()
    deadline = time.monotonic() + 2.0
    while (
        not service.metrics.waiting_for_stamped_replay and time.monotonic() < deadline
    ):
        time.sleep(0.005)
    assert service.update_count == 0
    with pytest.raises(StampedReplayUnavailableError):
        service.loader.sample_stamped()

    store.stamp_array(shard, "dino_features", semantic)
    try:
        assert service.await_updates(1, timeout=10.0)
    finally:
        service.stop(timeout=10.0)

    metrics = service.metrics
    assert metrics.update_count >= 1
    assert metrics.last_publication_update >= 1
    assert metrics.actor_entropy is not None and math.isfinite(metrics.actor_entropy)
    assert metrics.world_model_total is not None and math.isfinite(
        metrics.world_model_total
    )
    assert metrics.intrinsic_ensemble_loss is not None
    assert len(updates) >= 1
    assert len(publications) >= 1
    assert publications[0].update_count == 1
    assert all(value.device.type == "cpu" for value in publications[0].actor.values())
    live_actor_state = actor.state_dict()
    assert all(
        publications[0].actor[name].data_ptr() != live_actor_state[name].data_ptr()
        for name in publications[0].actor
    )
    assert parameters_changed(world_before, world_model)
    assert parameters_changed(actor_before, actor)
    assert parameters_changed(critic_before, critic)
    assert parameters_changed(intrinsic_before, intrinsic)
    assert service.state is PLearnState.STOPPED


def test_intrinsic_evidence_callback_receives_exact_reward_and_sampled_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence: list[PLearnIntrinsicEvidence] = []
    materialized: list[torch.Tensor] = []

    def capture_evidence(payload: PLearnIntrinsicEvidence) -> None:
        evidence.append(payload)
        materialized.append(service.registry.tensor(payload.reward).detach().clone())

    service, store, config, intrinsic, *_ = build_service(
        tmp_path,
        intrinsic_evidence_callback=capture_evidence,
    )
    sampled = []
    original_sample = service.loader.sample_stamped

    def capture_sample():
        loaded = original_sample()
        sampled.append(loaded)
        return loaded

    world_rewards: list[RegisteredReward] = []
    original_world_step = service.world_model_trainer.step

    def capture_world_step(batch, registered):
        world_rewards.append(registered[intrinsic.channel])
        return original_world_step(batch, registered)

    monkeypatch.setattr(service.loader, "sample_stamped", capture_sample)
    monkeypatch.setattr(service.world_model_trainer, "step", capture_world_step)
    shard, semantic = write_unstamped(store, config)
    stamped = store.stamp_array(shard, "dino_features", semantic)

    service.start()
    try:
        assert service.await_updates(1, timeout=10.0)
    finally:
        service.stop(timeout=10.0)

    assert evidence
    first = evidence[0]
    assert type(first) is PLearnIntrinsicEvidence
    assert type(first.reward) is RegisteredReward
    assert first.reward is world_rewards[0]
    assert first.windows is sampled[0].windows
    assert first.windows == (
        ReplayWindow(shard=stamped, start=0, stop=4, valid_steps=4),
        ReplayWindow(shard=stamped, start=0, stop=4, valid_steps=4),
    )
    assert first.reward.channels == (intrinsic.channel,)
    assert first.reward.steps == (0,)
    assert first.reward_step == 0
    assert first.update_count == 1
    assert materialized[0].shape == (config.batch_size, config.sequence_length)
    assert torch.equal(materialized[0], service.registry.tensor(first.reward))


def test_intrinsic_callback_generation_survives_concurrent_retention(
    tmp_path: Path,
) -> None:
    retention_results = []
    with ThreadPoolExecutor(max_workers=1) as retention_executor:

        def retain_during_callback(payload: PLearnIntrinsicEvidence) -> None:
            result = retention_executor.submit(
                store.enforce_retention,
                RetentionPolicy(capacity_bytes=0),
            ).result(timeout=5)
            retention_results.append(result)
            for window in payload.windows:
                current = store.get_info(window.shard.shard_id)
                assert current.generation_id == window.shard.generation_id

        service, store, config, *_ = build_service(
            tmp_path,
            intrinsic_evidence_callback=retain_during_callback,
        )
        shard, semantic = write_unstamped(store, config)
        stamped = store.stamp_array(shard, "dino_features", semantic)

        service.start()
        try:
            assert service.await_updates(1, timeout=10.0)
        finally:
            service.stop(timeout=10.0)

    assert retention_results
    assert all(result.evicted == () for result in retention_results)
    assert all(result.skipped == (stamped.shard_id,) for result in retention_results)
    released = store.enforce_retention(RetentionPolicy(capacity_bytes=0))
    assert released.evicted == (stamped.shard_id,)
    assert released.skipped == ()


def test_intrinsic_evidence_callback_failure_is_terminal_after_optimizer_boundary(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="intrinsic_evidence_callback"):
        build_service(
            tmp_path / "invalid",
            intrinsic_evidence_callback=object(),
        )

    callbacks: list[PLearnIntrinsicEvidence] = []

    def broken_evidence_sink(payload: PLearnIntrinsicEvidence) -> None:
        callbacks.append(payload)
        assert service.registry.tensor(payload.reward).ndim == 2
        raise RuntimeError("intrinsic evidence sink unavailable")

    (
        service,
        store,
        config,
        intrinsic,
        world_model,
        actor,
        _critic,
    ) = build_service(
        tmp_path / "failure",
        intrinsic_evidence_callback=broken_evidence_sink,
    )
    world_before = clone_parameters(world_model)
    actor_before = clone_parameters(actor)
    intrinsic_before = clone_parameters(intrinsic)
    shard, semantic = write_unstamped(store, config)
    store.stamp_array(shard, "dino_features", semantic)

    service.start()
    with pytest.raises(PLearnTerminalError, match="evidence sink unavailable"):
        service.await_updates(1, timeout=10.0)
    assert len(callbacks) == 1
    assert service.state is PLearnState.FAILED
    assert service.update_count == 0
    assert parameters_changed(world_before, world_model)
    assert parameters_changed(actor_before, actor)
    assert parameters_changed(intrinsic_before, intrinsic)
    with pytest.raises(PLearnTerminalError, match="evidence sink unavailable"):
        service.stop(timeout=10.0)
    released = store.enforce_retention(RetentionPolicy(capacity_bytes=0))
    assert released.evicted == (shard.shard_id,)
    assert released.skipped == ()


def test_stamped_sampling_ignores_concurrently_ingested_unstamped_shards(
    tmp_path: Path,
) -> None:
    service, store, config, *_ = build_service(tmp_path)
    ready, semantic = write_unstamped(store, config, shard_id="ready")
    store.stamp_array(ready, "dino_features", semantic)
    write_unstamped(store, config, shard_id="still-stamping")

    for seed in range(10):
        loaded = service.loader.sample_stamped(rng=np.random.default_rng(seed))
        assert {window.shard.shard_id for window in loaded.windows} == {"ready"}


def test_worker_surfaces_terminal_context_failure_and_stops(tmp_path: Path) -> None:
    def broken_context(_loaded):
        raise RuntimeError("Director modulation store unavailable")

    service, store, config, *_ = build_service(
        tmp_path,
        context_provider=broken_context,
    )
    shard, semantic = write_unstamped(store, config)
    store.stamp_array(shard, "dino_features", semantic)
    service.start()
    with pytest.raises(PLearnTerminalError, match="modulation store unavailable"):
        service.await_updates(1, timeout=5.0)
    assert service.state is PLearnState.FAILED
    with pytest.raises(PLearnTerminalError, match="modulation store unavailable"):
        service.stop(timeout=5.0)


def test_intrinsic_rejects_implicit_cuda_device_before_allocation() -> None:
    with pytest.raises(ValueError, match="explicit index"):
        LearnableDisagreementIntrinsic(
            RewardRegistry(),
            device="cuda",
            act_embedding_dim=4,
            semantic_target_dim=3,
        )


def test_actor_success_is_acknowledged_only_after_actor_optimizer_consumes_it(
    tmp_path: Path,
) -> None:
    updates = []
    service, store, config, *_ = build_service(
        tmp_path,
        update_callback=updates.append,
    )
    learner_shard, semantic = write_unstamped(
        store,
        config,
        shard_id="learner-ready-after-admission",
    )
    success_root = tmp_path / "actor-success"
    archive, ledger, _meta, _goal_receipt, _verdict_receipt, success_shard = (
        _durable_actor_success(
            success_root,
            store,
            latent_dim=config.latent_dim,
            include_return=False,
        )
    )
    admission = ActorSuccessAdmissionService(
        ledger,
        archive,
        store,
        state_path=tmp_path / "actor-success-outbox.sqlite",
        publish=lambda batch: service.submit_self_imitation(
            batch,
            idempotency_key=actor_success_batch_idempotency_key(batch),
            timeout=10.0,
        ),
        device="cpu",
    )
    executor = ThreadPoolExecutor(max_workers=1)
    service.start()
    scan = executor.submit(admission.scan_once)
    try:
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        assert service.pending_self_imitation == 1
        assert not scan.done()
        assert admission.snapshot().pending_admissions == 1
        assert admission.snapshot().acknowledged_admissions == 0

        store.stamp_array(learner_shard, "dino_features", semantic)
        result = scan.result(timeout=10.0)

        assert result.callback_publications == 1
        assert result.pending_admissions == 0
        assert result.acknowledged_admissions == 1
        assert service.metrics.self_imitation_updates == 1
        assert service.pending_self_imitation == 0
        assert len(service.applied_self_imitation_keys) == 1

        deadline = time.monotonic() + 5.0
        while not any(item.actor_imitation is not None for item in updates):
            assert time.monotonic() < deadline
            time.sleep(0.005)
        imitation_update = next(
            item for item in updates if item.actor_imitation is not None
        )
        assert imitation_update.actor_imitation_weight is not None
        assert imitation_update.actor_self_imitation_reference_loss is not None
        assert imitation_update.actor_reference_return is not None
        assert math.isfinite(imitation_update.actor_self_imitation_reference_loss)
        assert math.isfinite(imitation_update.actor_reference_return)
        assert imitation_update.self_imitation_reference is not None
        reference_slice = imitation_update.self_imitation_reference.replay_slice
        assert reference_slice.shard_id.startswith(ACTOR_SI_DERIVED_PREFIX)
        assert reference_slice.episode_id == success_shard.episode_meta.episode_id
        assert reference_slice.goal_id == success_shard.goal_id
        reference_id = imitation_update.self_imitation_reference.reference_id

        service.await_updates(imitation_update.update_count + 1, timeout=10.0)
        deadline = time.monotonic() + 5.0
        while not any(
            item.update_count > imitation_update.update_count for item in updates
        ):
            assert time.monotonic() < deadline
            time.sleep(0.005)
        ordinary_update = next(
            item
            for item in updates
            if item.update_count > imitation_update.update_count
        )
        assert ordinary_update.actor_imitation is None
        assert ordinary_update.actor_imitation_weight is None
        assert ordinary_update.actor_self_imitation_reference_loss is not None
        assert ordinary_update.actor_reference_return is not None
        assert ordinary_update.self_imitation_reference is not None
        assert ordinary_update.self_imitation_reference.reference_id == reference_id
    finally:
        try:
            service.stop(timeout=10.0)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            try:
                admission.close()
            finally:
                ledger.close()
                archive.close()


def test_same_key_concurrent_submissions_share_one_actor_optimizer_update(
    tmp_path: Path,
) -> None:
    service, store, config, *_ = build_service(tmp_path / "learner")
    learner_shard, semantic = write_unstamped(store, config)
    batch = _issued_self_imitation_batch(
        tmp_path / "issued-a",
        latent_dim=config.latent_dim,
    )
    different_batch = _issued_self_imitation_batch(
        tmp_path / "issued-b",
        latent_dim=config.latent_dim,
    )
    key = actor_success_batch_idempotency_key(batch)
    executor = ThreadPoolExecutor(max_workers=2)
    service.start()
    try:
        first = executor.submit(
            service.submit_self_imitation,
            batch,
            idempotency_key=key,
            timeout=10.0,
        )
        second = executor.submit(
            service.submit_self_imitation,
            batch,
            idempotency_key=key,
            timeout=10.0,
        )
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        assert service.pending_self_imitation == 1
        assert not first.done()
        assert not second.done()

        store.stamp_array(learner_shard, "dino_features", semantic)
        assert first.result(timeout=10.0) is None
        assert second.result(timeout=10.0) is None
        assert service.metrics.self_imitation_updates == 1
        assert service.applied_self_imitation_keys == frozenset({key})

        # At-least-once outbox replay observes the already durable-in-memory
        # actor update and does not cross another optimizer boundary.
        service.submit_self_imitation(
            batch,
            idempotency_key=key,
            timeout=0.0,
        )
        assert service.metrics.self_imitation_updates == 1

        with pytest.raises(
            PLearnSelfImitationKeyConflictError,
            match="names different replay",
        ):
            service.submit_self_imitation(
                different_batch,
                idempotency_key=key,
                timeout=0.0,
            )
        for invalid in ("", " ", " key", "key ", "key\x00suffix"):
            with pytest.raises(ValueError, match="nonblank trimmed"):
                service.submit_self_imitation(
                    batch,
                    idempotency_key=invalid,
                    timeout=0.0,
                )
    finally:
        try:
            service.stop(timeout=10.0)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)


def test_self_imitation_queue_is_bounded_and_stop_releases_submitters(
    tmp_path: Path,
) -> None:
    service, _store, config, *_ = build_service(
        tmp_path / "learner",
        self_imitation_queue_capacity=1,
    )
    batch = _issued_self_imitation_batch(
        tmp_path / "issued",
        latent_dim=config.latent_dim,
    )
    forged = object.__new__(VerifiedSelfImitationBatch)
    with pytest.raises(TypeError, match="issued from verified replay"):
        service.submit_self_imitation(forged)

    second_entered = Event()

    def second_submission() -> None:
        second_entered.set()
        service.submit_self_imitation(batch)

    executor = ThreadPoolExecutor(max_workers=2)
    service.start()
    try:
        first = executor.submit(service.submit_self_imitation, batch)
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        second = executor.submit(second_submission)
        assert second_entered.wait(2.0)
        time.sleep(0.05)
        assert service.pending_self_imitation == 1
        assert not first.done()
        assert not second.done()

        with pytest.raises(PLearnSelfImitationTimeoutError, match="capacity"):
            service.submit_self_imitation(batch, timeout=0.01)
    finally:
        try:
            service.stop(timeout=5.0)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    with pytest.raises(
        PLearnSelfImitationUnavailableError,
        match="stopped before self-imitation consumption",
    ):
        first.result(timeout=2.0)
    with pytest.raises(PLearnSelfImitationUnavailableError):
        second.result(timeout=2.0)
    assert service.pending_self_imitation == 0


def test_collapse_halt_keeps_worker_live_and_defers_unclaimed_admissions(
    tmp_path: Path,
) -> None:
    service, store, config, *_ = build_service(tmp_path / "learner")
    batch = _issued_self_imitation_batch(
        tmp_path / "issued",
        latent_dim=config.latent_dim,
    )
    executor = ThreadPoolExecutor(max_workers=1)
    service.start()
    try:
        submitted = executor.submit(
            service.submit_self_imitation,
            batch,
            idempotency_key=actor_success_batch_idempotency_key(batch),
            timeout=10.0,
        )
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert service.pending_self_imitation == 1

        service.halt_training(timeout=5.0)

        assert service.state is PLearnState.HALTED
        assert service.wait(timeout=0.01) is False
        assert service.pending_self_imitation == 0
        with pytest.raises(PLearnSelfImitationDeferredError, match="deferred"):
            submitted.result(timeout=2.0)
        with pytest.raises(PLearnSelfImitationDeferredError, match="halted"):
            service.submit_self_imitation(
                batch,
                idempotency_key=actor_success_batch_idempotency_key(batch),
                timeout=0.0,
            )

        # Replay collection/stamping remains writable while the live learner
        # owns no further optimizer boundaries.
        collected, semantic = write_unstamped(
            store,
            config,
            shard_id="collected-after-collapse",
        )
        store.stamp_array(collected, "dino_features", semantic)
        assert store.get_info(collected.shard_id).step_count == config.sequence_length
        assert service.await_updates(1, timeout=0.1) is False
        assert service.update_count == 0

        # Crash-replayed collapse actions are idempotent, and teardown remains
        # distinct from the healthy halted state.
        service.halt_training(timeout=5.0)
    finally:
        try:
            service.stop(timeout=5.0)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    assert service.state is PLearnState.STOPPED


def test_collapse_halt_waits_for_claimed_self_imitation_boundary(
    tmp_path: Path,
) -> None:
    service, store, config, *_ = build_service(tmp_path / "learner")
    learner_shard, semantic = write_unstamped(store, config)
    batch = _issued_self_imitation_batch(
        tmp_path / "issued",
        latent_dim=config.latent_dim,
    )
    actor_boundary_entered = Event()
    release_actor_boundary = Event()
    original_actor_step = service._actor_step

    def blocking_actor_step(*args, **kwargs):
        actor_boundary_entered.set()
        assert release_actor_boundary.wait(10.0)
        return original_actor_step(*args, **kwargs)

    service._actor_step = blocking_actor_step  # type: ignore[method-assign]
    executor = ThreadPoolExecutor(max_workers=2)
    service.start()
    try:
        submitted = executor.submit(
            service.submit_self_imitation,
            batch,
            idempotency_key=actor_success_batch_idempotency_key(batch),
            timeout=10.0,
        )
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert service.pending_self_imitation == 1
        store.stamp_array(learner_shard, "dino_features", semantic)
        assert actor_boundary_entered.wait(10.0)

        halted = executor.submit(service.halt_training, 10.0)
        time.sleep(0.05)
        assert not halted.done()
        assert not submitted.done()

        release_actor_boundary.set()
        assert submitted.result(timeout=10.0) is None
        assert halted.result(timeout=10.0) is None
        assert service.state is PLearnState.HALTED
        assert service.metrics.update_count == 1
        assert service.metrics.self_imitation_updates == 1
        assert service.pending_self_imitation == 0
        assert service.applied_self_imitation_keys == frozenset(
            {actor_success_batch_idempotency_key(batch)}
        )
    finally:
        release_actor_boundary.set()
        try:
            service.stop(timeout=5.0)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)


def test_verified_success_after_collapse_is_pending_and_runtime_stays_healthy(
    tmp_path: Path,
) -> None:
    service, store, config, *_ = build_service(tmp_path / "learner")
    archive, ledger, *_ = _durable_actor_success(
        tmp_path / "actor-success",
        store,
        latent_dim=config.latent_dim,
        include_return=False,
    )
    admission = ActorSuccessAdmissionService(
        ledger,
        archive,
        store,
        state_path=tmp_path / "self-imitation-outbox.sqlite",
        publish=lambda batch: _deliver_verified_self_imitation(
            service,
            batch,
            timeout_seconds=1.0,
        ),
        # Exercise the exact ready-check/collapse race: even if delivery was
        # selected just before the halt latched, Deferred is a healthy result.
        consumer_ready=lambda: True,
        device="cpu",
    )
    counters = RuntimeCounters()
    cancellation = CancellationToken()
    runtime = IntegratedRuntime(
        load_runtime_config(REPO_ROOT / "configs" / "runs" / "sm64_m1.yaml"),
        cancellation,
        counters,
    )
    service.start()
    try:
        service.halt_training(timeout=5.0)
        result = admission.scan_once()

        assert result.callback_publications == 1
        assert result.deferred_publications == 1
        assert result.pending_admissions == 1
        assert result.acknowledged_admissions == 0
        assert admission.last_fatal_error is None

        before = dict(counters.snapshot())
        collected, semantic = write_unstamped(
            store,
            config,
            shard_id="runtime-collection-after-collapse",
        )
        store.stamp_array(collected, "dino_features", semantic)
        counters.increment("observations", config.sequence_length)
        counters.increment("actions", config.sequence_length)
        counters.increment("replay_steps", config.sequence_length)
        after = dict(counters.snapshot())
        assert after["observations"] > before["observations"]
        assert after["actions"] > before["actions"]
        assert after["replay_steps"] > before["replay_steps"]
        assert after["learner_updates"] == before["learner_updates"] == 0

        with runtime._state_lock:
            runtime._state = "running"
        runtime._learner = service
        runtime._actor_success = admission
        runtime.raise_if_failed()
        assert not cancellation.cancelled
    finally:
        try:
            service.stop(timeout=5.0)
        finally:
            try:
                admission.close()
            finally:
                ledger.close()
                archive.close()


def test_retained_actor_success_cleanup_defers_tail_after_learner_stops(
    tmp_path: Path,
) -> None:
    service, store, config, *_ = build_service(tmp_path / "learner")
    archive, ledger, *_ = _durable_actor_success(
        tmp_path / "actor-success",
        store,
        latent_dim=config.latent_dim,
        include_return=False,
    )
    state_path = tmp_path / "self-imitation-outbox.sqlite"
    admission = ActorSuccessAdmissionService(
        ledger,
        archive,
        store,
        state_path=state_path,
        publish=lambda batch: _deliver_verified_self_imitation(
            service,
            batch,
            timeout_seconds=30.0,
        ),
        poll_interval_seconds=0.01,
        device="cpu",
    )
    runtime = object.__new__(IntegratedRuntime)
    runtime._cleanup = []
    close_attempts = 0

    def close_actor_success() -> None:
        nonlocal close_attempts
        close_attempts += 1
        admission.close(timeout_seconds=0.0 if close_attempts == 1 else 5.0)

    # This is the production ownership order.  Reverse cleanup first tries
    # actor-success, retains it after the deterministic timeout, then stops
    # P-LEARN so the blocked keyed submission can receive a final disposition.
    runtime._own("p_learn", lambda: service.stop(timeout=5.0))
    runtime._own("actor_success", close_actor_success)
    recovered: ActorSuccessAdmissionService | None = None
    restarted: ActorSuccessAdmissionService | None = None
    service.start()
    admission.start()
    try:
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert service.pending_self_imitation == 1

        first_errors = runtime._stop_owned()
        assert tuple(name for name, _error in first_errors) == ("actor_success",)
        assert service.state is PLearnState.STOPPED
        assert tuple(item.name for item in runtime._cleanup) == ("actor_success",)

        # The learner's unavailable disposition is not fatal to actor-success.
        # Its FULL/WAL row remains pending and the retained cleanup can join.
        assert runtime._stop_owned() == ()
        assert admission.last_fatal_error is None
        assert runtime._cleanup == []

        retried: list[VerifiedSelfImitationBatch] = []
        recovered = ActorSuccessAdmissionService(
            ledger,
            archive,
            store,
            state_path=state_path,
            publish=retried.append,
            device="cpu",
        )
        before = recovered.snapshot()
        assert before.pending_admissions == 1
        assert before.acknowledged_admissions == 0

        result = recovered.scan_once()
        assert result.derived_shards_created == 0
        assert result.callback_publications == 1
        assert result.pending_admissions == 0
        assert result.acknowledged_admissions == 1
        assert len(retried) == 1
        recovered.close()
        recovered = None

        # Production gives every fresh random-weight learner generation a new
        # outbox.  Shared immutable ledger/replay authority must therefore
        # rediscover the same success without recreating its derived shard.
        restarted_batches: list[VerifiedSelfImitationBatch] = []
        restarted = ActorSuccessAdmissionService(
            ledger,
            archive,
            store,
            state_path=tmp_path / "next-session-self-imitation-outbox.sqlite",
            publish=restarted_batches.append,
            device="cpu",
        )
        restarted_result = restarted.scan_once()
        assert restarted_result.derived_shards_created == 0
        assert restarted_result.callback_publications == 1
        assert restarted_result.pending_admissions == 0
        assert restarted_result.acknowledged_admissions == 1
        assert len(restarted_batches) == 1
        restarted.close()
        restarted = None
    finally:
        if restarted is not None:
            restarted.close()
        if recovered is not None:
            recovered.close()
        try:
            admission.close(timeout_seconds=5.0)
        finally:
            try:
                service.stop(timeout=5.0)
            finally:
                ledger.close()
                archive.close()


def test_terminal_failure_releases_pending_self_imitation_submitter(
    tmp_path: Path,
) -> None:
    def broken_context(_loaded):
        raise RuntimeError("Director modulation store unavailable")

    service, store, config, *_ = build_service(
        tmp_path / "learner",
        context_provider=broken_context,
    )
    learner_shard, semantic = write_unstamped(store, config)
    batch = _issued_self_imitation_batch(
        tmp_path / "issued",
        latent_dim=config.latent_dim,
    )
    executor = ThreadPoolExecutor(max_workers=1)
    service.start()
    stopped = False
    try:
        submitted = executor.submit(service.submit_self_imitation, batch)
        deadline = time.monotonic() + 5.0
        while service.pending_self_imitation != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert service.pending_self_imitation == 1

        store.stamp_array(learner_shard, "dino_features", semantic)
        with pytest.raises(
            PLearnSelfImitationUpdateError,
            match="modulation store unavailable",
        ):
            submitted.result(timeout=5.0)
        assert service.state is PLearnState.FAILED
        assert service.pending_self_imitation == 0
        with pytest.raises(PLearnTerminalError, match="modulation store unavailable"):
            service.stop(timeout=5.0)
        stopped = True
    finally:
        if not stopped:
            try:
                service.stop(timeout=5.0)
            except PLearnTerminalError:
                pass
        executor.shutdown(wait=True, cancel_futures=True)
