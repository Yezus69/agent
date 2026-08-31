"""WP-08 offline acceptance tests for the RSSM and prediction heads."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from autodidact.contracts import EpisodeMeta
from autodidact.culture.reward_registry import (
    CheckerSource,
    IntrinsicSource,
    RewardRegistry,
)
from autodidact.worldmodel import (
    RSSM,
    RSSMState,
    WorldModel,
    WorldModelBatch,
    WorldModelConfig,
    WorldModelTrainer,
    benchmark_gradient_steps_per_second,
    cuda_devices_by_name,
    load_world_model_config,
    select_cuda_device_by_name,
)
from autodidact.worldmodel.replay import ReplayStore, TrainingSignals
from autodidact.worldmodel.sequences import ReplaySequenceLoader
from ci_guards.acceptance import threshold

REPO_ROOT = Path(__file__).resolve().parents[1]
COLLECTION_BATCH_SIZE = 12
COLLECTION_CONTROL_HZ = 20
COLLECTION_ACTION_CHUNK = 4


class _AutocastPActHandler:
    def __init__(self, pipeline: object) -> None:
        self.pipeline = pipeline

    def act_batch(self, requests: object):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.pipeline.act_batch(requests)  # type: ignore[attr-defined]


class _CollectionLoad:
    """Twelve environments requesting one chunk every four control ticks."""

    def __init__(self, service: object, requests: tuple[object, ...]) -> None:
        self.service = service
        self.requests = requests
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.errors: list[BaseException] = []
        self.thread = threading.Thread(
            target=self._run,
            name="worldmodel-test-p-act-load",
            daemon=True,
        )

    def _run(self) -> None:
        period = COLLECTION_ACTION_CHUNK / COLLECTION_CONTROL_HZ
        while not self.stop.is_set():
            started = time.perf_counter()
            try:
                self.service.act_many(self.requests, timeout=10.0)  # type: ignore[attr-defined]
                self.ready.set()
            except BaseException as error:
                self.errors.append(error)
                self.stop.set()
                return
            self.stop.wait(max(0.0, period - (time.perf_counter() - started)))

    def __enter__(self) -> "_CollectionLoad":
        self.thread.start()
        if not self.ready.wait(timeout=15.0):
            self.stop.set()
            self.thread.join(timeout=15.0)
            self.service.close(wait=True)  # type: ignore[attr-defined]
            if self.errors:
                raise RuntimeError("P-ACT collection load failed") from self.errors[0]
            raise RuntimeError("P-ACT collection load did not become ready")
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join(timeout=15.0)
        self.service.close(wait=True)  # type: ignore[attr-defined]
        if self.thread.is_alive():
            raise RuntimeError("P-ACT collection-load thread did not terminate")
        if self.errors:
            raise RuntimeError("P-ACT collection load failed") from self.errors[0]


def _tiny_config(**changes: object) -> WorldModelConfig:
    base = replace(
        load_world_model_config(),
        act_embedding_dim=8,
        audio_embedding_dim=4,
        action_dim=3,
        dino_target_dim=6,
        deter_dim=16,
        stoch_groups=4,
        stoch_classes=4,
        hidden_dim=32,
        head_hidden_dim=32,
        head_layers=1,
        decoder_seed_channels=16,
        batch_size=2,
        sequence_length=6,
        precision="float32",
    )
    return replace(base, **changes)


def _registry(channel: str = "checker.star.delta") -> RewardRegistry:
    registry = RewardRegistry()
    registry.register(
        channel,
        CheckerSource(checker_id="fixture-star", validation_digest="0" * 64),
        cap=10.0,
        decay=1.0,
    )
    return registry


def test_rssm_gumbel_categorical_draw_matches_mixed_probabilities() -> None:
    torch.manual_seed(101)
    rssm = RSSM(
        embedding_dim=4,
        action_dim=2,
        deter_dim=8,
        stoch_groups=1,
        stoch_classes=3,
        hidden_dim=8,
        unimix_ratio=0.1,
    )
    logits = torch.tensor([2.0, 0.5, -1.0]).repeat(40_000, 1, 1)

    draws = rssm._categorical(logits, sample=True)

    expected = rssm._mixed_probabilities(logits[:1])[0, 0]
    observed = draws[:, 0].float().mean(dim=0)
    hard = torch.nn.functional.one_hot(
        draws.argmax(dim=-1),
        rssm.stoch_classes,
    ).to(draws.dtype)
    assert torch.allclose(draws.sum(dim=-1), torch.ones_like(draws[..., 0]))
    assert torch.allclose(draws, hard, rtol=0.0, atol=1e-6)
    assert torch.allclose(observed, expected, rtol=0.0, atol=0.01)


def _batch(
    config: WorldModelConfig,
    *,
    batch_size: int | None = None,
    length: int | None = None,
    seed: int = 7,
    pixels: bool = False,
) -> WorldModelBatch:
    generator = torch.Generator().manual_seed(seed)
    b = config.batch_size if batch_size is None else batch_size
    t = config.sequence_length if length is None else length
    is_first = torch.zeros((b, t), dtype=torch.bool)
    is_first[:, 0] = True
    return WorldModelBatch(
        act_embeddings=torch.randn(
            b, t, config.act_embedding_dim, generator=generator
        ),
        audio_embeddings=torch.randn(
            b, t, config.audio_embedding_dim, generator=generator
        ),
        previous_actions=torch.randn(
            b, t, config.action_dim, generator=generator
        ).tanh(),
        dino_targets=torch.randn(
            b, t, config.dino_target_dim, generator=generator
        ),
        continue_targets=torch.ones((b, t)),
        is_first=is_first,
        loss_mask=torch.ones((b, t), dtype=torch.bool),
        audit_frames=(
            torch.randint(
                0,
                256,
                (b, t, 90, 160, 3),
                generator=generator,
                dtype=torch.uint8,
            )
            if pixels
            else None
        ),
    )


def _issued(registry: RewardRegistry, channel: str, values: torch.Tensor):
    # Tests stand in for the trusted judge/fixture process. Learner code never
    # receives this issuer capability.
    return registry.issuer(channel).issue(values, step=0)


def test_model_seat_reference_and_production_shape_are_pinned() -> None:
    config = load_world_model_config()
    assert config.architecture == "rssm_dreamerv3_dino_v1"
    assert config.embedding_dim == 576
    assert config.action_dim == 18
    assert config.latent_dim == 5120
    assert config.batch_size == 16
    assert config.sequence_length == 64
    assert (REPO_ROOT / "docs" / "adr" / "ADR-001-world-model.md").is_file()
    vendor = REPO_ROOT / "extern" / "dreamerv3-torch-reference"
    assert "6ef8646d807cd10ce0c88e10a7e943211e7fc44c" in (
        vendor / "README.md"
    ).read_text(encoding="utf-8")
    assert "MIT License" in (vendor / "LICENSE").read_text(encoding="utf-8")


def test_production_occupant_is_within_architecture_parameter_budget() -> None:
    registry = _registry()
    model = WorldModel(load_world_model_config(), registry)
    assert 150_000_000 <= model.parameter_count <= 250_000_000


def test_rssm_reset_sequence_and_differentiable_closed_loop_step() -> None:
    torch.manual_seed(3)
    rssm = RSSM(
        embedding_dim=12,
        action_dim=3,
        deter_dim=16,
        stoch_groups=4,
        stoch_classes=4,
        hidden_dim=32,
    )
    first_state = rssm.initial(2)
    assert torch.count_nonzero(first_state.deter) == 0
    assert torch.count_nonzero(first_state.stoch) == 0
    assert torch.count_nonzero(first_state.logits) == 0
    action = torch.randn(2, 3, requires_grad=True)
    imagined = rssm.imagine_step(first_state, action, sample=False)
    assert imagined.feature.shape == (2, 32)
    imagined.feature.square().mean().backward()
    assert action.grad is not None
    assert float(action.grad.abs().sum()) > 0.0

    embedding = torch.randn(2, 12)
    reset = torch.ones(2, dtype=torch.bool)
    from_history, _ = rssm.observe_step(
        embedding, action.detach(), imagined.detach(), reset, sample=False
    )
    from_initial, _ = rssm.observe_step(
        embedding, action.detach(), None, reset, sample=False
    )
    assert torch.equal(from_history.deter, from_initial.deter)
    assert torch.equal(from_history.stoch, from_initial.stoch)

    sequence = rssm.observe(
        torch.randn(2, 5, 12),
        torch.randn(2, 5, 3),
        torch.tensor(
            [[True, False, False, True, False], [True, False, False, False, False]]
        ),
        sample=False,
    )
    assert sequence.posterior.feature.shape == (2, 5, 32)
    assert sequence.prior.logits.shape == (2, 5, 4, 4)


def test_rssm_kl_uses_the_same_uniform_mixture_as_sampling() -> None:
    rssm = RSSM(
        embedding_dim=4,
        action_dim=2,
        deter_dim=3,
        stoch_groups=2,
        stoch_classes=3,
        hidden_dim=8,
        unimix_ratio=0.2,
    )
    post_logits = torch.tensor(
        [[[8.0, -4.0, -4.0], [1.0, 2.0, 3.0]]], requires_grad=True
    )
    prior_logits = torch.tensor(
        [[[-4.0, 8.0, -4.0], [3.0, 2.0, 1.0]]], requires_grad=True
    )
    zeros = torch.zeros(1, 3)
    stoch = torch.zeros(1, 2, 3)
    posterior = RSSMState(zeros, stoch, post_logits)
    prior = RSSMState(zeros, stoch, prior_logits)
    _combined, raw, _dynamic, _representation = rssm.kl_terms(
        posterior,
        prior,
        free_nats=0.0,
        dynamic_scale=1.0,
        representation_scale=1.0,
    )

    def mixed(logits: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits, dim=-1)
        return 0.8 * probabilities + 0.2 / logits.shape[-1]

    expected = torch.distributions.kl_divergence(
        torch.distributions.Categorical(probs=mixed(post_logits)),
        torch.distributions.Categorical(probs=mixed(prior_logits)),
    ).sum(dim=-1)
    assert torch.allclose(raw, expected, atol=1e-6, rtol=1e-6)


def test_world_model_heads_train_only_from_same_registry_capabilities() -> None:
    config = _tiny_config()
    channel = "checker.star.delta"
    registry = _registry(channel)
    model = WorldModel(config, registry)
    batch = _batch(config)
    values = torch.linspace(-1.0, 1.0, batch.shape[0] * batch.shape[1]).reshape(
        batch.shape
    )
    registered = {channel: _issued(registry, channel, values)}

    objective = model.loss(batch, registry, registered)
    assert torch.isfinite(objective.total)
    assert set(objective.channels) == {channel}
    objective.total.backward()
    assert model.channel_heads.heads[
        model.channel_heads._keys[channel]
    ].network[-1].weight.grad is not None
    assert model.dino_head.network[-1].weight.grad is not None
    assert model.continue_head.network[-1].weight.grad is not None
    assert all(parameter.grad is None for parameter in model.audit_decoder.parameters())

    with pytest.raises(TypeError, match="RegisteredReward"):
        model.loss(batch, registry, {channel: values})  # type: ignore[dict-item]

    wrong_shape = _issued(registry, channel, values[:, :-1])
    with pytest.raises(ValueError, match="must have shape"):
        model.loss(batch, registry, {channel: wrong_shape})

    invalid_continue = replace(
        batch, continue_targets=torch.full(batch.shape, 1.5)
    )
    with pytest.raises(ValueError, match="probabilities"):
        model.loss(invalid_continue, registry, registered)

    nonfinite = replace(batch, dino_targets=batch.dino_targets.clone())
    nonfinite.dino_targets[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        model.loss(nonfinite, registry, registered)

    foreign = _registry(channel)
    with pytest.raises(ValueError, match="different registry"):
        model.loss(
            batch,
            registry,
            {channel: _issued(foreign, channel, values)},
        )

    registry.suspend(channel)
    with pytest.raises(ValueError, match="active model channels"):
        model.loss(batch, registry, registered)


def test_audit_decoder_is_explicit_nhwc_and_has_no_channel_dependency() -> None:
    config = _tiny_config()
    registry = _registry()
    model = WorldModel(config, registry)
    state = model.rssm.initial(2)
    pixels = model.decode_pixels_for_audit(state)
    assert pixels.shape == (2, 90, 160, 3)
    assert bool(((pixels >= 0.0) & (pixels <= 1.0)).all())

    prediction = model.evaluate_state(state)
    assert prediction.feature.shape == (2, config.latent_dim)
    assert prediction.continue_probability.shape == (2,)
    assert prediction.dino_features.shape == (2, config.dino_target_dim)
    assert set(prediction.channel_values) == set(model.channel_names)


def test_replay_sequence_semantics_and_offline_training_boundary(
    tmp_path: Path,
) -> None:
    config = _tiny_config(batch_size=2, sequence_length=6)
    channel = "checker.star.delta"
    count = 24
    rng = np.random.default_rng(19)
    arrays = {
        "act_embedding": rng.normal(
            size=(count, config.act_embedding_dim)
        ).astype(np.float32),
        "audio_embedding": rng.normal(
            size=(count, config.audio_embedding_dim)
        ).astype(np.float32),
        "previous_action": rng.uniform(
            -1, 1, size=(count, config.action_dim)
        ).astype(np.float32),
        "dino_features": rng.normal(
            size=(count, config.dino_target_dim)
        ).astype(np.float32),
        "continue": np.ones(count, dtype=np.uint8),
        "is_first": np.asarray([True] + [False] * (count - 1)),
        "frame_u8": rng.integers(
            0, 256, size=(count, 90, 160, 3), dtype=np.uint8
        ),
        f"reward.{channel}": (arrays_signal := rng.normal(size=count).astype(np.float32)),
    }
    store = ReplayStore(tmp_path / "replay", shard_steps=count)
    store.write_shard(
        "fixture-world-model",
        arrays,
        EpisodeMeta(
            episode_id="fixture-episode",
            source="actor",
            config_hash="sha256:fixture",
            adapter="fixture",
            speed_x=1.0,
            save_slot_origin=None,
        ),
    )

    loaded = ReplaySequenceLoader(store, config).sample(
        rng=np.random.default_rng(4)
    )
    batch = loaded.batch
    assert batch.shape == (2, 6)
    assert batch.is_first[:, 0].all()
    assert torch.count_nonzero(batch.previous_actions[:, 0]) == 0
    assert batch.audit_frames is None
    assert not hasattr(batch, "rewards")

    selected_values = np.stack(
        [arrays_signal[window.start : window.stop] for window in loaded.windows]
    )
    registry = _registry(channel)
    issued = _issued(registry, channel, torch.from_numpy(selected_values))
    trainer = WorldModelTrainer(
        WorldModel(config, registry), registry, device=torch.device("cpu")
    )
    result = trainer.step(batch, {channel: issued})
    assert np.isfinite(result.gradient_norm)
    assert np.isfinite(result.metrics["loss/total"])


def test_replay_short_tail_is_padded_and_loss_masked(tmp_path: Path) -> None:
    config = _tiny_config(batch_size=1, sequence_length=6)
    count = 4
    arrays = {
        "act_embedding": np.ones(
            (count, config.act_embedding_dim), dtype=np.float32
        ),
        "previous_action": np.ones(
            (count, config.action_dim), dtype=np.float32
        ),
        "dino_features": np.ones(
            (count, config.dino_target_dim), dtype=np.float32
        ),
        "continue": np.ones(count, dtype=np.uint8),
        "is_first": np.asarray([True, False, False, False]),
    }
    store = ReplayStore(tmp_path / "short-tail", shard_steps=8)
    store.write_shard(
        "tail",
        arrays,
        EpisodeMeta(
            episode_id="tail-episode",
            source="actor",
            config_hash="sha256:tail",
            adapter="fixture",
            speed_x=1.0,
            save_slot_origin=None,
        ),
    )
    loaded = ReplaySequenceLoader(store, config).sample(
        rng=np.random.default_rng(1)
    )
    assert loaded.windows[0].valid_steps == count
    assert loaded.batch.loss_mask is not None
    assert loaded.batch.loss_mask.tolist() == [[True, True, True, True, False, False]]
    assert torch.count_nonzero(loaded.batch.act_embeddings[:, count:]) == 0
    assert loaded.batch.is_first[:, count:].all()


def test_fixed_fixture_learning_improves_dino_and_channel_predictions(
    tmp_path: Path,
) -> None:
    torch.manual_seed(11)
    config = _tiny_config(
        dino_target_dim=2,
        deter_dim=32,
        stoch_groups=8,
        stoch_classes=8,
        hidden_dim=64,
        head_hidden_dim=64,
        batch_size=16,
        sequence_length=10,
        learning_rate=3e-3,
        audit_decoder_scale=0.0,
    )
    channel = "checker.fixture.binary"
    registry = _registry(channel)
    model = WorldModel(config, registry)

    def write_fixture(name: str, seed: int) -> ReplayStore:
        generator = np.random.default_rng(seed)
        store = ReplayStore(
            tmp_path / name, shard_steps=config.sequence_length
        )
        for episode in range(24):
            actions = np.zeros(
                (config.sequence_length, config.action_dim), dtype=np.float32
            )
            actions[1:, 0] = generator.choice(
                (-1.0, 1.0), size=config.sequence_length - 1
            )
            state = np.zeros(config.sequence_length, dtype=np.float32)
            state[0] = generator.uniform(-1.0, 1.0)
            for index in range(1, config.sequence_length):
                state[index] = 0.82 * state[index - 1] + 0.55 * actions[index, 0]
            act = np.zeros(
                (config.sequence_length, config.act_embedding_dim), dtype=np.float32
            )
            act[:, 0] = state
            act[:, 1] = np.square(state)
            act[:, 2] = np.sin(state)
            act[:, 3] = np.cos(state)
            act[:, 4:] = generator.normal(
                scale=0.02,
                size=(config.sequence_length, config.act_embedding_dim - 4),
            )
            targets = np.stack((state, np.sin(state)), axis=-1).astype(np.float32)
            labels = (state > 0.0).astype(np.float32)
            store.write_shard(
                f"{name}-{episode}",
                {
                    "act_embedding": act,
                    "audio_embedding": np.zeros(
                        (config.sequence_length, config.audio_embedding_dim),
                        dtype=np.float32,
                    ),
                    "previous_action": actions,
                    "dino_features": targets,
                    "continue": np.ones(config.sequence_length, dtype=np.uint8),
                    "is_first": np.asarray(
                        [True] + [False] * (config.sequence_length - 1)
                    ),
                    f"reward.{channel}": labels,
                },
                EpisodeMeta(
                    episode_id=f"{name}-episode-{episode}",
                    source="actor",
                    config_hash="sha256:fixture-quality",
                    adapter="fixture",
                    speed_x=1.0,
                    save_slot_origin=None,
                ),
                training=TrainingSignals(verified=True),
            )
        return store

    def load_fixture(
        store: ReplayStore, seed: int
    ) -> tuple[WorldModelBatch, torch.Tensor]:
        loaded = ReplaySequenceLoader(store, config).sample(
            rng=np.random.default_rng(seed)
        )
        selected: list[np.ndarray] = []
        for window in loaded.windows:
            assert window.shard.training.verified
            with store.open_sample(window.shard) as opened:
                values = np.array(
                    opened[f"reward.{channel}"][window.start : window.stop],
                    copy=True,
                )
            selected.append(values)
        return loaded.batch, torch.from_numpy(np.stack(selected))

    train_batch, train_labels = load_fixture(
        write_fixture("train", 21), 121
    )
    heldout_batch, heldout_labels = load_fixture(
        write_fixture("heldout", 22), 122
    )
    train_issued = {
        channel: _issued(registry, channel, train_labels)
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    first = float(model.loss(train_batch, registry, train_issued).total.detach())
    for _ in range(240):
        optimizer.zero_grad(set_to_none=True)
        objective = model.loss(train_batch, registry, train_issued)
        objective.total.backward()
        optimizer.step()
    last = float(model.loss(train_batch, registry, train_issued).total.detach())
    assert last < 0.6 * first

    with torch.no_grad():
        observed = model.observe(heldout_batch, sample=False)
        burn_in = 3
        posterior = observed.states.posterior
        start = RSSMState(
            deter=posterior.deter[:, burn_in - 1],
            stoch=posterior.stoch[:, burn_in - 1],
            logits=posterior.logits[:, burn_in - 1],
        )
        imagined = model.imagine(
            start,
            heldout_batch.previous_actions[:, burn_in:],
            sample=False,
        )
        # The checker-head acceptance is evaluated on held-out verified
        # observations, while the separate semantic test below is action-only.
        predictions = model.channel_heads.values(observed.features)[channel]
        auc = _binary_auc(
            predictions.flatten(), heldout_labels.flatten()
        )
        dino_prediction = imagined.dino_features
        target = heldout_batch.dino_targets[:, burn_in:]
        transformed_target = torch.sign(target) * torch.log1p(torch.abs(target))
        model_error = torch.mean(
            (dino_prediction - transformed_target) ** 2
        )
        train_actions = train_batch.previous_actions[:, 1:].reshape(
            -1, config.action_dim
        )
        train_targets = train_batch.dino_targets[:, 1:].reshape(
            -1, config.dino_target_dim
        )
        heldout_actions = heldout_batch.previous_actions[:, burn_in:].reshape(
            -1, config.action_dim
        )
        nearest = torch.cdist(heldout_actions, train_actions).argmin(dim=-1)
        baseline = train_targets[nearest]
        baseline = torch.sign(baseline) * torch.log1p(torch.abs(baseline))
        baseline_error = torch.mean(
            (baseline - transformed_target.reshape(-1, config.dino_target_dim))
            ** 2
        )
    print(
        f"held-out checker AUC={auc:.4f}; open-loop DINO MSE="
        f"{float(model_error):.5f}; action-NN MSE={float(baseline_error):.5f}"
    )
    assert auc >= threshold(
        "worldmodel", "reward_head_min_auc", root=REPO_ROOT
    )
    assert model_error < baseline_error


def _binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    comparisons = (positive[:, None] > negative[None, :]).float()
    ties = (positive[:, None] == negative[None, :]).float()
    return float((comparisons + 0.5 * ties).mean())


@pytest.mark.skipif(
    not cuda_devices_by_name("RTX 4090"),
    reason="no CUDA device whose queried name contains RTX 4090",
)
def test_gradient_throughput_on_name_selected_rtx_4090() -> None:
    """Canonical production-shape benchmark; not opt-in on the target box."""

    torch.manual_seed(29)
    config = load_world_model_config()
    channel = "intrinsic.fixture"
    registry = RewardRegistry()
    registry.register(
        channel,
        IntrinsicSource(signal="fixture-disagreement"),
        cap=1.0,
        decay=0.999,
    )
    selected = select_cuda_device_by_name("RTX 4090")
    assert "RTX 4090" in torch.cuda.get_device_name(selected.index)
    trainer = WorldModelTrainer(
        WorldModel(config, registry), registry, device=selected
    )
    from autodidact.actor import (
        PActPipeline,
        PActRequest,
        PActService,
        WorldModelActStepper,
        build_actor,
        load_actor_config,
    )
    from autodidact.substrate import build_act_encoder, build_audio_encoder

    actor_config = load_actor_config()
    actor = build_actor(actor_config).to(
        device=selected, dtype=actor_config.torch_dtype
    )
    inference_model = WorldModel(config, registry).to(selected).eval()
    inference_model.load_state_dict(trainer.model.state_dict())
    pipeline = PActPipeline(
        build_act_encoder(device=selected),
        actor,
        WorldModelActStepper(inference_model),
        device=selected,
        audio_encoder=build_audio_encoder(device=selected),
    )
    service = PActService(
        _AutocastPActHandler(pipeline),
        batch_window_ms=actor_config.pact_batch_window_ms,
        max_batch_size=actor_config.pact_max_batch_size,
    )
    requests = tuple(
        PActRequest(
            env_id=f"collection-{index}",
            frames_u8=torch.randint(
                0, 256, (4, 90, 160, 3), dtype=torch.uint8
            ),
            goal=torch.zeros(actor_config.goal_dim),
            audio_i16=torch.randint(
                -16_000,
                16_001,
                (3_200,),
                dtype=torch.int16,
            ),
            deterministic=True,
        )
        for index in range(COLLECTION_BATCH_SIZE)
    )
    batch = _batch(config, batch_size=16, length=64, seed=31).to(selected)
    values = torch.zeros((16, 64), dtype=torch.float32)
    registered = {channel: _issued(registry, channel, values)}
    with _CollectionLoad(service, requests):
        steps_per_second = benchmark_gradient_steps_per_second(
            trainer,
            batch,
            registered,
            # Continuous operation is the acceptance target.  Settle both the
            # learner and the already-live co-resident collection cadence,
            # then measure one long synchronized wall-clock interval so a
            # single 200 ms P-ACT phase boundary cannot decide the result.
            warmup_steps=5,
            measured_steps=20,
        )
    minimum = threshold(
        "worldmodel", "min_gradient_steps_per_second", root=REPO_ROOT
    )
    print(
        f"co-resident worldmodel throughput: {steps_per_second:.3f} grad-steps/s "
        f"on {torch.cuda.get_device_name(selected.index)} (minimum {minimum:.3f})"
    )
    assert steps_per_second >= minimum
