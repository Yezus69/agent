from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.device.sm64 import Sm64Fleet
from autodidact.substrate.act import (
    ACT_EMBEDDING_DIM,
    AUDIO_EMBEDDING_DIM,
    ActPathEncoder,
    AudioEncoder,
)
from autodidact.substrate.config import (
    build_act_encoder,
    build_audio_encoder,
    load_act_model_spec,
    load_audio_model_spec,
)
from autodidact.substrate.stack import (
    FrameStack,
    FrameStackEmptyError,
    RetrogradeObservationError,
)
from autodidact.substrate.semantic import (
    AsyncSemanticStamper,
    FrameValidationError,
    SemanticConfigurationError,
    SemanticEncoder,
    StampQueueFullError,
    StamperClosedError,
    load_semantic_model_specs,
)
from autodidact.substrate.stamping import (
    ReplayFeatureStamper,
    ReplayStampQueueFullError,
)
from autodidact.worldmodel.replay import ReplayStore
from ci_guards.acceptance import threshold


ROOT = Path(__file__).resolve().parents[1]
RUN_ACCEPTANCE = os.environ.get("AUTODIDACT_SUBSTRATE_ACCEPTANCE") == "1"


def _observation(value: int, timestamp: int) -> Observation:
    low = np.full((90, 160, 3), value, dtype=np.uint8)
    high = np.full((360, 640, 3), value, dtype=np.uint8)
    return Observation(
        frame_u8=low,
        frame_hi_u8=high,
        audio_i16=None,
        t_game_ms=timestamp,
    )


def _episode_meta() -> EpisodeMeta:
    return EpisodeMeta(
        episode_id="substrate-test",
        source="actor",
        config_hash="test-config",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )


def test_frame_stack_owns_orders_and_resets_canonical_observations() -> None:
    stack = FrameStack()
    with pytest.raises(FrameStackEmptyError):
        _ = stack.frames

    first = stack.push(_observation(1, 10))
    assert first.shape == (4, 90, 160, 3)
    assert first.dtype == np.uint8
    assert not first.flags.writeable
    assert np.all(first == 1)

    for value in range(2, 6):
        stack.push(_observation(value, value * 10))
    snapshot = stack.frames
    assert tuple(int(frame[0, 0, 0]) for frame in snapshot) == (2, 3, 4, 5)
    assert len(stack) == 4
    assert stack.full

    before = snapshot.copy()
    with pytest.raises(RetrogradeObservationError):
        stack.push(_observation(99, 1))
    assert np.array_equal(stack.frames, before)

    stack.reset()
    assert not stack.initialized
    restarted = stack.push(_observation(9, 0))
    assert np.all(restarted == 9)


def test_act_encoder_is_trainable_contract_sized_and_semantically_isolated() -> None:
    encoder = ActPathEncoder()
    assert encoder.parameter_count == 15_876_416
    assert encoder.output_dim == ACT_EMBEDDING_DIM
    assert all(parameter.requires_grad for parameter in encoder.parameters())

    frames = torch.randint(0, 256, (2, 4, 90, 160, 3), dtype=torch.uint8)
    with torch.no_grad():
        encoded = encoder(frames)
    assert encoded.shape == (2, ACT_EMBEDDING_DIM)
    assert encoded.dtype == torch.float32
    assert torch.isfinite(encoded).all()

    tiny = ActPathEncoder(base_channels=4, output_dim=8)
    loss = tiny(frames[:1]).square().mean()
    loss.backward()
    assert any(parameter.grad is not None for parameter in tiny.parameters())

    tree = ast.parse((ROOT / "src/autodidact/substrate/act.py").read_text("utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported.update(
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    )
    assert not any(
        "semantic" in module or "transformers" in module for module in imported
    )
    isolation = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from autodidact.substrate import ActPathEncoder; "
            "assert 'autodidact.substrate.semantic' not in sys.modules; "
            "assert 'transformers' not in sys.modules",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert isolation.returncode == 0, isolation.stderr

    stack = FrameStack()
    stacked = stack.push(_observation(17, 0))
    boundary_batch = torch.from_numpy(np.stack([stacked, stacked]))
    with torch.no_grad():
        boundary_output = encoder(boundary_batch)
    assert boundary_output.shape == (2, ACT_EMBEDDING_DIM)

    with pytest.raises(TypeError):
        encoder(boundary_batch.float())
    with pytest.raises(ValueError):
        encoder(torch.zeros((0, 4, 90, 160, 3), dtype=torch.uint8))
    with pytest.raises(ValueError):
        encoder(torch.zeros((1, 90, 160, 3), dtype=torch.uint8))


def test_audio_encoder_has_fixed_width_and_explicit_availability() -> None:
    encoder = AudioEncoder()
    missing, missing_mask = encoder.encode_optional(None, batch_size=3)
    assert missing.shape == (3, AUDIO_EMBEDDING_DIM)
    assert torch.count_nonzero(missing) == 0
    assert missing_mask.tolist() == [False, False, False]

    audio = torch.zeros((2, 800), dtype=torch.int16)
    present, present_mask = encoder.encode_optional(audio)
    assert present.shape == (2, AUDIO_EMBEDDING_DIM)
    assert torch.isfinite(present).all()
    assert present_mask.tolist() == [True, True]

    samples = torch.arange(1_600, dtype=torch.float32)
    tone = torch.sin(samples * (2.0 * torch.pi * 440.0 / 16_000.0)) * 20_000.0
    tone_i16 = tone.to(torch.int16).unsqueeze(0)
    tone_embedding = encoder(tone_i16)
    assert torch.isfinite(tone_embedding).all()
    assert not torch.equal(tone_embedding, encoder(torch.zeros_like(tone_i16)))
    tone_embedding.square().mean().backward()
    assert any(parameter.grad is not None for parameter in encoder.parameters())

    with pytest.raises(TypeError):
        encoder(tone_i16.float())
    with pytest.raises(ValueError):
        encoder(torch.zeros((1, 0), dtype=torch.int16))
    with pytest.raises(ValueError):
        encoder(tone_i16, batch_size=2)


def test_model_config_pins_separate_replay_and_place_seats() -> None:
    loaded = yaml.safe_load((ROOT / "configs/models.yaml").read_text("utf-8"))
    substrate = loaded["substrate"]
    assert substrate["act"]["output_dim"] == ACT_EMBEDDING_DIM
    assert substrate["semantic"]["replay"]["dimension"] == 768
    assert substrate["semantic"]["place"]["dimension"] == 384
    assert (
        substrate["semantic"]["replay"]["model_id"]
        != substrate["semantic"]["place"]["model_id"]
    )
    assert substrate["semantic"]["replay"]["local_files_only"] is True
    assert substrate["semantic"]["place"]["local_files_only"] is True
    replay_spec, place_spec = load_semantic_model_specs()
    assert replay_spec.dimension == 768
    assert place_spec.dimension == 384
    assert replay_spec.revision == substrate["semantic"]["replay"]["revision"]
    act_spec = load_act_model_spec()
    assert (
        act_spec.frame_height,
        act_spec.frame_width,
        act_spec.frame_stack,
        act_spec.frame_channels,
        act_spec.base_channels,
    ) == (90, 160, 4, 3, 64)
    configured_act = build_act_encoder(device="cpu")
    assert configured_act.parameter_count == 15_876_416
    assert next(configured_act.parameters()).dtype == torch.float16
    audio_spec = load_audio_model_spec()
    assert (
        audio_spec.sample_rate,
        audio_spec.n_fft,
        audio_spec.hop_length,
        audio_spec.mel_bins,
        audio_spec.output_dim,
    ) == (16_000, 400, 160, 64, 64)
    configured_audio = build_audio_encoder(device="cpu")
    assert configured_audio.embedding_dim == AUDIO_EMBEDDING_DIM


def test_model_config_rejects_incompatible_schema_and_seat_typos(
    tmp_path: Path,
) -> None:
    source = yaml.safe_load((ROOT / "configs/models.yaml").read_text("utf-8"))

    incompatible = yaml.safe_load(yaml.safe_dump(source))
    incompatible["schema_version"] = 2
    incompatible_path = tmp_path / "incompatible.yaml"
    incompatible_path.write_text(yaml.safe_dump(incompatible), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_act_model_spec(incompatible_path)
    with pytest.raises(ValueError, match="schema_version"):
        load_audio_model_spec(incompatible_path)
    with pytest.raises(SemanticConfigurationError, match="schema_version"):
        load_semantic_model_specs(incompatible_path)

    for seat, loader, expected_error in (
        ("act", load_act_model_spec, ValueError),
        ("audio", load_audio_model_spec, ValueError),
    ):
        misspelled = yaml.safe_load(yaml.safe_dump(source))
        misspelled["substrate"][seat]["output_dims"] = 999
        path = tmp_path / f"misspelled-{seat}.yaml"
        path.write_text(yaml.safe_dump(misspelled), encoding="utf-8")
        with pytest.raises(expected_error, match="unknown key"):
            loader(path)

    misspelled_semantic = yaml.safe_load(yaml.safe_dump(source))
    misspelled_semantic["substrate"]["semantic"]["replay"]["dimensions"] = 768
    semantic_path = tmp_path / "misspelled-semantic.yaml"
    semantic_path.write_text(
        yaml.safe_dump(misspelled_semantic),
        encoding="utf-8",
    )
    with pytest.raises(SemanticConfigurationError, match="unknown key"):
        load_semantic_model_specs(semantic_path)


class _FakeDino(torch.nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(dimension))
        self.register_buffer("basis", torch.linspace(0.5, 1.5, dimension))

    def forward(self, pixels: torch.Tensor) -> SimpleNamespace:
        pooled_rgb = pixels.mean(dim=(-2, -1))
        pooled = (
            pooled_rgb[:, :1] * self.basis
            + pooled_rgb[:, 1:2] * self.basis.flip(0)
            + pooled_rgb[:, 2:3]
        )
        return SimpleNamespace(pooler_output=pooled * self.scale)


class _GateDino(_FakeDino):
    def __init__(self, dimension: int) -> None:
        super().__init__(dimension)
        self.entered = Event()
        self.release = Event()
        self._first_call = True

    def forward(self, pixels: torch.Tensor) -> SimpleNamespace:
        if self._first_call:
            self._first_call = False
            self.entered.set()
            if not self.release.wait(timeout=10):
                raise TimeoutError("test did not release gated DINO inference")
        return super().forward(pixels)


class _FailOnceDino(_FakeDino):
    def __init__(self, dimension: int) -> None:
        super().__init__(dimension)
        self._should_fail = True

    def forward(self, pixels: torch.Tensor) -> SimpleNamespace:
        if self._should_fail:
            self._should_fail = False
            raise RuntimeError("synthetic one-shot model failure")
        return super().forward(pixels)


def test_semantic_encoders_are_frozen_typed_and_async() -> None:
    replay_model = _FakeDino(768)
    place_model = _FakeDino(384)
    encoder = SemanticEncoder(
        device="cpu",
        replay_model=replay_model,
        place_model=place_model,
        replay_precision="float32",
        place_precision="float32",
        replay_batch_size=3,
        place_batch_size=2,
    )
    assert not replay_model.training
    assert not place_model.training
    assert not any(parameter.requires_grad for parameter in replay_model.parameters())
    assert not any(parameter.requires_grad for parameter in place_model.parameters())

    replay_frames = np.stack(
        [np.full((90, 160, 3), value, dtype=np.uint8) for value in (32, 96, 160, 224)]
    )
    replay_features = encoder.encode_replay(replay_frames)
    assert replay_features.shape == (4, 768)
    assert replay_features.dtype == np.float32
    assert np.isfinite(replay_features).all()

    place_frames = np.stack(
        [np.full((360, 640, 3), value, dtype=np.uint8) for value in (32, 196)]
    )
    place_features = encoder.encode_places(place_frames)
    assert place_features.shape == (2, 384)
    assert place_features.dtype == np.float32
    assert np.allclose(np.linalg.norm(place_features, axis=1), 1.0, atol=1e-5)

    with AsyncSemanticStamper(
        encoder,
        device="cpu",
        max_batch_frames=4,
        queue_capacity=2,
    ) as stamper:
        first = stamper.submit(replay_frames[:2])
        second = stamper.submit(replay_frames[2:])
        assert first.result(timeout=10).shape == (2, 768)
        assert second.result(timeout=10).shape == (2, 768)

    with pytest.raises(FrameValidationError):
        encoder.encode_replay(np.zeros((1, 91, 160, 3), dtype=np.uint8))


def test_async_semantic_stamper_bounds_owned_work_and_preserves_wire_dtype() -> None:
    replay_model = _GateDino(768)
    encoder = SemanticEncoder(
        device="cpu",
        replay_model=replay_model,
        place_model=_FakeDino(384),
        replay_precision="float32",
        place_precision="float32",
        replay_batch_size=8,
    )
    opaque_white = np.full((1, 90, 160, 3), 255, dtype=np.uint8)
    normalized_white = np.ones((1, 90, 160, 3), dtype=np.float32)
    mutable_white = opaque_white.copy()
    stamper = AsyncSemanticStamper(
        encoder,
        device="cpu",
        max_batch_frames=4,
        queue_capacity=4,
    )
    try:
        futures = [stamper.submit(opaque_white)]
        assert replay_model.entered.wait(timeout=5)
        futures.append(stamper.submit(normalized_white))
        futures.append(stamper.submit(mutable_white))
        futures.append(stamper.submit(normalized_white))
        mutable_white.fill(0)

        assert stamper.pending == 4
        with pytest.raises(StampQueueFullError):
            stamper.submit(opaque_white, block=False)
        with pytest.raises(StampQueueFullError):
            stamper.submit(opaque_white, timeout=0.02)

        replay_model.release.set()
        outputs = [future.result(timeout=10) for future in futures]
        assert stamper.pending == 0
    finally:
        replay_model.release.set()
        stamper.close(wait=True)

    for output in outputs[1:]:
        assert np.allclose(output, outputs[0], atol=1e-5)
    with pytest.raises(StamperClosedError):
        stamper.submit(opaque_white)


def test_async_semantic_callback_close_and_reentrant_submit_cannot_deadlock() -> None:
    replay_model = _GateDino(768)
    encoder = SemanticEncoder(
        device="cpu",
        replay_model=replay_model,
        place_model=_FakeDino(384),
        replay_precision="float32",
        place_precision="float32",
    )
    frames = np.zeros((1, 90, 160, 3), dtype=np.uint8)
    stamper = AsyncSemanticStamper(
        encoder,
        device="cpu",
        max_batch_frames=1,
        queue_capacity=1,
    )
    callback_done = Event()
    callback_errors: list[BaseException] = []
    future = stamper.submit(frames)
    assert replay_model.entered.wait(timeout=5)

    def close_from_callback(_future: object) -> None:
        try:
            stamper.submit(frames)
        except BaseException as error:
            callback_errors.append(error)
        try:
            stamper.close(wait=True)
        finally:
            callback_done.set()

    future.add_done_callback(close_from_callback)
    replay_model.release.set()
    assert future.result(timeout=10).shape == (1, 768)
    assert callback_done.wait(timeout=5)
    stamper.close(wait=True)
    assert len(callback_errors) == 1
    assert isinstance(callback_errors[0], RuntimeError)
    assert stamper.closed


def test_async_semantic_cancellation_releases_pinned_admission_promptly() -> None:
    replay_model = _GateDino(768)
    encoder = SemanticEncoder(
        device="cpu",
        replay_model=replay_model,
        place_model=_FakeDino(384),
        replay_precision="float32",
        place_precision="float32",
    )
    frames = np.zeros((1, 90, 160, 3), dtype=np.uint8)
    stamper = AsyncSemanticStamper(
        encoder,
        device="cpu",
        max_batch_frames=1,
        queue_capacity=2,
    )
    try:
        first = stamper.submit(frames)
        assert replay_model.entered.wait(timeout=5)
        cancelled = stamper.submit(frames)
        assert stamper.pending == 2
        assert cancelled.cancel()
        assert stamper.pending == 1
        replacement = stamper.submit(frames, block=False)
        replay_model.release.set()
        assert first.result(timeout=10).shape == (1, 768)
        assert replacement.result(timeout=10).shape == (1, 768)
        assert stamper.pending == 0
    finally:
        replay_model.release.set()
        stamper.close(wait=True)

    assert cancelled.cancelled()


def test_async_semantic_model_failure_does_not_strand_the_worker() -> None:
    encoder = SemanticEncoder(
        device="cpu",
        replay_model=_FailOnceDino(768),
        place_model=_FakeDino(384),
        replay_precision="float32",
        place_precision="float32",
    )
    frames = np.zeros((1, 90, 160, 3), dtype=np.uint8)
    with AsyncSemanticStamper(
        encoder,
        device="cpu",
        max_batch_frames=1,
        queue_capacity=1,
    ) as stamper:
        with pytest.raises(RuntimeError, match="one-shot"):
            stamper.submit(frames).result(timeout=10)
        recovered = stamper.submit(frames).result(timeout=10)
        assert recovered.shape == (1, 768)
        assert stamper.pending == 0


class _CountingSemantic:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode_replay(self, frames: np.ndarray) -> np.ndarray:
        self.batch_sizes.append(frames.shape[0])
        means = frames.mean(axis=(1, 2, 3), dtype=np.float32)
        return np.repeat(means[:, None], 768, axis=1).astype(np.float32)


class _GateCountingSemantic(_CountingSemantic):
    def __init__(self) -> None:
        super().__init__()
        self.entered = Event()
        self.release = Event()

    def encode_replay(self, frames: np.ndarray) -> np.ndarray:
        self.entered.set()
        if not self.release.wait(timeout=10):
            raise TimeoutError("test did not release gated replay stamping")
        return super().encode_replay(frames)


class _CountingStore(ReplayStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root, shard_steps=7)
        self.stamp_calls = 0

    def stamp_array(self, shard, name, values):  # type: ignore[no-untyped-def]
        self.stamp_calls += 1
        return super().stamp_array(shard, name, values)


def test_replay_feature_stamping_is_batched_async_and_atomic(tmp_path: Path) -> None:
    store = _CountingStore(tmp_path / "replay")
    frames = np.arange(7 * 90 * 160 * 3, dtype=np.uint8).reshape(7, 90, 160, 3)
    shard = store.write_shard(
        "substrate-shard",
        {"frame_u8": frames},
        _episode_meta(),
    )
    encoder = _CountingSemantic()
    with ReplayFeatureStamper(store, encoder, max_batch_frames=3) as stamper:
        stamped = stamper.submit(shard).result(timeout=10)

    assert encoder.batch_sizes == [3, 3, 1]
    assert store.stamp_calls == 1
    assert "dino_features" in stamped.array_names
    with store.open_sample(stamped) as opened:
        features = np.array(opened["dino_features"], copy=True)
    assert features.shape == (7, 768)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_replay_stamper_bounds_jobs_and_closes_safely_from_callback(
    tmp_path: Path,
) -> None:
    store = _CountingStore(tmp_path / "bounded-replay")
    frames = np.zeros((7, 90, 160, 3), dtype=np.uint8)
    first_shard = store.write_shard(
        "bounded-first", {"frame_u8": frames}, _episode_meta()
    )
    second_shard = store.write_shard(
        "bounded-second",
        {"frame_u8": frames},
        _episode_meta(),
    )
    encoder = _GateCountingSemantic()
    stamper = ReplayFeatureStamper(
        store,
        encoder,
        max_batch_frames=7,
        queue_capacity=1,
    )
    callback_done = Event()
    callback_errors: list[BaseException] = []
    first = stamper.submit(first_shard)
    assert encoder.entered.wait(timeout=5)
    assert stamper.pending == 1
    with pytest.raises(ReplayStampQueueFullError):
        stamper.submit(second_shard, block=False)
    with pytest.raises(ReplayStampQueueFullError):
        stamper.submit(second_shard, timeout=0.02)

    def close_from_callback(_future: object) -> None:
        try:
            stamper.submit(second_shard)
        except BaseException as error:
            callback_errors.append(error)
        try:
            stamper.close()
        finally:
            callback_done.set()

    first.add_done_callback(close_from_callback)
    encoder.release.set()
    stamped = first.result(timeout=10)
    assert callback_done.wait(timeout=5)
    stamper.close()

    assert "dino_features" in stamped.array_names
    assert stamper.pending == 0
    assert stamper.closed
    assert len(callback_errors) == 1
    assert isinstance(callback_errors[0], RuntimeError)
    with pytest.raises(RuntimeError, match="closed"):
        stamper.submit(second_shard)


def test_replay_stamper_cancellation_releases_bounded_admission(
    tmp_path: Path,
) -> None:
    store = _CountingStore(tmp_path / "cancelled-replay")
    frames = np.zeros((7, 90, 160, 3), dtype=np.uint8)
    first_shard = store.write_shard(
        "cancel-first", {"frame_u8": frames}, _episode_meta()
    )
    second_shard = store.write_shard(
        "cancel-second",
        {"frame_u8": frames},
        _episode_meta(),
    )
    encoder = _GateCountingSemantic()
    stamper = ReplayFeatureStamper(
        store,
        encoder,
        max_batch_frames=7,
        queue_capacity=2,
    )
    first = stamper.submit(first_shard)
    assert encoder.entered.wait(timeout=5)
    cancelled = stamper.submit(second_shard)
    assert stamper.pending == 2
    assert cancelled.cancel()
    encoder.release.set()
    assert "dino_features" in first.result(timeout=10).array_names
    stamper.close()
    assert cancelled.cancelled()
    assert stamper.pending == 0


def _select_4090() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for substrate acceptance")
    device = torch.device("cuda", 0)
    if "4090" not in torch.cuda.get_device_name(device):
        pytest.skip("an RTX 4090 on logical cuda:0 is required for acceptance")
    return device


@pytest.fixture(scope="module")
def gpu_semantic_encoder() -> SemanticEncoder:
    device = _select_4090()
    encoder = SemanticEncoder(device=device)
    yield encoder
    del encoder
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def real_sm64_observations(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[tuple[Observation, ...], Observation]:
    runtime = tmp_path_factory.mktemp("substrate-native")
    action = Action(stick=(0.0, 0.0), buttons=0, chunk_len=3)
    with Sm64Fleet(runtime, instances=1, speed_x=5.0) as fleet:
        history = [fleet.observations()[0]]
        rendered: Observation | None = None
        for _ in range(20):
            observation = fleet.step((action,))[0]
            history.append(observation)
            if (
                observation.frame_hi_u8 is not None
                and np.ptp(observation.frame_hi_u8) > 1
            ):
                rendered = observation
                if len(history) >= 4:
                    break
        assert rendered is not None, "native SM64 did not emit rendered pixels"
        return tuple(history[-4:]), rendered


@pytest.mark.skipif(
    not RUN_ACCEPTANCE,
    reason="set AUTODIDACT_SUBSTRATE_ACCEPTANCE=1 for GPU capability tests",
)
def test_act_path_latency_acceptance() -> None:
    device = _select_4090()
    batch_size = int(threshold("substrate", "act_batch_size"))
    limit_ms = threshold("substrate", "act_latency_p99_max_ms")
    encoder = build_act_encoder(device=device).eval()
    host = torch.randint(
        0,
        256,
        (batch_size, 4, 90, 160, 3),
        dtype=torch.uint8,
        pin_memory=True,
    )
    assert host.is_pinned()

    with torch.inference_mode():
        for _ in range(50):
            encoder(host)
        torch.cuda.synchronize(device)
        samples: list[float] = []
        for _ in range(300):
            started = time.perf_counter()
            encoder(host)
            torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - started) * 1_000.0)
    p99_ms = float(np.percentile(samples, 99))
    print(f"act-path wall-clock p99: {p99_ms:.3f} ms")
    assert p99_ms <= limit_ms, f"act-path p99 {p99_ms:.3f} ms exceeds {limit_ms:.3f} ms"


@pytest.mark.skipif(
    not RUN_ACCEPTANCE,
    reason="set AUTODIDACT_SUBSTRATE_ACCEPTANCE=1 for GPU capability tests",
)
def test_real_sm64_observation_crosses_the_substrate_boundary(
    gpu_semantic_encoder: SemanticEncoder,
    real_sm64_observations: tuple[tuple[Observation, ...], Observation],
) -> None:
    history, rendered = real_sm64_observations
    stack = FrameStack()
    for observation in history:
        stacked = stack.push(observation)
    act_input = torch.from_numpy(np.array(stacked, copy=True)).unsqueeze(0)
    act_encoder = build_act_encoder(device=gpu_semantic_encoder.device).eval()
    with torch.inference_mode():
        act_features = act_encoder(act_input)
    replay_features = gpu_semantic_encoder.encode_replay(rendered.frame_u8[None])
    assert rendered.frame_hi_u8 is not None
    place_features = gpu_semantic_encoder.encode_places(rendered.frame_hi_u8[None])

    assert act_features.shape == (1, 512)
    assert replay_features.shape == (1, 768)
    assert place_features.shape == (1, 384)
    assert np.linalg.norm(place_features[0]) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.skipif(
    not RUN_ACCEPTANCE,
    reason="set AUTODIDACT_SUBSTRATE_ACCEPTANCE=1 for GPU capability tests",
)
def test_semantic_replay_stamping_throughput_acceptance(
    gpu_semantic_encoder: SemanticEncoder,
    real_sm64_observations: tuple[tuple[Observation, ...], Observation],
) -> None:
    _history, rendered = real_sm64_observations
    frame_count = 1_024
    frames = np.repeat(rendered.frame_u8[None], frame_count, axis=0)
    minimum_fps = threshold("substrate", "stamping_min_frames_per_second")

    with AsyncSemanticStamper(
        gpu_semantic_encoder,
        device=gpu_semantic_encoder.device,
        max_batch_frames=frame_count,
        queue_capacity=2,
    ) as semantic_worker:
        least_priority, _greatest_priority = torch.cuda.Stream.priority_range()
        assert semantic_worker.stream_priority == least_priority
        # Warm the complete shard shape so CUDA allocations and clock ramp are
        # excluded while host ownership, transfer, and output copies stay timed.
        semantic_worker.submit(frames).result(timeout=30)
        timings: list[float] = []
        output: np.ndarray | None = None
        for _ in range(7):
            started = time.perf_counter()
            output = semantic_worker.submit(frames).result(timeout=30)
            timings.append(time.perf_counter() - started)

    assert output is not None
    conservative_elapsed = float(np.percentile(timings, 90))
    measured_fps = frame_count / conservative_elapsed
    print(f"low-priority replay stamping: {measured_fps:.1f} frames/s")
    assert measured_fps >= minimum_fps
    assert output.shape == (frame_count, 768)
    assert output.dtype == np.float32
    assert np.isfinite(output).all()


@pytest.mark.skipif(
    not RUN_ACCEPTANCE,
    reason="set AUTODIDACT_SUBSTRATE_ACCEPTANCE=1 for GPU capability tests",
)
def test_real_semantic_stamper_publishes_replay_features_atomically(
    tmp_path: Path,
    gpu_semantic_encoder: SemanticEncoder,
    real_sm64_observations: tuple[tuple[Observation, ...], Observation],
) -> None:
    _history, rendered = real_sm64_observations
    frame_count = 7
    frames = np.repeat(rendered.frame_u8[None], frame_count, axis=0)
    store = _CountingStore(tmp_path / "real-semantic-replay")
    shard = store.write_shard(
        "real-semantic-substrate-shard",
        {"frame_u8": frames},
        _episode_meta(),
    )

    with AsyncSemanticStamper(
        gpu_semantic_encoder,
        device=gpu_semantic_encoder.device,
        max_batch_frames=frame_count,
        queue_capacity=2,
    ) as semantic_worker:
        with ReplayFeatureStamper(
            store,
            semantic_worker,
            max_batch_frames=frame_count,
        ) as replay_stamper:
            stamped = replay_stamper.submit(shard).result(timeout=30)

    assert store.stamp_calls == 1
    with store.open_sample(stamped) as opened:
        features = np.array(opened["dino_features"], copy=True)
    assert features.shape == (frame_count, 768)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def _place_probe_frames() -> np.ndarray:
    corpus = np.load(ROOT / "binaries/reference/corpus_v1/frames.npy", mmap_mode="r")
    selected = np.array(corpus[[3, 4, 256, 512], 30:210], copy=True)
    return np.repeat(np.repeat(selected, 2, axis=1), 2, axis=2)


@pytest.mark.skipif(
    not RUN_ACCEPTANCE,
    reason="set AUTODIDACT_SUBSTRATE_ACCEPTANCE=1 for GPU capability tests",
)
def test_place_embedding_scripted_probe_acceptance(
    gpu_semantic_encoder: SemanticEncoder,
) -> None:
    embeddings = gpu_semantic_encoder.encode_places(_place_probe_frames())
    similarities = embeddings @ embeddings.T
    same_location = float(similarities[0, 1])
    different_location = max(
        float(similarities[0, 2]),
        float(similarities[0, 3]),
    )
    print(
        "place probe cosine: "
        f"same={same_location:.4f}, hardest-different={different_location:.4f}"
    )
    assert same_location > different_location
