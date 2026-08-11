"""GOLDEN — rl.learner: the DreamerV3 seams, on CPU, in seconds.

Everything checked here is a place where a silent bug would produce a
plausible-looking loss curve and a policy that learns nothing:
symlog/two-hot round-tripping, encoder/decoder geometry, RSSM state
reset at is_first, and replay windows that never straddle the write head.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.learner.nets import (  # noqa: E402
    RSSM, Actor, ConvDecoder, ConvEncoder, ReturnNormalizer, TwoHotHead,
    categorical_kl, preprocess_images, symexp, symlog, two_hot)
from rl.learner.replay import SequenceReplay  # noqa: E402

torch.manual_seed(0)


def test_symlog_roundtrip() -> None:
    values = torch.tensor([-1e4, -20.0, -1.0, 0.0, 1.0, 20.0, 1e4])
    assert torch.allclose(symexp(symlog(values)), values, atol=1e-3)
    assert float(symlog(torch.zeros(1))) == 0.0


def test_two_hot_is_a_distribution_that_decodes_to_its_input() -> None:
    bins = torch.linspace(-20.0, 20.0, 255)
    values = torch.tensor([-20.0, -7.3, -0.01, 0.0, 0.04, 13.9, 20.0])
    encoded = two_hot(values, bins)
    assert encoded.shape == (7, 255)
    assert torch.allclose(encoded.sum(-1), torch.ones(7), atol=1e-6)
    assert (encoded >= 0).all()
    assert ((encoded > 0).sum(-1) <= 2).all()
    decoded = (encoded * bins).sum(-1)
    assert torch.allclose(decoded, values, atol=1e-4), decoded
    # out-of-range values clamp rather than explode
    clamped = two_hot(torch.tensor([1e6, -1e6]), bins)
    assert torch.allclose(clamped.sum(-1), torch.ones(2), atol=1e-6)


def test_two_hot_head_learns_a_constant() -> None:
    head = TwoHotHead(4, 32)
    features = torch.randn(64, 4)
    target = torch.full((64,), 7.0)
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-2)
    for _ in range(300):
        loss = head.loss(features, target).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert abs(float(head.mean(features).mean()) - 7.0) < 0.5


def test_encoder_decoder_geometry() -> None:
    for size in (64, 96):
        encoder = ConvEncoder(size, depth=8)
        images = torch.zeros(2, 3, size, size)
        embed = encoder(images)
        assert embed.shape == (2, encoder.out_dim)
        decoder = ConvDecoder(16, size, depth=8, stages=encoder.stages,
                              out_resolution=encoder.out_resolution)
        out = decoder(torch.zeros(2, 16))
        assert out.shape == (2, 3, size, size), (size, out.shape)
    try:
        ConvEncoder(30, depth=8)
    except ValueError:
        return
    raise AssertionError("an unhalvable observation size was accepted")


def test_preprocess_images() -> None:
    frames = torch.full((2, 5, 8, 8, 3), 255, dtype=torch.uint8)
    out = preprocess_images(frames)
    assert out.shape == (2, 5, 3, 8, 8)
    assert abs(float(out.max()) - 0.5) < 1e-6
    zeros = preprocess_images(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
    assert abs(float(zeros.min()) + 0.5) < 1e-6


def test_rssm_resets_state_at_is_first() -> None:
    rssm = RSSM(embed_dim=12, action_dim=6, deter=16, stoch=4, classes=4,
                units=16)
    state = rssm.initial(3, torch.device("cpu"))
    action = torch.randn(3, 6)
    embed = torch.randn(3, 12)
    torch.manual_seed(1)
    post, prior = rssm.obs_step(state, action, embed,
                                torch.zeros(3, dtype=torch.bool))
    assert post["deter"].shape == (3, 16)
    assert post["stoch"].shape == (3, 16)
    assert post["logits"].shape == (3, 4, 4)
    assert rssm.features(post).shape == (3, rssm.feature_dim)

    # A row flagged is_first must be identical to one started from zero,
    # whatever junk sits in its carried state or previous action.
    dirty = {"deter": torch.randn(2, 16), "stoch": torch.randn(2, 16),
             "logits": torch.zeros(2, 4, 4)}
    clean = {"deter": torch.zeros(2, 16), "stoch": torch.zeros(2, 16),
             "logits": torch.zeros(2, 4, 4)}
    first = torch.tensor([True, True])
    embed2 = torch.randn(2, 12)
    torch.manual_seed(7)
    a, _ = rssm.obs_step(dirty, torch.randn(2, 6), embed2, first)
    torch.manual_seed(7)
    b, _ = rssm.obs_step(clean, torch.zeros(2, 6), embed2, first)
    assert torch.allclose(a["deter"], b["deter"], atol=1e-6)


def test_kl_is_zero_for_identical_logits_and_positive_otherwise() -> None:
    logits = torch.randn(5, 4, 6)
    assert float(categorical_kl(logits, logits).abs().max()) < 1e-5
    other = torch.randn(5, 4, 6)
    assert float(categorical_kl(logits, other).min()) >= 0.0


def test_actor_heads_are_independent_and_scored_consistently() -> None:
    cardinalities = (25, 2, 2, 2, 2, 5)
    actor = Actor(8, cardinalities, units=16)
    features = torch.randn(7, 8)
    onehot, indices, logprob, entropy = actor.sample(features)
    assert onehot.shape == (7, sum(cardinalities))
    assert indices.shape == (7, 6)
    assert torch.allclose(onehot.sum(-1), torch.full((7,), 6.0))
    for head, cardinality in enumerate(cardinalities):
        assert int(indices[:, head].max()) < cardinality
    again_logprob, again_entropy = actor.evaluate(features, indices)
    assert torch.allclose(logprob, again_logprob, atol=1e-5)
    assert torch.allclose(entropy, again_entropy, atol=1e-5)
    # a zero-init head starts at (near) maximum entropy
    maximum = sum(np.log(c) for c in cardinalities)
    assert abs(float(entropy.mean()) - maximum) < 0.2


def test_return_normalizer_tracks_the_percentile_range() -> None:
    norm = ReturnNormalizer(decay=0.0)
    returns = torch.linspace(0.0, 100.0, 1000)
    _offset, scale = norm.update(returns)
    assert 80.0 < float(scale) < 95.0
    _offset, scale = norm.update(torch.zeros(1000))
    assert float(scale) >= 1.0     # clamped, never divides by ~0


def test_replay_windows_never_straddle_the_write_head() -> None:
    replay = SequenceReplay(n_envs=2, capacity=10, obs_shape=(4, 4, 3),
                            n_heads=6)
    assert not replay.can_sample(4)
    rng = np.random.default_rng(0)
    counter = 0
    for step in range(25):
        for env in range(2):
            counter += 1
            replay.add(env, np.full((4, 4, 3), counter % 251, dtype=np.uint8),
                       np.arange(6, dtype=np.int64), float(counter),
                       step == 0, False)
    assert len(replay) == 20
    for _ in range(200):
        batch = replay.sample(3, 4, rng)
        assert batch["obs"].shape == (3, 4, 4, 4, 3)
        assert batch["action"].shape == (3, 4, 6)
        rewards = batch["reward"]
        # rewards were written strictly increasing, so a window that
        # wrapped past the write head would show a backward jump
        deltas = np.diff(rewards, axis=1)
        assert (deltas == deltas[:, :1]).all(), rewards
        assert (deltas > 0).all(), rewards
    try:
        replay.sample(2, 50, rng)
    except ValueError:
        return
    raise AssertionError("sampled a window longer than the stored stream")


def test_replay_keeps_the_newest_data() -> None:
    replay = SequenceReplay(n_envs=1, capacity=5, obs_shape=(1, 1, 3),
                            n_heads=2)
    for step in range(12):
        replay.add(0, np.zeros((1, 1, 3), dtype=np.uint8),
                   np.zeros(2, dtype=np.int64), float(step), False, False)
    batch = replay.sample(1, 5, np.random.default_rng(0))
    assert list(batch["reward"][0]) == [7.0, 8.0, 9.0, 10.0, 11.0]
    assert replay.total_added == 12


def test_agent_trains_and_round_trips_a_checkpoint() -> None:
    """A real train step and checkpoint resume, tiny and on CPU."""

    import tempfile

    from rl.actions import ActionSpec
    from rl.config import Config
    from rl.learner.dreamer import DreamerAgent
    from rl.ring2 import PolicyObservation

    spec = ActionSpec(("a", "b"), (3, 2))
    config = Config(n_envs=2, obs_size=32, wm_deter=16, wm_stoch=4,
                    wm_classes=4, wm_units=16, wm_cnn_depth=4,
                    wm_horizon=3, batch_size=2, batch_length=6,
                    replay_capacity=2 * 24)
    agent = DreamerAgent(config, spec, device="cpu", seed=0)
    rng = np.random.default_rng(0)
    for step in range(24):
        for env in range(2):
            agent.observe(env,
                          PolicyObservation(rng.integers(
                              0, 255, (32, 32, 3), dtype=np.uint8)),
                          spec.uniform(rng), float(rng.normal()),
                          step == 0, step == 20 and env == 1)
    assert agent.ready() and agent.env_steps == 48
    metrics = agent.train_step()
    for key in ("wm_loss", "wm_image", "wm_kl_dyn", "actor_loss",
                "critic_loss", "actor_entropy"):
        assert key in metrics and np.isfinite(metrics[key]), (key, metrics)
    assert agent.train_steps == 1

    observations = [PolicyObservation(
        rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)) for _ in range(2)]
    valid = np.ones(2, dtype=bool)
    first = np.ones(2, dtype=bool)
    actions = agent.act(observations, valid, first)
    assert actions.shape == (2, 2)
    assert (actions[:, 0] < 3).all() and (actions[:, 1] < 2).all()
    # an invalid env is never asked to act
    none_valid = agent.act([None, observations[1]],
                           np.array([False, True]), first)
    assert list(none_valid[0]) == [0, 0]

    with tempfile.TemporaryDirectory() as tmp:
        path = agent.save(Path(tmp) / "ck.pt")
        clone = DreamerAgent(config, spec, device="cpu", seed=99)
        clone.load(path)
        assert clone.env_steps == agent.env_steps
        assert clone.train_steps == agent.train_steps
        a = agent.act(observations, valid, first, greedy=True)
        b = clone.act(observations, valid, first, greedy=True)
        assert (a == b).all(), (a, b)
        # a mismatched action space must be refused, not silently loaded
        other = DreamerAgent(config, ActionSpec(("a", "b"), (4, 2)),
                             device="cpu", seed=0)
        try:
            other.load(path)
        except ValueError:
            return
        raise AssertionError("checkpoint loaded into a different action space")


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_learner")
