"""GOLDEN — mind.worldmodel: RSSM end-to-end shapes, the exported
symlog/two-hot codec (encode->decode invertible across magnitudes), the
KL free-bits floor, weight-0 steps unable to move the loss (L-42),
imagination rollout shapes with no grad into start states, strictly
positive ensemble disagreement, one-batch learning (optimizer steps
reduce the loss and the encoder receives gradient), and bitwise
determinism under fixed seeds. CPU-only, no emulator.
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

from mind.config import MindConfig  # noqa: E402
from mind.obs import ACTION_DIM, POLICY_HEAD_SIZES, VEC_DIM  # noqa: E402
from mind.worldmodel import (TwoHot, WorldModel, symexp_t,  # noqa: E402
                             symlog_t)

CFG = MindConfig(wm_deter=64, wm_stoch=8, wm_classes=8, wm_cnn_depth=8,
                 wm_units=64, obs_size=64, batch_size=2, batch_length=8,
                 wm_ensemble=2)
FEAT_DIM = CFG.wm_deter + CFG.wm_stoch * CFG.wm_classes


def _batch(seed: int = 0):
    rng = np.random.default_rng(seed)
    b, t, s = CFG.batch_size, CFG.batch_length, CFG.obs_size
    idx = rng.integers(0, ACTION_DIM, (b, t))
    batch = {
        "pixels": torch.from_numpy(
            rng.integers(0, 256, (b, t, s, s, 3), dtype=np.uint8)),
        "goal": torch.from_numpy(
            rng.integers(0, 256, (b, t, s, s, 3), dtype=np.uint8)),
        "vec": torch.from_numpy(
            rng.standard_normal((b, t, VEC_DIM)).astype(np.float32)),
        "action": torch.from_numpy(
            np.eye(ACTION_DIM, dtype=np.float32)[idx]),
        "is_first": torch.zeros(b, t, dtype=torch.bool),
    }
    batch["is_first"][:, 0] = True
    batch["is_first"][1, 4] = True     # mid-window episode boundary
    rewards = torch.from_numpy(
        (rng.standard_normal((b, t)) * 5.0).astype(np.float32))
    terminals = torch.zeros(b, t, dtype=torch.float32)
    terminals[0, 5] = 1.0
    weight = torch.ones(b, t, dtype=torch.float32)
    return batch, rewards, terminals, weight


def _model(seed: int = 0) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel(CFG)


def _actor(feats: torch.Tensor):
    """Random per-head one-hots stacked to the 36-wide action vector."""

    n = feats.shape[0]
    out = torch.zeros(n, ACTION_DIM)
    offset = 0
    for size in POLICY_HEAD_SIZES:
        pick = torch.randint(0, size, (n,))
        out[torch.arange(n), offset + pick] = 1.0
        offset += size
    return out, {}


def test_twohot_roundtrip() -> None:
    codec = TwoHot()
    values = torch.tensor([-400.0, -50.0, -5.0, -0.7, 0.0, 0.3, 2.0,
                           17.0, 300.0])
    probs = codec.encode(values)
    assert probs.shape == (9, 255)
    assert torch.allclose(probs.sum(-1), torch.ones(9), atol=1e-5)
    decoded = codec.decode((probs + 1e-8).log())
    err = (decoded - values).abs()
    assert float(err.max()) < 0.1, f"twohot roundtrip err {err.max()}"
    x = torch.tensor([-1000.0, -3.5, 0.0, 0.01, 250.0])
    assert torch.allclose(symexp_t(symlog_t(x)), x, atol=1e-3, rtol=1e-5)
    print("PASS twohot_roundtrip")


def test_observe_shapes() -> None:
    model = _model()
    batch, rewards, terminals, weight = _batch()
    torch.manual_seed(7)
    loss, metrics, post = model.observe(batch, rewards, terminals, weight)
    assert loss.dim() == 0 and loss.requires_grad
    assert torch.isfinite(loss)
    n = CFG.batch_size * CFG.batch_length
    assert post["deter"].shape == (n, CFG.wm_deter)
    assert post["stoch"].shape == (n, CFG.wm_stoch, CFG.wm_classes)
    assert not post["deter"].requires_grad
    assert not post["stoch"].requires_grad
    for key, value in metrics.items():
        assert isinstance(value, float), f"metric {key} not a float"
        assert np.isfinite(value), f"metric {key} not finite"
    assert model.feat_dim == FEAT_DIM
    print("PASS observe_shapes")


def test_weight_masks_loss() -> None:
    """A weight-0 step's reward must be invisible to the loss (L-42)."""

    batch, rewards, terminals, weight = _batch()
    weight[0, 3] = 0.0
    model = _model()
    torch.manual_seed(7)
    loss_a, _, _ = model.observe(batch, rewards, terminals, weight)
    rewards2 = rewards.clone()
    rewards2[0, 3] += 1000.0
    torch.manual_seed(7)
    loss_b, _, _ = model.observe(batch, rewards2, terminals, weight)
    assert float(loss_a) == float(loss_b)
    print("PASS weight_masks_loss")


def test_kl_free_bits_floor() -> None:
    model = _model()
    batch, rewards, terminals, weight = _batch()
    torch.manual_seed(7)
    _, metrics, _ = model.observe(batch, rewards, terminals, weight)
    free = CFG.wm_kl_free
    assert metrics["kl_dyn"] >= free - 1e-5
    assert metrics["kl_rep"] >= free - 1e-5
    floor = (CFG.wm_kl_dyn_scale + CFG.wm_kl_rep_scale) * free
    assert metrics["loss_kl"] >= floor - 1e-5
    print("PASS kl_free_bits_floor")


def test_imagine_shapes_and_disagreement() -> None:
    model = _model()
    batch, rewards, terminals, weight = _batch()
    torch.manual_seed(7)
    _, _, post = model.observe(batch, rewards, terminals, weight)
    n = post["deter"].shape[0]
    horizon = 5
    torch.manual_seed(9)
    traj = model.imagine(_actor, post, horizon)
    assert traj["feats"].shape == (horizon + 1, n, FEAT_DIM)
    assert traj["action"].shape == (horizon, n, ACTION_DIM)
    assert traj["reward"].shape == (horizon, n)
    assert traj["cont"].shape == (horizon, n)
    assert traj["disagreement"].shape == (horizon, n)
    for key, value in traj.items():
        assert torch.isfinite(value).all(), f"NaN/inf in imagine {key}"
    assert float(traj["cont"].min()) >= 0.0
    assert float(traj["cont"].max()) <= 1.0
    # two distinct random heads must disagree everywhere
    assert float(traj["disagreement"].min()) > 0.0
    # no grad into start states: backward leaves the start leaves clean
    start = {"deter": post["deter"].clone().requires_grad_(True),
             "stoch": post["stoch"].clone().requires_grad_(True)}
    torch.manual_seed(9)
    leaf_traj = model.imagine(_actor, start, 2)
    leaf_traj["feats"].sum().backward()
    assert start["deter"].grad is None
    assert start["stoch"].grad is None
    print("PASS imagine_shapes_and_disagreement")


def test_optimizer_step_reduces_loss() -> None:
    model = _model()
    batch, rewards, terminals, weight = _batch(3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    torch.manual_seed(11)
    loss0, _, _ = model.observe(batch, rewards, terminals, weight)
    first = float(loss0)
    for step in range(5):
        torch.manual_seed(11)
        loss, _, _ = model.observe(batch, rewards, terminals, weight)
        opt.zero_grad()
        loss.backward()
        if step == 0:
            grad = model.enc_conv[0].weight.grad
            assert grad is not None and float(grad.abs().sum()) > 0.0, \
                "no gradient reached the encoder"
        opt.step()
    torch.manual_seed(11)
    loss1, _, _ = model.observe(batch, rewards, terminals, weight)
    assert float(loss1) < first, f"loss did not fall: {first} -> {float(loss1)}"
    print("PASS optimizer_step_reduces_loss")


def test_determinism() -> None:
    batch, rewards, terminals, weight = _batch()
    m1, m2 = _model(0), _model(0)
    torch.manual_seed(7)
    loss1, _, post1 = m1.observe(batch, rewards, terminals, weight)
    torch.manual_seed(7)
    loss2, _, post2 = m2.observe(batch, rewards, terminals, weight)
    assert float(loss1) == float(loss2)
    assert torch.equal(post1["deter"], post2["deter"])
    assert torch.equal(post1["stoch"], post2["stoch"])
    torch.manual_seed(13)
    traj1 = m1.imagine(_actor, post1, 4)
    torch.manual_seed(13)
    traj2 = m2.imagine(_actor, post2, 4)
    assert torch.equal(traj1["feats"], traj2["feats"])
    assert torch.equal(traj1["reward"], traj2["reward"])
    print("PASS determinism")


if __name__ == "__main__":
    test_twohot_roundtrip()
    test_observe_shapes()
    test_weight_masks_loss()
    test_kl_free_bits_floor()
    test_imagine_shapes_and_disagreement()
    test_optimizer_step_reduces_loss()
    test_determinism()
    print("ALL PASS mind worldmodel")
