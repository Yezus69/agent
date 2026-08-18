"""GOLDEN — mind.policy: lambda-returns exact, L-21 scale floor, C mask,
per-head entropy instruments, learning direction on a canned world model,
slow-critic polyak. CPU-only, no emulator."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

from mind.config import MindConfig                  # noqa: E402
from mind.policy import ActorCritic, lambda_returns  # noqa: E402

FEAT = 16


class FakeWM:
    """Duck-typed world model: constant feats, rewards decided by the
    action the actor_fn actually chose (canned imagination, no RSSM)."""

    def __init__(self, feat_dim: int, n: int, reward_fn,
                 disagreement: float = 0.0) -> None:
        self.feat_dim = int(feat_dim)
        self.n = int(n)
        self.reward_fn = reward_fn
        self.disagreement = float(disagreement)

    def imagine(self, actor_fn, start_states, horizon: int) -> dict:
        del start_states
        feats = torch.ones(horizon + 1, self.n, self.feat_dim)
        actions, rewards = [], []
        for t in range(horizon):
            # The real worldmodel.imagine unpacks (onehot, extras).
            onehot, _extras = actor_fn(feats[t])
            actions.append(onehot)
            rewards.append(self.reward_fn(onehot))
        return {"feats": feats,
                "action": torch.stack(actions),
                "reward": torch.stack(rewards),
                "cont": torch.ones(horizon, self.n),
                "disagreement": torch.full((horizon, self.n),
                                           self.disagreement)}


def _small_cfg(**kwargs) -> MindConfig:
    return MindConfig().replace(wm_units=64, wm_horizon=5, **kwargs)


def _opts(ac: ActorCritic, lr: float = 1e-3):
    return (torch.optim.Adam(ac.actor.parameters(), lr=lr),
            torch.optim.Adam(ac.critic.parameters(), lr=lr))


def test_lambda_return_hand_computed() -> None:
    reward = torch.tensor([[1.0], [2.0], [3.0]])
    discount = torch.tensor([[0.9], [0.8], [0.7]])
    value = torch.tensor([[10.0], [20.0], [30.0], [40.0]])
    lam = 0.95
    got = lambda_returns(reward, discount, value, lam)
    r2 = 3.0 + 0.7 * ((1 - lam) * 40.0 + lam * 40.0)    # bootstrap = v_last
    r1 = 2.0 + 0.8 * ((1 - lam) * 30.0 + lam * r2)
    r0 = 1.0 + 0.9 * ((1 - lam) * 20.0 + lam * r1)
    want = torch.tensor([[r0], [r1], [r2]])
    assert got.shape == (3, 1), got.shape
    assert torch.allclose(got, want, atol=1e-5), (got, want)
    print("PASS lambda-returns match the hand-computed 3-step example")


def test_scale_floors_at_one_on_constant_returns() -> None:
    torch.manual_seed(0)
    cfg = _small_cfg()
    ac = ActorCritic(cfg, FEAT)
    wm = FakeWM(FEAT, 4, lambda onehot: torch.zeros(onehot.shape[0]))
    opt_a, opt_c = _opts(ac)
    metrics = ac.train_step(wm, None, opt_a, opt_c, cfg)
    assert metrics["return_scale"] == 1.0, metrics["return_scale"]
    # The normalizer is agent state: it must travel in the state_dict.
    state = ac.state_dict()
    for key in ("_ret_low", "_ret_high", "_ret_inited"):
        assert key in state, sorted(state)
    print("PASS return scale floors at 1 on constant returns (buffers "
          "persisted)")


def test_masked_c_forces_index_zero() -> None:
    torch.manual_seed(1)
    cfg = _small_cfg(mind_allow_c=False)
    ac = ActorCritic(cfg, FEAT)
    feats = torch.randn(128, FEAT)
    indices, onehot, entropy = ac.act(feats, None, 1.0)
    assert indices.shape == (128, 5) and indices.dtype == torch.long
    assert onehot.shape == (128, 36) and onehot.dtype == torch.float32
    assert (indices[:, 4] == 0).all(), indices[:, 4].unique()
    assert (onehot[:, 31] == 1.0).all() and (onehot[:, 32:] == 0.0).all()
    assert float(entropy["C"].max()) < 1e-3, float(entropy["C"].max())
    assert float(entropy["stick"].mean()) > 1.0   # live head stays alive
    # Same guarantee inside training (mask applied before entropy).
    wm = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]))
    opt_a, opt_c = _opts(ac)
    metrics = ac.train_step(wm, None, opt_a, opt_c, cfg)
    assert metrics["entropy_C"] < 1e-3, metrics["entropy_C"]
    print("PASS masked C head forces index 0 with ~zero entropy")


def test_metrics_log_all_five_heads() -> None:
    torch.manual_seed(2)
    cfg = _small_cfg()
    ac = ActorCritic(cfg, FEAT)
    wm = FakeWM(FEAT, 8,
                lambda oh: oh[:, :25].argmax(-1).float() * 0.1,
                disagreement=0.5)
    opt_a, opt_c = _opts(ac)
    metrics = ac.train_step(wm, None, opt_a, opt_c, cfg)
    for name in ("stick", "A", "B", "Z", "C"):
        key = f"entropy_{name}"
        assert key in metrics and np.isfinite(metrics[key]), key
    assert metrics["entropy_stick"] > 1.0        # uniform init ~ ln 25
    for key in ("return_mean", "value_mean", "return_scale", "actor_loss",
                "critic_loss", "disagreement_mean"):
        assert key in metrics and np.isfinite(metrics[key]), key
    assert abs(metrics["disagreement_mean"] - 0.5) < 1e-6
    print("PASS train_step logs entropies for all 5 heads + core metrics")


def test_learning_direction_on_canned_reward() -> None:
    torch.manual_seed(3)
    cfg = _small_cfg()
    ac = ActorCritic(cfg, FEAT)
    target = 7

    def reward_fn(onehot: torch.Tensor) -> torch.Tensor:
        return (onehot[:, :25].argmax(-1) == target).float()

    wm = FakeWM(FEAT, 32, reward_fn)
    opt_a, opt_c = _opts(ac, lr=5e-3)
    probe = torch.ones(1, FEAT)
    before = float(ac.policy_probs(probe)["stick"][0, target])
    for _ in range(60):
        ac.train_step(wm, None, opt_a, opt_c, cfg)
    after = float(ac.policy_probs(probe)["stick"][0, target])
    assert after > before * 1.5 and after > before + 0.02, (before, after)
    print(f"PASS canned reward moved p(stick={target}) "
          f"{before:.4f} -> {after:.4f}")


def test_slow_critic_moves_toward_online() -> None:
    torch.manual_seed(4)
    cfg = _small_cfg()
    ac = ActorCritic(cfg, FEAT)
    # slow starts as an exact copy; push the online critic away.
    with torch.no_grad():
        for param in ac.critic.parameters():
            param.add_(1.0)
    slow_before = [p.clone() for p in ac.slow_critic.parameters()]
    ac._update_slow_critic()
    rate = cfg.ac_slow_rate
    for old, slow, online in zip(slow_before, ac.slow_critic.parameters(),
                                 ac.critic.parameters()):
        want = old * (1.0 - rate) + online * rate
        assert torch.allclose(slow, want, atol=1e-6)
    # And train_step runs the polyak: slow moves when the online moves.
    snapshot = [p.clone() for p in ac.slow_critic.parameters()]
    wm = FakeWM(FEAT, 4, lambda oh: torch.ones(oh.shape[0]))
    opt_a, opt_c = _opts(ac)
    ac.train_step(wm, None, opt_a, opt_c, cfg)
    moved = any(not torch.equal(before, after) for before, after in
                zip(snapshot, ac.slow_critic.parameters()))
    assert moved
    print("PASS slow critic polyak-tracks the online critic")


if __name__ == "__main__":
    test_lambda_return_hand_computed()
    test_scale_floors_at_one_on_constant_returns()
    test_masked_c_forces_index_zero()
    test_metrics_log_all_five_heads()
    test_learning_direction_on_canned_reward()
    test_slow_critic_moves_toward_online()
    print("ALL PASS mind policy")
