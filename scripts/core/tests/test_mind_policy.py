"""Test policy returns, regularization, action masks, and critic updates."""
from __future__ import annotations

import platform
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
                 novelty: float = 0.0, cont: float = 1.0) -> None:
        self.feat_dim = int(feat_dim)
        self.n = int(n)
        self.reward_fn = reward_fn
        self.novelty = float(novelty)
        self.cont = float(cont)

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
                "cont": torch.full((horizon, self.n), self.cont),
                "novelty": torch.full((horizon, self.n), self.novelty)}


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
                novelty=0.5)
    opt_a, opt_c = _opts(ac)
    metrics = ac.train_step(wm, None, opt_a, opt_c, cfg)
    for name in ("stick", "A", "B", "Z", "C"):
        key = f"entropy_{name}"
        assert key in metrics and np.isfinite(metrics[key]), key
    assert metrics["entropy_stick"] > 1.0        # uniform init ~ ln 25
    for key in ("return_mean", "value_mean", "return_scale", "actor_loss",
                "critic_loss", "novelty_mean", "cont_mean",
                "horizon_decisions"):
        assert key in metrics and np.isfinite(metrics[key]), key
    assert abs(metrics["novelty_mean"] - 0.5) < 1e-6
    print("PASS train_step logs entropies for all 5 heads + core metrics")


def test_horizon_is_an_instrument() -> None:
    """Reported horizon includes both configured and learned discounts."""

    torch.manual_seed(5)
    cfg = _small_cfg()
    ac = ActorCritic(cfg, FEAT)
    opt_a, opt_c = _opts(ac)
    honest = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]), cont=1.0)
    metrics = ac.train_step(honest, None, opt_a, opt_c, cfg)
    assert abs(metrics["horizon_decisions"] - 1.0 / (1.0 - cfg.gamma)) < 1.0

    forged = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]),
                    cont=0.9334)
    metrics = ac.train_step(forged, None, opt_a, opt_c, cfg)
    assert 10.0 < metrics["horizon_decisions"] < 20.0, metrics
    print(f"PASS the horizon is an instrument "
          f"({metrics['horizon_decisions']:.1f} decisions at cont 0.9334)")


def test_entropy_bonus_is_per_head() -> None:
    """Entropy normalization gives each action head equal influence."""

    import math
    from mind.policy import _ENTROPY_NORM
    from mind.obs import POLICY_HEAD_SIZES

    for norm, size in zip(_ENTROPY_NORM, POLICY_HEAD_SIZES):
        assert abs(norm * math.log(size) - 1.0) < 1e-9

    # a fully collapsed A head must still move the actor loss
    torch.manual_seed(6)
    cfg = _small_cfg(ac_entropy=1.0)
    ac = ActorCritic(cfg, FEAT)
    with torch.no_grad():                      # drive A hard to one side
        ac.actor[-1].bias[25] = -8.0
        ac.actor[-1].bias[26] = 8.0
    wm = FakeWM(FEAT, 16, lambda oh: torch.zeros(oh.shape[0]))
    opt_a, opt_c = _opts(ac, lr=5e-3)
    probe = torch.ones(1, FEAT)
    before = float(ac.policy_probs(probe)["A"][0, 0])
    for _ in range(150):
        ac.train_step(wm, None, opt_a, opt_c, cfg)
    after = float(ac.policy_probs(probe)["A"][0, 0])
    # a head starting at p=0.005 (the unimix floor's neighbourhood)
    # recovers all the way to its own maximum-entropy point
    assert after > 4.0 * before, (before, after)
    assert abs(after - 0.5) < 0.15, after
    print(f"PASS the entropy bonus reaches a collapsed head "
          f"(p(A=0) {before:.4f} -> {after:.4f})")


def test_teacher_clone_is_masked_to_the_heads_it_drove() -> None:
    """Behavior cloning ignores heads the teacher did not control."""

    rows = 32
    actions = torch.zeros(rows, 5, dtype=torch.long)
    actions[:, 0] = 11        # the teacher's stick
    actions[:, 3] = 0         # Z: FORCED by the act path, never chosen

    def run(heads):
        torch.manual_seed(7)
        cfg = _small_cfg(ac_entropy=0.0)
        ac = ActorCritic(cfg, FEAT)
        wm = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]))
        opt_a, opt_c = _opts(ac, lr=5e-3)
        bc = {"feats": torch.ones(rows, FEAT), "actions": actions,
              "heads": heads, "weight": 1.0}
        for _ in range(40):
            metrics = ac.train_step(wm, None, opt_a, opt_c, cfg, bc=bc)
        probe = torch.ones(1, FEAT)
        probs = ac.policy_probs(probe)
        return (float(probs["stick"][0, 11]), float(probs["Z"][0, 0]),
                metrics)

    stick_all, z_all, _ = run((0, 1, 2, 3, 4))
    stick_masked, z_masked, metrics = run((0, 1, 2))

    assert stick_masked > 0.5, stick_masked        # the clone still lands
    assert z_all > 0.97, z_all                     # unmasked cloning collapses Z
    assert abs(z_masked - 0.5) < 0.02, z_masked    # the new way leaves it
    assert metrics["bc_rows"] == rows and metrics["bc_loss"] > 0.0
    assert 0.0 <= metrics["bc_agreement"] <= 1.0
    print(f"PASS the clone is masked to the driven heads "
          f"(stick -> {stick_masked:.3f}; Z {z_all:.3f} cloned vs "
          f"{z_masked:.3f} masked)")


def test_clone_terms_compose_and_report_under_their_own_names() -> None:
    """Teacher cloning and self-imitation train together as named terms."""

    rows = 32
    teacher = torch.zeros(rows, 5, dtype=torch.long)
    teacher[:, 0] = 11
    own = torch.zeros(rows, 5, dtype=torch.long)
    own[:, 0] = 4

    torch.manual_seed(10)
    cfg = _small_cfg(ac_entropy=0.0)
    ac = ActorCritic(cfg, FEAT)
    wm = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]))
    opt_a, opt_c = _opts(ac, lr=5e-3)
    # Distinct feature points so the two clones do not fight each other.
    t_feats = torch.ones(rows, FEAT)
    s_feats = -torch.ones(rows, FEAT)
    terms = [
        {"feats": t_feats, "actions": teacher, "heads": (0,), "weight": 1.0},
        {"feats": s_feats, "actions": own, "heads": (0,), "weight": 1.0,
         "name": "self_bc"},
    ]
    for _ in range(60):
        metrics = ac.train_step(wm, None, opt_a, opt_c, cfg, bc=terms)
    for key in ("bc_loss", "bc_rows", "bc_agreement", "self_bc_loss",
                "self_bc_rows", "self_bc_agreement"):
        assert key in metrics, sorted(metrics)
    assert metrics["bc_rows"] == rows and metrics["self_bc_rows"] == rows
    p_teacher = float(ac.policy_probs(t_feats[:1])["stick"][0, 11])
    p_own = float(ac.policy_probs(s_feats[:1])["stick"][0, 4])
    assert p_teacher > 0.5, p_teacher
    assert p_own > 0.5, p_own
    # The single-dict form still works and keeps its metric names.
    single = ac.train_step(wm, None, opt_a, opt_c, cfg, bc=terms[0])
    assert "bc_loss" in single and "self_bc_loss" not in single
    print(f"PASS named clone terms compose (teacher stick -> "
          f"{p_teacher:.2f}, own stick -> {p_own:.2f})")


def test_row_weights_gate_what_the_clone_learns() -> None:
    """Zero-weighted rows of a clone term teach nothing, even at the
    same feature point as fully-weighted rows."""

    rows = 32
    actions = torch.zeros(rows, 5, dtype=torch.long)
    actions[:16, 0] = 11                  # weighted: must be learned
    actions[16:, 0] = 4                   # zero-weighted: must not be
    row_w = torch.cat([torch.ones(16), torch.zeros(16)])
    torch.manual_seed(11)
    cfg = _small_cfg(ac_entropy=0.0)
    ac = ActorCritic(cfg, FEAT)
    wm = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]))
    opt_a, opt_c = _opts(ac, lr=5e-3)
    term = {"feats": torch.ones(rows, FEAT), "actions": actions,
            "heads": (0,), "weight": 1.0, "row_weight": row_w}
    for _ in range(60):
        ac.train_step(wm, None, opt_a, opt_c, cfg, bc=term)
    probs = ac.policy_probs(torch.ones(1, FEAT))["stick"]
    assert float(probs[0, 11]) > 0.5, float(probs[0, 11])
    assert float(probs[0, 4]) < 0.1, float(probs[0, 4])
    print(f"PASS row weights gate the clone "
          f"(p11={float(probs[0, 11]):.2f}, p4={float(probs[0, 4]):.3f})")


def test_kl_anchor_holds_a_button_open_where_entropy_cannot() -> None:
    """A uniform KL anchor restores a saturated action head."""

    import math as _math

    # The anchor's restoring force overtakes entropy near saturation.
    def d_entropy(q):                      # d/dq of a 2-way entropy
        return _math.log((1.0 - q) / q)

    def d_anchor(q):                       # d/dq of KL(uniform || pi)
        return 0.5 * (1.0 / q - 1.0 / (1.0 - q))

    ratios = [d_anchor(q) / d_entropy(q) for q in (0.10, 0.02, 0.005)]
    assert ratios == sorted(ratios), ratios          # grows toward 0
    assert ratios[-1] > 15.0, ratios                 # ~19x at the floor
    assert ratios[0] < 3.0, ratios                   # mild near uniform

    # Check the effect under a representative normalized advantage.
    def run(anchor):
        torch.manual_seed(8)
        cfg = _small_cfg(ac_entropy=3e-4, ac_kl_anchor=anchor)
        ac = ActorCritic(cfg, FEAT)
        wm = FakeWM(FEAT, 32, lambda oh: oh[:, 25] * 0.05)   # A=0 pays
        opt_a, opt_c = _opts(ac, lr=5e-3)
        # ARM64 needs a few more optimizer steps for the same fixed-seed effect.
        steps = 250 if platform.machine() == "arm64" else 200
        for _ in range(steps):
            m = ac.train_step(wm, None, opt_a, opt_c, cfg)
        return float(ac.policy_probs(torch.ones(1, FEAT))["A"][0, 1]), m

    # Masked heads must not contribute a constant offset to the metric.
    torch.manual_seed(9)
    fresh_cfg = _small_cfg(ac_kl_anchor=3e-4)
    fresh = ActorCritic(fresh_cfg, FEAT)
    quiet = FakeWM(FEAT, 8, lambda oh: torch.zeros(oh.shape[0]))
    o_a, o_c = _opts(fresh)
    at_uniform = fresh.train_step(quiet, None, o_a, o_c, fresh_cfg)
    assert at_uniform["kl_anchor"] < 0.05, (
        f"the anchor reads {at_uniform['kl_anchor']:.3f} on a uniform "
        f"actor: the masked head is drowning the instrument")

    p_without, _ = run(0.0)
    p_with, metrics = run(3e-4)
    assert p_without < 0.25, (
        f"the control did not decay ({p_without:.4f}); the test is not "
        f"measuring what it claims")
    assert p_with > 1.3 * p_without, (p_without, p_with)
    assert "kl_anchor" in metrics and np.isfinite(metrics["kl_anchor"])
    print(f"PASS the KL anchor outpulls entropy at saturation "
          f"({ratios[-1]:.0f}x at q=0.005) and holds a punished button "
          f"higher (p(A=1) {p_without:.4f} -> {p_with:.4f})")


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
    test_horizon_is_an_instrument()
    test_entropy_bonus_is_per_head()
    test_teacher_clone_is_masked_to_the_heads_it_drove()
    test_clone_terms_compose_and_report_under_their_own_names()
    test_row_weights_gate_what_the_clone_learns()
    test_kl_anchor_holds_a_button_open_where_entropy_cannot()
    test_learning_direction_on_canned_reward()
    test_slow_critic_moves_toward_online()
    print("ALL PASS mind policy")
