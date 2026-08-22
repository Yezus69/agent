"""GOLDEN — mind.worldmodel: RSSM end-to-end shapes, the exported
symlog/two-hot codec (encode->decode invertible across magnitudes), the
KL free-bits floor, weight-0 steps unable to move the loss (L-42),
imagination rollout shapes with no grad into start states, strictly
positive RND novelty, THE OUTCOME HEADS' TIME ALIGNMENT (L-62: they
speak about step t+1 from (latent_t, action_t), so a row's own reward
cannot be its own label), one-batch learning (optimizer steps reduce
the loss and the encoder receives gradient), and bitwise determinism
under fixed seeds. CPU-only, no emulator.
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
                 wm_units=64, obs_size=64, batch_size=2, batch_length=8)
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


def test_outcome_heads_speak_about_the_next_step() -> None:
    """L-62: reward_head(latent_t, action_t) predicts step t+1.

    The old head read feats_t and predicted reward_t -- and the
    observation vector carries the reward that just arrived, so the head
    was reading its own training label off an input channel (measured at
    HEAD 96fc95c: vec[36] == symlog(reward[t]) on 100% of 155,508 stored
    rows, max error 1.19e-07; vec[37] == terminated on 155,507). The
    consequences did not exist in imagination either, because imagine()
    never calls embed(): ~90% of the model's death signal rode on two
    scalars the actor could never see at plan time.

    The test that pins it: row 0's reward and terminal are targets for
    NOBODY (there is no row -1), so the loss must be exactly invariant
    to them -- while row 1's must move it.
    """

    model = _model()
    batch, rewards, terminals, weight = _batch()
    torch.manual_seed(7)
    base, _, _ = model.observe(batch, rewards, terminals, weight)

    first = rewards.clone()
    first[:, 0] += 1000.0
    torch.manual_seed(7)
    same, _, _ = model.observe(batch, first, terminals, weight)
    assert float(base) == float(same), \
        "row 0's own reward moved the loss: a head is reading its label"

    term0 = terminals.clone()
    term0[:, 0] = 1.0
    torch.manual_seed(7)
    same_t, _, _ = model.observe(batch, rewards, term0, weight)
    assert float(base) == float(same_t), \
        "row 0's own terminal moved the loss"

    later = rewards.clone()
    later[:, 1] += 1000.0
    torch.manual_seed(7)
    moved, _, _ = model.observe(batch, later, terminals, weight)
    assert float(base) != float(moved), \
        "row 1's reward is row 0's target and must move the loss"

    # and the heads are literally functions of (feats, action)
    feats = torch.zeros(3, FEAT_DIM)
    a = torch.zeros(3, ACTION_DIM)
    a[:, 0] = 1.0
    b = torch.zeros(3, ACTION_DIM)
    b[:, 7] = 1.0
    with torch.no_grad():
        ra = model.reward_head(torch.cat([feats, a], -1))
        rb = model.reward_head(torch.cat([feats, b], -1))
    assert not torch.equal(ra, rb), \
        "the outcome head ignores the action it is asked about"
    print("PASS outcome heads speak about the next step (L-62)")


def test_vec_is_a_reconstruction_target() -> None:
    """L-56: the latent must PAY for the agent's self-knowledge.

    Measured at HEAD: linear probes separated death at 0.81 on the
    encoder embedding and 0.16 on the latent the actor consumes; place
    memory 0.88 -> 0.02; goal 0.73 -> 0.08; previous action 0.64 -> 0.04.
    Nothing priced the vec and KL dropped it for free.
    """

    model = _model()
    batch, rewards, terminals, weight = _batch()
    torch.manual_seed(7)
    _, metrics, _ = model.observe(batch, rewards, terminals, weight)
    assert "loss_vec" in metrics and metrics["loss_vec"] > 0.0
    torch.manual_seed(7)
    loss, _, _ = model.observe(batch, rewards, terminals, weight)
    loss.backward()
    grad = model.vec_head.net[0].weight.grad
    assert grad is not None and float(grad.abs().sum()) > 0.0
    print("PASS the vec is a reconstruction target (L-56)")


def test_cont_is_calibrated_after_upweighting() -> None:
    """L-72: cont is not an ordinary head -- it IS the discount.

    L-55 upweights terminal rows so a 1-in-1e3..1e5 event is worth
    fitting at all. Weighted logistic regression minimizes at
    odds_trained = odds_true / w, so consuming the raw sigmoid shortens
    every plan by that factor -- in exactly the channel where forged
    hindsight terminations had already cost this program a 33.3 s
    horizon delivered as 1.4 s. The weighting stays (it is the learning
    signal); log(w) comes back off the LOGIT wherever a probability is
    consumed.
    """

    import torch.nn.functional as F

    torch.manual_seed(3)
    model = _model()
    weight = float(CFG.wm_cont_terminal_weight)
    rate, rows = 0.05, 4096
    feats = torch.zeros(rows, FEAT_DIM)
    action = torch.zeros(rows, ACTION_DIM)
    action[:, 0] = 1.0
    terminal = (torch.rand(rows) < rate).float()
    truth = 1.0 - float(terminal.mean())

    x = torch.cat([feats, action], -1)
    opt = torch.optim.Adam(model.cont_head.parameters(), lr=1e-2)
    for _ in range(400):
        logits = model.cont_head(x).squeeze(-1)
        per_row = (1.0 + weight * terminal) * \
            F.binary_cross_entropy_with_logits(
                logits, 1.0 - terminal, reduction="none")
        opt.zero_grad()
        per_row.mean().backward()
        opt.step()

    with torch.no_grad():
        raw = float(torch.sigmoid(model.cont_head(x).squeeze(-1))[0])
        calibrated = float(model.cont_prob(feats, action)[0])
    assert abs(calibrated - truth) < 0.03, (calibrated, truth)
    assert raw < truth - 0.15, (
        f"the raw head reads {raw:.3f} against a true continuation rate "
        f"of {truth:.3f}: used as the discount it would cut the planning "
        f"horizon by the terminal weight")
    # and the horizon that comes out the other end
    gamma = 0.997
    print(f"PASS cont is calibrated (raw {raw:.3f} -> {calibrated:.3f} "
          f"vs truth {truth:.3f}; horizon "
          f"{1 / (1 - gamma * raw):.0f} -> "
          f"{1 / (1 - gamma * calibrated):.0f} decisions)")


def test_the_reservoir_never_reaches_the_discount() -> None:
    """L-72 restored, and L-76 REFUTED BY ITS OWN RUN.

    The continuation head is trained on a batch whose terminal prior is
    not the world's, because the protected reservoir deliberately
    over-samples rare events. Two cures were tried on the emulator:

      L-72  correct the PRIOR shift on the logit, keep the rows.
      L-76  drop the reservoir's rows from this head's loss entirely.

    L-76 lost, at every reservoir size above 8. Measured as the
    fraction of a perfectly-calibrated horizon achieved, controlling
    for each run's own true terminal rate, over prot bands
    1-8 / 9-16 / 17-24 / 25-33: run7 (L-72) ~100 / 99 / 94 / 85%,
    run8 (L-76) ~99 / 83 / 73 / 49%. Removing the reservoir removed the
    only REPEATED examples of what an episode-ending state looks like,
    and the head lost state-conditional structure faster than it gained
    calibration.

    So the rows stay, and this pins what that means: the reservoir's
    terminals DO train the head, the two priors DIVERGE, and the bias
    carries the correction. The residual -- the covariate half, which
    no scalar can fix -- is the open problem; importance weighting is
    the untried cure.
    """

    import math as _math

    model = _model()
    b, t, s = 2, 8, CFG.obs_size
    rng = np.random.default_rng(23)
    batch = {
        "pixels": torch.from_numpy(
            rng.integers(0, 256, (b, t, s, s, 3), dtype=np.uint8)),
        "goal": torch.from_numpy(
            rng.integers(0, 256, (b, t, s, s, 3), dtype=np.uint8)),
        "vec": torch.from_numpy(
            rng.standard_normal((b, t, VEC_DIM)).astype(np.float32)),
        "action": torch.from_numpy(np.eye(ACTION_DIM, dtype=np.float32)[
            rng.integers(0, ACTION_DIM, (b, t))]),
        "is_first": torch.zeros(b, t, dtype=torch.bool),
    }
    batch["is_first"][:, 0] = True
    rewards = torch.zeros(b, t)
    weight = torch.ones(b, t)
    unbiased = torch.zeros(b, t)
    unbiased[0] = 1.0                 # row 0 live, row 1 from the reservoir

    base_t = torch.zeros(b, t)
    torch.manual_seed(4)
    _, base, _ = model.observe(batch, rewards, base_t, weight,
                               unbiased=unbiased)

    protected_flip = base_t.clone()
    protected_flip[1, 5] = 1.0        # a terminal inside a PROTECTED window
    torch.manual_seed(4)
    _, prot, _ = model.observe(batch, rewards, protected_flip, weight,
                               unbiased=unbiased)
    assert prot["loss_cont"] != base["loss_cont"], (
        "the reservoir's terminals must still TRAIN this head -- "
        "removing them was L-76 and it measured worse")
    assert prot["term_batch"] > base["term_batch"], \
        "the batch prior must move with the reservoir"
    assert abs(prot["term_env"] - base["term_env"]) < 1e-12, \
        "the WORLD prior must be estimated from unbiased rows only"

    # the two priors diverge, and the bias carries exactly that gap
    model._term_env.fill_(1.0 / 7.0)
    model._term_batch.fill_(4.0 / 14.0)
    model._term_inited.fill_(1.0)
    want = (_math.log(CFG.wm_cont_terminal_weight + 1.0)
            + _math.log(6.0) - _math.log(2.5))
    assert abs(float(model.cont_bias()) - want) < 1e-4, float(model.cont_bias())

    # a calibration may CORRECT a known reweighting, never invent one
    model._term_env.fill_(1e-9)
    model._term_batch.fill_(0.5)
    assert float(model.cont_bias()) <= 12.0 + 1e-6
    model._term_env.fill_(0.5)
    model._term_batch.fill_(1e-9)
    assert float(model.cont_bias()) >= 0.0
    print("PASS the reservoir trains cont and the prior shift is "
          "corrected (L-72; L-76 refuted)")


def test_imagine_shapes_and_novelty() -> None:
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
    assert traj["novelty"].shape == (horizon, n)
    for key, value in traj.items():
        assert torch.isfinite(value).all(), f"NaN/inf in imagine {key}"
    assert float(traj["cont"].min()) >= 0.0
    assert float(traj["cont"].max()) <= 1.0
    # The bonus is normalized against its own running statistics: 0 at
    # an ordinary transition, bounded above at RND_CLIP sd. (L-66: the
    # old 4-head ensemble measured 4.4e-05 against a 0.002 step cost,
    # with a hard 4-head ceiling of 0.0234 -- it could not have worked
    # at any beta, because heads trained on identical inputs, identical
    # targets and identical loss are one head.)
    assert float(traj["novelty"].min()) >= 0.0
    assert float(traj["novelty"].max()) > 0.0
    assert float(traj["novelty"].max()) <= 5.0
    # no grad into start states: backward leaves the start leaves clean
    start = {"deter": post["deter"].clone().requires_grad_(True),
             "stoch": post["stoch"].clone().requires_grad_(True)}
    torch.manual_seed(9)
    leaf_traj = model.imagine(_actor, start, 2)
    leaf_traj["feats"].sum().backward()
    assert start["deter"].grad is None
    assert start["stoch"].grad is None
    print("PASS imagine_shapes_and_novelty")


def test_novelty_is_epistemic() -> None:
    """L-66: the bonus must FALL where the agent has actually been.

    That is the whole difference between RND and the ensemble it
    replaces. An ensemble trained on one sampled target learns the
    conditional mean and its variance measures the WORLD's noise
    (aleatoric, unlearnable, a noisy-TV magnet); a predictor chasing a
    FROZEN random projection can only improve where it has seen data,
    so its error is a statement about the AGENT's ignorance.
    """

    model = _model()
    batch, rewards, terminals, weight = _batch()
    torch.manual_seed(7)
    _, _, post = model.observe(batch, rewards, terminals, weight)
    feats = torch.cat(
        [post["deter"], post["stoch"].reshape(post["deter"].shape[0], -1)],
        -1).detach()
    seen = feats[:8]
    unseen = torch.randn_like(seen) * 3.0
    action = torch.zeros(8, ACTION_DIM)
    action[:, 3] = 1.0

    def raw(x):
        pair = torch.cat([x, action], -1)
        with torch.no_grad():
            return float(((model.rnd_pred(pair)
                           - model.rnd_target(pair)) ** 2).mean())

    before_seen, before_unseen = raw(seen), raw(unseen)
    opt = torch.optim.Adam(model.rnd_pred.parameters(), lr=1e-3)
    for _ in range(60):
        pair = torch.cat([seen, action], -1)
        loss = ((model.rnd_pred(pair)
                 - model.rnd_target(pair).detach()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    after_seen, after_unseen = raw(seen), raw(unseen)
    assert after_seen < before_seen, "visiting did not reduce the error"
    assert after_seen < after_unseen, \
        f"unvisited states are not more novel: {after_seen} vs {after_unseen}"
    ratio = after_unseen / max(1e-12, after_seen)
    assert ratio > 2.0, f"novelty barely separates seen from unseen: {ratio}"
    print(f"PASS novelty is epistemic (unseen/seen = {ratio:.1f}x)")


def test_running_statistics_update_only_while_learning() -> None:
    """The guard must guard, and the update must update.

    Both trackers here (RND's error statistics and L-72's terminal
    priors) exist to normalize things the agent CONSUMES, so a read-only
    probe must not move them -- and this is exactly where that reasoning
    went wrong once: the check was written as
    `with torch.no_grad(): if torch.is_grad_enabled():`, which is false
    by construction, so the statistics silently never updated at all and
    the "normalized" novelty bonus was raw error for a whole live run.
    A guard with no test is a coin flip.
    """

    model = _model()
    batch, rewards, terminals, weight = _batch()

    before = (float(model._rnd_mean), float(model._rnd_var),
              float(model._rnd_inited), float(model._term_inited))
    with torch.no_grad():                      # a probe
        model.observe(batch, rewards, terminals, weight)
    after_probe = (float(model._rnd_mean), float(model._rnd_var),
                   float(model._rnd_inited), float(model._term_inited))
    assert after_probe == before, (before, after_probe)

    model.observe(batch, rewards, terminals, weight)   # a train step
    assert float(model._rnd_inited) == 1.0, "RND statistics never updated"
    assert float(model._rnd_mean) > 0.0
    assert float(model._term_inited) == 1.0, "terminal priors never updated"
    print("PASS running statistics update on learning, freeze on probes")


def test_the_novelty_bonus_is_not_identically_zero() -> None:
    """L-75. The channel must still EXIST after the model has trained.

    Two bugs in one session made this bonus exactly 0.0000 on 100% of
    transitions, and both looked healthy from outside:

      1. the running statistics never updated at all, because the guard
         read `torch.is_grad_enabled()` from inside `torch.no_grad()`;
      2. once they did update, the bonus was a Z-SCORE clamped below at
         zero -- and a predictor that is LEARNING has a monotonically
         falling error, so the trailing mean (0.260) sat permanently
         above the live error (0.145) and the clamp annihilated it.

    The old ensemble channel this replaced measured 4.4e-05 against a
    0.002 step cost. Zero is not an improvement on 4.4e-05. A test that
    only asserts `max >= 0` passes all three of these.
    """

    torch.manual_seed(5)
    model = _model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch, rewards, terminals, weight = _batch(9)
    for _ in range(30):                       # let the predictor LEARN
        loss, _, post = model.observe(batch, rewards, terminals, weight)
        opt.zero_grad()
        loss.backward()
        opt.step()

    feats = torch.cat(
        [post["deter"], post["stoch"].reshape(post["deter"].shape[0], -1)],
        -1).detach()
    action = batch["action"].reshape(-1, ACTION_DIM)
    with torch.no_grad():
        seen = model.novelty(feats, action)
        # somewhere the agent has never been
        strange = model.novelty(torch.randn_like(feats) * 4.0, action)

    assert float(model._rnd_inited) == 1.0
    assert float(seen.mean()) > 0.0, (
        "the exploration bonus is identically zero after training: the "
        "channel does not exist (L-75)")
    assert float(seen.max()) > 0.0 and float(seen.min()) >= 0.0
    assert float(strange.mean()) > float(seen.mean()), (
        "unfamiliar states do not pay more than familiar ones: the "
        "bonus is not measuring novelty")
    ratio = float(strange.mean()) / max(1e-9, float(seen.mean()))
    assert ratio > 1.5, f"novelty barely discriminates: {ratio:.2f}x"
    print(f"PASS the novelty bonus exists after training "
          f"(seen {float(seen.mean()):.3f}, unseen "
          f"{float(strange.mean()):.3f}, {ratio:.1f}x)")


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
    test_outcome_heads_speak_about_the_next_step()
    test_vec_is_a_reconstruction_target()
    test_cont_is_calibrated_after_upweighting()
    test_the_reservoir_never_reaches_the_discount()
    test_imagine_shapes_and_novelty()
    test_novelty_is_epistemic()
    test_running_statistics_update_only_while_learning()
    test_the_novelty_bonus_is_not_identically_zero()
    test_optimizer_step_reduces_loss()
    test_determinism()
    print("ALL PASS mind worldmodel")
