import math

import numpy as np
import torch

from couch.agent.one import NA, STICK
from couch.agent.world import NSC, TwoHot, World, lam_returns


def batch(B=3, T=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.zeros(B, T, NA)
    a[..., :STICK] = torch.nn.functional.one_hot(torch.randint(0, STICK, (B, T), generator=g), STICK).float()
    a[..., STICK:] = (torch.rand(B, T, NA - STICK, generator=g) < 0.5).float()
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    return {"tok": torch.randint(-100, 100, (B, T, 15, 20, 64), generator=g, dtype=torch.int8), "sc": torch.rand(B, T, NSC, generator=g), "prev": a, "act": a.roll(-1, 1), "first": first,
            "seen": torch.ones(B, T, dtype=torch.bool), "reward": torch.zeros(B, T), "cont": torch.ones(B, T)}


def world():
    torch.manual_seed(0)
    return World("XS", stoch=4, classes=4, ens=3)


def run(w, b, seed=5):
    torch.manual_seed(seed)
    return w.observe(b["tok"], b["sc"], b["prev"], b["first"], b["seen"])


def test_two_hot_targets_decode_to_the_value_and_clamp_at_the_ends():
    h = TwoHot(8)
    y = torch.tensor([0.0, 0.3, -2.5, 17.0, 1e12, -1e12])
    lg = torch.zeros(len(y), 255, dtype=torch.float64, requires_grad=True)
    h.loss(lg, y).sum().backward()
    target = 1.0 / 255 - lg.grad
    assert torch.allclose(target.sum(-1), torch.ones(len(y), dtype=torch.float64), atol=1e-5) and (target > -1e-6).all() and ((target > 1e-6).sum(-1) <= 2).all()
    got = (target.double() * h.bins.double()).sum(-1)
    assert torch.allclose(got[:4], y[:4].double(), rtol=1e-4, atol=1e-4), got
    assert got[4] > 1e8 and got[5] < -1e8, "values beyond the bins go to the last bin, not to garbage"
    assert float(h.mean(torch.zeros(1, 255))) == 0.0, "an untrained head reads zero"


def test_lambda_returns_are_the_recursion_and_stop_where_the_world_model_says_the_life_ends():
    g = torch.Generator().manual_seed(0)
    r, c, v = torch.rand(5, 2, generator=g), torch.full((5, 2), 0.9), torch.rand(6, 2, generator=g)
    R = lam_returns(r, c, v, 1.0)
    assert torch.allclose(R[0], sum(0.9 ** i * r[i] for i in range(5)) + 0.9 ** 5 * v[5])
    assert torch.allclose(lam_returns(r, c, v, 0.0), r + 0.9 * v[1:]), "lambda zero is the one-step target from the NEXT state's value"
    c[2, 0] = 0.0
    R = lam_returns(r, c, v, 0.95)
    assert torch.allclose(R[2, 0], r[2, 0]) and not torch.allclose(R[2, 1], r[2, 1]), "nothing is earned past an end"


def test_a_first_tick_forgets_the_state_before_it_and_no_other_tick_does():
    w, b = world(), batch()
    h0 = run(w, b)[0]
    b2 = batch()
    b2["tok"][:, :3] = batch(seed=9)["tok"][:, :3]
    assert not torch.allclose(run(w, b2)[0][:, 5], h0[:, 5]), "without a first tick the past reaches the present"
    b["first"][:, 3], b2["first"][:, 3] = True, True
    assert torch.allclose(run(w, b)[0][:, 3:], run(w, b2)[0][:, 3:]), "a first tick cuts the past off"


def test_the_state_at_a_tick_depends_on_the_pad_before_it_and_never_on_a_later_pad_or_frame():
    w, b = world(), batch()
    h0 = run(w, b)[0]
    b2 = batch()
    b2["prev"][:, 4] = batch(seed=3)["prev"][:, 4]
    b2["tok"][:, 4] = batch(seed=3)["tok"][:, 4]
    h1 = run(w, b2)[0]
    assert torch.allclose(h1[:, :4], h0[:, :4]), "a later pad or frame leaked into an earlier state"
    assert not torch.allclose(h1[:, 4], h0[:, 4]), "the pad before a tick does not reach its state"
    b3 = batch()
    b3["tok"][:, 4] = batch(seed=3)["tok"][:, 4]
    assert torch.allclose(run(w, b3)[0][:, 4], h0[:, 4]), "the deterministic state at a tick is set before its frame is seen"
    assert not torch.allclose(run(w, b3)[1][:, 4], run(w, b)[1][:, 4]), "the frame at a tick does not reach its latent"


def test_a_tick_whose_frame_is_missing_is_filled_from_the_prediction_and_is_not_trained_on():
    w, b = world(), batch()
    b["seen"][:, 2] = False
    z0 = run(w, b)[1]
    b2 = batch()
    b2["seen"][:, 2] = False
    b2["tok"][:, 2] = batch(seed=3)["tok"][:, 2]
    assert torch.allclose(run(w, b2)[1][:, 2], z0[:, 2]), "an unseen frame reached the state"
    torch.manual_seed(1)
    l0 = w.model_loss(b)[2]
    torch.manual_seed(1)
    l1 = w.model_loss(b2)[2]
    assert abs(l0["rec"] - l1["rec"]) < 1e-4 * max(1.0, abs(l0["rec"])), "an unseen frame was a target"


def test_the_actor_starts_uniform_and_every_part_of_the_pad_moves_its_log_probability():
    w = world()
    f = torch.randn(5, w.f)
    assert torch.allclose(w.actor.entropy(f), torch.full((5,), math.log(STICK) + (NA - STICK) * math.log(2.0)), atol=1e-3)
    torch.nn.init.normal_(w.actor.o.weight, std=0.5)
    a = w.actor.sample(f)
    assert a[:, :STICK].sum(-1).eq(1).all() and set(a[:, STICK:].unique().tolist()) <= {0.0, 1.0}
    lp = w.actor.logp(f, a)
    for j in range(STICK, NA):
        a2 = a.clone()
        a2[:, j] = 1.0 - a2[:, j]
        assert not torch.allclose(w.actor.logp(f, a2), lp), f"button {j - STICK} is not in the log probability"
    a2 = a.clone()
    a2[:, :STICK] = a2[:, :STICK].roll(1, -1)
    assert not torch.allclose(w.actor.logp(f, a2), lp)


def test_one_update_reaches_every_part_and_imagination_reaches_the_actor_and_both_critics():
    w, b = world(), batch(B=4, T=8)
    loss, feat, m = w.model_loss(b, free=0.0)
    la, lc, mb = w.behaviour_loss(feat.detach().flatten(0, 1), b["cont"].flatten(), horizon=5)
    (loss + la + lc).backward()
    zero_at_start = ("rew.out", "v_ext.head.out", "v_int.head.out", "actor.o", "rew_m", "v_ext.m", "v_int.m", "actor.m")
    dead = [n for n, p in w.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    assert not [n for n in dead if not n.startswith(zero_at_start)], dead
    assert float(w.actor.o.weight.grad.abs().sum()) > 0 and float(w.v_int.head.out.weight.grad.abs().sum()) > 0 and float(w.rew.out.bias.grad.abs().sum()) > 0
    assert all(np.isfinite(v) for v in (m | mb).values())
    assert mb["bonus"] > 0, "the ensemble members agree exactly, so there is nothing to be curious about"


def chunk(C, n, tag, star=None):
    c = {"tok": np.full((C, n, 15, 20, 64), tag, np.int8), "sc": np.zeros((C, n, NSC), np.float16), "act": np.zeros((C, n, 8), np.uint8), "first": np.zeros((C, n), bool), "cont": np.ones((C, n), bool),
         "reward": np.zeros((C, n), np.float32)}
    c["act"][..., 0] = (np.arange(C)[:, None] + np.arange(n)[None]) % STICK
    if star is not None:
        c["reward"][star] = 1.0
    return c


def test_memory_keeps_the_newest_play_a_fair_sample_of_all_play_and_what_led_to_a_star():
    from scripts.learn import Replay
    rng = np.random.default_rng(0)
    r = Replay(torch.device("cpu"), gb=0.012, seg=8, kept=0.4, vault=0.2, lead=2)
    nf = r.slots - r.nv - r.nr
    assert r.nv >= 6 and r.nr >= 10 and nf >= 10
    assert r.add("a", 0, chunk(5, 2, 1), rng) == 0, "a short chunk is not a segment"
    k = 0
    while r.cf < 3 * nf + 4:
        r.add("a", 8 * k, chunk(8, 2, k % 100), rng)
        k += 1
    newest = {int(v) for v in r.tok[r.nv + r.nr:, 0, 0, 0, 0].unique()}
    assert newest <= {(k - 1 - j) % 100 for j in range(nf // 2 + 2)}, "the newest part holds only the latest play"
    old = {int(v) for v in r.tok[r.nv:r.nv + r.nr, 0, 0, 0, 0].unique()}
    assert len(old - newest) >= 3, "the kept part still holds play that the newest part has dropped"
    assert not r.filled[:r.nv].any(), "nothing is set aside before a star"
    r.add("a", 8 * k, chunk(8, 2, 101, star=(3, 1)), rng)
    kept = sorted(int(v) for v in r.tok[:r.nv][r.filled[:r.nv], 0, 0, 0, 0])
    assert kept == sorted([(k - 2) % 100, (k - 1) % 100, 101]) and r.stars == 1, "the star's segment and the two before it, of that body, are set aside"
    b = r.sample(6, 5, rng)
    assert b["tok"].shape == (6, 5, 15, 20, 64) and b["first"][:, 0].all() and b["seen"].all()
    assert torch.equal(b["prev"][:, 1:], b["act"][:, :-1]) and float(b["prev"][:, 0].abs().sum()) == 0.0, "the pad before a tick is the pad chosen on the tick before"
