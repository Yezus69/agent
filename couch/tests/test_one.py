import numpy as np
import torch

from couch.agent.one import EFF, NA, NB, Net, Reach, Tape, TwoHot, parts, reach_path, vtrace


def test_vtrace_on_policy_equals_lambda_return_and_stops_at_terminal():
    r = torch.tensor([[1.0, 0.0, 2.0, 0.0]])
    v = torch.tensor([[0.5, 0.4, 0.3, 0.2, 9.0]])
    disc = torch.tensor([[0.9, 0.9, 0.0, 0.9]])
    vs, _ = vtrace(v, r, disc, torch.ones_like(r), lam=1.0)
    g2 = 2.0
    g1 = 0.0 + 0.9 * g2
    g0 = 1.0 + 0.9 * g1
    g3 = 0.0 + 0.9 * 9.0
    assert torch.allclose(vs, torch.tensor([[g0, g1, g2, g3]]))


def test_pay_at_a_row_credits_the_pad_before_it(tmp_path):
    n, d, T = 1, 384, 6
    tp = Tape(str(tmp_path / "t"), n, d, 64, create=True)
    for t in range(EFF + T + 1):
        tp.open(t)
        tp.fill(t, np.zeros((n, d), np.float16), np.array([[12] + [0] * NB], np.uint8), np.full((n, NA + 1), 0.5, np.float16), np.ones(n, bool), np.ones(n, bool),
                np.zeros(n, np.int32), np.ones(n, bool), np.zeros((n, 2), np.float16))
    hit = EFF + 3
    tp.pay(hit, 0, 1.0)
    rows = np.arange(EFF + T + 1)
    bt = {k: torch.as_tensor(np.asarray(getattr(tp, k))[rows][None, :, 0]) for k in ("h", "pad", "mu", "rew", "lid", "fresh", "lit", "cut", "ok", "rs")}
    q = parts(Net("S"), TwoHot(), bt, EFF, 0.99)
    assert q["r"][0].nonzero().flatten().tolist() == [hit - EFF - 1]


def test_end_cuts_the_death_row_and_drops_the_rest_of_that_life(tmp_path):
    tp = Tape(str(tmp_path / "t"), 1, 8, 64, create=True)
    for t in range(10):
        tp.open(t)
        tp.fill(t, np.zeros((1, 8), np.float16), np.zeros((1, 1 + NB), np.uint8), np.zeros((1, NA + 1), np.float16), np.ones(1, bool), np.ones(1, bool),
                np.full(1, 0 if t < 9 else 1, np.int32), np.ones(1, bool), np.zeros((1, 2), np.float16))
    tp.end(4, 9, 0)
    assert np.asarray(tp.cut)[:, 0].nonzero()[0].tolist() == [4]
    assert np.asarray(tp.ok)[:10, 0].tolist() == [True] * 5 + [False] * 4 + [True]


def test_reach_pays_only_new_ground_and_refit_keeps_the_best():
    torch.manual_seed(0)
    net = Net("S").eval()
    H = torch.randn(40, net.d)
    path = torch.cat([H[:20], H[:20].flip(0)])
    rc = Reach(1, torch.device("cpu"))
    gains = [float(rc.step(net, path[t:t + 1], np.ones(1, bool))[0]) for t in range(len(path))]
    d = reach_path(net.reach(path).detach())
    assert abs(sum(gains) - float(d.max())) < 1e-4
    assert abs(float(rc.best[0]) - float(d.max())) < 1e-4
    best = float(rc.best[0])
    rc.refit(net)
    assert abs(float(rc.best[0]) - best) < 1e-4


def test_reach_pairs_skip_dark_frames_but_not_life_changes():
    from couch.agent.one import next_lit
    lit = torch.tensor([[1, 0, 0, 1, 1, 0, 1]], dtype=torch.bool)
    lid = torch.tensor([[0, 0, 0, 0, 1, 1, 1]])
    nxt, near = next_lit(lit, lid)
    assert near[0].tolist() == [True, False, False, False, True, False, False]
    assert nxt[0, 0] == 3 and nxt[0, 4] == 6


def test_switch_choice_matches_its_recorded_probabilities_and_starts_at_a_quarter():
    from couch.agent.one import logp, logp_probs, probs, sample
    torch.manual_seed(1)
    net = Net("S").eval()
    h, e = torch.randn(4000, net.d), torch.zeros(4000, EFF * NB)
    with torch.no_grad():
        lg = net.act(h, e)
        pad, sw = sample(lg)
        assert abs(float(sw.float().mean()) - 0.25) < 0.03
        assert torch.allclose(logp(lg, pad, sw), logp_probs(probs(lg), pad, sw), atol=1e-4)
        assert torch.allclose(logp(lg[:1], pad[:1], torch.tensor([False])), torch.log(torch.tensor([0.75])), atol=1e-3)


def test_reach_restarts_after_a_dark_run_and_rare_places_pay_more():
    torch.manual_seed(0)
    net = Net("S").eval()
    H = torch.randn(30, net.d)
    rc = Reach(1, torch.device("cpu"), gap=3)
    lit = [True] * 10 + [False] * 3 + [True] * 17
    for t in range(30):
        rc.step(net, H[t:t + 1], np.array([lit[t]]))
    seg = reach_path(net.reach(H[13:]).detach())
    assert abs(float(rc.best[0]) - float(seg.max())) < 1e-4
    rr = Reach(1, torch.device("cpu"), rare=5000)
    rr.remember(net.reach(H[:1].repeat(2000, 1) + 0.01 * torch.randn(2000, net.d)).detach())
    assert float(rr.rarity(net.reach(H[:1]).detach())[0]) < float(rr.rarity(net.reach(H[5:6]).detach())[0])


def test_new_places_pay_once_and_not_on_the_way_back():
    torch.manual_seed(0)
    net = Net("S").eval()
    H = torch.randn(20, net.d) * 3
    rc = Reach(1, torch.device("cpu"), tau=1e-3, smooth=1)
    gains = [float(rc.step(net, H[t:t + 1], np.ones(1, bool))[0]) for t in range(20)]
    back = [float(rc.step(net, H[t:t + 1], np.ones(1, bool))[0]) for t in range(19, -1, -1)]
    assert sum(gains) == 19 and sum(back) == 0


def test_rarity_stays_finite_when_the_screen_freezes():
    torch.manual_seed(0)
    net = Net("S").eval()
    rr = Reach(1, torch.device("cpu"), rare=5000, sub=1.0)
    still = net.reach(torch.randn(1, net.d)).detach()
    rr.remember(net.reach(torch.randn(1200, net.d)).detach())
    for _ in range(300):
        rr.remember(still.repeat(8, 1))
    assert rr.med > 0 and torch.isfinite(rr.rarity(still)).all() and torch.isfinite(rr.rarity(net.reach(torch.randn(4, net.d)).detach())).all()
