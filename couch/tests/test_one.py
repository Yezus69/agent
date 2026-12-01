import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from couch.agent.one import (
    DRAWN, EFF, EVENTS, GRID, HELD, K, NA, NB, NMEM, NSC, STICK, STILL,
    Cache, HintGuide, Kept, L2InitAdamW, Net, Prefs, Progress, Reader, Tape, TwoHot,
    forecast_loss, load_net, mem_tick, own_logits, parts, pref_loss, probs, read_window,
    rl_loss, stack_windows, step, unroll,
)

PRICES = dict(objective=50.0, progress=0.0, hurt=0.1, death=0.5, place=0.5, pref=0.0)


def make_batch(B=2, P=EFF, T=32, stick_n=STICK, nb=NB, seed=3):
    L = P + T + 1
    g = torch.Generator().manual_seed(seed)
    pad = torch.cat([torch.randint(0, stick_n, (B, L, 1), generator=g), torch.randint(0, 2, (B, L, nb), generator=g)], -1).to(torch.uint8)
    bt = dict(
        tok=torch.randint(-90, 90, (B, L, *GRID, K), generator=g, dtype=torch.int8),
        pad=pad, sc=torch.rand(B, L, NSC, generator=g), first=torch.zeros(B, L, dtype=torch.bool),
        m0=0.1 * torch.randn(B, NMEM, generator=g), lit=torch.ones(B, L, dtype=torch.bool),
        ok=torch.ones(B, L, dtype=torch.bool), cut=torch.zeros(B, L, dtype=torch.bool),
        went=torch.zeros(B, L), lid=torch.zeros(B, L, dtype=torch.long),
        fresh=torch.rand(B, L, generator=g) < 0.5, since=torch.randint(0, 9, (B, L), generator=g),
        mu=torch.full((B, L, stick_n + nb + 1), 1.0 / stick_n), ev=torch.zeros(B, L, len(EVENTS)),
        pg=torch.ones(B, dtype=torch.bool),
    )
    bt["mu"][..., stick_n:stick_n + nb] = 0.5
    bt["mu"][..., -1] = 0.35
    bt["first"][0, 12] = True
    bt["lid"][1, 15:] = 1
    bt["cut"][1, 14] = True
    bt["ev"][0, P + 5, 0] = 1.0
    bt["ev"][1, 13, 2] = 1.0
    return bt


@pytest.mark.parametrize("stick_n,nb", [(STICK, NB), (25, 8)])
def test_step_matches_unroll_exact_parity_across_games(stick_n, nb):
    torch.manual_seed(7)
    net = Net("S", ctx=32, stick_n=stick_n, n_buttons=nb, init_seed=7).eval()
    with torch.no_grad():
        torch.nn.init.normal_(net.mem_out.weight, std=0.05)
        torch.nn.init.normal_(net.inp_p.weight, std=0.05)
    bt = make_batch(B=2, P=EFF, T=32, stick_n=stick_n, nb=nb)
    B, L = bt["lit"].shape
    cache = Cache(net, B, "cpu", dtype=torch.float32)
    m_st = bt["m0"].clone()
    states = []
    with torch.no_grad():
        for t in range(1, L):
            y_t = step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], bt["first"][:, t])
            h_t, m_st, _ = mem_tick(net, y_t, m_st, bt["first"][:, t])
            states.append(h_t)
        h_un = unroll(net, bt)
    assert torch.allclose(h_un[:, 1:], torch.stack(states, 1), atol=3e-4)


@pytest.mark.parametrize("stick_n,nb", [(STICK, NB), (25, 8)])
def test_end_to_end_losses_plan_and_optimizer_groups(stick_n, nb):
    from scripts.one import GROUPS, make_init_params
    net = Net("S", ctx=32, stick_n=stick_n, n_buttons=nb, init_seed=11)
    named = dict(net.named_parameters())
    assert sum(len([p for n, p in named.items() if n.startswith(pre)]) for pre in GROUPS) == len(named)
    assert make_init_params(net) is not None
    bt = make_batch(B=2, P=EFF, T=32, stick_n=stick_n, nb=nb)
    th = TwoHot()
    h, views, prop = unroll(net, bt, EFF, views=True, return_prop=True)
    ema_lg = own_logits(net, bt, EFF)
    l_rl, st_rl, q = rl_loss(net, th, bt, h, EFF, PRICES, prop=prop, ema_lg=ema_lg, ref_lg=ema_lg, return_q=True)
    l_f, st_f = forecast_loss(net, h, bt, EFF, anchors=16, views=views, prop=prop, r_streams=q["r_streams"])
    total = l_rl + l_f
    assert total.isfinite() and "v_loss" in st_rl and "f_loss" in st_f and float(net.guess_scale) > 0.0
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    net.eval()
    with torch.no_grad():
        lg_pl, info = net.plan(h[:, -1], q["lg"][:, -1], th, sc=bt["sc"][:, -1], plan_scale=1.0)
        assert lg_pl.shape == (2, stick_n + nb + 1) and lg_pl.isfinite().all() and "kl_shift" in info


def test_forced_ticks_and_non_pg_windows_mask_policy_gradient():
    net = Net("S", ctx=32, init_seed=5)
    bt = make_batch(B=2, P=EFF, T=24)
    bt["pg"][:] = False
    bt["mu"][..., -1] = DRAWN
    th = TwoHot()
    h, prop = unroll(net, bt, EFF, return_prop=True)
    ema_lg = own_logits(net, bt, EFF)
    l_rl, st_rl = rl_loss(net, th, bt, h, EFF, PRICES, prop=prop, ema_lg=ema_lg, ref_lg=None, ent_w=0.0, kl_ema=0.0)
    assert st_rl["pg_loss"] == 0.0 and l_rl.isfinite()


def test_tape_kept_prefs_and_surgery_roundtrip(tmp_path):
    from scripts.one_surgery import read as surgery_read
    B, cap, P, T = 2, 120, EFF, 24
    tp = Tape(tmp_path / "t0", B, cap, create=True)
    rng = np.random.default_rng(1)
    for t in range(P + T + 75):
        tp.open(t)
        tok = rng.integers(-60, 60, (B, *GRID, K), dtype=np.int8)
        pad = np.zeros((B, 1 + NB), np.uint8)
        pad[:, 0] = rng.integers(0, STICK, size=B)
        mu = np.full((B, NA + 1), 1.0 / STICK, np.float16)
        mu[:, STICK:NA] = 0.2
        mu[:, -1] = 0.3
        tp.fill(t, tok, pad, mu, np.zeros((B, NMEM), np.float16), np.zeros((B, NSC), np.float16),
                np.array([t == 0] * B), np.ones(B, bool), np.ones(B, bool), np.zeros(B, np.int32), np.ones(B, np.uint8), np.ones(B, bool))
    tp.meta["closed"] = True
    tp.write_meta()
    tp2 = Tape(tmp_path / "t0")
    win = read_window(tp2, 0, 72, T, P)
    assert win["tok"].shape == (P + T + 1, *GRID, K)
    kept = Kept(tmp_path / "kept")
    assert kept.offer(tp2, 0, P + T + 70, P + T)
    assert len(kept) == 1 and kept.window(rng, T, P)["tok"].shape == (P + T + 1, *GRID, K)
    net = Net("S", ctx=32, init_seed=2).eval()
    rep = surgery_read(net, [tp2], torch.device("cpu"), start=net, batches=1, B=2, T=T, P=P)
    assert "forecast" in rep and "policy" in rep and "plasticity" in rep
    pb = {
        "tok_a": torch.randint(-60, 60, (2, 12, *GRID, K), dtype=torch.int8),
        "tok_b": torch.randint(-60, 60, (2, 12, *GRID, K), dtype=torch.int8),
        "pad_a": torch.zeros((2, 12, 1 + NB), dtype=torch.uint8),
        "pad_b": torch.zeros((2, 12, 1 + NB), dtype=torch.uint8),
        "sc_a": torch.zeros((2, 12, NSC)), "sc_b": torch.zeros((2, 12, NSC)),
        "first_a": torch.zeros((2, 12), dtype=torch.bool), "first_b": torch.zeros((2, 12), dtype=torch.bool),
        "y": torch.tensor([1.0, -2.0]),
    }
    l_pf, st_pf = pref_loss(net, pb)
    assert l_pf.isfinite() and 0.0 <= st_pf["pref_acc"] <= 1.0


def test_hint_guide_h7_refusal_and_goal_retirement(tmp_path):
    from scripts.one import args, play
    rng = np.random.default_rng(4)
    anchor = rng.integers(-90, 90, (*GRID, K), dtype=np.int8)
    other = rng.integers(-90, 90, (*GRID, K), dtype=np.int8)
    bias = np.zeros(NA + 1, np.float32)
    bias[STICK + 1] = 4.5
    np.savez(tmp_path / "h1.npz", tok=anchor[None], bias=bias, thresh=np.float32(0.8), goal="Star 1")
    hg = HintGuide(tmp_path, goal="Star 1")
    assert hg.scan() == 1
    out, hit = hg.guide(torch.as_tensor(np.stack([anchor, other])))
    assert bool(hit[0]) and not bool(hit[1]) and float(out[0, STICK + 1]) > 4.0
    assert hg.scan(goal="Star 2") == 0
    for bad in (["--run", str(tmp_path / "r1"), "--frozen", "1", "--hints", "1"],
                ["--run", str(tmp_path / "r2"), "--rt", "1", "--hints", "1"]):
        with pytest.raises(SystemExit):
            play(args(bad))


def test_l2init_adamw_carry_opt_and_checkpoint_load(tmp_path):
    from scripts.one import GROUPS, carry_opt, make_init_params
    net = Net("S", ctx=32, init_seed=3)
    named = dict(net.named_parameters())
    groups = [[p for n, p in named.items() if n.startswith(pre)] for pre in GROUPS]
    opt = L2InitAdamW([{"params": g, "lr": 1e-4, "l2_wd": 1e-2} for g in groups], init_params=make_init_params(net))
    for p in net.parameters():
        p.grad = torch.ones_like(p) * 1e-3
    opt.step()
    ck = tmp_path / "net.pt"
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "opt": opt.state_dict(), "updates": 5}, ck)
    net2, s0, fresh = load_net(ck, "cpu")
    assert not fresh and s0["updates"] == 5
    named2 = dict(net2.named_parameters())
    groups2 = [[p for n, p in named2.items() if n.startswith(pre)] for pre in GROUPS]
    opt2 = L2InitAdamW([{"params": g, "lr": 1e-4, "l2_wd": 1e-2} for g in groups2], init_params=make_init_params(net2))
    assert carry_opt(s0["opt"], opt2) == len(GROUPS)
