import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from couch.agent.motor import H, Chunks
from couch.agent.scorer import GAMMA, PX, price
from couch.agent.wm import CTX, FACT, L, WM, Data
from couch.agent.wmp import QK, REL, W50, Moments, Policy, attach, cost, rellabels
from couch.perception.entities import pack
from couch.tests.test_wmp import N, R, still_dyn, synth


def ents(root, seed=0):
    rng = np.random.default_rng(seed)
    e = np.zeros((R, N, 8, 11), np.float32)
    for b in range(N):
        on = np.zeros(R, bool)
        for t0 in rng.integers(150, R - 40, 4):
            on[t0:t0 + 8] = True
        for t in range(R):
            e[t, b, 0] = [1, 1, 160, 105 if on[t] else 60, 20, 30, 0, 0, t, 0.8, 1]
            e[t, b, 3] = [3, 3, 160, 150, 40, 60, 0, 0, t, 0.5, 1]
    pack(e.reshape(-1, 8, 11)).reshape(R, N, 8).tofile(root / "entities.bin")


def test_relation_td_target_equals_the_monte_carlo_value_and_the_50_tick_label():
    ev, prog, on = np.zeros(L, bool), np.zeros(L, np.float32), np.zeros(L, bool)
    stop, seg = np.zeros(L, bool), np.zeros(L, np.int32)
    p = 40
    ev[p + H + 5] = True
    on[p + H + 3:p + H + 8] = True
    prog[p + 1:p + 2 * H + 1] = 0.01
    r2, m2, d2 = rellabels(ev, prog, on, stop, seg, [p], n=2)
    r1, m1, _ = rellabels(ev, prog, on, stop, seg, [p], n=1)
    rn, mn, _ = rellabels(ev, prog, on, stop, seg, [p + H], n=1)
    assert d2.tolist() == [2 * H] and m2.tolist() == m1.tolist() == mn.tolist() == [[1, 1]]
    assert np.isclose(r2[0, 0], GAMMA ** (H + 5)) and r2[0, 1] == 0 and np.isclose(r2[0, 3], GAMMA ** (2 * H))
    assert r1[0, 0] == 0 and np.isclose(r1[0, 1], GAMMA ** H) and np.isclose(rn[0, 0], GAMMA ** 5)
    assert np.isclose(r1[0, 0] + r1[0, 1] * rn[0, 0], r2[0, 0])
    assert np.isclose(r1[0, 2] + r1[0, 3] * rn[0, 2], r2[0, 2]) and np.isclose(r2[0, 2], 0.01 * (1 - GAMMA ** (2 * H)) / (1 - GAMMA), rtol=1e-4)
    assert r2[0, 4] == 1 and rellabels(ev, prog, on, stop, seg, [p + H + 10], n=2)[0][0, 4] == 0
    stop[p + H + 2] = True
    r, m, _ = rellabels(ev, prog, on, stop, seg, [p], n=2)
    assert r[0, 0] == r[0, 1] == r[0, 3] == r[0, 4] == 0 and np.isclose(r[0, 2], 0.01 * (1 - GAMMA ** (H + 2)) / (1 - GAMMA), rtol=1e-4)
    _, m, d = rellabels(ev, prog, on, stop, seg, [CTX - 1], n=2)
    assert d.tolist() == [0] and m.tolist() == [[0, 1]]
    assert W50 + CTX - 1 < L


def test_the_relation_critic_trains_with_a_shuffled_twin_and_prices_into_the_cost(tmp_path):
    for i in range(3):
        synth(tmp_path / f"r{i}", seed=i)
        ents(tmp_path / f"r{i}", seed=i)
        if i < 2:
            (tmp_path / f"r{i}" / "events.jsonl").write_text("".join(json.dumps({"kind": "attempt", "env": b, "track": [3, 0], "confirmed": True}) + "\n" for b in range(N)))
    d = Data([tmp_path / f"r{i}" / "store" for i in range(3)], A=3, threads=2)
    rp = attach(d.src, 3, "on_top")
    assert rp["events"] > 0 and rp["held"] > 0 and all(s.rev.any() and s.rsens for s in d.src[:2]) and not d.src[2].rsens and not d.src[2].rev.any()
    d.src = d.src[:2]
    d.f, d.U, d.Fn, d.Rn = d.f[:2], d.U[:2], d.Fn[:2], d.Rn[:2]
    mo = Moments(d, A=3, seed=0, threads=2)
    bt = mo.batch(6)
    assert bt["rl"].shape == (6, 3, 5) and bt["rm"].shape == (6, 3, 2) and (bt["rs"] == 1).all() and (bt["rm"][..., 1] == 1).all()
    spec = importlib.util.spec_from_file_location("wm_policy", Path(__file__).resolve().parents[2] / "scripts/wm_policy.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    torch.manual_seed(0)
    wm = WM(d=32, slots=4, layers=1, heads=2).eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    pols = [Policy(FACT, d=32, w=32, rel=REL) for _ in range(2)]
    for pol in pols:
        pol.p_dh, pol.p_md, pol.t_ms, pol.events, pol.rprice = 0.3, 0.1, None, [1, 5, 0, 0], [rp["held"], rp["prog"]]
    assert pols[0].critic[-1].out_features == 4 + REL and pols[0].critic[-1].bias[5] == 0 and pols[0].critic[-1].bias[4] == -4
    a = SimpleNamespace(samples=6, random=2, temp=1.0, tcost=3.0, beta=1.0, tau=0.5)
    P = torch.as_tensor(price(pols[0], np.full(18, PX * 60.0, np.float32)))
    dev, rng = torch.device("cpu"), np.random.default_rng(1)
    opts = [torch.optim.Adam(p.parameters(), 3e-3) for p in pols]
    hist = []
    for _ in range(30):
        pre = wp.wmstate(wm, bt, dev)
        row = []
        for i, (pol, opt) in enumerate(zip(pols, opts)):
            perm = (torch.arange(6) + 1) % 6 if i else None
            l, met = wp.step_losses(wm, pol, bt, a, rng, Chunks(1, FACT, 0), P, dev, pre, perm, dyn=still_dyn())
            loss = l["im"] + 0.5 * l["bc"] + l["q"] + l["rel"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            row.append((float(l["rel"]), met))
        hist.append(row)
    assert all(np.isfinite(hist[-1][i][0]) for i in range(2)) and hist[-1][0][0] < hist[0][0][0]
    m = hist[-1][0][1]
    assert {"y_held", "q_held", "y_prog", "q_prog", "y50", "p50", "rel_actor", "rel_logged", "p50_actor"} <= set(m) and m["rel_rows"] > 0
    pol = pols[0]
    with torch.no_grad():
        mem = wp.wmstate(wm, bt, dev)[0]
        cand = torch.randint(0, 2, (18, 5, H, 9))
        cand[..., 0] = torch.randint(0, 25, (18, 5, H))
        foot0, goal = torch.full((18, 2), 100.0), torch.full((18, 2), 150.0)
        c, info = cost(wm, pol, mem, cand, foot0, goal, torch.ones(18), P, anchor_xy=foot0[:, None, None].expand(18, 5, H, 2))
        pol.rprice = None
        c0, i0 = cost(wm, pol, mem, cand, foot0, goal, torch.ones(18), P, anchor_xy=foot0[:, None, None].expand(18, 5, H, 2))
    assert "rel" in info and "rel" not in i0 and torch.allclose(c, c0 - info["rel"], atol=1e-3) and (info["p50"] >= 0).all()
    path = tmp_path / "p.pt"
    pols[1].save(path)
    q = Policy.load(path)
    assert q.rel == REL and q.rprice == pols[1].rprice and torch.equal(q.critic[-1].weight, pols[1].critic[-1].weight)
    assert QK.index(H) == 0
