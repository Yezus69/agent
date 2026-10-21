import numpy as np
import torch

from couch.agent.crl import CRL, Prop, goalvec
from couch.agent.motor import H, Chunks, Planner
from couch.agent.scorer import PROP, ROW, Scorer

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
FACTORS = [25] + [2] * len(BUTTONS)


def test_head_shapes_and_sampler_fits_a_chunk():
    torch.manual_seed(0)
    p = Prop(FACTORS)
    s, g = torch.randn(4, 256), torch.randn(4, 4)
    fut = torch.zeros(4, H, 9, dtype=torch.long)
    fut[..., 0], fut[:, 7:9, 1], fut[:, 12, 3] = 3, 1, 1
    st, bt = p.logp(s, g, fut)
    assert st.shape == (4, H) and bt.shape == (4, H, 8) and (st <= 0).all() and (bt <= 0).all()
    x = p.sample(s, g, 5, torch.Generator().manual_seed(1))
    assert x.shape == (4, 5, H, 9) and x[..., 0].max() < 25 and x[..., 1:].max() <= 1 and x.min() >= 0
    opt = torch.optim.Adam(p.parameters(), 3e-3)
    for _ in range(800):
        st, bt = p.logp(s, g, fut)
        loss = -(st.sum(1) + bt.sum((1, 2))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.equal(p.sample(s, g, 1, greedy=True)[:, 0], fut)
    y = p.sample(s, g, 64, torch.Generator().manual_seed(2))
    assert (y[:, :, 7, 1] == 1).float().mean() > 0.9 and (y[:, :, 6, 1] == 0).float().mean() > 0.9


def test_goalvec():
    f = torch.tensor([[160.0, 120.0, 1, 1, 0]])
    assert torch.allclose(goalvec(f, torch.tensor([[260.0, 20.0]])), torch.tensor([[1.0, -1.0, 0.0, 0.0]]))


class Toward:
    def __init__(self, block, goal):
        self.block, self.goal = block, goal

    def rollout(self, tok3, prev, foot3, futs, support=False):
        pred = foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone()
        pred[:, self.block] = self.goal
        return pred


def test_proposals_fill_the_block_flag_prop_and_regen_exactly(tmp_path):
    torch.manual_seed(0)
    n, S, K = 4, 80, 8
    m = CRL(FACTORS).eval()
    p, t = Prop(FACTORS).eval(), Prop(FACTORS).eval()
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=5, xp=0.0, arms=("C",), model=m, ctx=8, prop=K, phead=p, ptwin=t)
    plan = Planner(n, Chunks(n, FACTORS, 5), S)
    plan.score = sc
    foot = torch.zeros(n, 3, 5)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160.0, 120.0, 1.0, 1.0
    goals = torch.tensor([160.0, 60.0]).expand(n, 2).clone()
    tok = torch.randint(-60, 60, (n, 3, 15, 20, 64), dtype=torch.int8)
    prev = torch.zeros(n, 2, len(FACTORS), dtype=torch.long)
    allow = np.ones((n, len(BUTTONS)), bool)
    sent = []
    for k in range(10):
        dyn = Toward(slice(S - 1 - K, S - 1) if k % 2 else slice(0, 1), torch.tensor([160.0, 60.0]))
        out = plan(dyn, list(range(n)), tok, prev, foot, goals, allow=allow)
        sc.step(k, tok, prev, foot, out, np.zeros(n, bool), np.zeros(n, bool))
        sent.append(out)
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    pr = np.fromfile(tmp_path / "prop.bin", sc.prow)
    assert (rows["flag"] & PROP).all() and len(pr) == 5 * n and sc.parm == ["P", "T", "P", "T"]
    assert ((pr["pick"] >= S - 1 - K) & (pr["pick"] < S - 1)).all()
    for r in pr:
        assert (r["chunk"][0] == sent[r["tick"]][r["i"]]).all()
    for k in range(10):
        for i in range(n):
            f = sc.regen(plan.chunks, rows[k, i], i, S, plan.stops, "cpu")
            assert int(sc.check(f)[0]) == int(rows[k, i]["sum"]) and (f[0, S - 1 - K:S - 1] == 0).all()


def test_no_prop_keeps_the_old_checksum(tmp_path):
    from couch.agent.scorer import checksum
    sc = Scorer(2, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=5, xp=0.0)
    f = torch.randint(0, 2, (2, 64, H, 9))
    assert torch.equal(sc.check(f), checksum(f))


def test_batched_regen_equals_one_body_regen(tmp_path):
    torch.manual_seed(0)
    n, S = 6, 64
    m = CRL(FACTORS).eval()
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=3, xp=0.0, arms=("K", "S", "C"), model=m, ctx=8)
    plan = Planner(n, Chunks(n, FACTORS, 3), S)
    plan.score = sc
    foot = torch.zeros(n, 3, 5)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160.0, 120.0, 1.0, 1.0
    goals = torch.tensor([[160.0, 60.0], [60.0, 120.0], [300.0, 200.0]]).repeat(2, 1)
    tok = torch.randint(-60, 60, (n, 3, 15, 20, 64), dtype=torch.int8)
    prev = torch.zeros(n, 2, len(FACTORS), dtype=torch.long)
    allow = np.ones((n, len(BUTTONS)), bool)
    allow[1, 1] = allow[4, 0] = False
    for k in range(4):
        out = plan(m.dyn, list(range(n)), tok, prev, foot, goals, allow=allow)
        sc.step(k, tok, prev, foot, out, np.zeros(n, bool), np.zeros(n, bool))
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    for k in range(4):
        f = sc.regen(plan.chunks, rows[k], np.arange(n), S, plan.stops, "cpu")
        assert (sc.check(f).numpy() == rows[k]["sum"]).all()
        for i in range(n):
            assert torch.equal(f[i], sc.regen(plan.chunks, rows[k, i], i, S, plan.stops, "cpu")[0])


def test_trainer_targets_own_arm_plans_and_imagined_rows_and_trains_only_the_head(tmp_path):
    import json
    from couch.agent.crl import IMG, Windows, losses
    from couch.agent.motor import Store
    from couch.agent.scorer import FORCED
    rng, n, R = np.random.default_rng(0), 6, 220
    st = Store(tmp_path / "store", n, FACTORS)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
        st.add(tok=rng.integers(-60, 60, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=np.zeros(n, bool), count=np.zeros((n, 4)), tick=np.full(n, 1000 + t))
    st.close()
    pl = np.zeros((R, n), ROW)
    pl["tick"], pl["i"], pl["gx"], pl["gy"] = (1000 + np.arange(R))[:, None], 3, 100.0, 50.0
    pl["flag"][100] = FORCED
    pl.tofile(tmp_path / "plan.bin")
    json.dump({"arms": ["V", "W"], "envs": {"V": [0, 2, 4], "W": [1, 3, 5]}}, open(tmp_path / "crl_arms.json", "w"))
    from couch.agent.crl import Source
    s = Source(tmp_path / "store", parms=["V"])
    assert s.pt[50, 0] and not s.pt[50, 1] and not s.pt[100, 0] and not s.pt[R - 5, 0]
    assert s.pt[100 - H, 0] and not s.pt[100 - H + 1, 0] and not s.pt[90, 0] and s.pt[101, 0] and s.pt[R - H - 1, 0] and not s.pt[R - H, 0]
    rec = np.zeros(2, IMG)
    rec["root"], rec["row"], rec["body"], rec["weight"] = s.sid, [60, 70], [1, 5], 0.8
    rec["chunk"][0, :, 0] = 7
    rec.tofile(tmp_path / "im.bin")
    w = Windows([tmp_path / "store"], ctx=12, warm=4, anchors=4, seed=1, threads=2, parms=["W"], imagined=tmp_path / "im.bin")
    src = w.src[0]
    assert src.pt[50, 1] and not src.pt[50, 0] and src.im.keys() == {(60, 1)} and src.props == int(src.pt[:, src.bodies].sum()) + 1
    assert {"prop", "imag"} <= set(w.MIX)
    bt = w.batch(16)
    assert (bt["pw"] > 0).any() and (np.abs(bt["pw"].numpy()[..., None] - [0.0, 0.8, 1.0]).min(-1) < 0.01).all()
    m = CRL(FACTORS).train()
    l = losses(m, bt)
    assert torch.isfinite(l["prop"]) and float(l["prop"]) > 0
    g = torch.autograd.grad(l["prop"], [p for k, p in m.named_parameters() if not k.startswith("prop.")], allow_unused=True)
    assert all(x is None for x in g)
    assert "pw" not in Windows([tmp_path / "store"], ctx=12, warm=4, anchors=4, seed=1, threads=2).batch(2)


def test_in_model_heads_sample_per_lineage(tmp_path):
    torch.manual_seed(0)
    n, S, K = 4, 80, 8
    m, c = CRL(FACTORS).eval(), CRL(FACTORS).eval()
    for x in (m, c):
        x.p_dh, x.events, x.hzevents, x.p_md, x.t_ms = 0.5, [1, 1, 0, 0], [1, 1, 0], 0.0, None
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=5, xp=0.0, arms=("V", "W"), model=m, ctx=8, cmodel=c, cpath=str(tmp_path / "none.pt"), prop=K)
    seen = []
    for name, mod in (("V", m), ("W", c)):
        orig = mod.prop.sample
        mod.prop.sample = lambda s, g, k, gen=None, greedy=False, T=H, orig=orig, name=name: (seen.append((name, len(s))), orig(s, g, k, gen))[1]
    plan = Planner(n, Chunks(n, FACTORS, 5), S)
    plan.score = sc
    foot = torch.zeros(n, 3, 5)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160.0, 120.0, 1.0, 1.0
    goals = torch.tensor([160.0, 60.0]).expand(n, 2).clone()
    tok = torch.randint(-60, 60, (n, 3, 15, 20, 64), dtype=torch.int8)
    prev = torch.zeros(n, 2, len(FACTORS), dtype=torch.long)
    for k in range(3):
        out = plan(Toward(slice(S - 1 - K, S - 1), torch.tensor([160.0, 60.0])), list(range(n)), tok, prev, foot, goals, allow=np.ones((n, len(BUTTONS)), bool))
        sc.step(k, tok, prev, foot, out, np.zeros(n, bool), np.zeros(n, bool))
    rows = np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)
    assert sc.parm == ["V", "W", "V", "W"] and seen == [("V", 2), ("W", 2)] * 3 and (rows["flag"] & PROP).all()
    for i in range(n):
        f = sc.regen(plan.chunks, rows[2, i], i, S, plan.stops, "cpu")
        assert int(sc.check(f)[0]) == int(rows[2, i]["sum"])
