import json

import numpy as np
import torch

from couch.agent.archive import COMMANDED, DIED, DONE, FUTURE, INDEPENDENT, Archive, Run, goal_targets, retrace_targets
from couch.agent.motor import ACK, Store, layout

FACT = [25, 2, 2]


def raw(root, n, R, tick=None, flag=None, count=None, tok=None):
    root.mkdir(parents=True)
    json.dump({"n": n, "factors": FACT, "stride": 1}, open(root / "meta.json", "w"))
    cols = layout(FACT, False)
    for c in ("tok", "foot", "pad", "y", "flag", "count", "tick"):
        dt, sh = cols[c]
        x = np.zeros((R, n, *sh), dt)
        if c == "tick":
            x[:] = (np.arange(R) if tick is None else tick)[:, None]
        if c == "pad":
            x[..., 0] = np.arange(R)[:, None] % 25
        if c == "count":
            x[:] = (3, 0, 4, 8) if count is None else count
        if c == "flag" and flag is not None:
            x[:] = flag
        if c == "tok" and tok is not None:
            x[:] = tok
        x.tofile(root / f"{c}.bin")
    return root


def put(store, R, n, rng, thumb=True):
    for r in range(R):
        a = np.zeros(n, ACK)
        a["ok"], a["late"], a["obs_ns"], a["act_ns"], a["seq"] = 1, 0, 1000 * r, 1000 * r + 7, r
        a["ok"][0] = 0
        img = np.zeros((n, 72, 96, 3), np.uint8)
        img[:, :, :48] = (40 * r) % 256
        img[:, 20:50, 50:] = 200
        store.add(tok=np.zeros((n, 15, 20, 64), np.int8), foot=np.zeros((n, 5)), pad=np.zeros((n, 3)), y=np.inf, flag=0, count=np.tile([5, 1, 4, 8], (n, 1)), tick=np.full(n, r), ev=0, ms=0, ent=0,
                  thumb=img if thumb else None, hud=np.tile([2, 4, 5, 1], (n, 1)), prob=np.full(n, -3.25 - r, np.float32), ack=a)
    return img


def test_store_v2_columns_roundtrip_and_old_stores_still_load(tmp_path):
    n, rng = 3, np.random.default_rng(0)
    st = Store(tmp_path / "a" / "store", n, FACT)
    img = put(st, 4, n, rng)
    st.close()
    run = Run(tmp_path / "a" / "store", settle=0)
    assert run.version["version"] == 2 and run.R == 4
    x, ok = run.thumb(3, 1)
    assert ok and x.shape == (72, 96, 3) and np.abs(x.astype(int) - img[1]).mean() < 6
    assert np.allclose(run.prob(np.arange(4), 1), -3.25 - np.arange(4), atol=0.01) and np.isnan(run.prob(np.arange(4), 0)).all()
    assert (run.hud(np.arange(4), 2) == [2, 4, 5, 1]).all() and run.ack(np.arange(4), 1)["act_ns"].tolist() == [7, 1007, 2007, 3007]
    with open(tmp_path / "a" / "store" / "thumb.dat", "ab") as fh:
        fh.write(b"torn")
    size = (tmp_path / "a" / "store" / "thumb.dat").stat().st_size
    Store(tmp_path / "a" / "store", n, FACT).close()
    assert (tmp_path / "a" / "store" / "thumb.dat").stat().st_size == size - 4
    old = Store(tmp_path / "b" / "store", n, FACT, extra=False)
    put(old, 3, n, rng)
    old.close()
    assert not (tmp_path / "b" / "store" / "prob.bin").exists()
    run = Run(tmp_path / "b" / "store", settle=0)
    assert run.version["version"] == 1 and np.isnan(run.prob(np.arange(3), 1)).all() and not run.thumb(2, 1)[1]
    assert (run.hud(np.arange(3), 0) == [-1, 4, 5, 1]).all() and (run.ack(np.arange(3), 0)["ok"] == 255).all()
    again = Store(tmp_path / "b" / "store", n, FACT)
    put(again, 1, n, rng)
    again.close()
    run = Run(tmp_path / "b" / "store", settle=0)
    assert run.R == 4 and np.isnan(run.prob(np.arange(3), 1)).all() and abs(run.prob(np.arange(4), 1)[3] + 3.25) < 0.01
    assert [run.thumb(r, 1)[1] for r in range(4)] == [False, False, False, True] and run.since == 3
    assert run.hud(np.arange(4), 1).tolist() == [[-1, 4, 5, 1]] * 3 + [[2, 4, 5, 1]]


def test_first_hit_reward_only_at_the_exact_endpoint():
    rows = np.arange(100, 110)[None].repeat(2, 0)
    seq = {"store": np.zeros(2, int), "body": np.zeros(2, int), "row": rows, "term": np.zeros((2, 10), bool), "cut": np.zeros((2, 10), bool)}
    r, c, mask = goal_targets(seq, np.array([[0, 105, 0], [0, 105, 1]]), np.array([600, 600]))
    assert r[0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0] and mask[0].tolist() == [True] * 5 + [False] * 5
    assert r[1].sum() == 0 and mask[1, :-1].all() and (c == 1).all()
    r, c, mask = goal_targets(seq, np.array([[0, 105, 0], [0, 99, 0]]), np.array([3, 600]))
    assert mask[0].tolist() == [True, True, True] + [False] * 7 and not mask[1].any()


def test_cut_inside_the_horizon_censors_and_never_certifies_failure(tmp_path):
    R, n = 1200, 2
    tick = np.r_[np.arange(500), 900 + np.arange(R - 500)]
    a = Archive([raw(tmp_path / "s", n, R, tick=tick)], settle=0, seed=1)
    run = a.runs[0]
    assert run.cut[499].all() and not run.term[499].any() and run.first[500].all()
    out = a.assemble(np.array([[0, 440, 0], [0, 300, 0]]), np.array([[0, 10, 1], [0, 10, 1]]), np.array([200, 50]), np.array([INDEPENDENT] * 2), np.zeros(2, bool), 64, False)
    j = 499 - 440
    assert out["cut"][0, j] and not out["mask"][0, j] and out["c"][0, j] == 1 and out["r"][0].sum() == 0
    assert out["censor"][0, :j + 1].all() and torch.isnan(out["mc"][0, :j + 1]).all()
    assert not out["censor"][1].any() and (out["mc"][1, :50] == 0).all()
    for _ in range(20):
        s = a.goals(8, 48, thumbs=False)
        assert (s["c"][s["cut"]] == 1).all() and not s["mask"][s["cut"]].any()
        k = s["censor"]
        assert torch.isnan(s["mc"][k]).all()


def test_true_terminations_set_continuation_to_zero(tmp_path):
    R, n = 1500, 3
    flag = np.zeros((R, n), np.uint8)
    flag[300, 0] = DONE
    count = np.tile(np.array([3, 0, 4, 8], np.int16), (R, n, 1))
    count[650:660, 1] = -1
    count[700:, 1, 2] = 3
    count[800, 2, 2] = 2
    count[900:, 2, 2] = 3
    a = Archive([raw(tmp_path / "s", n, R, flag=flag, count=count)], settle=0)
    run = a.runs[0]
    assert run.term[299, 0] and run.term[699, 1] and run.term[:, 2].sum() == 0 and run.term.sum() == 2
    out = a.assemble(np.array([[0, 250, 0]]), np.array([[0, 5, 2]]), np.array([200]), np.array([INDEPENDENT]), np.zeros(1, bool), 64, False)
    assert out["c"][0, 49] == 0 and out["mask"][0, 49] and (out["c"][0, :49] == 1).all()
    assert (out["mc"][0, :50] == 0).all() and not out["censor"][0].any()
    out = a.assemble(np.array([[0, 250, 0]]), np.array([[0, 280, 0]]), np.array([200]), np.array([FUTURE]), np.zeros(1, bool), 64, False)
    assert out["r"][0, 29] == 1 and abs(out["mc"][0, 0] - 0.999 ** 29) < 1e-6
    st = Store(tmp_path / "v2" / "store", 2, FACT)
    for r in range(50):
        st.add(tok=np.zeros((2, 15, 20, 64)), foot=np.zeros((2, 5)), pad=np.zeros((2, 3)), y=np.zeros((2, 4, 2)), flag=np.array([DIED if r == 20 else 0, 2 if r == 30 else 0]), count=np.zeros((2, 4)), tick=np.full(2, r))
    st.close()
    run = Run(tmp_path / "v2" / "store", settle=0)
    assert run.term[19, 0] and run.term.sum() == 0 + 1 and run.scene[30, 1] and not run.cut[29, 1]


def test_deadlines_are_independent_of_the_endpoint_distance(tmp_path):
    a = Archive([raw(tmp_path / "s", 2, 2600)], settle=0, seed=3)
    d, D = [], []
    for _ in range(100):
        s = a.goals(32, 16, mix=(0, 1, 0), thumbs=False)
        assert (s["kind"] == FUTURE).all()
        d += (s["goal_key"][:, 1] - s["key"][:, 1]).tolist()
        D += s["deadline"].tolist()
    d, D = np.array(d), np.array(D)
    assert abs(np.corrcoef(d, D)[0, 1]) < 0.05 and abs(D[d < 150].mean() - D[d > 400].mean()) < 25 and 0.4 < (D >= d).mean() < 0.65
    assert D.min() >= 1 and D.max() <= 600 and d.min() >= 1 and d.max() <= 600 and abs(np.median(D) - 300) < 25


def test_goal_kinds_mix_equally(tmp_path):
    root = raw(tmp_path / "s", 2, 1500)
    with open(root / "commands.jsonl", "w") as fh:
        for k in range(20):
            fh.write(json.dumps({"body": k % 2, "row": 60 * k, "deadline": 300, "goal": {"store": str(root), "row": 1400, "body": 0}}) + "\n")
    a = Archive([root], settle=0, recent=1500)
    kinds = np.concatenate([a.goals(30, 24, thumbs=False)["kind"].numpy() for _ in range(100)])
    f = np.bincount(kinds, minlength=3) / len(kinds)
    assert np.abs(f - 1 / 3).max() < 0.03 and a.stats["fallback"] == 0
    s = a.goals(60, 24, mix=(1, 0, 0), thumbs=False)
    assert (s["kind"] == COMMANDED).all() and (s["goal_key"][:, 1] == 1400).all()
    st = s["key"][:, 1] - 60 * (s["key"][:, 1] // 60)
    assert ((s["deadline"] >= 1) & (s["deadline"] <= 300)).all() and (s["deadline"] + st <= 300).all()


def test_half_recent_half_age_balanced(tmp_path):
    a = Archive([raw(tmp_path / "old", 2, 2000), raw(tmp_path / "new", 6, 2000)], settle=0, recent=1000, seed=5)
    keys = [a.goals(16, 20, thumbs=False) for _ in range(75)] + [a.sample(16, 10, hist=10, thumbs=False) for _ in range(75)]
    rec = torch.cat([k["key"][k["recent"]] for k in keys])
    bal = torch.cat([k["key"][~k["recent"]] for k in keys])
    assert len(rec) == len(bal) and (rec[:, 0] == 1).all() and (rec[:, 1] >= 1000).all()
    assert abs((bal[:, 0] == 0).float().mean() - 0.5) < 0.05


def test_retrace_matches_a_hand_computation():
    g, lam = 0.9, 1.0
    q = torch.tensor([[0.5, 0.2, 0.3]])
    v = torch.tensor([[0.4, 0.3, 0.6]])
    mu = torch.tensor([[0.5, 0.25, 0.2]])
    pi = torch.tensor([[0.25, 0.5, 0.1]])
    r = torch.tensor([[0.0, 0.0, 1.0]])
    c = torch.tensor([[1.0, 1.0, 1.0]])
    k1, k2 = 0.5, 1.0
    G2 = 1.0
    G1 = 0 + g * (0.3 + k2 * (G2 - 0.2))
    G0 = 0 + g * (0.4 + k1 * (G1 - 0.5))
    out = retrace_targets((q, v), mu, pi, r, c, n=5, gamma=g, lam=lam)
    assert torch.allclose(out, torch.tensor([[G0, G1, G2]]))
    delta = lambda t, Gq, Gv: [0.0, 0.0][t] + g * Gv - Gq
    G0s = 0 + g * 0.4 + g * k1 * (0 + g * 0.3 - 0.5) + g * g * k1 * k2 * (1.0 - 0.2)
    assert abs(G0 - G0s) < 1e-6
    one = retrace_targets((q, v), mu, pi, r, c, n=1, gamma=g)
    assert torch.allclose(one, r + g * (1 - r) * c * v)
    nan = retrace_targets((q, v), torch.full_like(mu, float("nan")), pi, r, c, n=5, gamma=g)
    assert torch.allclose(nan, one)
    cut = retrace_targets((q, v), mu, pi, r, c, n=5, gamma=g, mask=torch.tensor([[True, False, True]]))
    assert torch.allclose(cut[0, 0], one[0, 0])
    term = retrace_targets((q, v), mu, pi, r, torch.tensor([[1.0, 0.0, 1.0]]), n=5, gamma=g)
    assert term[0, 1] == 0 and abs(term[0, 0] - g * (0.4 + k1 * (0 - 0.5))) < 1e-6


def test_goal_hit_labels_are_exact_endpoints_and_audits_are_not_labels(tmp_path):
    n, R = 2, 800
    tok = np.zeros((R, n, 15, 20, 64), np.int8)
    rng = np.random.default_rng(0)
    base = rng.integers(-60, 60, (R // 50 + 1, 15, 20, 64)).astype(np.int8)
    tok[:] = base[np.arange(R) // 50][:, None]
    a = Archive([raw(tmp_path / "s", n, R, tok=tok)], settle=0, seed=2)
    seen = 0
    for _ in range(20):
        h = a.hits(8, 32, mix=(0, 1, 0), thumbs=False)
        at = h["row"] == h["goal_key"][:, 1:2]
        assert (h["hit"][at] == 1).all() and torch.isnan(h["hit"][~at]).all()
        seen += int(at.sum())
    assert seen > 0
    goal = np.array([[0, 120, 0]])
    rep = a.audit(goal, k=512, clip=5)
    assert rep and all(x["sim"] >= x["floor"] for x in rep) and all(abs(x["frame"][1] - 120) > 5 or x["frame"][2] != 0 for x in rep)
    assert all(x["frame"][1] // 50 == 2 for x in rep)
    h = a.hits(4, 16, mix=(0, 1, 0), thumbs=False)
    assert set(torch.unique(h["hit"][~torch.isnan(h["hit"])]).tolist()) <= {1.0}


def test_sequences_for_jepa_from_old_and_new_stores(tmp_path):
    R, n = 600, 2
    tick = np.r_[np.arange(300), 1000 + np.arange(R - 300)]
    a = Archive([raw(tmp_path / "s", n, R, tick=tick)], settle=0)
    for _ in range(10):
        s = a.sample(4, 32, hist=48)
        assert s["tok"].shape == (4, 80, 15, 20, 64) and s["pad"].shape == (4, 80, 3) and s["hud"].shape == (4, 80, 4) and int(s["hist"]) == 48
        assert not s["cut"][:, :-1].any() and s["first"][:, 0].all() and (s["row"][:, 0] + 79 < 300).logical_or(s["row"][:, 0] >= 300).all()
        assert torch.isnan(s["prob"]).all() and not s["has_thumb"].any() and (s["thumb"] == 0).all() and (s["ack_ok"] == 255).all() and (s["hud"][..., 1] == 4).all()
        assert torch.equal(s["pad"][..., 0], s["row"] % 25)
    st = Store(tmp_path / "v" / "store", 2, FACT)
    put(st, 40, 2, np.random.default_rng(0))
    st.close()
    s = Archive([tmp_path / "v" / "store"], settle=0).sample(6, 8, hist=4)
    assert s["has_thumb"].all() and s["thumb"].shape == (6, 12, 72, 96, 3) and (s["hud"] == torch.tensor([2, 4, 5, 1], dtype=torch.int16)).all()
    one = s["key"][:, 2] == 1
    assert (s["ack_ok"][one] == 1).all() and not torch.isnan(s["prob"][one]).any() and torch.isnan(s["prob"][~one]).all()
    assert torch.allclose(s["prob"][one], -3.25 - s["row"][one].float(), atol=0.02) and torch.equal(s["ack_seq"], s["row"])


def test_split_is_by_whole_runs_and_bodies_never_by_frame(tmp_path):
    roots = [raw(tmp_path / "a", 6, 300), raw(tmp_path / "b", 6, 300)]
    a = Archive(roots, settle=0)
    tr = torch.cat([a.sample(8, 8, hist=8, thumbs=False)["key"] for _ in range(40)])
    he = torch.cat([a.sample(8, 8, hist=8, split="held", thumbs=False)["key"] for _ in range(40)])
    assert (tr[:, 2] != 5).all() and (he[:, 2] == 5).all() and set(he[:, 0].tolist()) == {0, 1}
    g = torch.cat([a.goals(8, 8, mix=(0, 0, 1), thumbs=False)["goal_key"] for _ in range(40)])
    assert (g[:, 2] != 5).all()
    a = Archive(roots, settle=0, held=lambda root, b: root.name == "b")
    tr = torch.cat([a.sample(8, 8, hist=8, thumbs=False)["key"] for _ in range(20)])
    he = torch.cat([a.sample(8, 8, hist=8, split="held", thumbs=False)["key"] for _ in range(20)])
    assert (tr[:, 0] == 0).all() and (he[:, 0] == 1).all()


def test_resume_reproduces_the_sampling_stream(tmp_path):
    root = raw(tmp_path / "s", 2, 800)
    a = Archive([root], settle=0, seed=7)
    a.goals(4, 16, thumbs=False)
    state = a.state()
    x = [a.goals(4, 16, thumbs=False)["key"], a.sample(4, 16, hist=8, thumbs=False)["key"]]
    b = Archive([root], settle=0, seed=99)
    b.load(torch.load(_save(tmp_path, state), weights_only=False))
    y = [b.goals(4, 16, thumbs=False)["key"], b.sample(4, 16, hist=8, thumbs=False)["key"]]
    assert all(torch.equal(p, q) for p, q in zip(x, y)) and b.stats == a.stats
    assert state["rows"] == [800]


def _save(tmp_path, state):
    torch.save(state, tmp_path / "arch.pt")
    return tmp_path / "arch.pt"


def test_live_store_growth_is_indexed_on_refresh(tmp_path):
    st = Store(tmp_path / "run" / "store", 2, FACT)
    assert Run(tmp_path / "run" / "store", settle=0).R == 0
    put(st, 30, 2, np.random.default_rng(0), thumb=False)
    a = Archive([tmp_path / "run" / "store"], settle=5)
    assert a.runs[0].R == 25 and a.runs[0].cut[24].all()
    put(st, 30, 2, np.random.default_rng(0), thumb=False)
    a.refresh()
    assert a.runs[0].R == 55 and int(a.off["train"][-1]) == 55 and a.runs[0].cut[29].all()
    st.close()


def test_xp_chunks_are_indexed_from_plan_bin(tmp_path):
    from couch.agent.scorer import CONTROL, ROW, XP
    n, R = 3, 200
    root = raw(tmp_path / "run" / "store", n, R, tick=np.arange(R) + 50)
    pl = np.zeros((R + 20, n), ROW)
    pl["tick"] = np.arange(R + 20)[:, None] + 50
    pl["flag"][100:112, 1] = XP | CONTROL
    pl["flag"][140:149, 2] = XP
    pl["flag"][150:152, 2] = XP
    pl.tofile(root.parent / "plan.bin")
    with open(root.parent / "experiments.jsonl", "w") as fh:
        fh.write(json.dumps({"kind": "xp", "env": 1, "tick": 150, "len": 12, "control": True}) + "\n")
        fh.write(json.dumps({"kind": "xp", "env": 2, "tick": 189, "len": 15, "control": False}) + "\n")
        fh.write(json.dumps({"kind": "forced", "env": 2, "tick": 3}) + "\n")
    x = Archive([root], settle=0).xp()
    got = sorted((int(c["body"]), int(c["row"]), int(c["tick"]), int(c["len"]), int(c["planned"]), bool(c["control"])) for c in x)
    assert got == [(1, 100, 150, 12, 12, True), (2, 140, 190, 9, 15, False), (2, 150, 200, 2, -1, False)]
