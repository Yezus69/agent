import importlib.util
import json
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent.practice import Practice, surrogate
from couch.agent.student import Student

CFG = {"frames": 3, "k": 8, "w": 16, "z": 32, "dil": (1, 2)}
REAL = Path("/home/yezus/agent/runs/hands/student/student.pt")
F5 = Path("/home/yezus/agent/runs/hands/f5")
torch.set_num_threads(8)


class Words:
    def embed(self, texts):
        out = []
        for t in texts:
            v = torch.randn(256, generator=torch.Generator().manual_seed(zlib.crc32(t.encode())))
            out.append(v / v.norm())
        return torch.stack(out)


def make(root, arms, seed=0, **kw):
    path = Path(root) / "student.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        torch.manual_seed(0)
        torch.save({"net": Student(**CFG).state_dict(), "cfg": CFG}, path)
    return type("Toy", (Practice,), {"cap": 1 << 14, "lr": 1e-4} | kw)(path, Words(), root, len(arms), arms, "cpu", "cpu", seed)


def obs(seed, i, k, mark):
    r = np.random.default_rng([seed, i, k])
    t = r.integers(-30, 31, (3, 15, 20, 8)).astype(np.int8)
    if mark:
        t[..., 0] = 127
    f = np.concatenate([r.uniform(0, 300, (3, 2)), np.ones((3, 1)), np.zeros((3, 2))], 1).astype(np.float32)
    return t, f


def region(c):
    return (c // 20 < 5) & (c % 20 < 5)


class Credit:
    def __init__(self, p, seed=0, D=6):
        self.p, self.seed, self.D, n = p, seed, D, p.n
        self.d, self.cnt, self.hit, self.tick = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), 0
        self.res = {"L": [], "P": []}

    def step(self, learn=True):
        p = self.p
        for i in np.flatnonzero(self.d == 0):
            p.segment(i, self.tick, "start", key="corner")
        ob = [obs(self.seed, i, self.cnt[i], self.d[i] == 3) for i in range(p.n)]
        _, _, ex = p.act(np.arange(p.n), torch.from_numpy(np.stack([o[0] for o in ob])), torch.from_numpy(np.stack([o[1] for o in ob])), ["reach the corner"] * p.n)
        m = self.d == 3
        self.hit[m] = region(ex["cell"][m])
        self.d += 1
        self.cnt += 1
        for i in np.flatnonzero(self.d == self.D):
            p.segment(i, self.tick, "end", reward=float(self.hit[i]))
            self.res[p.arm[i]].append(int(self.hit[i]))
            self.d[i] = 0
        self.tick += 5
        while learn and p.learn():
            pass

    def run(self, segs):
        while min(len(v) for v in self.res.values()) < segs:
            self.step()
        return {a: np.array(v[:segs]) for a, v in self.res.items()}


@torch.no_grad()
def mass(net, seed=99, n=64):
    ob = [obs(seed, i, 0, True) for i in range(n)]
    e = Words().embed(["reach the corner"]).expand(n, -1)
    cell = net(torch.from_numpy(np.stack([o[0] for o in ob])), torch.from_numpy(np.stack([o[1] for o in ob])), e)[0].softmax(1)
    return float(cell[:, region(np.arange(300))].sum(1).mean())


def arms(n):
    return ["L" if i % 2 == 0 else "P" for i in range(n)]


def test_credit_anchored(tmp_path):
    p = make(tmp_path, arms(32))
    r = Credit(p).run(2000)
    m = {"sft": mass(p.sft), "L": mass(p.net["L"]), "P": mass(p.net["P"])}
    print("anchored", {a: [round(float(v[k:k + 250].mean()), 3) for k in range(0, 2000, 250)] for a, v in r.items()}, m, p.stats()["beta"])
    assert r["L"][-500:].mean() - r["P"][-500:].mean() > 0.03
    assert m["L"] > 1.5 * m["sft"] and abs(m["P"] - m["sft"]) < 0.3 * m["sft"]
    assert p.updates["L"] == p.updates["P"] > 0
    rows = [json.loads(x) for x in open(tmp_path / "practice" / "rounds.jsonl")]
    assert all(r[a]["recon"] is None or r[a]["recon"][1] < 1e-5 for r in rows for a in "LP")
    assert not p.stats()["alarms"]


def test_credit_unanchored(tmp_path):
    p = make(tmp_path, arms(32), lr=1e-3, mb=128, beta0=0.0, kl_target=1e9)
    r = Credit(p).run(2000)
    print("unanchored", {a: [round(float(v[k:k + 250].mean()), 3) for k in range(0, 2000, 250)] for a, v in r.items()})
    assert r["L"][-250:].mean() > 0.8 and r["P"][-250:].mean() < 0.2


def surrogate_grad(p):
    r = p.ring["L"]
    rows = np.flatnonzero(r.serial >= 0)
    b = p.dev(p.batch("L", rows))
    out = p.net["L"](b["tok"], b["foot"], b["emb"])
    cell, jump = out[0].detach().requires_grad_(True), out[2].detach().requires_grad_(True)
    term, _ = surrogate(cell, jump, b, p.eps, p.clip)
    term.sum().backward()
    return r.serial[rows], np.isfinite(r.adv[rows]), np.concatenate([cell.grad.numpy(), jump.grad.numpy()[:, None]], 1)


def test_alignment(tmp_path):
    grads = {}
    for reward in (0.0, 1.0):
        p = make(tmp_path / str(reward), ["L"], lag=0)
        tick, k = 0, 0

        def act():
            nonlocal k
            t, f = obs(0, 0, k, False)
            k += 1
            p.act([0], torch.from_numpy(t[None]), torch.from_numpy(f[None]), ["go"], tick=tick)

        for r in (1.0, 0.0, 1.0, 0.0):
            p.segment(0, tick, "start", key="w")
            act()
            p.segment(0, tick, "end", reward=r)
            tick += 5
        p.segment(0, tick, "start", key="w")
        for _ in range(5):
            act()
            tick += 5
        t = tick - 5
        for _ in range(2):
            act()
            tick += 5
        p.segment(0, t, "end", reward=reward)
        p.segment(0, tick, "start", key="w")
        for _ in range(4):
            act()
            tick += 5
        grads[reward] = surrogate_grad(p)
        assert p.count["L"]["late_rows"] == 2
    s0, f0, g0 = grads[0.0]
    s1, f1, g1 = grads[1.0]
    assert (s0 == s1).all() and (f0 == f1).all()
    test = (s0 >= 4) & (s0 < 9)
    after = s0 >= 9
    assert f0[test].all() and not f0[after].any()
    assert (g0[after] == 0).all() and (g1[after] == 0).all()
    assert (np.abs(g1[test] - g0[test]).sum(1) > 0).all()


def test_resume(tmp_path):
    def env(p):
        return Credit(p, seed=3)

    a = make(tmp_path / "a", arms(8), mb=64)
    ea = env(a)
    for _ in range(240):
        ea.step()
    b = make(tmp_path / "b", arms(8), mb=64)
    eb = env(b)
    for _ in range(120):
        eb.step()
    b.save()
    c = make(tmp_path / "b", arms(8), mb=64)
    assert c.load()
    eb.p = c
    for _ in range(120):
        eb.step()
    assert a.rounds == c.rounds > 0 and a.updates == c.updates and a.version == c.version and a.beta == c.beta
    for k in "LP":
        for x, y in ((a.net[k], c.net[k]), (a.actor[k], c.actor[k])):
            assert all(torch.equal(u, v) for u, v in zip(x.state_dict().values(), y.state_dict().values()))
        sa, sc = a.opt[k].state_dict()["state"], c.opt[k].state_dict()["state"]
        assert all(torch.equal(sa[j][q], sc[j][q]) for j in sa for q in sa[j])
        ra, rc = a.ring[k].state(), c.ring[k].state()
        assert all(np.array_equal(ra[q], rc[q], equal_nan=ra[q].dtype.kind == "f") for q in ra if q != "n") and ra["n"] == rc["n"]
    assert a.rng.bit_generator.state == c.rng.bit_generator.state and a.lrng.bit_generator.state == c.lrng.bit_generator.state
    assert ea.res == eb.res


def test_thread(tmp_path):
    p = make(tmp_path, arms(16), mb=64)
    e = Credit(p)
    p.start()
    for _ in range(300):
        e.step(learn=False)
    alive = p.thread.is_alive()
    p.stop()
    p.save()
    assert alive and p.rounds > 0 and p.updates["L"] == p.updates["P"] and not p.error
    assert (tmp_path / "practice" / "state.pt").exists()


def test_placebo_within_block(tmp_path):
    p = make(tmp_path, arms(16), block=300, lag=8)
    rng = np.random.default_rng(5)
    d = np.zeros(16, int)
    for tick in range(0, 6000, 5):
        for i in np.flatnonzero(d == 0):
            p.segment(i, tick, "start", key=f"w{i % 3}")
        t, f = obs(0, 0, tick, False)
        p.act(np.arange(16), torch.from_numpy(np.repeat(t[None], 16, 0)), torch.from_numpy(np.repeat(f[None], 16, 0)), ["go"] * 16)
        d += 1
        for i in np.flatnonzero(d >= rng.integers(2, 9, 16)):
            p.segment(i, tick, "end", reward=float(rng.random() < 0.3))
            d[i] = 0
    rows = [json.loads(x) for x in open(tmp_path / "practice" / "segments.jsonl")]
    L, P = [r for r in rows if r["arm"] == "L"], [r for r in rows if r["arm"] == "P"]
    assert all(r["used"] == r["a"] for r in L)
    closed = sorted({r["block"] for r in P if r["block"] < p.cur["P"]})
    assert len(closed) >= 10
    for blk in closed:
        b = [r for r in P if r["block"] == blk]
        used, own = Counter(round(r["used"], 6) for r in b), Counter(round(r["a"], 6) for r in b)
        assert sum((used - own).values()) <= 1 and set(used - own) <= {0.0}
    a, u = np.array([r["a"] for r in P]), np.array([r["used"] for r in P])
    assert np.mean(a == u) < 0.2 and abs(np.corrcoef(a, u)[0, 1]) < 0.15
    assert p.count["P"]["released"] + len(p.pending["P"]) == p.count["P"]["ended"]


@pytest.mark.skipif(not REAL.exists(), reason="no student weights")
def test_real_student(tmp_path):
    p = type("Real", (Practice,), {"cap": 256, "mb": 8, "lag": 0})(REAL, Words(), tmp_path, 4, ["L", "P", "L", "P"], "cpu", "cpu")
    rng = np.random.default_rng(0)
    for tick in range(0, 60, 5):
        for i in range(4):
            if tick % 20 == 0:
                if tick:
                    p.segment(i, tick, "end", reward=float(rng.random() < 0.5))
                p.segment(i, tick, "start", key="plank")
        xy, lp, ex = p.act(np.arange(4), torch.from_numpy(rng.integers(-60, 60, (4, 3, 15, 20, 64)).astype(np.int8)), torch.from_numpy(rng.uniform(0, 300, (4, 3, 5)).astype(np.float32)),
                           ["cross the wooden plank"] * 4)
        assert xy.shape == (4, 2) and np.isfinite(lp).all() and (lp <= 0).all()
    assert p.learn()
    row = json.loads(open(tmp_path / "practice" / "rounds.jsonl").readline())
    assert row["L"]["recon"][1] < 1e-4 and row["L"]["kl"] < 0.01 and row["L"]["mi0"] > 0
    p.save()
    assert torch.load(tmp_path / "practice" / "L.pt", weights_only=False)["version"] == 1


def funnel():
    spec = importlib.util.spec_from_file_location("funnel", Path(__file__).parents[2] / "scripts" / "funnel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(not (F5 / "telem").exists(), reason="no f5 run")
def test_funnel_f5():
    res, text = funnel().funnel(F5, draw=False)
    tot = res["arms"]["all"]["rows"][-1]
    assert res["bodies"] == 12 and tot["window"] == "total" and tot["body_h"] == 30.0
    assert tot["zone_s"] == 38.4 and tot["post_s"] == 3.0 and tot["top_s"] == 0 and tot["death_t"] == 56


class Pro:
    answers = []

    def __init__(self, n):
        self.n, self.tok3 = n, None

    def __call__(self, tick, ready, free):
        return [None] * self.n

    def drop(self, i):
        pass


class Judge:
    def __init__(self):
        self.calls, self.out = [], []

    def life(self, i, ticks, phrases):
        self.calls.append((len(self.calls) + 1, int(i), list(ticks), list(phrases)))
        return len(self.calls)

    def results(self):
        out, self.out = self.out, []
        return out


def test_chain_life_path(tmp_path):
    from couch.agent.chain import ChainPointer
    torch.manual_seed(0)
    net = Student(**CFG)
    with torch.no_grad():
        net.edge[2].bias[:2] = -50.0
    torch.save({"net": net.state_dict(), "cfg": CFG}, tmp_path / "student.pt")
    wps = [{"id": f"w{k}", "phrase": ph, "variants": [], "expect": "", "program": None, "cycles": 1, "timeout_s": 60} for k, ph in enumerate(("the plank", "the lift", "the post"))]
    (tmp_path / "chain.json").write_text(json.dumps({"objective": "star", "waypoints": wps, "written": "now", "source": "thinker"}))
    n = 4
    p = make(tmp_path, arms(n), mb=32, lag=2)
    c = ChainPointer(tmp_path / "chain.json", n, Pro(n), (240, 320), words=Words(), log=tmp_path, student=p.sft, buttons=("A", "B", "Z"), factors=[25, 2, 2, 2])
    c.policy, c.verifier = p, Judge()
    judge, tick, rng = c.verifier, 0, np.random.default_rng(0)

    def run(ticks):
        nonlocal tick
        for _ in range(ticks):
            c.tok3 = torch.from_numpy(rng.integers(-30, 31, (n, 3, 15, 20, 8)).astype(np.int8))
            c.foot3 = torch.from_numpy(rng.uniform(0, 300, (n, 3, 5)).astype(np.float32))
            out = c(tick, np.ones(n, bool))
            assert all(o is None or o[0] in ("goal", "program") for o in out)
            tick += 1

    for life in range(12):
        c.tick = tick
        for i in range(n):
            c.enter(i, 1.0)
        run(60)
        c.tick = tick
        for i in range(n):
            c.advance(i, "test")
        run(60)
        c.tick = tick
        for i in range(n):
            c.leave(i, "fade")
        for cid, i, ticks, phrases in judge.calls[-n:]:
            assert phrases == ["the plank", "the lift"] and len(ticks) == 16 and ticks[0] == tick - 120 and ticks[-1] == tick
            first = tick - 90 if (life + i) % 3 == 0 else tick - 30
            verdict = "abstain" if life == 0 and i == 0 else "achieved"
            judge.out.append((cid, i, "life", verdict, {"reached": [True, False], "first_tick": [first, -1], "abstain": [verdict == "abstain"] * 2}))
        judge.out.append((999, 0, "star", "failed", {}))
        assert c.verdicts(judge.results()) == [(999, 0, "star", "failed", {})]
        while p.learn():
            pass
    rows = [json.loads(x) for x in open(tmp_path / "practice" / "segments.jsonl")]
    assert len(rows) == 2 * n * 12 - 2 - sum(len(p.pending[a]) for a in "LP")
    for r in rows:
        assert r["r"] == float(r["key"] == "w0" and (r["t0"] // 120 + r["body"]) % 3 == 0)
        assert r["live"] == r["n"] > 0 and r["t1"] - r["t0"] == 60
    assert p.count["L"]["abandoned"] == 2 and not c.lives
    assert p.rounds > 0 and p.updates["L"] == p.updates["P"]
    L, P = [r for r in rows if r["arm"] == "L"], [r for r in rows if r["arm"] == "P"]
    assert all(r["used"] == r["a"] for r in L) and any(r["a"] != 0 for r in L)
    assert any(r["used"] != r["a"] for r in P)
    assert c.stats()["practice_L_released"] == len(L)
