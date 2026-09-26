import json

import numpy as np
import torch

from couch.agent.hud import STAR_BOX
from couch.agent.reward import Quest

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")
MACRO = [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]]


class World:
    def __init__(self, n, T, k):
        self.t = 0
        self.ok, self.dark, self.done, self.died = (np.zeros((T, n), bool) for _ in range(4))
        self.mass, self.glyph = np.zeros((T, n, k)), np.full((T, n), "0", object)

    def frames(self):
        f = np.full((self.ok.shape[1], 240, 320, 3), 100, np.uint8)
        x0, y0 = STAR_BOX[0], STAR_BOX[1]
        for i, g in enumerate(self.glyph[self.t]):
            if g == "0":
                f[i, y0 + 3:y0 + 17, x0 + 4:x0 + 16] = (255, 160, 0)
                f[i, y0 + 5:y0 + 15, x0 + 6:x0 + 14] = 100
            if g == "1":
                f[i, y0 + 3:y0 + 17, x0 + 9:x0 + 12] = (255, 160, 0)
        f[self.dark[self.t]] = 0
        return f


class Loc:
    def __init__(self, w):
        self.w = w

    def __call__(self, patches, drop):
        return {"ok": self.w.ok[self.w.t].copy()}


class Probe:
    def __init__(self, w, k, near, weight, macro=False):
        self.w, self.k, self.near, self.weight, self.macro, self.floor = w, k, near, weight, macro, 0.0

    def prob(self, patches):
        m = torch.as_tensor(self.w.mass[self.w.t][:, self.k], dtype=torch.float32)
        return (torch.arange(300)[None] < m[:, None]).float().view(len(patches), 15, 20)


class Avatar:
    def prob(self, patches):
        return torch.zeros(len(patches), 15, 20)


class Lives:
    def __init__(self, w):
        self.w, self.resets = w, []

    def reset(self, i):
        self.resets.append((self.w.t, i))

    def __call__(self, i, rgb):
        return bool(self.w.died[self.w.t, i])


def scripted(T=90):
    w = World(3, T, 2)
    w.ok[2:, 0] = True
    w.dark[80:83, 0] = True
    w.dark[87:, 0] = True
    for t, m in {2: 1, 3: 3, 4: 2, 5: 3, 6: 6, 7: 6, 8: 6, 9: 4, 10: 7, 11: 7, 12: 7}.items():
        w.mass[t, 0, 0] = m
    w.mass[13:, 0, 0] = 2
    w.mass[30:33, [0, 2], 1] = 9
    w.died[[40, 45, 75], 0] = True
    w.glyph[50:61, 0] = "1"
    w.glyph[80:83, 0] = ""
    w.ok[:, 1] = True
    w.done[20, 1] = True
    w.died[10, 1] = True
    w.died[10, 2] = True
    return w


def test_quest_scripted(tmp_path):
    T, n = 90, 3
    w = scripted(T)
    lives = Lives(w)
    q = Quest(n, [Probe(w, 0, 5.0, 1.0), Probe(w, 1, 8.0, 2.0, True)], Loc(w), Avatar(), lives, tmp_path / "visits.jsonl", BUTTONS, p_macro=1.0, delay=0, arm=1)
    patches = torch.zeros(n, 300, 768)
    R, E, ON, labels, acts = np.zeros((T, n)), np.zeros((T, n), bool), np.zeros((T, n), bool), {}, []
    for t in range(T):
        w.t = t
        r, end, on = q(None, w.frames(), patches, w.done[t])
        act = torch.cat([torch.full((n, 1), 7), torch.ones(n, 5, dtype=torch.long)], 1)
        out = q.hint(act)
        acts.append(out.numpy())
        R[t], E[t], ON[t] = r, end, on
        labels[t] = [q.label(i) for i in range(n)]
    L = lambda m, near=5.0: min(m, 2 * near) / near
    want = np.zeros((T, n))
    want[2, 0] = 5
    want[3, 0] = 2 * (L(3) - L(1))
    want[6, 0] = 2 * (L(6) - L(3))
    want[8, 0] = 5
    want[10, 0] = 2 * (L(7) - L(6))
    want[30, 0] = 2 * 2 * L(9, 8.0)
    want[32, 0] = 5 * 2
    want[54, 0] = 50
    want[83, 0] = 5
    want[89, 0] = -3
    want[0, 1] = 5
    want[21, 1] = 5
    np.testing.assert_allclose(R, want, atol=1e-4)
    assert np.flatnonzero(E[:, 0]).tolist() == [82, 89] and np.flatnonzero(E[:, 1]).tolist() == [20] and not E[:, 2].any()
    assert ON[2:82, 0].all() and not ON[:2, 0].any() and not ON[82, 0] and ON[83:89, 0].all() and not ON[89, 0]
    assert ON[:20, 1].all() and not ON[20, 1] and ON[21:, 1].all() and not ON[:, 2].any()
    assert (20, 1) in lives.resets
    A = np.stack(acts)
    assert (A[:, :, 0] == 7).all()
    assert (A[30:36, 0, 1:] == MACRO).all()
    assert (A[:30, :, 1:] == 1).all() and (A[36:, :, 1:] == 1).all() and (A[:, 1:, 1:] == 1).all()
    assert labels[31][0] == ("course", "m2/9NM") and labels[34][0] == ("course", "m2/0M") and labels[40][0] == ("course", "m2/0")
    assert labels[31][2] == ("net", "m0/9") and labels[0][0] == ("net", "m0/0")
    rows = [json.loads(x) for x in (tmp_path / "visits.jsonl").read_text().splitlines()]
    assert rows == [{"env": 1, "entry": 0, "ticks": 20, "m0": 0.0, "m1": 0.0, "n0": 0, "n1": 0, "macros": 0, "dark": False, "star": False, "checks": 0, "hits": 0},
                    {"env": 0, "entry": 2, "ticks": 78, "m0": 7.0, "m1": 9.0, "n0": 6, "n1": 3, "macros": 6, "dark": True, "star": True, "checks": 0, "hits": 0},
                    {"env": 0, "entry": 83, "ticks": 4, "m0": 2.0, "m1": 0.0, "n0": 0, "n1": 0, "macros": 0, "dark": True, "star": False, "checks": 0, "hits": 0}], rows
    s = q.stats()
    assert s["visits"] == 3 and s["macros"] == 6 and s["dark_ends"] == 2 and s["hud_deaths"] == 5 and s["stars"] == 1 and s["m0"] == 2.0 and s["near0"] == s["near1"] == 1 / 3, s


class FakeEnv:
    def __init__(self, w, run, n=3, T=300):
        self.w, self.run, self.n, self.T = w, run, n, T
        self.factors, self.buttons, self.frame_hw = [25, 2, 2, 2, 2, 2], BUTTONS, (240, 320)
        self.k, self.sent = 0, []

    def step(self, pad):
        if self.k:
            self.sent.append(pad.copy())
            self.w.t = min(self.k, self.T - 1)
        self.k += 1
        if len(self.sent) >= self.T:
            (self.run / "STOP").touch()
        return self.w.frames()

    def dones(self):
        return self.w.done[self.w.t]

    def live(self):
        return np.ones(self.n, bool)


class Eyes:
    def __call__(self, frames):
        g = torch.Generator().manual_seed(int(frames[:, ::16, ::16].sum()))
        x = torch.randn(len(frames), 300, 768, generator=g)
        return x.half(), x.mean(1).half()


def test_fly_quest(tmp_path):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO, logp

    torch.manual_seed(0)
    T, n = 300, 3
    w = World(n, T, 1)
    w.ok[5:, :2] = True
    w.mass[:, :, 0] = np.where((np.arange(T) % 40 >= 20)[:, None], 9.0, 1.0)
    w.done[150, 0] = True
    env = FakeEnv(w, tmp_path)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32)
    ppo = PPO(net, T=32)
    q = Quest(n, [Probe(w, 0, 8.0, 1.0, True)], Loc(w), Avatar(), Lives(w), tmp_path / "visits.jsonl", BUTTONS, p_macro=0.3, delay=0, arm=1)
    rec = {"st": [], "samp": [], "hint": [], "add": []}
    step, sample, hint, add = net.step, net.sample, q.hint, ppo.add

    def spy_step(*a):
        out = step(*a)
        rec["st"].append((out[0].clone(), out[1].clone()))
        return out

    def spy_sample(*a):
        out = sample(*a)
        rec["samp"].append(out.clone())
        return out

    def spy_hint(act):
        out = hint(act)
        rec["hint"].append((q.going.copy(), (q.near & q.mk).any(1)))
        return out

    def spy_add(*a):
        rec["add"].append((a[2].clone(), a[3].clone()))
        return add(*a)

    net.step, net.sample, q.hint, ppo.add = spy_step, spy_sample, spy_hint, spy_add
    fly(env, tmp_path, 5, net, film=1, device="cpu", eyes=Eyes(), ppo=ppo, task=q)
    K = len(env.sent)
    assert K == T and ppo.updates >= 8, (K, ppo.updates)
    sent = np.stack(env.sent)[:, :, :6]
    samp = torch.stack(rec["samp"]).numpy()
    going = np.stack([g for g, _ in rec["hint"]])
    near = np.stack([x for _, x in rec["hint"]])
    assert (sent[:, :, 0] == samp[:, :, 0]).all()
    assert (sent[~going] == samp[~going]).all()
    assert going.sum() >= 30 and not going[:, 2].any()
    starts = going & ~np.vstack([np.zeros((1, n), bool), going[:-1]])
    assert near[starts].all()
    changed = (sent[going][:, 1:] != samp[going][:, 1:]).any(1)
    assert changed.sum() >= 10
    for t, i in zip(*np.nonzero(starts)):
        m = min(6, int(np.argmin(np.r_[going[t:, i], False])))
        assert (sent[t:t + m, i, 1:] == np.array(MACRO)[:m]).all()
    for t, (act, lp) in enumerate(rec["add"]):
        st, bt = rec["st"][t]
        assert (act.numpy() == sent[t]).all()
        assert torch.allclose(lp, logp(st, bt, act))
    diff = [t for t in range(len(rec["add"])) if going[t].any() and (sent[t] != samp[t]).any()]
    t = diff[0]
    assert not torch.allclose(rec["add"][t][1], logp(*rec["st"][t], torch.as_tensor(samp[t])))
    rows = [json.loads(x) for x in (tmp_path / "visits.jsonl").read_text().splitlines()]
    assert rows and any(r["macros"] > 0 for r in rows)


def test_quest_delay(tmp_path):
    T, n = 60, 1
    w = World(n, T, 1)
    w.ok[:, 0] = True
    w.mass[5:, 0, 0] = 9
    w.dark[40:, 0] = True
    q = Quest(n, [Probe(w, 0, 8.0, 1.0)], Loc(w), Avatar(), Lives(w), tmp_path / "visits.jsonl", BUTTONS, p_macro=0.0, delay=10, arm=1)
    R = []
    for t in range(T):
        w.t = t
        r, end, on = q(None, w.frames(), torch.zeros(n, 300, 768), w.done[t])
        R.append(float(r[0]))
    assert R[0] == 5 and R[5] == 0 and R[15] == 2 * 9 / 8 and R[17] == 5 and R[42] == -3 and sum(R) == 5 + 2 * 9 / 8 + 5 - 3
    w = World(n, T, 1)
    w.ok[:, 0] = True
    w.mass[35:, 0, 0] = 9
    w.dark[40:, 0] = True
    q = Quest(n, [Probe(w, 0, 8.0, 1.0)], Loc(w), Avatar(), Lives(w), tmp_path / "visits.jsonl", BUTTONS, p_macro=0.0, delay=10, arm=1)
    R = []
    for t in range(T):
        w.t = t
        r, end, on = q(None, w.frames(), torch.zeros(n, 300, 768), w.done[t])
        R.append(float(r[0]))
    assert sum(R) == 5 - 3, R
    rows = [json.loads(x) for x in (tmp_path / "visits.jsonl").read_text().splitlines()]
    assert rows[-1]["m0"] == 0.0 and rows[-1]["n0"] == 0, rows[-1]


def test_quest_window(tmp_path):
    T, n = 40, 1
    w = World(n, T, 1)
    w.ok[:, 0] = True
    w.mass[:, 0, 0] = 4
    w.mass[10:13, 0, 0] = 9
    w.mass[20:, 0, 0] = 9
    q = Quest(n, [Probe(w, 0, 8.0, 1.0)], Loc(w), Avatar(), Lives(w), tmp_path / "visits.jsonl", BUTTONS, p_macro=0.0, delay=0, arm=1, window=5)
    R, M = [], []
    for t in range(T):
        w.t = t
        r, end, on = q(None, w.frames(), torch.zeros(n, 300, 768), w.done[t])
        R.append(float(r[0]))
        M.append(float(q.mass[0, 0]))
    assert M[0] == 4 and max(M[10:13]) == 4 and M[24] == 9 and M[20] == 4
    assert R[0] == 5 and sum(R[1:20]) == 0 and abs(R[24] - 2 * (9 / 8 - 4 / 8)) < 1e-6 and R[26] == 5


def test_quest_check(tmp_path):
    from couch.agent.reward import Checker

    T, n = 60, 1
    w = World(n, T, 1)
    w.ok[:, 0] = True
    w.mass[:, 0, 0] = 9
    seen = []

    def judge(frame):
        seen.append(frame.shape)
        return {"on_post": True, "post_sunk": False}

    q = Quest(n, [Probe(w, 0, 8.0, 1.0, True)], Loc(w), Avatar(), Lives(w), tmp_path / "visits.jsonl", BUTTONS, p_macro=1.0, delay=0, arm=1,
              check=Checker(judge, workers=1), check_rewards={"on_post": 10, "post_sunk": 25}, check_after=2, check_gap=5, check_cap=2)
    R = []
    for t in range(T):
        w.t = t
        r, end, on = q(None, w.frames(), torch.zeros(n, 300, 768), w.done[t])
        q.hint(torch.cat([torch.full((n, 1), 7), torch.ones(n, 5, dtype=torch.long)], 1))
        R.append(float(r[0]))
    q.check.pool.shutdown(wait=True)
    assert seen and all(s == (240, 320, 3) for s in seen)
    assert sum(1 for x in R if x >= 10) == 2 and abs(sum(R) - (5 + 5 + 20)) < 1e-6, R
