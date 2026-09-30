import json

import numpy as np
import pytest
import torch

from couch.agent.reward import Task

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")


class World:
    def __init__(self, n, T):
        self.t, self.n = 0, n
        self.coins, self.stars, self.lives = np.zeros((T, n), int), np.zeros((T, n), int), np.full((T, n), 4)
        self.course, self.dark, self.done = np.zeros((T, n), bool), np.zeros((T, n), bool), np.zeros((T, n), bool)

    def frames(self):
        f = np.full((self.n, 240, 320, 3), 100, np.uint8)
        f[self.dark[self.t]] = 0
        return f

    def read(self, patches):
        t = self.t
        return {"coins": self.coins[t].copy(), "stars": self.stars[t].copy(), "lives": self.lives[t].copy(), "course": self.course[t].copy(), "health": np.full(self.n, 8), "black": self.dark[t].copy(), "text": np.zeros(self.n, bool), "scene": np.zeros(self.n, int), "shown": np.ones((self.n, 4), bool)}


def scripted(T=90):
    w = World(3, T)
    w.course[2:70, 0] = True
    w.coins[10:, 0], w.coins[20:, 0], w.coins[30:32, 0], w.coins[33:36, 0], w.coins[40, 0], w.coins[50:, 0] = 1, 3, 7, 1, -1, 9
    w.stars[60:, 0] = 1
    w.dark[70:, 0] = True
    w.course[:30, 1] = True
    w.dark[30:50, 1] = True
    w.lives[35:, 1] = 3
    w.done[50, 1] = True
    w.coins[:, 2] = 5
    return w


def run(w, T, **kw):
    kw.setdefault("arm", 10)
    q = Task(w.n, w.read, kw.pop("log"), **kw)
    R, E, ON = np.zeros((T, w.n)), np.zeros((T, w.n), bool), np.zeros((T, w.n), bool)
    for t in range(T):
        w.t = t
        R[t], E[t], ON[t] = q(None, w.frames(), None, w.done[t])
    return q, R, E, ON


def test_task_scripted(tmp_path):
    T = 90
    w = scripted(T)
    q, R, E, ON = run(w, T, log=tmp_path / "visits.jsonl")
    want = np.zeros((T, 3))
    want[12, 0], want[22, 0], want[69, 0] = 6, 2, 50
    want[10, 1], want[39, 1] = 5, -20
    np.testing.assert_allclose(R, want)
    assert np.flatnonzero(E[:, 0]).tolist() == [79] and np.flatnonzero(E[:, 1]).tolist() == [39, 50] and not E[:, 2].any()
    assert ON[11:79, 0].all() and not ON[:11, 0].any() and not ON[79:, 0].any()
    assert ON[9:39, 1].all() and not ON[39:, 1].any() and not ON[:, 2].any()
    rows = [json.loads(x) for x in (tmp_path / "visits.jsonl").read_text().splitlines()]
    assert rows == [{"env": 1, "entry": 9, "ticks": 30, "coins": 0, "picks": 0, "valid": 1.0, "dark": True, "star": False, "near": 0.0},
                    {"env": 0, "entry": 11, "ticks": 68, "coins": 3, "picks": 3, "valid": round(67 / 68, 3), "dark": False, "star": True, "near": 0.0}], rows
    s = q.stats()
    assert s["visits"] == 2 and s["picks"] == 3 and s["dark_ends"] == 1 and s["hud_deaths"] == 1 and s["stars"] == 1 and s["coins_max"] == 3, s
    assert q.label(2) == ("net", "c5s0l4")


def test_task_shuffle(tmp_path):
    T = 90
    w = scripted(T)
    _, R, _, _ = run(w, T, log=tmp_path / "visits.jsonl", shuffle=True)
    want = np.zeros((T, 3))
    want[12, 0], want[69, 0] = 5, 50
    want[12, 1], want[22, 1] = 1, 2
    want[10, 1], want[39, 1] = 5, -20
    np.testing.assert_allclose(R, want)


def test_task_flicker(tmp_path):
    T = 60
    w = World(1, T)
    w.course[:, 0] = True
    w.coins[20:23, 0], w.coins[30:, 0] = 6, 2
    _, R, _, _ = run(w, T, log=tmp_path / "visits.jsonl")
    want = np.zeros((T, 1))
    want[10, 0], want[32, 0] = 5, 2
    np.testing.assert_allclose(R, want)
    w = World(1, T)
    w.course[:, 0] = True
    w.stars[20:, 0] = 1
    w.stars[35:37, 0], w.stars[50:, 0] = 0, 2
    q, R, _, _ = run(w, T, log=tmp_path / "visits.jsonl")
    assert np.flatnonzero(R[:, 0] >= 50).tolist() == [29, 59] and q.smax[0] == 2


class FakeEnv:
    def __init__(self, w, run, T):
        self.w, self.run, self.n, self.T = w, run, w.n, T
        self.factors, self.buttons, self.frame_hw = [25, 2, 2, 2, 2, 2], BUTTONS, (240, 320)
        self.k, self.sent = 0, []
        self.ticks, self.events, self.frames = [], [], self.w.frames()
        self._dones = self.w.done[0].copy()

    def send(self, pad):
        self.events.append("send")
        if self.k:
            self.sent.append(pad.copy())
            self.ticks.append(self.k)
        t = self.w.t
        self.w.t = min(self.k, self.T - 1)
        self.frames[:] = self.w.frames()
        self.frames[:, 0, 0] = self.w.t % 256
        self._dones[:] = self.w.done[self.w.t]
        self.w.t = t

    def recv(self):
        self.events.append("recv")
        self.w.t = min(self.k, self.T - 1)
        self.k += 1
        if len(self.sent) >= self.T:
            (self.run / "STOP").touch()
        return self.frames

    def step(self, pad):
        self.send(pad)
        return self.recv()

    def dones(self):
        return self._dones.copy()

    def live(self):
        return np.ones(self.n, bool)


class Eyes:
    def __call__(self, frames):
        g = torch.Generator().manual_seed(int(frames[:, ::16, ::16].sum()))
        x = torch.randn(len(frames), 300, 768, generator=g)
        return x.half(), x.mean(1).half()


@pytest.mark.parametrize("kw", [{"delay": 1}, {"hold": 0.5}])
def test_fly_pipe_delay(tmp_path, kw):
    from couch.agent.play import fly

    with pytest.raises(ValueError, match="pipe does not combine"):
        fly(None, tmp_path, 1, None, device="cpu", pipe=True, **kw)


@pytest.mark.parametrize("pipe", [False, True])
def test_fly_task(tmp_path, monkeypatch, pipe):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO

    torch.manual_seed(0)
    T, n = 300, 3
    w = World(n, T)
    w.course[5:, :2] = True
    w.coins[:, 0] = np.arange(T) // 25
    w.done[150, 0] = True
    env = FakeEnv(w, tmp_path, T)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32)
    ppo = PPO(net, T=32)
    q = Task(n, w.read, tmp_path / "visits.jsonl", arm=10)
    rec = {"samp": [], "add": [], "step": [], "frames": []}
    sample, add, step = net.sample, ppo.add, net.step

    def spy_sample(*a):
        out = sample(*a)
        rec["samp"].append(out.clone())
        return out

    def spy_add(*a, **k):
        rec["add"].append((a[2].clone(), np.array(a[5]), np.array(a[8]), a[3].clone(), np.array(a[6]), np.array(a[7]), a[1].clone()))
        return add(*a, **k)

    def spy_step(tok, prev, goal, h):
        env.events.append("net")
        out = step(tok, prev, goal, h)
        rec["step"].append((prev.clone(), h.clone(), out[0].clone(), out[1].clone()))
        return out

    def spy_roundtrip(frames):
        env.events.append("see")
        rec["frames"].append(frames[:, 0, 0, 0].clone())
        return frames

    net.sample, ppo.add, net.step = spy_sample, spy_add, spy_step
    monkeypatch.setattr("couch.agent.play.roundtrip", spy_roundtrip)
    fly(env, tmp_path, 5, net, film=1, device="cpu", eyes=Eyes(), ppo=ppo, task=q, pipe=pipe)
    assert len(env.sent) == T and ppo.updates >= 8, (len(env.sent), ppo.updates)
    sent = np.stack(env.sent)[:, :, :6]
    samp = torch.stack(rec["samp"]).numpy()
    want = samp.copy()
    if pipe:
        want[1:] = samp[:-1]
        want[0] = 0
        want[0, :, 0] = 12
        want[w.done] = np.array([12, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(torch.stack([x[0] for x in rec["step"]]).numpy(), sent)
        assert env.events[2:] == [x for _ in range(T) for x in ("send", "see", "net", "recv")]
    else:
        assert env.events[2:] == [x for _ in range(T) for x in ("see", "net", "send", "recv")]
    np.testing.assert_array_equal(sent, want)
    assert env.ticks == list(range(1, T + 1))
    np.testing.assert_array_equal(torch.stack(rec["frames"]).numpy(), np.repeat((np.arange(T) % 256)[:, None], n, axis=1))
    acts = torch.stack([x[0] for x in rec["add"]]).numpy()
    np.testing.assert_array_equal(acts, samp[:len(acts)])
    from couch.agent.ppo import logp

    for t, row in enumerate(rec["add"]):
        torch.testing.assert_close(row[3], logp(*rec["step"][t][2:], rec["samp"][t]))
        torch.testing.assert_close(row[6], rec["step"][t][0])
    assert not rec["step"][150][1][:, 0].any()
    np.testing.assert_array_equal(np.stack([x[4] for x in rec["add"]]), w.done[1:])
    np.testing.assert_array_equal(np.stack([x[5] for x in rec["add"]]), w.done[:-1])
    _, expected_r, _, expected_on = run(w, T, log=tmp_path / "expected.jsonl")
    r = np.stack([x[1] for x in rec["add"]])
    on = np.stack([x[2] for x in rec["add"]])
    np.testing.assert_allclose(r, expected_r[1:])
    np.testing.assert_array_equal(on, expected_on[:-1])
    assert r[:, 0].sum() >= 5 + 7 and r[:, 2].sum() == 0 and on[20:140, :2].all() and not on[:, 2].any(), (r.sum(0), on.mean(0))
    paid = np.flatnonzero(r[:, 0] > 0)
    assert on[paid, 0].all(), paid
    rows = [json.loads(x) for x in (tmp_path / "visits.jsonl").read_text().splitlines()]
    assert rows and rows[0]["env"] == 0 and rows[0]["picks"] >= 4, rows


class Near:
    thr = 0.5

    def __init__(self, sizes):
        self.sizes, self.t = sizes, 0

    def top(self, patches, thr):
        s = torch.as_tensor(self.sizes[self.t], dtype=torch.float32)
        return (s > 0).float(), None, s


def test_task_approach(tmp_path):
    T = 60
    w = World(1, T)
    w.course[:, 0] = True
    sizes = np.zeros((T, 1))
    sizes[15:20, 0], sizes[20:25, 0], sizes[25:30, 0], sizes[35:, 0] = 10, 20, 5, 12
    w.coins[30:, 0] = 1
    near = Near(sizes)
    q = Task(1, w.read, tmp_path / "v.jsonl", arm=10, approach=near, approach_w=0.1, approach_cap=8)
    R = np.zeros(T)
    for t in range(T):
        w.t = near.t = t
        R[t] = q(None, w.frames(), np.zeros(1), w.done[t])[0][0]
    want = np.zeros(T)
    want[10], want[15], want[20], want[32], want[35] = 5, 0.8, 0.8, 1, 0.8
    np.testing.assert_allclose(R, want)
    assert q.stats()["visits"] == 0 and round(float(q.near[0]), 2) == 2.4


@pytest.mark.parametrize("pipe", [False, True])
def test_fly_verification_before_update(tmp_path, monkeypatch, pipe):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO

    class Confirm:
        def __init__(self):
            self.t, self.phi = 0, np.zeros(1)

        def __call__(self, patches, frames, hud, d, live):
            self.t += 1
            confirmed = [(0, 6, 7.0)] if self.t == 9 else []
            return np.zeros(1), np.array([bool(confirmed)]), np.zeros((1, 16)), np.array([int(self.t >= 9)]), confirmed

    w = World(1, 13)
    env = FakeEnv(w, tmp_path, 13)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32)
    ppo = PPO(net, T=4, epochs=1, lag=1)
    q = Task(1, w.read, tmp_path / "visits.jsonl")
    chain, captured, kept = Confirm(), [], []
    update, keep = ppo._update, ppo.keep

    def spy_update(v):
        captured.append(torch.stack([row[5] for row in ppo.buf]))
        return update(v)

    def spy_keep(i, n):
        kept.append((i, n, ppo.history[1]["r"].item()))
        return keep(i, n)

    ppo._update, ppo.keep = spy_update, spy_keep
    monkeypatch.setattr("couch.agent.play.roundtrip", lambda frames: frames)
    fly(env, tmp_path, 1, net, film=0, device="cpu", eyes=Eyes(), ppo=ppo, task=q, chain=chain, pipe=pipe)
    assert captured[0][:, 0].tolist() == [0, 7, 0, 0]
    assert kept == [(0, 600, 7)]
    assert ppo.sil[0]["r"].tolist() == [0, 7, 0, 0, 0, 0, 0, 0]
    assert not any("late_missed" in row for row in (tmp_path / "log.jsonl").read_text().splitlines())


def test_fly_base_acts_off_objective(tmp_path):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO

    torch.manual_seed(1)
    T, n = 120, 3
    w = World(n, T)
    w.course[40:, 0] = True
    env = FakeEnv(w, tmp_path, T)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32)
    base = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32).eval()
    ppo = PPO(net, T=32)
    q = Task(n, w.read, tmp_path / "visits.jsonl", arm=10)
    rec = {"net": [], "base": []}
    sn, sb = net.sample, base.sample
    net.sample = lambda *a: rec["net"].append(sn(*a)) or rec["net"][-1]
    base.sample = lambda *a: rec["base"].append(sb(*a)) or rec["base"][-1]
    on = []
    active = q.active
    q.active = lambda: on.append(active().copy()) or on[-1]
    fly(env, tmp_path, 5, net, film=1, device="cpu", eyes=Eyes(), ppo=ppo, task=q, base=base)
    sent = np.stack(env.sent)[:, :, :6]
    mine, theirs = torch.stack(rec["net"]).numpy(), torch.stack(rec["base"]).numpy()
    m = np.stack(on[::2])[:len(sent)]
    assert (sent[~m] == theirs[:len(sent)][~m]).all() and (sent[m] == mine[:len(sent)][m]).all() and m[:, 0].any() and (~m).any()


@pytest.mark.parametrize("pipe", [False, True])
def test_fly_explorer_overrides_and_masks_ppo(tmp_path, monkeypatch, pipe):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO

    class Chain:
        def __init__(self):
            self.phi = np.ones(1)

        def __call__(self, patches, frames, hud, d, live):
            return np.zeros(1), np.zeros(1, bool), np.zeros((1, 16)), np.ones(1, int)

    class Explorer:
        away = np.zeros(1, int)

        def __init__(self):
            self.rows = []

        def propose(self, i, feature):
            pass

        def act(self, i):
            return np.array([0, 1, 1, 1, 1, 1])

        def observe(self, i, feature, pad, near, score):
            self.rows.append(pad.copy())

        def abort(self, i):
            pass

        def credit(self, i, back):
            pass

        def stats(self):
            return {}

    w = World(1, 8)
    w.course[:, 0] = True
    env = FakeEnv(w, tmp_path, 8)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * .05, emb=16, hid=32)
    ppo = PPO(net, T=32)
    task = Task(1, w.read, tmp_path / "visits.jsonl")
    explore, rows, add = Explorer(), [], ppo.add

    def spy(*a, **kw):
        rows.append((a[2].clone(), np.asarray(a[8]), np.asarray(kw["imitate"])))
        return add(*a, **kw)

    ppo.add = spy
    monkeypatch.setattr("couch.agent.play.roundtrip", lambda frames: frames)
    fly(env, tmp_path, 1, net, film=0, device="cpu", eyes=Eyes(), ppo=ppo, task=task, chain=Chain(), explore=explore, pipe=pipe)
    want = np.array([0, 1, 1, 1, 1, 1])
    sent = np.stack(env.sent)[:, 0, :6]
    assert np.stack(explore.rows).shape[1] == 6 and (np.stack(explore.rows) == want).all()
    assert (sent[pipe:] == want).all()
    assert rows and all((a.numpy()[0] == want).all() and not on[0] and imitate[0] for a, on, imitate in rows)
