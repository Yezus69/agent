import json
import threading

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
    kw.setdefault("gamma", 1.0)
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
    want[10, 1], want[39, 1], want[50, 1] = 5, -20, -3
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
        rec["add"].append((a[2].clone(), np.array(a[5]), np.array(a[8]), a[3].clone(), np.array(a[6]), np.array(a[7]), a[1].clone(), np.array(k["far"])))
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
    _, expected_r, _, expected_on = run(w, T, log=tmp_path / "expected.jsonl", gamma=q.gamma)
    r = np.stack([x[1] for x in rec["add"]])
    on = np.stack([x[2] for x in rec["add"]])
    far = np.stack([x[7] for x in rec["add"]])
    np.testing.assert_allclose(r, expected_r[1:])
    np.testing.assert_array_equal(far, ~expected_on[:-1])
    assert on.all() and r[:, 0].sum() >= 5 + 7 and r[:, 2].sum() == 0 and not far[20:140, :2].any() and far[:, 2].all(), (r.sum(0), far.mean(0))
    paid = np.flatnonzero(r[:, 0] > 0)
    assert not far[paid, 0].any(), paid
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
    q = Task(1, w.read, tmp_path / "v.jsonl", arm=10, approach=near, approach_w=0.1, approach_cap=8, gamma=1.0)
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
            self.t, self.phi, self.near = 0, np.zeros(1), np.zeros(1)

        def frontier(self):
            return np.zeros(1, bool)

        def __call__(self, patches, frames, hud, d, live, reset=None):
            self.t += 1
            confirmed = [(0, 6, 7.0, True, False), (0, 2, 9.0, False, False)] if self.t == 9 else []
            return np.zeros(1), np.array([bool(confirmed)]), np.zeros((1, 16)), np.array([int(self.t >= 9)]), confirmed

    w = World(1, 13)
    env = FakeEnv(w, tmp_path, 13)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32)
    ppo = PPO(net, T=4, epochs=1, lag=1)
    q = Task(1, w.read, tmp_path / "visits.jsonl")
    chain, captured, kept = Confirm(), [], []
    update, keep = ppo._update, ppo.keep

    def spy_update(v, buf, h0, hp0, rows):
        captured.append(torch.stack([row[5] for row in buf]))
        return update(v, buf, h0, hp0, rows)

    def spy_keep(i, n, back=0, tier=1.0):
        kept.append((i, n, back, tier, ppo.history[1]["r"].item()))
        return keep(i, n, back, tier)

    ppo._update, ppo.keep = spy_update, spy_keep
    monkeypatch.setattr("couch.agent.play.roundtrip", lambda frames: frames)
    fly(env, tmp_path, 1, net, film=0, device="cpu", eyes=Eyes(), ppo=ppo, task=q, chain=chain, pipe=pipe)
    assert captured[0][:, 0].tolist() == [0, 7, 0, 0]
    assert kept == [(0, 600, 6, 7.0, 7)]
    assert ppo.sil[0]["r"].tolist() == [0, 7] and float(ppo.sil[0]["tier"]) == 7
    assert not any("late_missed" in row for row in (tmp_path / "log.jsonl").read_text().splitlines())


def test_coins_pay_once_per_episode(tmp_path):
    T, g = 160, 0.998
    w = World(1, T)
    w.course[:60, 0], w.course[80:150, 0] = True, True
    w.coins[20:60, 0], w.coins[30:60, 0], w.coins[40:60, 0] = 1, 2, 4
    w.coins[80:, 0] = 0
    w.coins[100:, 0], w.coins[110:, 0], w.coins[120:, 0] = 2, 4, 6
    w.done[155, 0] = True
    _, R, E, _ = run(w, T, log=tmp_path / "v.jsonl", gamma=g, entry=0.0)
    assert R[:60, 0].max() > 0.9 and R[60:115, 0].max() < 0.01 and R[115:125, 0].max() > 1.5 and R[155, 0] < -5.9
    assert abs(sum(g ** t * x for t, x in enumerate(R[:, 0]))) < 1e-4


def test_hud_migrate_keeps_two_digit_slots(tmp_path):
    from couch.agent.hud import Head, Reader, migrate, split

    torch.manual_seed(0)
    h = Head().eval()
    with torch.no_grad():
        h.where.normal_(0, 3)
    sd = h.state_dict()
    old = dict(sd, where=torch.cat([sd["where"][:5], sd["where"][6:]]))
    torch.save({"head": old}, tmp_path / "reader.pt")
    r = Reader(tmp_path / "reader.pt", "cpu")
    x = torch.randint(0, 256, (6, 240, 320, 3), dtype=torch.uint8)
    with torch.no_grad():
        f = r.head.trunk(x.permute(0, 3, 1, 2).float() / 255 - 0.5)
        want = torch.einsum("kp,ncp->nkc", torch.softmax(old["where"], -1), r.head.glyph(f).flatten(2)).argmax(-1)
        p = {k: v.argmax(-1) for k, v in split(r.logits(x.numpy())).items()}
    assert torch.equal(torch.cat([p["coins"], p["stars"][:, :2], p["lives"]], 1), want) and torch.equal(p["stars"][:, 2], p["stars"][:, 1])
    assert len(migrate(r.head.state_dict())["where"]) == 8


def test_relabel_reads_changes_and_refits(tmp_path):
    import io
    from concurrent.futures import Future

    from PIL import Image

    from couch.agent.hud import Head, Reader, Relabel

    class S2:
        def __init__(self):
            self.n = 0

        def ask(self, text, images, key=None):
            assert all(isinstance(x, np.ndarray) and x.ndim == 3 for x in images)
            self.n += 1
            f = Future()
            f.set_result([{"frame": j + 1, "black": False, "text_box": False, "scene": "course", "coins": 3, "stars": 12, "lives": 4, "health": 8, "hud": ["lives", "coins", "stars"]} for j in range(4)])
            return f

    jpg = lambda x: (lambda b: (Image.fromarray(x).save(b, "JPEG"), b.getvalue())[1])(io.BytesIO())
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) for _ in range(8)]
    js = [jpg(f) for f in frames]
    np.savez(tmp_path / "base.npz", src=np.array([f"e{k}:0" for k in range(8)]), jpg=np.frombuffer(b"".join(js), np.uint8), off=np.cumsum([0] + [len(b) for b in js]))
    (tmp_path / "base.json").write_text(json.dumps({f"e{k}:0": {"coins": 1, "stars": 0, "lives": 4, "hud": ["lives", "coins", "stars"]} for k in range(8)}))
    torch.save({"head": Head().state_dict()}, tmp_path / "r.pt")
    s2 = S2()
    r = Relabel(s2, [(tmp_path / "base.npz", tmp_path / "base.json")], tmp_path / "hud", every=0.0, need=8, rate=0.0, device="cpu", steps=5)
    r.current = Reader(tmp_path / "r.pt", "cpu")
    read = lambda c: {"coins": np.full(2, c), "stars": np.zeros(2, int), "lives": np.full(2, 4)}
    r.offer(np.stack(frames[:2]), read(0))
    assert not r.pool
    for c in range(1, 5):
        r.offer(np.stack(frames[:2]), read(c))
    assert s2.n == 2 and len(r.rows) == 4
    r.offer(np.stack(frames[:2]), read(5))
    assert len(r.rows) == 8 and r.rows[next(iter(r.rows))]["stars"] == 12 and r.fitting is not None
    r.fitting.join()
    fit = json.loads((tmp_path / "hud" / "fits.json").read_text())[0]
    assert fit["live"] == 8 and fit["base"] == 8 and (r.reader is not None) == fit["accepted"]
    back = Relabel(s2, [], tmp_path / "hud", device="cpu")
    assert len(back.rows) == 8 and len(back.jpgs) == 8


def test_fly_background_learner(tmp_path, monkeypatch):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO

    torch.manual_seed(0)
    T, n = 300, 3
    w = World(n, T)
    w.course[5:, :2] = True
    w.coins[:, 0] = np.arange(T) // 25
    env = FakeEnv(w, tmp_path, T)
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * 0.05, emb=16, hid=32)
    ppo = PPO(net, T=32, lag=1)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    acted = []
    sample = Policy.sample

    def spy(*a, **k):
        acted.append(threading.current_thread() is threading.main_thread())
        return sample(*a, **k)

    monkeypatch.setattr(Policy, "sample", staticmethod(spy))
    monkeypatch.setattr("couch.agent.play.roundtrip", lambda frames: frames)
    fly(env, tmp_path, 5, net, film=0, device="cpu", eyes=Eyes(), ppo=ppo, task=Task(n, w.read, tmp_path / "visits.jsonl", arm=10), background=True)
    rows = [json.loads(l) for l in open(tmp_path / "log.jsonl") if '"update"' in l]
    assert ppo.updates >= 3 and ppo.updates - 1 <= len(rows) <= ppo.updates and all(acted)
    assert any(not torch.equal(before[k], v) for k, v in net.state_dict().items())


def test_blue_coin_rise_reaches_the_chain_uncapped(tmp_path):
    T = 60
    w = World(1, T)
    w.course[:, 0] = True
    w.coins[20:, 0] = 5
    q, R, _, _ = run(w, T, log=tmp_path / "v.jsonl", cap=3, jump=4)
    hits = np.flatnonzero(R[:, 0] > 0)
    assert hits.tolist() == [10, 25] and R[25, 0] == 3
    w.t = 25
    q2 = Task(1, w.read, tmp_path / "v2.jsonl", arm=10, gamma=1.0, cap=3, jump=4)
    rises, picks, entries = [], [], []
    for t in range(T):
        w.t = t
        q2(None, w.frames(), None, w.done[t])
        rises.append(int(q2.hud["rise"][0]))
        picks.append(int(q2.hud["picks"][0]))
        entries.append(bool(q2.hud["entry"][0]))
    assert rises[25] == 5 and picks[25] == 3 and sum(rises) == 5 and sum(picks) == 3 and entries.index(True) == 9 and sum(entries) == 1


def test_referee_confirms_rises_reads_at_starts_and_visit_ends(tmp_path):
    from concurrent.futures import Future

    from couch.agent.hud import Referee

    class S2:
        def __init__(self):
            self.asked, self.pending = [], None

        def ask(self, text, images, key=None, effort=None):
            self.asked.append((text, images[0].shape))
            self.pending = Future()
            return self.pending

    def answer(f, stars, lives):
        f.set_result([{"frame": 1, "stars": stars, "lives": lives, "coins": 0, "hud": ["lives", "coins", "stars"]}])

    T = 100
    w = World(1, T)
    w.course[:70, 0] = True
    w.stars[:, 0] = 9
    w.stars[30:, 0] = 1
    w.lives[50:, 0] = 2
    s2 = S2()
    ref = Referee(s2, cool=5)
    q = Task(1, w.read, tmp_path / "v.jsonl", arm=10, gamma=1.0, referee=ref, death=0.0, entry=0.0)
    R, late, stars, asks = [], [], [], []
    for t in range(T):
        w.t = t
        if t in (3, 7):
            answer(s2.pending, 9, 4)
        if t in (45, 50):
            answer(s2.pending, 10, 4)
        if t == 62:
            answer(s2.pending, 10, 2)
        if t in (85, 90):
            answer(s2.pending, 11, 2)
        R.append(q(None, w.frames(), None, w.done[t])[0][0])
        late.append(int(q.hud["late"][0]))
        stars.append(int(q.hud["stars"][0]))
        asks.append(len(s2.asked))
    assert asks[0] == 1 and asks[4] == 1 and asks[5] == 2 and asks[38] == 2 and asks[39] == 3 and asks[45] == 4 and asks[59] == 5 and asks[79] == 5 and asks[80] == 6 and asks[85] == 7 and asks[-1] == 7
    assert "read the heads-up display" in s2.asked[0][0] and s2.asked[0][1][2] == 3
    assert stars[6] == -1 and stars[7] == 9 and stars[49] == 9 and stars[50] == 10 and stars[89] == 10 and stars[90] == 11 and q.conf[0] == 11
    assert np.flatnonzero(np.array(R) >= 50).tolist() == [50, 90] and late[50] == 11 and late[90] == 10 and sum(late) == 21
    assert q.val["lives"][0] == 2 and ref.stats() == {"referee_calls": 7, "referee_changed": 2, "referee_pending": 0}
    w.t = 85
    q3 = Task(1, w.read, tmp_path / "v3.jsonl", arm=10, gamma=1.0, referee=Referee(s2, cool=5))

    def read(value, lives=2):
        q3.ask_due[0] = True
        q3.clock[0] += 10
        q3(None, w.frames(), None, np.zeros(1, bool))
        answer(s2.pending, value, lives)
        q3(None, w.frames(), None, np.zeros(1, bool))

    read(11)
    assert q3.conf[0] == -1 and q3.pend[0][0] == 11 and q3.ask_due[0]
    read(11)
    assert q3.conf[0] == 11 and 0 not in q3.pend
    read(7)
    assert q3.conf[0] == 11 and q3.pend[0][0] == 7
    read(12)
    assert q3.conf[0] == 11 and q3.pend[0][0] == 12 and not q3.hud["star"][0]
    read(12)
    assert q3.conf[0] == 12 and q3.hud["star"][0] and 0 not in q3.pend
    q3.ask_due[0] = True
    n0 = len(s2.asked)
    for _ in range(30):
        q3(None, w.frames(), None, np.zeros(1, bool))
        if s2.pending is not None and not s2.pending.done():
            s2.pending.set_result(None)
    assert 4 <= len(s2.asked) - n0 <= 7
    assert q.hud["star_frame"] == {} and len(set(j[3] for j in [])) == 0
    w.t = 85
    q2 = Task(1, w.read, tmp_path / "v2.jsonl", arm=10, gamma=1.0, referee=Referee(s2, cool=5))
    q2(None, w.frames(), None, np.zeros(1, bool))
    answer(s2.pending, 11, 2)
    q2(None, w.frames(), None, np.zeros(1, bool))
    assert q2.conf[0] == -1 and q2.pend[0][0] == 11 and not q2.hud["star"][0] and q2.ask_due[0]
    q2(None, w.frames(), None, np.ones(1, bool))
    assert q2.conf[0] == -1 and q2.ask_due[0] and 0 not in q2.referee.jobs and 0 not in q2.pend


def test_referee_retries_a_change_rejected_or_unread(tmp_path):
    from concurrent.futures import Future

    from couch.agent.hud import Referee

    class S2:
        def __init__(self):
            self.asked, self.pending = [], None

        def ask(self, text, images, key=None, effort=None):
            self.asked.append(text)
            self.pending = Future()
            return self.pending

    T = 60
    w = World(1, T)
    w.course[:, 0] = True
    w.stars[:, 0] = 9
    w.stars[20:, 0] = 10
    s2 = S2()
    q = Task(1, w.read, tmp_path / "v.jsonl", arm=10, gamma=1.0, referee=Referee(s2, cool=100))
    for t in range(T):
        w.t = t
        if t == 2:
            s2.pending.set_result([{"frame": 1, "stars": None, "lives": 4, "coins": 0, "hud": ["lives", "coins"]}])
        q(None, w.frames(), None, w.done[t])
    assert len(s2.asked) == 1 and q.ask_due[0] and q.conf[0] == -1
    q.referee.cool = 1
    w.t = 59
    q(None, w.frames(), None, np.zeros(1, bool))
    assert len(s2.asked) == 2
