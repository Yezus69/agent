import collections

import numpy as np
import torch

from couch.agent import motor, play
from couch.agent.player import Player, program

BUTTONS = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"]
FACT = [25] + [2] * 8
EMPTY = np.zeros((0, 9), np.int64)


class Env:
    def __init__(self, run, n, stop, dark=()):
        self.run, self.n, self.stop, self.dark = run, n, stop, dark
        self.frame_hw, self.factors, self.buttons, self.sent = (240, 320), FACT, BUTTONS, []

    def send(self, pads):
        self.sent.append(np.array(pads).copy())
        if len(self.sent) >= self.stop:
            (self.run / "STOP").touch()

    def recv(self):
        t = len(self.sent) - 1
        return np.full((self.n, 240, 320, 3), 5 if any(a <= t < b for a, b in self.dark) else 128, np.uint8)

    def step(self, pads):
        self.send(pads)
        return self.recv()

    def dones(self):
        return np.zeros(self.n, bool)


class Eyes:
    def __init__(self, *a, **k):
        pass

    def __call__(self, frames):
        return None, None


class Tokens:
    ready = True

    def offer(self, patches):
        pass

    def encode(self, patches):
        return torch.zeros(2, 15, 20, 64, dtype=torch.int8)


class Foot:
    def __call__(self, tok3, img):
        return torch.tensor([[160.0, 120.0, 1.0, 1.0, 0.0]]).repeat(len(tok3), 1)


class Flow:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:-1])


class Dyn:
    factors = FACT
    h0 = torch.nn.Linear(1, 8)


class Thinker:
    instant = False

    def __init__(self, n, script, standing):
        self.n, self.script, self.st, self.t = n, script, standing, 0
        self.fut, self.asked, self.lat = [None] * n, np.full(n, -10 ** 9), 60
        self.last = [collections.deque([[0, "", "", "the post sinks", ""]]) for _ in range(n)]
        self.reports, self.attempts, self.ready = [[] for _ in range(n)], [], []

    def offer(self, jp):
        pass

    def drop(self, i):
        pass

    def __call__(self, t, ready):
        self.t = t
        self.ready.append(ready.copy())
        out = [None] * self.n
        for i, a in self.script.get(t, []):
            if a == "ask":
                self.asked[i] = t
            else:
                out[i] = a
        return out

    def report(self, i, what):
        self.reports[i].append((self.t, what))

    def attempt(self, phrase, kind, secs=0.0, env=0):
        self.attempts.append((env, phrase, kind))

    def same(self, a, b):
        return Player.same(self, a, b)


class Course(Thinker):
    def in_course(self, i):
        return self.t > 20


class Ground:
    def __init__(self, n, script):
        self.fut, self.asked, self.script, self.asks, self.t = [None] * n, np.full(n, -10 ** 9), script, [], -1

    def take(self, i):
        if i == 0:
            self.t += 1
        return self.script.pop((self.t, i), None)

    def ask(self, i, t, frame, intent=None, move=None, on=False):
        self.asks.append((t, i, intent, move, on))
        self.asked[i] = t

    def check(self, *a):
        pass

    def verdicts(self):
        return []

    def stats(self):
        return {}


class Ver:
    def __init__(self, verdict="achieved", delay=5):
        self.verdict, self.delay, self.claims, self.pending, self.t = verdict, delay, [], [], 0

    def feed(self, tick, jpgs):
        self.t = tick

    def claim(self, i, tick, kind, intent, expect, fid=None):
        cid = len(self.claims)
        self.claims.append((cid, i, tick, kind, intent, expect))
        self.pending.append((self.t + self.delay, cid, i, kind))
        return cid

    def results(self):
        out = [(cid, i, kind, self.verdict, "the post sank") for t, cid, i, kind in self.pending if t <= self.t]
        self.pending = [p for p in self.pending if p[0] > self.t]
        return out

    def cost(self):
        return {"claims": len(self.claims)}


def go(x, intents, then=EMPTY, use=()):
    return ("goal", x, 120, list(use), then, False, intents)


HOLDS = []


def setup(monkeypatch, tmp_path):
    calls = []
    HOLDS.clear()

    class Spy:
        def __init__(self, n, chunks, samples=256, support=0.0, eps=0.0, seed=0, keep=0.0):
            self.best, self.forced = [None] * n, []

        def __call__(self, dyn, idx, tok3, prev, foot3, goals, psi=None, frame=None, tokg=None, footg=None, allow=None, haz=None, hold=None, risk=None):
            calls.append((list(idx), np.array(allow).copy()))
            HOLDS.append((list(idx), np.array(hold).copy(), goals.clone()))
            out = np.zeros((len(idx), 9), np.int64)
            out[:, 0] = 13
            return out
    monkeypatch.setattr(motor, "Planner", Spy)
    monkeypatch.setattr(play, "Eyes", Eyes)
    return calls


def run(tmp_path, thinker, ground, ver=None, stop=120, dark=(), ask_floor=0.0, **kw):
    env = Env(tmp_path, 2, stop, dark)
    out = play.drive(env, tmp_path, 5, Tokens(), Foot(), Flow(), Dyn(), thinker, ground=ground, fast=2, device="cpu", film=0, verifier=ver, ask_floor=ask_floor, **kw)
    return env, out


def test_a_fade_in_a_course_claims_a_star(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    script = {0: [(0, "ask")], 3: [(0, go(190, ["the open grass", "the post top"]))]}
    th, ver = Course(2, script, []), Ver()
    run(tmp_path, th, Ground(2, {}), ver, stop=70, dark=((10, 18), (40, 48)))
    stars = [c for c in ver.claims if c[3] == "star"]
    assert [(c[1], c[2]) for c in stars] == [(0, 39), (1, 39)]
    assert any("a star was collected" in w for _, w in th.reports[0])


def test_the_ask_floor_holds_back_asks_while_the_queue_has_work(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    found = {(8, 0): {"t": 7, "intent": "the post top", "hazards": [], "visible": True, "side": "none", "done": False, "jump": False, "ready": False, "target": (250.0, 120.0)}}
    ready = []
    for floor in (0.0, 3.0):
        th = Thinker(2, {0: [(0, "ask")], 3: [(0, go(300, ["the post top"]))], 5: [(0, "ask")]}, [])
        env, out = run(tmp_path / str(floor), th, Ground(2, dict(found)), None, stop=40, ask_floor=floor)
        ready.append([r[0] for r in th.ready])
    assert any(ready[0][9:35]) and not any(ready[1][6:35]) and any(ready[1][36:])
    assert out["floored"] == 1


POST = program([{"buttons": [], "ticks": 3}, {"buttons": ["A"], "ticks": 3}, {"buttons": [], "ticks": 1}, {"buttons": ["Z"], "ticks": 3}, {"buttons": [], "ticks": 12}], BUTTONS, FACT)
POST = np.concatenate([np.concatenate([POST, POST[-1:]], 0)] * 3, 0)
RESTART = program([{"buttons": ["START"], "ticks": 2}, {"buttons": [], "ticks": 5}, {"buttons": ["A"], "ticks": 2}, {"buttons": [], "ticks": 3}], BUTTONS, FACT)


def events(path):
    import json
    f = path / "experiments.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
