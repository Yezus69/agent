import json

import numpy as np
import torch

from couch.agent import plan as planmod
from couch.agent.explore import NEUTRAL, SXY

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")


class World:
    def __init__(self, n, T):
        self.t, self.n = 0, n
        self.post = np.zeros((T, n, 3), np.float32)
        self.star = np.zeros((T, n, 3), np.float32)
        self.feet = np.tile(np.array([160.0, 156.0], np.float32), (T, n, 1))
        self.done = np.zeros((T, n), bool)
        self.on = np.ones((T, n), bool)

    def frames(self):
        return np.full((self.n, 240, 320, 3), 90, np.uint8)


class FakeSpot:
    def __init__(self, path, device="cuda"):
        self.path, self.thr, self.w = path, 0.5, None

    def __call__(self, patches):
        arr = self.w.post if "post" in self.path else self.w.star if "star" in self.path else None
        t = self.w.t
        if arr is None:
            p = torch.ones(self.w.n)
            return p, torch.as_tensor(self.w.feet[t]), torch.full((self.w.n,), 20.0)
        return torch.as_tensor(arr[t, :, 0]), torch.as_tensor(arr[t, :, 1:]), torch.full((self.w.n,), 40.0)


def spec():
    return {"avatar": "mario.pt", "objects": {"post": {"detector": "post.pt", "thr": 0.5}, "star": {"detector": "star.pt", "thr": 0.5}},
            "verbs": {"ground_pound": ["A", "A", "", "Z", "Z", "Z"], "jump": ["A", "A", "", "", ""]},
            "steps": [{"goto": "post"}, {"do": "ground_pound", "near": "post", "repeat": 2, "advance": 0, "check": ["on the post", "sunk"]}, {"goto": "star", "ground": False, "verb_near": "jump"}]}


def make(w, tmp_path, answers, monkeypatch, sp=None):
    monkeypatch.setattr(planmod, "Spot", FakeSpot)
    calls = []

    def ask(image, prompt, tag="", timeout=3):
        calls.append(prompt)
        return answers.pop(0) if answers else None

    p = planmod.Plan(w.n, sp or spec(), BUTTONS, tmp_path / "plan.jsonl", seed=0, device="cpu", ask=ask, after=2, hold=1, radius=(30.0, 30.0), far=(10.0, 10.0))
    for d in list(p.det.values()) + [(p.feet, 0)]:
        d[0].w = w
    return p, calls


def run(p, w, T):
    out, drive, pays = [], [], []
    for t in range(T):
        w.t = t
        act = torch.cat([torch.full((w.n, 1), 7), torch.zeros(w.n, 5, dtype=torch.long)], 1)
        a, dr = p(act, w.frames(), None, w.done[t], w.on[t])
        out.append(a.numpy().copy())
        drive.append(dr.copy())
        pays.append(p.pay.copy())
        import time

        time.sleep(0.01)
    return np.stack(out), np.stack(drive), np.stack(pays)


def test_plan_steps(tmp_path, monkeypatch):
    T, n = 80, 2
    w = World(n, T)
    w.post[:10, 0] = [1.0, 260.0, 120.0]
    w.post[10:, 0] = [1.0, 165.0, 150.0]
    w.post[:, 1] = [0.0, 0.0, 0.0]
    w.star[35:, 0] = [1.0, 170.0, 60.0]
    p, calls = make(w, tmp_path, [[True, False], [True, True]], monkeypatch)
    out, drive, pays = run(p, w, T)
    assert drive[1:, 0].all() and not drive[0, 0] and not drive[:, 1].any()
    assert (out[:, 1] == np.array([7, 0, 0, 0, 0, 0])).all()
    right = SXY[out[1, 0, 0]]
    assert right[0] > 0.5 and out[1, 0, 1:].sum() == 0
    assert p.step[0] >= 1 and (out[10, 0, 1:] == 0).all()
    verbs = np.flatnonzero((out[:, 0, 1] == 1) | (out[:, 0, 3] == 1))
    assert len(verbs) >= 5, verbs
    first = verbs[0]
    assert out[first:first + 6, 0, 1].tolist() == [1, 1, 0, 0, 0, 0] and out[first:first + 6, 0, 3].tolist() == [0, 0, 0, 1, 1, 1]
    assert (out[first:first + 6, 0, 0] == NEUTRAL).all()
    assert len(calls) == 2 and "on the post" in calls[0]
    assert p.step[0] == 2 and len(p.confirmed) == 2 and p.confirmed[0][0] == 0
    assert pays[:, 0].sum() >= 10 + 20 + 0.5 * 5, pays[:, 0].sum()
    rows = [json.loads(x) for x in (tmp_path / "plan.jsonl").read_text().splitlines()]
    assert [r["answer"] for r in rows] == [[True, False], [True, True]]
    s = p.stats()
    assert s["checks"] == 2 and s["confirmed"] == 2 and s["advanced"] == 2 and s["steps"][2] == 1


class FakeProbe:
    def __init__(self, path, device="cuda"):
        self.g, self.w = None, None

    def prob(self, patches):
        m = self.w.chomp[self.w.t]
        return (torch.arange(300)[None] < torch.as_tensor(m)[:, None]).float().view(self.w.n, 15, 20)


def test_plan_wait_and_shaping(tmp_path, monkeypatch):
    T, n = 60, 1
    w = World(n, T)
    w.chomp = np.zeros((T, n))
    w.chomp[:, 0] = 6.0
    w.chomp[30:, 0] = 4.0
    w.post[:, 0] = [1.0, 165.0, 150.0]
    monkeypatch.setattr(planmod, "Avatar", FakeProbe)
    sp = spec()
    sp["context"] = {"chomp": {"probe": "chomp.pt", "least": 3.0, "window": 50, "sightings": 3}}
    sp["steps"] = [{"goto": "post", "context": "chomp", "far": [10, 10]}, {"wait": "chomp", "timeout": 100}, {"do": "ground_pound", "near": "post", "context": "chomp", "far": [10, 10], "check": ["on"]}]
    p, calls = make(w, tmp_path, [[True]], monkeypatch, sp)
    for d in p.ctx.values():
        d[0].w = w
    out, drive, pays = run(p, w, T)
    assert p.step[0] >= 2, p.step
    wait_ticks = np.flatnonzero((out[:, 0, 0] == NEUTRAL) & (out[:, 0, 1:].sum(1) == 0))
    assert len(wait_ticks) >= 20 and wait_ticks[0] < 10
    first_a = np.flatnonzero(out[:, 0, 1] == 1)[0]
    assert first_a > 31, first_a
    assert pays[:5, 0].sum() >= 2 * (1.0 + 2.0) - 1e-6 and pays[5:30, 0].sum() == 0


def test_plan_reset_and_star(tmp_path, monkeypatch):
    T, n = 40, 1
    w = World(n, T)
    w.post[:, 0] = [1.0, 165.0, 150.0]
    w.on[20:25, 0] = False
    p, calls = make(w, tmp_path, [[True, True]] * 4, monkeypatch)
    out, drive, pays = run(p, w, T)
    assert not drive[20:25, 0].any() and p.step[0] == 2
    w = World(n, T)
    w.star[:, 0] = [1.0, 170.0, 60.0]
    p, calls = make(w, tmp_path, [], monkeypatch)
    p.step[0] = 2
    out, drive, pays = run(p, w, T)
    assert drive[1:, 0].all() and (out[:, 0, 1] == 1).sum() >= 4 and not calls
