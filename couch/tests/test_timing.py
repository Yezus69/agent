import json

import numpy as np
import torch

from couch.agent.motor import H, Chunks, Planner
from couch.agent.scorer import DELAYS, TROW, WAIT, ROW, Scorer, delayed, grid

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
FACTORS = [25] + [2] * len(BUTTONS)


class Walk:
    def rollout(self, tok3, prev, foot3, futs, support=False):
        mv = (futs[..., 0] != 12).float().cumsum(-1) * 4
        out = foot3[:, -1, None, None, :2].expand(*futs.shape[:3], 2).clone()
        out[..., 1] -= mv
        return out


class Dyn:
    def out(self, h):
        return torch.stack([torch.zeros_like(h[..., 1]), -h[..., 1], torch.ones_like(h[..., 1])], -1)


class Opp:
    hb, p_dh, p_md, t_ms, events, hzevents = 2, 1.0, None, None, [1, 1, 0, 0], None

    def __init__(self, phase=5, period=60, out=20):
        self.phase, self.period, self.outt, self.now, self.dyn = phase, period, out, 0, Dyn()
        self.start_pad = torch.tensor([12] + [0] * len(BUTTONS))

    def embed(self, tok3, prev, foot3, ent=None):
        e = torch.zeros(len(tok3), 3)
        e[:, 0] = self.phase + self.now
        return e

    def track(self, e, pad, b=None):
        return torch.zeros(*e.shape[:2], self.hb)

    def start(self, e, b):
        return e

    def roll(self, s0, fut):
        mv = (fut[..., 0] != 12).float()
        t = s0[:, None, 0] + torch.arange(1, fut.shape[1] + 1)[None].float()
        return torch.stack([t, s0[:, None, 1] + 4 * mv.cumsum(1), mv], -1)

    def ev(self, h):
        bad = ((h[..., 0] % self.period) < self.outt) & (h[..., 2] > 0)
        z = torch.zeros_like(h[..., 0])
        return torch.stack([z + 10, z, z, z - 10, torch.where(bad, z + 10, z - 10)], -1)

    def value(self, s, b):
        return torch.zeros(len(s), 4)

    def horizon(self, s, b):
        return torch.zeros(len(s), 3)

    def predict(self, tok3, prev, foot3, futs, b=None, goal=None, ent=None):
        B, S = futs.shape[:2]
        s0 = self.start(self.embed(tok3, prev, foot3), b)[:, None].expand(-1, S, -1).reshape(B * S, -1)
        h = self.roll(s0, futs.flatten(0, 1))
        ev = torch.sigmoid(self.ev(h)).view(B, S, -1, 5)
        return {"u": torch.zeros(B, S, 4), "hz": torch.zeros(B, S, 3), "hit": ev[..., 4], "fade": ev[..., 3]}


def body(n, goal):
    foot = torch.zeros(n, 3, 5)
    foot[..., 0], foot[..., 1], foot[..., 2], foot[..., 3] = 160.0, 120.0, 1.0, 1.0
    return foot, torch.tensor(goal, dtype=torch.float32).expand(n, 2).clone()


def zeros(n):
    return torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8), torch.zeros(n, 2, len(FACTORS), dtype=torch.long)


def make(tmp_path, phase, timing, n=2):
    m = Opp(phase)
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=3, xp=0.0, arms=("V", "C"), model=m, ctx=5, ret=60.0, timing=timing)
    plan = Planner(n, Chunks(n, FACTORS, 3), 64)
    plan.score = sc
    return m, sc, plan


def run(tmp_path, phase, timing, ticks=40, n=2):
    m, sc, plan = make(tmp_path, phase, timing, n)
    foot, goals = body(n, [160.0, 20.0])
    allow, pads = np.ones((n, len(BUTTONS)), bool), []
    for t in range(ticks):
        m.now = t
        tok, prev = zeros(n)
        new = plan(Walk(), [0, 1], tok, prev, foot, goals, allow=allow)
        sc.step(t, tok, prev, foot, new, np.zeros(n, bool), np.zeros(n, bool))
        pads.append(new)
    return sc, np.stack(pads), np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)


def test_grid_crosses_every_candidate_with_every_delay_and_the_held_remainder():
    dl, ci = grid(3)
    assert dl.shape == (1, 3 * len(DELAYS)) and sorted(set(zip(dl[0].tolist(), ci[0].tolist()))) == sorted((d, c) for d in DELAYS for c in range(3))
    dl, ci = grid(3, np.array([7, 0]))
    assert dl.shape == (2, 3 * len(DELAYS) + 1) and dl[:, -1].tolist() == [7, 0] and ci[:, -1].tolist() == [2, 2]


def test_delayed_rollout_prices_the_chunk_after_a_neutral_prefix():
    m = Opp(5)
    s0, b = m.embed(torch.zeros(1), None, None), torch.zeros(1, 2)
    go = torch.zeros(1, 2, H, len(FACTORS), dtype=torch.long)
    go[..., 0] = 12
    go[0, 1, :, 0] = 2
    dl = torch.tensor([[0, 0, 20, 10]])
    c = delayed(m, s0, b, go[:, [0, 1, 1, 1]], dl, torch.tensor([[160.0, 120.0]]), torch.tensor([[160.0, 20.0]]), np.array([[1800.0, 1800.0, 0, 0]], np.float32), (4, 9, 19), 3.0)
    assert c.shape == (1, 4)
    assert abs(float(c[0, 0]) - (115 + 100)) < 0.5
    assert float(c[0, 1]) > 1800 and float(c[0, 3]) > 1800
    assert abs(float(c[0, 2]) - (20 + 3 * 40 + 20)) < 0.5
    h = m.roll(s0, torch.cat([m.start_pad.expand(1, 20, -1), go[:, 1]], 1))
    assert torch.equal(h[:, -1], m.roll(m.roll(s0, m.start_pad.expand(1, 20, -1))[:, -1], go[:, 1])[:, -1])


def test_body_waits_out_the_danger_then_goes_and_the_hold_is_logged(tmp_path):
    sc, pads, rows = run(tmp_path, 5, ("V",))
    w = (rows["flag"][:, 0] & WAIT) > 0
    assert w[:5].all() and not (rows["flag"][:, 1] & WAIT).any()
    assert (pads[w.nonzero()[0], 0] == [12] + [0] * len(BUTTONS)).all()
    go = int(np.flatnonzero(~w)[0])
    assert 14 <= go <= 21 and (pads[go:go + 10, 0, 0] != 12).all()
    assert sc.stats["timing_holds"] >= 1 and sc.stats["timing_go"] >= 1 and sc.stats["timing_wait_ticks"] == int(w.sum())
    t = np.fromfile(tmp_path / "timing.bin", TROW)
    assert len(t) == 40 and (t["i"] == 0).all() and t["d"][0] > 0 and ((t["hold"] & 1) > 0).tolist() == w.tolist()
    j = [json.loads(line) for line in open(tmp_path / "experiments.jsonl") if '"wait"' in line]
    assert j and j[0]["kind"] == "delay" and j[0]["what"] == "wait" and j[0]["env"] == 0 and j[0]["d"] in DELAYS and j[0]["gain"] > 0


def test_safe_phase_goes_now_and_timing_off_is_the_plain_priced_arm(tmp_path):
    for k in "abc":
        (tmp_path / k).mkdir()
    sc, pads, rows = run(tmp_path / "a", 25, ("V",), ticks=10)
    assert not (rows["flag"] & WAIT).any() and sc.stats["timing_holds"] == 0 and (pads[:, 0, 0] != 12).all()
    _, p_on, r_on = run(tmp_path / "b", 25, ("V",), ticks=10)
    off, p_off, r_off = run(tmp_path / "c", 25, (), ticks=10)
    assert np.array_equal(p_on, p_off) and np.array_equal(r_on, r_off) and "timing_plans" not in off.stats and not (tmp_path / "c/timing.bin").exists()


def test_off_arm_walks_into_the_danger(tmp_path):
    sc, pads, rows = run(tmp_path, 5, (), ticks=10)
    assert not (rows["flag"] & WAIT).any()


def test_hold_breaks_when_something_else_drives_the_body(tmp_path):
    n = 2
    m, sc, plan = make(tmp_path, 5, ("V",), n)
    foot, goals = body(n, [160.0, 20.0])
    tok, prev = zeros(n)
    new = plan(Walk(), [0, 1], tok, prev, foot, goals, allow=np.ones((n, len(BUTTONS)), bool))
    assert sc.hc[0] is not None and sc.tw[0] > 0 and new[0, 0] == 12
    new[0, 0] = 3
    sc.step(0, tok, prev, foot, new, np.zeros(n, bool), np.zeros(n, bool))
    assert sc.hc[0] is None and sc.hd[0] == 0 and sc.stats["timing_broken"] == 1
