import json

import numpy as np
import torch

from couch.agent.motor import H, Chunks, Planner
from couch.agent.scorer import EK, WAIT, ROW, Scorer, delayed, paths, scene, touch
from couch.tests.test_timing import BUTTONS, FACTORS, Opp, Walk, body, zeros


class Blind(Opp):
    def __init__(self, air=False):
        super().__init__(25)
        self.air = air

    def ev(self, h):
        z = torch.zeros_like(h[..., 0])
        return torch.stack([z if self.air else z + 10, z + 10 if self.air else z, z, z - 10, z - 10], -1)

    def predict(self, tok3, prev, foot3, futs, b=None, goal=None, ent=None):
        B, S = futs.shape[:2]
        out = super().predict(tok3, prev, foot3, futs, b, goal)
        h = self.roll(self.embed(tok3, prev, foot3)[:, None].expand(-1, S, -1).reshape(B * S, -1), futs.flatten(0, 1))
        return out | {"pix": foot3[:, -1, None, None, :2] + self.dyn.out(h)[..., :2].view(B, S, -1, 2)}


def ent(n, x0, t=0, vx=3.0):
    e = np.zeros((n, 8, 11), np.float32)
    e[:, 0] = [1, 1, 160, 108, 16, 24, 0, 0, 50, 1, 1]
    e[:, 1] = [2, 2, x0 + vx * t, 50, 30, 30, vx, 0, 50, 1, 1]
    return e


def loop(tmp_path, ents, timing=("V",), ticks=40, n=2, x0=120.0):
    m = Blind()
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=3, xp=0.0, arms=("V", "C"), model=m, ctx=5, ret=60.0, timing=timing, ents=ents)
    plan = Planner(n, Chunks(n, FACTORS, 3), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 20.0])
    allow, pads = np.ones((n, len(BUTTONS)), bool), []
    for t in range(ticks):
        m.now = t
        sc.see(ent(n, x0, t))
        tok, prev = zeros(n)
        new = plan(Walk(), [0, 1], tok, prev, foot, goals, allow=allow)
        sc.step(t, tok, prev, foot, new, np.zeros(n, bool), np.zeros(n, bool))
        pads.append(new)
    return sc, np.stack(pads), np.fromfile(tmp_path / "plan.bin", ROW).reshape(-1, n)


def test_paths_are_constant_velocity_without_a_model_head_and_follow_the_head_when_present():
    e = torch.from_numpy(ent(1, 100.0))
    p = paths(None, None, None, e, 60)
    assert p.shape == (1, 60, 8, 2) and torch.allclose(p[0, :, 1, 0], 100 + 3 * torch.arange(1, 61).float()) and torch.allclose(p[0, :, 1, 1], torch.full((60,), 50.0))

    class Head:
        def ent_ahead(self, s0, b, ent):
            k = torch.tensor(EK, dtype=torch.float32)
            return ent[:, None, :, 2:4] + torch.stack([torch.zeros(5), 10 * k], -1)[None, :, None]

    q = paths(Head(), None, None, e, 60)
    assert torch.allclose(q[0, 4, 1], torch.tensor([100.0, 100.0])) and torch.allclose(q[0, 14, 1], torch.tensor([100.0, 200.0])) and torch.allclose(q[0, 59, 1], torch.tensor([100.0, 650.0]))


def test_touch_is_box_overlap_of_avatar_and_enemy_and_ignores_the_target_and_non_enemies():
    e = torch.from_numpy(ent(1, 160.0, vx=0.0))
    s = scene(None, None, None, e, [0], [False], 3)
    assert s["asz"].tolist() == [[16.0, 24.0]] and s["live"][0, 1] == 1 and s["live"][0, 0] == 0
    on = touch(torch.tensor([[[160.0, 70.0]]]), s["E"][:, :1], s)
    off = touch(torch.tensor([[[160.0, 120.0]]]), s["E"][:, :1], s)
    assert float(on) > 0.9 and float(off) < 0.05
    t = scene(None, None, None, e, [2], [False], 3)
    assert float(touch(torch.tensor([[[160.0, 70.0]]]), t["E"][:, :1], t)) == 0 and int(t["tgt"][0]) == 1


def test_delayed_prices_predicted_contact_and_waiting_lets_the_enemy_pass():
    m = Blind()
    s0, b = m.embed(torch.zeros(1), None, None), torch.zeros(1, 2)
    go = torch.zeros(1, 2, H, len(FACTORS), dtype=torch.long)
    go[..., 0] = 12
    go[0, 1, :, 0] = 2
    dl = torch.tensor([[0, 10, 20, 30]])
    P = np.array([[1800.0, 1800.0, 0, 0]], np.float32)
    s = scene(m, s0, b, torch.from_numpy(ent(1, 120.0)), [0], [False], 70)
    args = (m, s0, b, go[:, [1, 1, 1, 1]], dl, torch.tensor([[160.0, 120.0]]), torch.tensor([[160.0, 20.0]]), P, (4, 9, 19), 3.0)
    blind, seen = delayed(*args), delayed(*args, ent=s)
    assert float(seen[0, 0] - blind[0, 0]) > 1500 and float(blind[0, 0]) < 200
    assert float(seen[0, 1]) > 1000 and float(seen[0, 2]) < 400 and float(seen[0, 3]) < 400 and int(seen.argmin()) in (2, 3)
    assert int(blind.argmin()) == 0


def test_body_waits_for_the_tracked_enemy_to_pass_only_with_entity_pricing(tmp_path):
    for k in "ab":
        (tmp_path / k).mkdir()
    sc, pads, rows = loop(tmp_path / "a", True)
    w = (rows["flag"][:, 0] & WAIT) > 0
    assert w[:5].all() and sc.stats["timing_holds"] >= 1
    go = int(np.flatnonzero(~w)[0])
    assert 14 <= go <= 31 and (pads[go:go + 10, 0, 0] != 12).all()
    up = 120 - 4 * np.cumsum(pads[:, 0, 0] != 12)
    xe = 120 + 3 * np.arange(len(pads))
    assert not ((np.abs(xe - 160) < 23) & (np.abs(up - 12 - 50) < 27)).any()
    off, pads0, rows0 = loop(tmp_path / "b", False)
    assert not (rows0["flag"] & WAIT).any() and (pads0[:5, 0, 0] != 12).all()
    up0 = 120 - 4 * np.cumsum(pads0[:, 0, 0] != 12)
    assert ((np.abs(xe - 160) < 23) & (np.abs(up0 - 12 - 50) < 27)).any()


def test_plain_priced_arm_also_prices_contact(tmp_path):
    sc, pads, rows = loop(tmp_path, True, timing=(), x0=150.0, ticks=6)
    assert sc.stats["risk_plans"] > 0 and not (rows["flag"] & WAIT).any()


def strike(tmp_path, feet, wp, ticks=3):
    n = 2
    m = Blind(air=True)
    sc = Scorer(n, FACTORS, BUTTONS, ("A", "B", "Z"), tmp_path, seed=3, xp=0.0, arms=("V", "C"), model=m, ctx=5, ret=60.0, strike=True)
    plan = Planner(n, Chunks(n, FACTORS, 3), 64)
    plan.score = sc
    foot, goals = body(n, [160.0, 40.0])
    foot[..., 0], foot[..., 1] = feet
    e = np.zeros((n, 8, 11), np.float32)
    e[:, 0] = [1, 1, feet[0], feet[1] - 12, 16, 24, 0, 0, 50, 1, 1]
    e[:, 1] = [5, 3, 160, 60, 40, 40, 0, 0, 50, 1, 1]
    allow, pads, (tok, prev) = np.ones((n, len(BUTTONS)), bool), [], zeros(n)
    sc.step(-1, tok, prev, foot, np.tile([12] + [0] * 8, (n, 1)), np.zeros(n, bool), np.zeros(n, bool), [wp, wp])
    for t in range(ticks):
        sc.see(e)
        new = plan(Walk(), [0, 1], tok, prev, foot, goals, allow=allow)
        sc.step(t, tok, prev, foot, new, np.zeros(n, bool), np.zeros(n, bool), [wp, wp])
        pads.append(new)
    return sc, np.stack(pads)


WP = {"id": "base", "entity": 5, "on": "top", "program": [{"stick": "up", "buttons": ["A"], "ticks": 2}, {"stick": "none", "buttons": ["Z"], "ticks": 2}, {"stick": "none", "buttons": [], "ticks": 9}]}


def test_strike_presses_the_waypoints_own_button_when_the_predicted_feet_are_over_the_target(tmp_path):
    sc, pads = strike(tmp_path, (160.0, 45.0), WP)
    z = 1 + BUTTONS.index("Z")
    assert sc.sk[0] == [z] and pads[0, 0, z] == 1 and pads[0, 0, 0] == 12 and pads[0, 1, z] == 1
    assert pads[1, 0, z] == 1 and sc.stats["strikes"] == 2
    j = [json.loads(line) for line in open(tmp_path / "experiments.jsonl") if '"strike"' in line]
    assert len(j) == 2 and j[0]["entity"] == 5 and j[0]["wp"] == "base"


def test_no_strike_beside_the_target_or_without_on_top(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    sc, pads = strike(tmp_path / "a", (100.0, 45.0), WP)
    assert sc.stats["strikes"] == 0 and sc.stats["strike_checks"] > 0
    sc, pads = strike(tmp_path / "b", (160.0, 45.0), WP | {"on": "side"})
    assert sc.stats["strikes"] == 0 and sc.stats["strike_checks"] == 0


def test_strike_keys_come_from_the_thinker():
    sc = Scorer.__new__(Scorer)
    sc.buttons = list(BUTTONS)
    assert sc.keys(WP) == [3] and sc.keys(WP | {"strike": ["B"]}) == [2] and sc.keys({"id": "p"}) is None and sc.keys(None) is None
