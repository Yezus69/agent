import collections
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from couch.agent.chain import CHAIN, PLAYER, PROPOSER, ChainPointer, curve, remaining, timings

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
FACTORS = [25] + [2] * len(BUTTONS)
STEP = [{"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 2}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 3}]


def chain(tmp, timeout=60.0, program0=True, restart=None):
    wps = [{"id": "w0", "phrase": "the near end of the wooden bridge", "variants": ["the first planks of the bridge", "the bridge deck"], "expect": "on the bridge", "program": STEP if program0 else None, "cycles": 2, "timeout_s": timeout},
           {"id": "w1", "phrase": "the far end of the bridge", "variants": ["the landing beyond the bridge"], "expect": "across", "program": None, "cycles": 1, "timeout_s": timeout},
           {"id": "w2", "phrase": "the top of the anchor post", "variants": [], "expect": "post sinks", "program": STEP, "cycles": 3, "timeout_s": timeout}]
    p = tmp / "chain.json"
    p.write_text(json.dumps({"objective": "test star", "waypoints": wps, "written": "now", "source": "thinker"} | ({"restart": restart} if restart else {})))
    return p


JPG = {v: cv2.imencode(".jpg", np.full((240, 320, 3), v, np.uint8))[1].tobytes() for v in (0, 120, 246, 255)}
G = torch.Generator().manual_seed(0)
VIEW = {k: torch.randint(-127, 128, (15, 20, 64), generator=G, dtype=torch.int8) for k in ("menu", "spawn", "lobby", "course", "cave")}


def entry(lead=12):
    return [("walk", 120)] * lead + [("white", 255)] * 6 + [("menu", 246)] * 20 + [("white", 255)] * 6 + [("spawn", 120)] * 40


def death():
    return [("black", 0)] * 6 + [("walk", 120)] * 40


class Sim:
    def __init__(self, n):
        self.n, self.script, self.tok3 = n, [[] for _ in range(n)], None
        self.foot3 = torch.zeros(n, 3, 5)
        self.foot3[..., 0], self.foot3[..., 1], self.foot3[..., 3] = 160.0, 200.0, 1.0

    def push(self, i, rows):
        self.script[i] += rows

    def frame(self):
        jp, tok = [], []
        for i in range(self.n):
            kind, lum = self.script[i].pop(0) if self.script[i] else ("walk", 120)
            jp.append(JPG[lum])
            tok.append(VIEW[kind] if kind in VIEW else torch.full((15, 20, 64), 0, dtype=torch.int8) if kind in ("white", "black") else torch.randint(-127, 128, (15, 20, 64), generator=G, dtype=torch.int8))
        tok = torch.stack(tok)
        self.tok3 = tok[:, None].repeat(1, 3, 1, 1, 1) if self.tok3 is None else torch.cat([self.tok3[:, 1:], tok[:, None]], 1)
        return jp


class FakeProposer:
    def __init__(self, n):
        self.n, self.answers, self.calls, self.drops, self.tok3 = n, [], [], [], None

    def drop(self, i):
        self.drops.append(i)

    def __call__(self, t, idle, free=None):
        self.calls.append(np.flatnonzero(free).tolist())
        return [("goal", 10.0, 20.0, "walk", -1) if free[i] else None for i in range(self.n)]


class FakeNet(nn.Module):
    def __init__(self, cell=5 * 20 + 3, done=-10.0, jump=-10.0, vis=0.0):
        super().__init__()
        self.cell, self.done, self.jump, self.vis = cell, done, jump, vis

    def forward(self, tok3, foot3, e):
        b = len(tok3)
        c = torch.full((b, 300), -20.0)
        c[:, self.cell] = 20.0
        return c, torch.full((b,), self.done), torch.full((b,), self.jump), torch.full((b,), self.vis), torch.zeros(b, 5)


class FakeWords:
    def embed(self, texts):
        return torch.zeros(len(texts), 256)


class FakePlayer:
    def __init__(self, n):
        self.n, self.fut, self.asked, self.lat, self.answers = n, [None] * n, np.full(n, -10 ** 9), 70, []
        self.last = [collections.deque(maxlen=3) for _ in range(n)]
        self.drops, self.free, self.events, self.reports, self.tok3, self.foot3 = [], [], [], [], None, None

    def offer(self, jpgs):
        pass

    def drop(self, i):
        self.drops.append(i)

    def report(self, i, what):
        self.reports.append((i, what))

    def attempt(self, phrase, kind, secs=0.0, env=0):
        self.events.append((env, phrase, kind))

    def stats(self):
        return {"play_calls": 0}

    def __call__(self, t, idle, free=None):
        self.free.append(np.flatnonzero(free).tolist())
        return [("goal", 1, 2, [], None, False, ["thinker intent"]) if free[i] and t % 7 == 0 else None for i in range(self.n)]


def make(tmp, n=2, mode="qwen", net=None, player=None, **kw):
    return ChainPointer(chain(tmp, **kw), n, FakeProposer(n), (240, 320), words=FakeWords(), seed=3, log=tmp, mode=mode, student=net, player=player, buttons=BUTTONS, factors=FACTORS)


def tick(ptr, sim, t):
    ptr.offer(sim.frame())
    ptr.tok3, ptr.foot3 = sim.tok3, sim.foot3
    return ptr(t, np.ones(sim.n, bool))


def run(ptr, sim, t0, t1, hook=None):
    outs = []
    for t in range(t0, t1):
        out = tick(ptr, sim, t)
        outs.append(out)
        if hook is not None:
            hook(t, out)
    return outs


def log(tmp):
    return [json.loads(l) for l in open(tmp / "chain.jsonl")]


def test_castle_to_course_and_reset(tmp_path):
    ptr, sim = make(tmp_path), Sim(2)
    sim.push(0, entry())
    sim.push(1, entry(30))
    outs = run(ptr, sim, 0, 140)
    assert ptr.inside.tolist() == [True, True] and ptr.k.tolist() == [0, 0]
    assert len(ptr.refs) == 1 and (tmp_path / "spawn.npz").exists()
    assert all(c == [0, 1] for c in ptr.proposer.calls[:10])
    assert outs[-1][0] is None or outs[-1][0][0] in ("goal", "program")
    ptr.attempt(ptr.waypoint(0)["phrase"], "reached", 2.0, env=0)
    assert ptr.k[0] == 1
    sim.push(0, death())
    run(ptr, sim, 140, 190)
    assert not ptr.inside[0] and ptr.k[0] == -1 and ptr.owner[0] == PROPOSER and ptr.inside[1]
    sim.push(0, entry())
    run(ptr, sim, 190, 280)
    rows = log(tmp_path)
    enters = [r for r in rows if r["kind"] == "enter" and r["env"] == 0]
    assert len(enters) == 2 and enters[1]["cos"] >= 0.99
    assert ptr.inside[0] and ptr.k[0] == 0 and ptr.owner[0] == CHAIN
    assert [r["why"] for r in rows if r["kind"] == "leave"] == ["fade"]
    ptr.drop(1)
    assert not ptr.inside[1] and 1 in ptr.proposer.drops


def test_false_leave_in_course_cancelled_then_death_dated_to_onset(tmp_path):
    from couch.agent.motor import DEATH
    from couch.agent.play import outcomes
    ptr, sim = make(tmp_path, n=1), Sim(1)
    lead = [("lobby", 120)] * 40 + entry() + [("course", 120)] * 60 + [("cave", 120)] * 10
    quick = [("black", 0)] * 6 + [("cave", 120)] * 3 + [("black", 0)] * 6 + [("course", 120)] * 60
    walk = [("walk", 120)] * 400
    sim.push(0, lead + quick + walk + [("black", 0)] * 6 + [("lobby", 120)] * 60)
    onset, rows = len(lead + quick + walk), []
    run(ptr, sim, 0, len(lead) + len(quick), lambda t, out: rows.extend(outcomes(ptr, t)))
    assert ptr.inside[0] and [r["kind"] for r in log(tmp_path) if r["kind"] in ("leave", "leave_cancelled")] == ["leave_cancelled"] and rows == [(0, "entry", 32, rows[0][3], 0)]
    run(ptr, sim, len(lead) + len(quick), onset + 66, lambda t, out: rows.extend(outcomes(ptr, t)))
    left = [r for r in log(tmp_path) if r["kind"] == "leave"]
    assert not ptr.inside[0] and len(left) == 1 and left[0]["why"] == "fade" and left[0]["cout"] > left[0]["cin"]
    death = [r for r in rows if r[1] == "death"]
    assert len(death) == 1 and death[0][2] & DEATH and death[0][3] - death[0][4] == onset
    twin = make(tmp_path, n=1)
    assert 0 < len(twin.outs) == twin.nout < ptr.nout


def test_qwen_emits_queue_and_advances_on_reached(tmp_path):
    ptr, sim = make(tmp_path, n=1), Sim(1)
    sim.push(0, entry())
    sent = []
    run(ptr, sim, 0, 120, lambda t, out: sent.append(out[0]) if out[0] is not None and out[0][5:6] == ("lost",) else None)
    a = sent[0]
    assert a[0] == "goal" and a[5] == "lost" and a[6][0] in ptr.wps[0]["arms"] and a[6][1:] == ["the far end of the bridge", "the top of the anchor post"]
    assert isinstance(a[4], np.ndarray) and len(a[4]) == 2 * 6
    ptr.attempt(a[6][0], "tries", env=0)
    out = tick(ptr, sim, 120)
    assert out[0] is None or out[0][0] == "program"
    ptr.attempt(a[6][0], "reached", 4.0, env=0)
    assert ptr.k[0] == 1
    out = tick(ptr, sim, 121)
    assert out[0][5] == "lost" and out[0][6][0] in ptr.wps[1]["arms"] and out[0][4] is None
    ptr.attempt("the top of the anchor post", "reached", 4.0, env=0)
    assert ptr.k[0] == 3 and ptr.waypoint(0) is None
    kinds = [r["kind"] for r in log(tmp_path)]
    assert kinds.count("advance") == 3 and kinds.count("claim") == 2


def test_student_goals_hop_and_done(tmp_path):
    ptr, sim = make(tmp_path, n=1, mode="student", net=FakeNet()), Sim(1)
    sim.push(0, entry())
    outs = run(ptr, sim, 0, 140)
    goals = [o[0] for o in outs if o[0] is not None and len(o[0]) == 7 and o[0][5] is True]
    assert goals and goals[-1][1:3] == (3 * 16 + 8.0, 5 * 16 + 8.0) and goals[-1][6] == [ptr.wps[0]["arms"][ptr.v[0]]]
    ptr.net.jump = 10.0
    outs = run(ptr, sim, 140, 150)
    hop = [o[0] for o in outs if o[0] is not None and o[0][0] == "program"][0]
    assert hop[1][:, 1].any() and ptr.counts["hops"] == 1
    ptr.net.jump, ptr.net.done = -10.0, 10.0
    outs = run(ptr, sim, 150, 200)
    prog = [o[0] for o in outs if o[0] is not None and o[0][0] == "program" and len(o[0][1]) == 18]
    assert ptr.k[0] == 2 and prog and prog[0][3] == [ptr.wps[2]["arms"][ptr.v[0]]]
    claims = [r for r in log(tmp_path) if r["kind"] == "claim"]
    assert claims[0]["source"] == "student" and claims[0]["wp"] == "w2" and claims[0]["skip"] == 2
    assert sum(ptr.arms["w0"]["a"]) == 4.0 and sum(ptr.arms["w1"]["a"]) == 2.0


def test_timeout_advances_without_credit(tmp_path):
    ptr, sim = make(tmp_path, n=1, timeout=3.0, program0=False), Sim(1)
    assert [w["timeout"] for w in ptr.wps] == [200, 200, 200]
    sim.push(0, entry())
    sent = []
    run(ptr, sim, 0, 800, lambda t, out: sent.append(out[0][6][0]) if out[0] is not None and out[0][5:6] == ("lost",) else None)
    rows = log(tmp_path)
    kinds = [r["kind"] for r in rows]
    assert kinds.count("timeout_advance") == 2 and kinds.count("timeout") >= 1 and "advance" not in kinds
    assert ptr.k[0] == 2 and sent[-1] in ptr.wps[2]["arms"]
    assert sum(ptr.arms["w0"]["a"]) == 3.0 and sum(ptr.arms["w0"]["b"]) == 4.0 and sum(ptr.arms["w2"]["b"]) >= 2.0
    assert any(r.get("chain_timeout") for r in ptr.ledger.rows)
    sim.push(0, death() + entry())
    run(ptr, sim, 800, 960)
    assert ptr.inside[0] and ptr.k[0] == 0


def test_propensities_sum_to_one(tmp_path):
    ptr = make(tmp_path, n=4)
    ptr.inside[:] = True
    ptr.arms["w0"] = {"arms": ptr.wps[0]["arms"], "a": [5.0, 1.0, 2.0], "b": [1.0, 4.0, 2.0]}
    for i in range(4):
        for _ in range(5):
            ptr.reset(i, "test")
    draws = [r for r in log(tmp_path) if r["kind"] == "draw"]
    assert len(draws) == 20
    for r in draws:
        assert abs(sum(r["p"]) - 1.0) < 1e-9 and r["p"][r["variant"]] > 0
    assert np.mean([r["variant"] == 0 for r in draws]) > 0.5


def test_deterministic_resume(tmp_path):
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir()
    ptr, sim = make(a_dir, n=2, mode="student", net=FakeNet(jump=10.0)), Sim(2)
    sim.push(0, entry())
    sim.push(1, entry(20))
    run(ptr, sim, 0, 150)
    ptr.save()
    shutil.copytree(a_dir, b_dir)
    twin = make(b_dir, n=2, mode="student", net=FakeNet(jump=10.0))
    assert json.dumps(twin.state()) == json.dumps(ptr.state()) and twin.arms == ptr.arms and len(twin.refs) == len(ptr.refs)
    twin.decided, twin.busy, twin.owner, twin.still, twin.sent = ptr.decided.copy(), ptr.busy.copy(), ptr.owner.copy(), ptr.still.copy(), list(ptr.sent)
    g = G.get_state()
    x = run(ptr, sim, 150, 200)
    G.set_state(g)
    sim2 = Sim(2)
    sim2.tok3, sim2.script = sim.tok3, [[] for _ in range(2)]
    y = []
    for t in range(150, 200):
        y.append(tick(twin, sim2, t))
    flat = lambda outs: [None if o is None else (o[0], np.asarray(o[1]).tolist()) for out in outs for o in out]
    assert flat(x) == flat(y)
    tail = lambda d: [l for l in open(d / "chain.jsonl")][-5:]
    assert tail(a_dir) == tail(b_dir)


def test_thinker_mux_cap_and_forwarding(tmp_path):
    player = FakePlayer(3)
    ptr, sim = make(tmp_path, n=3, mode="thinker", player=player, net=FakeNet()), Sim(3)
    assert ptr.instant is False and ptr.fut is player.fut and ptr.lat == 70 and ptr.last is player.last
    ptr.options = True
    assert player.options is True
    ptr.cap(1)
    sim.push(2, entry())
    run(ptr, sim, 0, 60)
    assert player.free[0] == [0] and ptr.proposer.calls[0] == [1, 2]
    run(ptr, sim, 60, 120)
    assert ptr.inside[2] and ptr.owner.tolist() == [PROPOSER, PROPOSER, PLAYER] and player.free[-1] == [2]
    assert 0 in player.drops and player.asked[2] == -10 ** 9
    outs = run(ptr, sim, 120, 130)
    for out in outs:
        for i in (0, 1):
            assert out[i] is None or out[i][0] == "program" or (out[i][0] == "goal" and out[i][5] is True)
    ptr.attempt("the far end of the bridge", "reached", 3.0, env=2)
    assert ptr.k[2] == 2 and player.events[-1] == (2, "the far end of the bridge", "reached")
    sim.push(2, death())
    run(ptr, sim, 130, 180)
    assert ptr.owner.tolist() == [PLAYER, PROPOSER, PROPOSER] and ptr.entered.tolist() == [False, False, True] and 2 in player.drops
    switches = [r for r in log(tmp_path) if r["kind"] == "switch"]
    assert switches and all(r["frm"] != r["to"] for r in switches)
    assert "play_calls" in ptr.stats() and ptr.stats()["chain_owner"] == [1, 2, 0]
    ptr.cap(0)
    run(ptr, sim, 180, 182)
    assert ptr.owner.tolist() == [PLAYER, PLAYER, PROPOSER]


def test_release_on_still_view(tmp_path):
    ptr, sim = make(tmp_path, n=1, mode="student", net=FakeNet()), Sim(1)
    sim.push(0, entry() + [("spawn", 120)] * 60)
    outs = run(ptr, sim, 0, 200)
    rel = [o[0] for o in outs if o[0] is not None and o[0][0] == "program" and 20 <= len(o[0][1]) <= 40]
    assert ptr.counts["release"] >= 1 and rel


if __name__ == "__main__":
    pytest.main([__file__, "-q"])


def test_program_waypoint_held_until_verified(tmp_path):
    ptr, sim = make(tmp_path, n=1, timeout=3.0), Sim(1)
    sim.push(0, entry())
    run(ptr, sim, 0, 800)
    kinds = [r["kind"] for r in log(tmp_path)]
    assert ptr.k[0] == 0 and kinds.count("timeout_advance") == 0 and kinds.count("timeout") >= 2
    ptr.attempt(ptr.wps[0]["arms"][0], "verified", env=0)
    assert ptr.k[0] == 1


class FakePolicy:
    def __init__(self):
        self.opened, self.closed = [], []

    def open(self, i, tick, wid):
        self.opened.append((i, tick, wid))
        return len(self.opened)

    def close(self, sid, r, t1):
        self.closed.append((sid, r, t1))

    def save(self):
        pass


def test_hot_reload_keeps_positions_and_arm_stats(tmp_path):
    ptr, sim = make(tmp_path, n=3, program0=False), Sim(3)
    ptr.policy = FakePolicy()
    for i in range(3):
        sim.push(i, entry(10 + 8 * i))
    run(ptr, sim, 0, 150)
    assert ptr.inside.all() and ptr.k.tolist() == [0, 0, 0]
    ptr.attempt("the far end of the bridge", "reached", 2.0, env=0)
    ptr.attempt("the top of the anchor post", "reached", 2.0, env=2)
    ptr.v[0] = 0
    ptr.arms["w1"] = {"arms": ["the far end of the bridge", "the landing beyond the bridge"], "a": [5.0, 2.0], "b": [3.0, 1.0]}
    assert ptr.k.tolist() == [2, 0, 3]
    c = json.loads((tmp_path / "chain.json").read_text())
    w0, w1, w2 = c["waypoints"]
    w1 = w1 | {"variants": ["a new way to the far end"]}
    new = {"id": "w3", "phrase": "the grassy step beside the post", "variants": [], "expect": "", "program": None, "cycles": 1, "timeout_s": 60}
    c["waypoints"] = [w1, new, w2]
    (tmp_path / "chain.json").write_text(json.dumps(c))
    os.utime(tmp_path / "chain.json", ns=(ptr.mtime + 10 ** 9, ptr.mtime + 10 ** 9))
    k0, opened = ptr.k.copy(), len(ptr.policy.opened)
    run(ptr, sim, 150, 599)
    assert (ptr.k == k0).all() and ptr.wps[0]["id"] == "w0"
    run(ptr, sim, 599, 601)
    assert [w["id"] for w in ptr.wps] == ["w1", "w3", "w2"]
    assert ptr.k.tolist() == [2, 0, 3] and ptr.waypoint(0)["id"] == "w2" and ptr.waypoint(1)["id"] == "w1" and ptr.waypoint(2) is None
    assert ptr.arms["w1"] == {"arms": ["the far end of the bridge", "a new way to the far end"], "a": [5.0, 1.0], "b": [3.0, 1.0]}
    voids = [c for c in ptr.policy.closed if c[1] is None and c[2] == 600]
    assert len(voids) == 2 and len(ptr.policy.opened) == opened + 2 and ptr.counts["reload_void"] == 2
    rows = [r for r in log(tmp_path) if r["kind"] == "reload"]
    assert len(rows) == 1 and rows[0]["ids"] == ["w1", "w3", "w2"] and rows[0]["old"] == ["w0", "w1", "w2"]
    run(ptr, sim, 601, 1201)
    assert len([r for r in log(tmp_path) if r["kind"] == "reload"]) == 1
    (tmp_path / "chain.json").write_text("{broken")
    os.utime(tmp_path / "chain.json", ns=(ptr.mtime + 10 ** 9, ptr.mtime + 10 ** 9))
    run(ptr, sim, 1201, 1801)
    assert [w["id"] for w in ptr.wps] == ["w1", "w3", "w2"] and [r["kind"] for r in log(tmp_path)].count("reload_failed") == 1


EXIT = [{"buttons": ["START"], "ticks": 1}, {"ticks": 3}, {"stick": "down", "ticks": 1}, {"ticks": 2}, {"buttons": ["A"], "ticks": 1}]


def inside(tmp, back=100):
    ptr, sim = make(tmp, n=1, restart=EXIT), Sim(1)
    sim.push(0, entry())
    run(ptr, sim, 0, 140)
    assert ptr.inside[0] and ptr.k[0] == 0 and ptr.exit_pads is not None and len(ptr.exit_pads) == 8
    ptr.exits[:] = True
    ptr.times = {"back": [back] * 5, "reach": {"w0": [0] * 5}, "done": {}, "cut": {}}
    return ptr, sim


def restarts(outs, ptr):
    return [t for t, out in outs if out[0] is not None and out[0][0] == "program" and np.array_equal(out[0][1], ptr.exit_pads)]


def stamp(ptr, sim, t0, t1):
    return [(t, tick(ptr, sim, t)) for t in range(t0, t1)]


def test_km_with_censoring():
    u, s, tmax = curve([2, 4], [3, 5])
    assert u.tolist() == [2, 4] and np.allclose(s, [0.75, 0.375]) and tmax == 5
    assert remaining(u, s, tmax, 0) == pytest.approx(3.875) and remaining(u, s, tmax, 3) == pytest.approx(1.5)
    assert remaining(u, s, tmax, 4) == np.inf and remaining(*curve([], [3, 9]), 1) == np.inf
    assert remaining(*curve([5, 5], []), 2) == pytest.approx(3.0)


def test_ret_none_until_samples(tmp_path):
    ptr, sim = make(tmp_path, n=1, restart=EXIT), Sim(1)
    sim.push(0, entry())
    run(ptr, sim, 0, 140)
    assert ptr.waypoint(0)["ret"] is None and ptr.ret("w0") is None
    ptr.times["back"] = [100, 120, 80, 90, 110]
    assert ptr.ret("w0") is None
    ptr.times["reach"]["w0"] = [0, 0, 0, 0, 0]
    assert ptr.waypoint(0)["ret"] == 10.0 and ptr.ret("w1") is None


def test_stale_only_when_age_past_return_and_arrival_not_near(tmp_path):
    ptr, sim = inside(tmp_path, back=200)
    born = ptr.clk[0]["since"]
    ptr.times["done"]["w0"] = [210] * 5
    outs = stamp(ptr, sim, 140, born + 205)
    assert ptr.age(0) >= 200 and not restarts(outs, ptr) and ptr.expect("w0", ptr.age(0)) < 200
    outs = stamp(ptr, sim, born + 205, born + 230)
    got = restarts(outs, ptr)
    assert got and got[0] >= born + 210
    row = [r for r in log(tmp_path) if r["kind"] == "restart"][0]
    assert row["wp"] == "w0" and row["age"] >= 210 and row["R"] == 200.0 and row["M"] is None


def test_age_survives_timeout_redraw(tmp_path):
    ptr, sim = make(tmp_path, n=1, timeout=3.0), Sim(1)
    sim.push(0, entry())
    run(ptr, sim, 0, 700)
    rows = log(tmp_path)
    enter = [r["tick"] for r in rows if r["kind"] == "enter"][0]
    assert sum(r["kind"] == "timeout" for r in rows) >= 2 and ptr.k[0] == 0 and ptr.start[0] > enter
    assert ptr.age(0) == 699 - enter


def test_never_during_program_or_confirm_and_program_once(tmp_path):
    ptr, sim = inside(tmp_path, back=10)
    ptr.busy[0] = 10 ** 6
    assert not restarts(stamp(ptr, sim, 140, 150), ptr)
    ptr.busy[0], ptr.confirm[0] = 0, (0, 10 ** 6)
    assert not restarts(stamp(ptr, sim, 150, 160), ptr)
    ptr.exits[0] = False
    del ptr.confirm[0]
    assert not restarts(stamp(ptr, sim, 160, 170), ptr)
    ptr.exits[0] = True
    got = restarts(stamp(ptr, sim, 170, 300), ptr)
    assert got == [170] and ptr.exiting[0] == 170 and ptr.tries[0] == 1 and ptr.counts["restart"] == 1


def test_own_fade_is_exit_and_reentry_is_timed(tmp_path):
    ptr, sim = inside(tmp_path)
    t0 = ptr.clk[0]["since"] + 100
    stamp(ptr, sim, 140, t0 + 1)
    assert ptr.exiting[0] == t0
    sim.push(0, death())
    run(ptr, sim, t0 + 1, t0 + 60)
    rows = log(tmp_path)
    assert [r["why"] for r in rows if r["kind"] == "leave"] == ["exit"] and not ptr.inside[0] and ptr.tries[0] == 0
    assert ptr.times["cut"]["w0"] == [[r["tick"] for r in rows if r["kind"] == "leave"][0] - ptr.clk[0]["born"]]
    left = [r["tick"] for r in rows if r["kind"] == "leave"][0]
    sim.push(0, entry())
    run(ptr, sim, t0 + 60, t0 + 200)
    enter = [r["tick"] for r in log(tmp_path) if r["kind"] == "enter"][-1]
    assert ptr.inside[0] and ptr.times["back"] == [100] * 5 + [enter - left]
    ptr.exits[0] = False
    sim.push(0, death())
    run(ptr, sim, t0 + 200, t0 + 260)
    assert [r["why"] for r in log(tmp_path) if r["kind"] == "leave"] == ["exit", "fade"]


def test_retries_then_failed_and_holdoff(tmp_path):
    ptr, sim = inside(tmp_path)
    t0 = ptr.clk[0]["since"] + 100
    got = restarts(stamp(ptr, sim, 140, t0 + 1300), ptr)
    rows = log(tmp_path)
    kinds = [r["kind"] for r in rows]
    assert got[:4] == [t0, t0 + 151, t0 + 302, t0 + 453] and kinds.count("retry") == 3 and kinds.count("restart_failed") == 1
    hold = [r for r in rows if r["kind"] == "holdoff"][0]
    assert hold["until"] == t0 + 604 + 600 and got[4] == t0 + 1204 and [r["n"] for r in rows if r["kind"] == "retry"][:3] == [1, 2, 3]
    assert len([r for r in rows if r["kind"] == "retry"][0]["foot"]) == 5 and ptr.inside[0]


def test_inert_without_restart_program(tmp_path):
    ptr, sim = make(tmp_path, n=1), Sim(1)
    sim.push(0, entry())
    ptr.exits[:] = True
    ptr.times = {"back": [1] * 5, "reach": {"w0": [0] * 5}, "done": {}, "cut": {}}
    run(ptr, sim, 0, 300)
    assert [r["kind"] for r in log(tmp_path)].count("restart_inert") == 1 and ptr.counts["restart"] == 0


def test_timings_parse_and_resume(tmp_path):
    rows = [("enter", 100, 0, {}), ("draw", 100, 0, {"wp": "a"}), ("enter", 120, 1, {}), ("draw", 120, 1, {"wp": "a"}), ("timeout", 400, 0, {"wp": "a"}), ("draw", 400, 0, {"wp": "a"}),
            ("advance", 450, 0, {"wp": "a"}), ("draw", 450, 0, {"wp": "b"}), ("leave", 500, 0, {"why": "fade"}), ("timeout_advance", 700, 1, {"wp": "a"}), ("draw", 700, 1, {"wp": "b"}),
            ("enter", 900, 0, {}), ("draw", 900, 0, {"wp": "a"}), ("spawn_ref", 950, -1, {}), ("enter", 50, 0, {}), ("draw", 50, 0, {"wp": "a"}), ("advance", 80, 0, {"wp": "a"}), ("draw", 80, 0, {"wp": "b"}), ("arrived", 95, 0, {"wp": "b"})]
    f = tmp_path / "old.jsonl"
    f.write_text("".join(json.dumps({"kind": k, "tick": t, "env": e} | kw) + "\n" for k, t, e, kw in rows))
    T = timings([f])
    assert T["back"] == [400] and T["reach"] == {"a": [0, 0, 0, 0], "b": [350, 580, 30]}
    assert T["done"] == {"a": [350, 30]} and T["cut"] == {"b": [50, 15], "a": [580]}
    T2 = timings([f, f])
    assert T2["back"] == [400, 400] and len(T2["reach"]["a"]) == 8
    (tmp_path / "run").mkdir()
    ptr = make(tmp_path / "run", n=1, restart=EXIT)
    ptr.prime([f])
    assert ptr.times == T and ptr.timed
    ptr.save()
    twin = make(tmp_path / "run", n=1, restart=EXIT)
    twin.prime([f, f])
    assert twin.times == T and json.dumps(twin.state()) == json.dumps(ptr.state())


def test_hybrid_lost_spell_then_found(tmp_path):
    ptr, sim = make(tmp_path, n=1, mode="hybrid", net=FakeNet(vis=-5.0)), Sim(1)
    sim.push(0, entry())
    outs = run(ptr, sim, 0, 140)
    lost = [o[0] for o in outs if o[0] is not None and o[0][0] == "goal" and o[0][5:6] == ("lost",)]
    assert len(lost) == 1 and lost[0][1:3] == (0, 0) and lost[0][6][0] in ptr.wps[0]["arms"]
    assert not [o[0] for o in outs if o[0] is not None and o[0][5:6] == (True,)] and ptr.counts["hops"] == 0
    assert ptr.counts["lost"] == 1 and ptr.grounding().tolist() == [True]
    ptr.attempt(lost[0][6][0], "reached", 3.0, env=0)
    outs = run(ptr, sim, 140, 160)
    again = [o[0] for o in outs if o[0] is not None and o[0][5:6] == ("lost",)]
    assert ptr.k[0] == 1 and len(again) == 1 and again[0][6][0] in ptr.wps[1]["arms"] and ptr.counts["lost"] == 2
    ptr.net.vis = 5.0
    outs = run(ptr, sim, 160, 200)
    goals = [o[0] for o in outs if o[0] is not None and o[0][0] == "goal" and o[0][5:6] == (True,)]
    assert goals and ptr.counts["found"] == 1 and ptr.grounding().tolist() == [False]
    assert all((g[1] - 160.0) ** 2 + (g[2] - 200.0) ** 2 >= 15 ** 2 for g in goals)
    (tmp_path / "q").mkdir()
    assert make(tmp_path / "q", n=1, mode="student", net=FakeNet()).grounding() is None


def test_hybrid_builds_a_grounder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("drive", Path(__file__).resolve().parents[2] / "scripts" / "drive.py")
    drive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drive)
    ns = lambda mode, ground=1: type("A", (), {"ground": ground, "point": 0, "chain": "c.json", "chain_mode": mode})
    assert drive.grounded(ns("hybrid")) and drive.grounded(ns("qwen")) and not drive.grounded(ns("student")) and not drive.grounded(ns("hybrid", ground=0))


def test_route_keeps_old_ids_in_order_and_the_last_one():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from route import validate
    a, b, c, d = ({"id": i, "phrase": i, "program": STEP if i == "b" else None} for i in "abcd")
    old = {"objective": "o", "waypoints": [a, d, b]}
    good = {"objective": "o", "restart": STEP, "waypoints": [a, c, b]}
    assert validate(old, good) == (["c"], ["d"])
    for bad in ({**good, "waypoints": [a, c]}, {**good, "waypoints": [a, c, b, b]}, {k: v for k, v in good.items() if k != "restart"}, {**good, "waypoints": [b, a]},
                {**good, "waypoints": [a, c] + [{"id": str(k), "phrase": "x", "program": None} for k in range(3)] + [b]}, {**good, "waypoints": [a, c | {"phrase": " "}, b]}):
        with pytest.raises(ValueError):
            validate(old, bad)
    path = Path("/home/yezus/agent/runs/s4/chain.json")
    if path.exists():
        validate(json.loads(Path("/home/yezus/agent/runs/s3/chain/chain.json").read_text()), json.loads(path.read_text()))


class Checks:
    def __init__(self):
        self.asked, self.answer, self.out = [], {}, []

    def check(self, mid, stage, frame, intent):
        self.asked.append((mid, stage, intent))
        if stage == 2:
            self.out.append((mid, stage, self.answer.get(int(mid.split(":")[2]), False)))

    def verdicts(self):
        out, self.out = self.out, []
        return out


def test_near_checks_only_on_a_program_waypoint_and_expire(tmp_path):
    for near in (0, 10):
        (tmp_path / str(near)).mkdir()
        ptr, sim = make(tmp_path / str(near), n=1, timeout=30.0), Sim(1)
        ptr.arrive, ptr.near, ptr.frames = Checks(), near, [None]
        sim.push(0, entry())
        run(ptr, sim, 0, 120)
        assert ptr.inside[0] and ptr.k[0] == 0
        if not near:
            assert not any(s == 2 for _, s, _ in ptr.arrive.asked) and not ptr.nearby().any()
            continue
        asks = [m for m, s, _ in ptr.arrive.asked if s == 2]
        assert asks and all(int(m.split(":")[2]) % 10 == 0 for m in asks) and all(i == ptr.wps[0]["arms"][0] or i in ptr.wps[0]["arms"] for _, s, i in ptr.arrive.asked if s == 2)
        assert not ptr.nearby().any()
        ptr.arrive.answer[120] = True
        run(ptr, sim, 120, 122)
        assert ptr.nearby()[0]
        run(ptr, sim, 122, 150)
        assert ptr.nearby()[0]
        run(ptr, sim, 150, 152)
        assert not ptr.nearby()[0]
        ptr.arrive.answer[160] = True
        run(ptr, sim, 152, 162)
        assert ptr.nearby()[0]
        ptr.advance(0, "done")
        assert ptr.k[0] == 1 and not ptr.nearby()[0]
        n = len(ptr.arrive.asked)
        run(ptr, sim, 162, 220)
        assert not any(s == 2 for _, s, _ in ptr.arrive.asked[n:])


class Arrive:
    def __init__(self):
        self.asked, self.out = [], []

    def check(self, mid, stage, frame, intent):
        self.asked.append((mid, stage, intent))

    def verdicts(self):
        out, self.out = self.out, []
        return out


def test_hot_reload_mid_waypoint_keeps_ids_clock_and_pending_checks(tmp_path):
    ptr, sim = make(tmp_path, n=2, program0=False), Sim(2)
    ptr.policy, ptr.arrive, ptr.frames = FakePolicy(), Arrive(), [None, None]
    for i in range(2):
        sim.push(i, entry(10 + 8 * i))
    run(ptr, sim, 0, 150)
    ptr.attempt("the near end of the wooden bridge", "reached", 2.0, env=1)
    assert ptr.k.tolist() == [0, 1]
    run(ptr, sim, 150, 590)
    start0, v0 = int(ptr.start[0]), int(ptr.v[0])
    ptr.arrive.out = [("0:0:580:w0", 0, True)]
    c = json.loads((tmp_path / "chain.json").read_text())
    w0, w1, w2 = c["waypoints"]
    new = [{"id": "w4", "phrase": "the stone steps before the bridge", "variants": [], "expect": "", "program": None, "cycles": 1, "timeout_s": 60}, w0,
           {"id": "w3", "phrase": "the post when the chomp has lunged away", "variants": [], "expect": "", "program": None, "cycles": 1, "timeout_s": 60}, w2]
    (tmp_path / "chain.json").write_text(json.dumps(c | {"waypoints": new}))
    os.utime(tmp_path / "chain.json", ns=(ptr.mtime + 10 ** 9, ptr.mtime + 10 ** 9))
    run(ptr, sim, 590, 599)
    assert ptr.confirm == {0: (0, 600)}
    opened = len(ptr.policy.opened)
    run(ptr, sim, 599, 601)
    assert [w["id"] for w in ptr.wps] == ["w4", "w0", "w3", "w2"]
    assert ptr.k.tolist() == [1, 2] and ptr.waypoint(0)["id"] == "w0" and ptr.waypoint(1)["id"] == "w3"
    assert int(ptr.start[0]) == start0 and int(ptr.v[0]) == v0 and int(ptr.start[1]) == 600
    assert [o[2] for o in ptr.policy.opened[opened:]] == ["w0", "w3"]
    stage1 = [m for m, s, _ in ptr.arrive.asked if s == 1]
    assert stage1 == ["0:1:600:w0"] and 0 not in ptr.confirm
    ptr.arrive.out = [("0:1:585:w1", 0, True)]
    run(ptr, sim, 601, 602)
    assert 0 not in ptr.confirm
    ptr.arrive.out = [(stage1[0], 1, True)]
    run(ptr, sim, 602, 604)
    rows = [r for r in log(tmp_path) if r["kind"] in ("arrived", "advance") and r["env"] == 0 and r["tick"] > 600]
    assert [(r["kind"], r["wp"]) for r in rows] == [("arrived", "w0"), ("advance", "w0")] and ptr.waypoint(0)["id"] == "w3"
    assert not [r for r in log(tmp_path) if r["kind"] == "arrived" and r["wp"] == "w1" and r["tick"] > 590] and 0 not in ptr.confirm
