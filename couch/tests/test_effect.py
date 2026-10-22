import json
import sys
from pathlib import Path

import numpy as np
import pytest

from couch.agent.chain import EFFECT, EFFECTS, ChainPointer
from couch.agent.motor import DEALT, MILESTONE
from couch.agent.play import outcomes
from couch.agent.verify import Luna
from couch.tests.test_chain import BUTTONS, FACTORS, FakeProposer, FakeWords, Sim, chain, entry, run
from couch.tests.test_experiments import POUND, X, When, think
from couch.tests.test_luna import Client, Clock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import route


class Judge:
    def __init__(self, answer=True, ok=True):
        self.answer, self.ok, self.asked, self.out, self.answers = answer, ok, [], [], {}

    def ask(self, kind, mid, body, tick, frame, text, schema=None):
        self.asked.append((kind, mid, body, tick, frame, text, schema))
        if self.ok and kind == "effect":
            self.out.append((mid, kind, self.answer(mid) if callable(self.answer) else self.answer))
            self.answers[mid] = {"seen": "the post sank", "yes": self.out[-1][2]}
        return self.ok

    def verdicts(self, kinds):
        out, self.out = [v for v in self.out if v[1] in kinds], [v for v in self.out if v[1] not in kinds]
        return out


def setup(tmp, judge, n=2, xp=X, milestone=False):
    path = chain(tmp, timeout=60.0, program0=False)
    think(tmp, path, [xp | {"expect": "the guard is knocked over"}], 2)
    if milestone:
        c = json.loads(path.read_text())
        c["waypoints"][0]["milestone"] = True
        path.write_text(json.dumps(c))
    ptr, sim = ChainPointer(path, n, FakeProposer(n), (240, 320), words=FakeWords(), seed=3, log=tmp, mode="qwen", buttons=BUTTONS, factors=FACTORS), Sim(n)
    ptr.arrive, ptr.luna = When(), judge
    for i in range(n):
        sim.push(i, entry(10 + 8 * i))
    return ptr, sim


def frames_at(ptr, n, t):
    ptr.frames = [np.full((8, 8, 3), (t + 7 * i) % 250, np.uint8) for i in range(n)]


def go(ptr, sim, t0, t1, n, rows, hook=None):
    frames_at(ptr, n, t0)

    def h(t, out):
        rows.extend(outcomes(ptr, t))
        if hook is not None:
            hook(t, out)
        frames_at(ptr, n, t + 1)
    run(ptr, sim, t0, t1, h)


def read(tmp, kind):
    return [r for r in map(json.loads, open(tmp / "experiments.jsonl")) if r["kind"] == kind]


def test_effect_judged_on_three_frames_and_feeds_dealt_and_the_table(tmp_path):
    lu, rows = Judge(lambda mid: int(mid.split(":")[2]) % 2 == 0), []
    ptr, sim = setup(tmp_path, lu)
    go(ptr, sim, 0, 1600, 2, rows)
    fired, fx, done = read(tmp_path, "experiment_fired"), read(tmp_path, "effect"), read(tmp_path, "experiment")
    asks = [a for a in lu.asked if a[0] == "effect"]
    assert len(fired) >= 4 and len(asks) == len(fx) == len(fired) and {r["control"] for r in fx} == {True, False}
    for kind, mid, body, tick, frame, text, schema in asks:
        t0 = int(mid.split(":")[2])
        assert tick == t0 + 30 and schema is EFFECTS and text == EFFECT.format(expect="the guard is knocked over")
        assert [int(f[0, 0, 0]) for f in frame] == [(t + 7 * body) % 250 for t in (t0, t0 + 10, t0 + 30)]
        assert (tmp_path / "effects" / f"{mid.replace(':', '_')}.npz").exists()
    for r in fx:
        assert r["yes"] == (r["tick"] % 2 == 0) and r["why"] == ("yes" if r["yes"] else "no") and r["ref"] == "x1" and r["tag"] == "experiment" and r["seen"] == "the post sank"
    yes = {(r["env"], r["tick"]) for r in fx if r["yes"]}
    dealt = [(e, t - b) for e, k, bit, t, b in rows if k == "dealt" and bit == DEALT]
    assert sorted(dealt) == sorted(yes) and not [r for r in rows if r[1] == "milestone"]
    for r in done:
        assert r["effect"] == ((r["env"], r["tick"]) in yes) and r["bits"]["effect"] == r["bits"]["dealt"] == int(r["effect"])
    tab = route.table(tmp_path, {"x1"})
    assert sum(a["effect"] for a in tab["x1"].values()) == sum(r["effect"] for r in done) and sum(a["judged"] for a in tab["x1"].values()) == len(done)
    assert "effect judged" in route.outcomes(tab, json.loads((tmp_path / "notebook.json").read_text()))
    assert json.loads((tmp_path / "chain.json").read_text())["experiments"][0]["expect"] == "the guard is knocked over"


def test_milestone_waypoint_yes_is_a_milestone(tmp_path):
    rows = []
    ptr, sim = setup(tmp_path, Judge(True), milestone=True)
    go(ptr, sim, 0, 700, 2, rows)
    fx = read(tmp_path, "effect")
    assert fx and all(r["yes"] and r["milestone"] for r in fx)
    ms = sorted((e, t - b) for e, k, bit, t, b in rows if k == "milestone" and bit == MILESTONE)
    assert ms == sorted((r["env"], r["tick"]) for r in fx)


def test_death_before_3_s_voids_and_skip_still_closes_the_experiment(tmp_path):
    lu, rows = Judge(True), []
    ptr, sim = setup(tmp_path, lu, n=1)
    dropped = []

    def hook(t, out):
        for r in read(tmp_path, "experiment_fired") if (tmp_path / "experiments.jsonl").exists() else []:
            if r["tick"] + 15 == t and not dropped:
                ptr.drop(0)
                sim.push(0, entry())
                dropped.append(t)
    go(ptr, sim, 0, 400, 1, rows, hook)
    fx = read(tmp_path, "effect")
    assert dropped and fx[0]["why"] == "drop" and fx[0]["yes"] is None and not [a for a in lu.asked if a[1] == fx[0]["mid"]]
    lu.ok, rows, n0 = False, [], len(fx)
    go(ptr, sim, 400, 1400, 1, rows)
    fx = read(tmp_path, "effect")[n0:]
    assert fx and all(r["why"] == "skip" for r in fx) and not [r for r in rows if r[1] == "dealt"]
    done = {(r["env"], r["tick"]): r for r in read(tmp_path, "experiment")}
    assert all(done[(r["env"], r["tick"])]["effect"] is None for r in fx if (r["env"], r["tick"]) in done)
    assert all(r["seen"] - r["tick"] < 600 for r in done.values())


def test_standing_program_and_no_expect_fallbacks(tmp_path):
    lu = Judge(True)
    ptr, sim = setup(tmp_path, lu, n=1)
    frames_at(ptr, 1, 0)
    ptr.tick = 5
    assert ptr.fired(0, "the post sinks", "program", "w2", True)
    assert not ptr.fired(0, "", "program", "w2") and ptr.counts["effect_void"] == 1
    ptr.frames = None
    assert not ptr.fired(0, "x", "trigger", "k")
    assert read(tmp_path, "effect")[0]["why"] == "replaced"


def test_luna_effect_sends_three_frames_with_its_schema_and_keeps_the_answer(tmp_path):
    clk, cl = Clock(), Client()
    lu = Luna(tmp_path, cap=60, client=cl, clock=clk)
    fr = [np.zeros((4, 4, 3), np.uint8)] * 3
    assert lu.ask("effect", "0:e:5:x1", 0, 35, fr, "q", schema=EFFECTS)
    cl.futs[-1][2].set_result({"seen": "knocked over", "yes": True})
    assert lu.verdicts(("effect",)) == [("0:e:5:x1", "effect", True)] and lu.answers["0:e:5:x1"]["seen"] == "knocked over"
    row = json.loads(open(tmp_path / "luna.jsonl").read().splitlines()[-1])
    assert row["answer"]["seen"] == "knocked over" and row["kind"] == "effect"


def test_effect_answers_become_dealt_labels(tmp_path, monkeypatch):
    import sense_label as L
    run = tmp_path / "run"
    (run / "effects").mkdir(parents=True)
    rows = [{"kind": "effect", "env": 3, "tick": 100, "mid": "3:e:100:x1", "yes": True, "expect": "e", "seen": "s"}, {"kind": "effect", "env": 5, "tick": 200, "mid": "5:e:200:x1", "yes": False},
            {"kind": "effect", "env": 6, "tick": 300, "mid": "6:e:300:x1", "yes": None}, {"kind": "experiment", "env": 3, "tick": 100}]
    (run / "experiments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows[:3]:
        np.savez_compressed(run / "effects" / f"{r['mid'].replace(':', '_')}.npz", frames=np.stack([np.full((8, 8, 3), v + r["env"], np.uint8) for v in (10, 100, 200)]))
    w1 = str(tmp_path / "w1") + "/"
    Path(w1).mkdir()
    monkeypatch.setattr(L, "W1", w1)
    keys = L.deffect([str(run)], w1)
    assert keys == [f"{run}:3:100:effect", f"{run}:5:200:effect"]
    ks, get, y, body = L.dlabels(luna=False)
    assert ks == keys and list(y) == [1, 0] and list(body) == [3, 5]
    a, b = get(0)
    assert abs(int(a[0, 0, 0]) - 13) <= 2 and abs(int(b[0, 0, 0]) - 103) <= 2


def fleet(tmp, yes, cap=60, starve=0, T=420):
    import torch
    from couch.agent.motor import Labels, Store
    from couch.agent.play import outcome_log
    from couch.tests.test_chain import FakeNet, FakeWords as W
    from couch.tests.test_dealt import FACT, Shift
    path = chain(tmp, timeout=60.0)
    c = json.loads(path.read_text())
    c["waypoints"][2]["milestone"] = True
    path.write_text(json.dumps(c))
    ptr, sim = ChainPointer(path, 1, FakeProposer(1), (240, 320), words=W(), seed=3, log=tmp, mode="student", student=FakeNet(done=10.0), buttons=BUTTONS, factors=FACTORS), Sim(1)
    clk, cl = Clock(), Client()
    ptr.luna = Luna(tmp, cap=cap, client=cl, clock=clk)
    first = []
    sim.push(0, entry())
    L, st = Labels(1, FACT, torch.device("cpu"), ring=64, k=20), Store(tmp / "store", 1, FACT)
    tok3 = torch.zeros(1, 3, 15, 20, 64, dtype=torch.int8)

    def hook(t, out):
        clk.t = t / 10
        first.extend([ptr.fx[0]["tick"]] if ptr.fx[0] is not None and not first else [])
        if starve and (not first or t < first[0] + starve):
            ptr.luna.bucket.level, ptr.luna.bucket.t = -0.5, clk.t
        for key, _, f in cl.futs:
            if key.startswith("effect:") and not f.done():
                f.set_result({"seen": "the post sank a little", "yes": yes})
        outcome_log(tmp, st, outcomes(ptr, t))
        L.step(Shift(), tok3, None, torch.tensor([[160.0, 180.0, 1, 1, 0]]), torch.zeros(1, 9, dtype=torch.long), torch.tensor([t == 0]))
        st.step(L, tick=t)
        frames_at(ptr, 1, t + 1)
    frames_at(ptr, 1, 0)
    run(ptr, sim, 0, T, hook)
    st.close()
    return ptr, st, read(tmp, "effect"), [json.loads(x) for x in open(tmp / "events.jsonl")]


@pytest.mark.parametrize("yes", [True, False])
def test_program_firing_end_to_end_marks_the_store_and_logs_the_effect(tmp_path, yes):
    ptr, st, fx, ev = fleet(tmp_path, yes)
    r, n, answer = fx[0], int(yes), "yes" if yes else "no"
    assert r["tag"] == "program" and r["ref"] == "w2" and r["milestone"] and r["why"] == answer and r["yes"] is yes and r["ms"] is yes
    e = [x for x in ev if x["kind"] == "effect"]
    assert (len(fx), int(ptr.k[0])) == (1, 3) if yes else len(fx) >= 3 and int(ptr.k[0]) == 2 and all(x["ref"] == "w2" and x["answer"] == "no" and x["tick"] >= y["seen"] for x, y in zip(e[1:], e))
    adv = [x for x in map(json.loads, open(tmp_path / "chain.jsonl")) if x["kind"] == "advance" and x["wp"] == "w2"]
    assert [x["why"] for x in adv] == (["effect"] if yes else [])
    n = int(yes)
    t0 = r["tick"]
    e = [x for x in ev if x["kind"] == "effect"]
    assert e[0] == {"tick": t0, "env": 0, "kind": "effect", "seen": e[0]["seen"], "tag": "program", "ref": "w2", "waypoint": "w2", "expect": "post sinks", "answer": answer, "dealt": yes, "milestone": yes}
    assert e[0]["seen"] >= t0 + 30
    tick, col_ev, col_ms = np.asarray(st.view("tick"))[:, 0], np.asarray(st.view("ev"))[:, 0], np.asarray(st.view("ms"))[:, 0]
    assert tick[np.flatnonzero(col_ev & DEALT)].tolist() == tick[np.flatnonzero(col_ms & MILESTONE)].tolist() == [t0] * n
    assert [x["tick"] for x in ev if x["kind"] == "dealt"] == [x["tick"] for x in ev if x["kind"] == "milestone"] == [t0] * n


def test_an_effect_over_the_cap_is_held_and_asked_when_a_token_comes_back(tmp_path):
    ptr, st, fx, ev = fleet(tmp_path, True, cap=6, starve=60, T=500)
    r = fx[0]
    skips = [x for x in ev if x["kind"] == "luna_skip" and x["check"] == "effect"]
    assert skips and r["why"] == "yes" and ptr.counts["effect_asks"] == 1 and ptr.counts.get("effect_skip", 0) == 0
    assert all((x["tick"] - r["tick"]) % 10 == 0 for x in skips) and [x["tick"] for x in ev if x["kind"] == "dealt"] == [r["tick"]]
    assert np.asarray(st.view("tick"))[np.flatnonzero(np.asarray(st.view("ev"))[:, 0] & DEALT), 0].tolist() == [r["tick"]]
