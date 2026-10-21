import argparse
import json
import sys
from pathlib import Path

import numpy as np

from couch.agent.chain import ChainPointer, compiled
from couch.agent.play import outcome_log
from couch.agent.sense import HIT
from couch.tests.test_chain import BUTTONS, FACTORS, STEP, FakeProposer, FakeWords, Sim, chain, entry, run

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import route

POUND = [{"stick": "none", "tilt": "full", "buttons": ["A"], "ticks": 5}, {"stick": "none", "tilt": "full", "buttons": [], "ticks": 1}, {"stick": "none", "tilt": "full", "buttons": ["Z"], "ticks": 3}]
X = {"id": "x1", "hypothesis": "a jump then a pound at the right moment hurts the guard", "at": "w0", "when": "the guard has lunged away", "variants": [{"program": POUND, "cycles": 1}],
     "control": {"program": [], "cycles": 1}, "bit": "hit", "direction": "fewer"}


class When:
    def __init__(self):
        self.asked, self.out = [], []

    def check(self, mid, stage, frame, intent):
        self.asked.append((mid, stage, intent))
        if stage == 3:
            self.out.append((mid, stage, True))

    def verdicts(self):
        out, self.out = self.out, []
        return out


def answer(c, xps, verdicts=()):
    return {"objective": c["objective"], "restart": STEP, "waypoints": [w | {"program": w["program"] or []} for w in c["waypoints"]], "experiments": xps, "verdicts": list(verdicts), "rationale": "test"}


def think(tmp, path, xps, v, verdicts=()):
    c = json.loads(path.read_text())
    book = json.loads((tmp / "notebook.json").read_text()) if (tmp / "notebook.json").exists() else {}
    b = {"v": v, "vdir": tmp, "chain": c, "book": book, "tab": route.table(tmp, set(book))}
    return route.apply(argparse.Namespace(chain=str(path), install=1), tmp, b, answer(c, xps, verdicts), {"time": "now", "model": "fake"}, tmp, 0)


def test_one_experiment_end_to_end_with_a_control(tmp_path):
    path = chain(tmp_path, timeout=60.0, program0=False)
    new = think(tmp_path, path, [X, X | {"id": "bad", "at": "nowhere"}], 2)
    assert [x["id"] for x in new["experiments"]] == ["x1"] and new["experiments_rejected"] and json.loads(path.read_text())["experiments"][0]["id"] == "x1"
    ptr, sim = ChainPointer(path, 2, FakeProposer(2), (240, 320), words=FakeWords(), seed=3, log=tmp_path, mode="qwen", buttons=BUTTONS, factors=FACTORS), Sim(2)
    assert [x["id"] for x in ptr.xps] == ["x1"] and ptr.xps[0]["control"] is None
    ptr.arrive, ptr.frames = When(), [None, None]
    for i in range(2):
        sim.push(i, entry(10 + 8 * i))
    pound, progs, seen = compiled(POUND, 1, BUTTONS, FACTORS)[0], [], set()

    def hook(t, out):
        for i, a in enumerate(out):
            if a is not None and a[0] == "program":
                progs.append((t, i, a[1]))
        if (tmp_path / "experiments.jsonl").exists():
            for r in map(json.loads, open(tmp_path / "experiments.jsonl")):
                if r["kind"] == "experiment_fired" and not r["control"] and (r["env"], r["tick"]) not in seen and t == r["tick"] + 10:
                    seen.add((r["env"], r["tick"]))
                    outcome_log(tmp_path, None, [(r["env"], "hit", HIT, t, 0)])
    run(ptr, sim, 0, 1600, hook)
    rows = [json.loads(l) for l in open(tmp_path / "experiments.jsonl")]
    fired, done = [r for r in rows if r["kind"] == "experiment_fired"], [r for r in rows if r["kind"] == "experiment"]
    assert all(s == 3 and q == X["when"] for _, s, q in ptr.arrive.asked if s == 3)
    assert {r["control"] for r in done} == {True, False} and len(done) >= 6
    for r in done:
        assert r["id"] == "x1" and r["at"] == "w0" and r["window"] == 50 and r["bits"]["hit"] == int(not r["control"]) and r["variant"] == (-1 if r["control"] else 0)
        assert r["p"] == 0.5 and r["seen"] >= r["tick"] + 150
    for r in fired:
        mine = [p for t, i, p in progs if t == r["tick"] and i == r["env"]]
        assert (not mine) if r["control"] else (len(mine) == 1 and np.array_equal(mine[0], pound))
    assert ptr.counts["trial_variant"] + ptr.counts["trial_control"] == len(fired)
    tab = route.table(tmp_path, {"x1"})
    c, v = tab["x1"][-1], tab["x1"][0]
    assert c["n"] + v["n"] == len(done) and c["hit"] == 0 and v["hit"] == v["n"]
    text = route.outcomes(tab, json.loads((tmp_path / "notebook.json").read_text()))
    assert "variant 1 minus control, share with hit within 5 s: +" in text
    again = think(tmp_path, path, [X], 3, [{"id": "x1", "keep": False, "conclusion": "the pound got hurt every time"}])
    book = json.loads((tmp_path / "notebook.json").read_text())
    assert book["x1"]["status"] == "dropped" and book["x1"]["table"]["0"]["hit"] == v["hit"] and [x["id"] for x in again["experiments"]] == ["x1_r3"]
    assert "x1 [dropped]" in route.notes(book) and book["x1_r3"]["status"] == "testing"


def test_experiment_waits_for_its_waypoint_and_the_when_yes(tmp_path):
    path = chain(tmp_path, timeout=60.0, program0=False)
    think(tmp_path, path, [X | {"at": "w1"}], 2)
    ptr, sim = ChainPointer(path, 1, FakeProposer(1), (240, 320), words=FakeWords(), seed=3, log=tmp_path, mode="qwen", buttons=BUTTONS, factors=FACTORS), Sim(1)
    ptr.arrive, ptr.frames = When(), [None]
    sim.push(0, entry())
    run(ptr, sim, 0, 400)
    assert not [a for a in ptr.arrive.asked if a[1] == 3] and not ptr.counts["experiment_fired"]
    ptr.advance(0, "verified")
    run(ptr, sim, 400, 700)
    assert [a for a in ptr.arrive.asked if a[1] == 3] and ptr.counts["experiment_fired"] >= 1
