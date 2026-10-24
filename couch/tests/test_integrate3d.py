import json

import numpy as np
import torch

from couch.agent import play
from couch.agent.hands3d import POINT, PREDICTED, Disk, Goal3, Hands
from couch.agent.local3d import Stub, World
from couch.agent.motor import Labels, Store
from couch.tests.test_play_permissions import Dyn
from couch.tests.test_play_post import EMPTY, FACT, Env, Eyes, Flow, Foot, Thinker, Tokens


class Atlas(Thinker):
    def __init__(self, n, world, at):
        super().__init__(n, {}, [])
        self.world, self.at, self.asked[:] = world, at, 0

    def __call__(self, t, ready):
        self.t = t
        if t == 0:
            return [("goal", 250, 120, [], EMPTY, True, ["target"])] * self.n
        if t == self.at:
            return [("atlas", {"kind": "place", "node": None, "anchor": {"kid": self.world.last[i], "offset": [0.0, 0.0, 1.0]}}, ["target"]) for i in range(self.n)]
        return [None] * self.n


def test_an_atlas_goal_reaches_only_the_atlas_arms_hands_and_is_logged_with_its_window_states(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    n, arms = 2, ["A", "J"]
    ids = [f"{tmp_path.name}/{x}/i{i}/b{i}" for i, x in enumerate(arms)]
    store = Store(tmp_path / "store", n, FACT)
    hands = Hands(store, Goal3(FACT, c=8, w=16), source=Stub(n, (240, 320), ids, FACT))
    seen, call = [], hands.term.__class__.__call__

    def spy(self, idx, *a):
        seen.append({int(i): bool(self.on[i]) for i in idx})
        return call(self, idx, *a)
    monkeypatch.setattr(hands.term.__class__, "__call__", spy)
    world = World(tmp_path, n, arms, hands.source, tmp_path / "atlas", ids, hands=hands, store=store)
    play.drive(Env(tmp_path, n, 90), tmp_path, 1, Tokens(), Foot(), Flow(), Dyn(), pointer=Atlas(n, world, 40), labels=Labels(n, FACT, torch.device("cpu")), store=store,
               device="cpu", film=0, samples=16, hands3d=hands, world=world)
    rows = [json.loads(x) for x in open(tmp_path / "goal3d.jsonl")]
    assert len(rows) == 1 and rows[0]["arm"] == "A" and rows[0]["body"] == 0 and rows[0]["tick"] == 40 and rows[0]["source"] == "thinker"
    kid = rows[0]["identity"]
    assert kid.startswith(ids[0] + "/") and rows[0]["ref"] == {"body": ids[0], "tick": int(kid.rsplit("/", 1)[1])}
    assert any(s.get(0) for s in seen) and not any(s.get(1) for s in seen) and all(set(s) == {0, 1} for s in seen)
    w = Disk(tmp_path / "store").win()
    assert len(w) == store.rows > 40 and (w["status"][20:] == PREDICTED).all() and (w["win"][20:] >= 0).all()
    on = w["tick"][:, 0] > 40
    assert (w["gkind"][on, 0] == POINT).all() and (w["gkind"][:, 1] == 0).all() and np.isfinite(w["goal"][on, 0]).all()
    local = [json.loads(x) for x in open(tmp_path / "local3d.jsonl")]
    assert {r["kind"] for r in local} == {"local3d", "link3d"} and any(r["kind"] == "local3d" and r["goal"] and r["goal"]["trial"] == rows[0]["trial"] for r in local)
    m = world.maps["A"]
    assert "J" not in world.maps and any(e["kind"] == "goal" for e in m.log.values()) and (tmp_path / "atlas" / "A" / "log.json").exists()
