import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.agent.program import Runner, Sandbox, See
from couch.tests.test_task import BUTTONS, Eyes, FakeEnv, World

SOURCE = """PARAMS = {'gain': [0, 1], 'other': [0, 1]}
def when(see, mem, P):
    return True
def act(see, mem, P):
    return {'stick': 14, 'buttons': ['A'], 'done': True}
"""


@pytest.mark.parametrize("bad", ["import os\n", "while True:\n    pass\n", "exec('pass')\n", "x = math.__dict__\n", "x = see.__class__\n", SOURCE.replace("see, mem, P", "see: act({}, {}, {}), mem, P")])
def test_sandbox_rejects(bad):
    with pytest.raises(ValueError):
        Sandbox(bad + SOURCE)


HELPERS = SOURCE.replace("def when", "SPEED = 3\ndef push(x, y=1):\n    return x + y + SPEED\ndef when").replace("'stick': 14", "'stick': push(10)")


@pytest.mark.parametrize("bad", [HELPERS.replace("def when(see, mem, P)", "def when(see, mem)"), HELPERS.replace("def act(see, mem, P)", "def act(see, mem, P=1)"), HELPERS + "def act(see, mem, P):\n    return None\n",
                                 HELPERS.replace("    return x + y", "    def inner(z):\n        return z\n    return x + y"), HELPERS.replace("push(10)", "ghost(10)"), HELPERS + "PARAMS = {}\n", "SPEED = 3\n" + SOURCE])
def test_sandbox_helpers(bad):
    box = Sandbox(HELPERS)
    assert box.call("when", {}, {}, {}) and box.call("act", {}, {}, {})["stick"] == 14
    with pytest.raises(ValueError):
        Sandbox(bad)


def test_sandbox_budget_and_sequence_bound():
    for body in ("for i in range(256):\n        for j in range(256):\n            mem['x'] = i + j", "mem['x'] = 'x' * 1000000000"):
        box = Sandbox(SOURCE.replace("return {'stick':", body + "\n    return {'stick':"))
        with pytest.raises((TimeoutError, ValueError)):
            box.call("act", {}, {}, {"gain": 0, "other": 0})
        assert box.failures == 1


def test_cem_credit_and_resume(tmp_path):
    r = Runner(1, BUTTONS, tmp_path, rho=1, seed=6)
    r.add(SOURCE)
    initial = r.versions[0]["mean"][0]
    for t in range(24):
        r.rho = 1
        r([{}], t * 32, [False], [True])
        a = r.closed[0][-1]
        assert r.credit(0, t * 32 + 3, a["params"]["gain"])
        r.rho = 0
        r([{}], t * 32 + 31, [False], [True])
    assert r.versions[0]["attempts"] == 24 and r.versions[0]["mean"][0] > initial + .2
    mean = r.versions[0]["mean"]
    r.close()
    restored = Runner(1, BUTTONS, tmp_path)
    assert restored.versions[0]["mean"] == mean and restored.versions[0]["attempts"] == 24
    restored.close()
    assert json.loads((tmp_path / "program.jsonl").read_text().splitlines()[-1])["scored"]


def test_credit_prefers_containing_attempt_and_reset(tmp_path):
    r = Runner(1, BUTTONS, tmp_path, rho=1)
    r.add(SOURCE)
    r([{}], 0, [False], [True])
    r([{}], 1, [False], [True])
    assert r.credit(0, 0, 5) and r.credit(0, 3, 7)
    assert [a["outcome"] for a in r.closed[0]] == [5, 7]
    r([{}], 4, [True], [True])
    assert r.credit(0, 0, 2) and not r.credit(0, 35, 1)
    for t in range(5, 17):
        r([{}], t, [False], [True])
    assert r.credit(0, 4, 3) and len(r.closed[0]) > 8
    r.close()


@pytest.mark.parametrize("pipe", [False, True])
@pytest.mark.parametrize("rho", [0, 1])
def test_fly_program_and_shadow(tmp_path, monkeypatch, pipe, rho):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO
    from couch.agent.reward import Task

    w = World(1, 12)
    w.course[:] = True
    w.coins[3:] = 1
    class Chain:
        phi = near = np.zeros(1)

        def frontier(self):
            return np.zeros(1, bool)
        t = 0
        def __call__(self, *args):
            self.t += 1
            return np.full(1, 99), np.zeros(1, bool), np.zeros((1, 16)), np.zeros(1, int), [(0, 6, 7, True, False)] if self.t == 9 else []
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * .05, emb=16, hid=32)
    ppo = PPO(net, T=32)
    env = FakeEnv(w, tmp_path, 12)
    r = Runner(1, BUTTONS, tmp_path / "program", rho=rho, see=lambda *args: [{}])
    r.add(SOURCE)
    monkeypatch.setattr("couch.agent.play.roundtrip", lambda x: x)
    fly(env, tmp_path, 1, net, film=0, device="cpu", eyes=Eyes(), task=Task(1, w.read, tmp_path / "visits.jsonl", arm=1), ppo=ppo, chain=Chain(), program=r, pipe=pipe)
    if rho:
        sent = np.stack(env.sent)[int(pipe):, 0, :6]
        success = (sent == [14, 1, 0, 0, 0, 0]).all(1)
        assert success.sum() >= len(success) - r.failed
        assert r.versions[0]["score"] == 8
        for t, row in enumerate(ppo.history):
            assert not (success[t] and (row["on"].any() or row["imitate"].any()))
    else:
        assert all(row["teach_mask"].all() and row["teach"][0, :2].tolist() == [14, 1] for row in ppo.history)
        ppo.beta_on = ppo.beta_off = ppo.aux_w = 0
        before = net.stick.bias.detach().clone()
        stats = ppo.update(torch.zeros(1))
        assert stats["teach_n"] == len(ppo.buf) and net.stick.bias[14] > before[14]


def test_see_plain_coordinates():
    chain = SimpleNamespace(program_boxes={"object": np.array([[10, 20, 0, 8, 16, 24, .9]])}, program_facts={"condition": np.array([.7])})
    task = SimpleNamespace(readout={"coins": [3], "stars": [1], "lives": [4], "health": [8]})
    seen = See(lambda p: (torch.tensor([.8]), torch.tensor([[30., 40.]]), torch.tensor([10.])))(None, chain, task, [{"stick": 12, "buttons": []}], [9], [2])[0]
    assert seen["objs"]["object"]["bottom"] == 24 and seen["me"]["y"] == 40 and seen["hud"]["coins"] == 3
    json.dumps(seen)


class FakeS2:
    def __init__(self, answers=None):
        self.calls, self.threads, self.asked, self.answers = 0, 0, [], answers

    def thread(self):
        self.threads += 1
        return f"t{self.threads}"

    def ask(self, text, frames, thread=None, effort=None):
        from concurrent.futures import Future
        self.calls += 1
        self.asked.append((thread, text))
        f = Future()
        a = self.answers.pop(0) if self.answers else {"source": "import os" if self.calls == 1 else SOURCE}
        f.set_result(a)
        return f

    def close(self):
        pass


def test_coach_retry_and_competing_versions(tmp_path):
    from couch.agent.coach import Coach
    S2 = FakeS2
    s2 = S2()
    coach = Coach(s2, "brief", None, BUTTONS)
    r = Runner(1, BUTTONS, tmp_path, coach=coach)
    r.add(SOURCE)
    coach.request(r)
    coach.pending.result(10)
    coach.poll(r)
    assert s2.calls == 2 and len(r.versions) == 2
    r.close()


@pytest.mark.parametrize("hud", [False, True])
def test_verified_win_teaches_attempt(tmp_path, monkeypatch, hud):
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO
    from couch.agent.reward import Task

    w = World(1, 40)
    w.course[:] = True
    w.stars[20:] = int(hud)
    class Chain:
        phi = near = np.zeros(1)

        def frontier(self):
            return np.zeros(1, bool)
        t = 0
        def __call__(self, *args):
            self.t += 1
            return np.zeros(1), np.zeros(1, bool), np.zeros((1, 16)), np.zeros(1, int), [(0, 3, 50.0, True, False)] if self.t == 20 and not hud else []
    net = Policy(BUTTONS, torch.zeros(768), torch.randn(768, 8) * .05, emb=16, hid=32)
    ppo = PPO(net, T=64)
    env = FakeEnv(w, tmp_path, 40)
    r = Runner(1, BUTTONS, tmp_path / "program", rho=1, see=lambda *args: [{}])
    r.add(SOURCE.replace("'done': True", "'done': False"))
    monkeypatch.setattr("couch.agent.play.roundtrip", lambda x: x)
    fly(env, tmp_path, 1, net, film=0, device="cpu", eyes=Eyes(), task=Task(1, w.read, tmp_path / "visits.jsonl", arm=1), ppo=ppo, chain=Chain(), program=r, distill=30.0)
    seg = ppo.gold[-1]
    assert not ppo.sil and float(seg["tier"]) == 50 and bool(seg["imitate"].any()) and bool(seg["imitate"][-1])


def test_coach_objects_request_detectors(tmp_path):
    from couch.agent.coach import Coach
    class S2(FakeS2):
        def ask(self, text, frames, thread=None, effort=None):
            from concurrent.futures import Future
            f = Future()
            f.set_result({"source": SOURCE, "why": "t", "objects": ["the  big ball", "known", 3]})
            return f
        def close(self):
            pass
    wanted = []
    chain = SimpleNamespace(chains=[], names=["known"], lab=SimpleNamespace(want=wanted.append))
    coach = Coach(S2(), "brief", chain, BUTTONS)
    r = Runner(1, BUTTONS, tmp_path, coach=coach)
    coach.request(r)
    coach.pending.result(10)
    coach.poll(r)
    assert wanted == ["the big ball"] and len(r.versions) == 1
    r.close()


def test_weak_versions_retire(tmp_path):
    r = Runner(1, BUTTONS, tmp_path)
    r.add(SOURCE)
    r.add(SOURCE)
    r.versions[0].update(attempts=1000, hist={"0": 998, "8.0": 2})
    r.versions[1].update(attempts=40, hist={"0": 32, "8.0": 8})
    assert r.live() == [1]
    r.versions[0].update(hist={"0": 800, "8.0": 200})
    assert r.live() == [0, 1]
    r.close()


def test_top_tier_beats_many_small(tmp_path):
    r = Runner(1, BUTTONS, tmp_path)
    r.add(SOURCE)
    r.add(SOURCE)
    r.versions[0].update(attempts=1000, wins=900, hist={"0": 100, "1.0": 900})
    r.versions[1].update(attempts=40, wins=2, hist={"0": 38, "8.0": 2})
    assert r.top() == {0: 0, 1: 2} and r.live() == [1]
    r.close()
    state = json.loads((tmp_path / "programs.json").read_text())
    for v in state["versions"]:
        del v["hist"]
    (tmp_path / "programs.json").write_text(json.dumps(state))
    back = Runner(1, BUTTONS, tmp_path)
    assert [(v["attempts"], v["wins"], v["hist"]) for v in back.versions] == [(0, 0, {})] * 2 and back.top() == {0: 0, 1: 0}
    back.close()


def test_object_effects_split_attempts():
    from couch.agent.coach import effects
    a = {"trace": [[0, [100, 200, 1.0], {"ball": [105, 205, 20, 0.9]}, None, 8]], "damage": 3, "outcome": 0}
    b = {"trace": [[0, [100, 200, 1.0], {"ball": [300, 200, 20, 0.9]}, None, 8]], "damage": 0, "outcome": 4}
    e = effects([a, b])["ball"]
    assert e["near"] == {"attempts": 1, "damaged": 1.0, "won": 0.0} and e["never"] == {"attempts": 1, "damaged": 0.0, "won": 1.0}


def test_coach_retained_thread_notes_and_compact_payload(tmp_path):
    from couch.agent.coach import Coach, compact
    s2 = FakeS2([{"source": SOURCE, "notes": "the post needs three pounds"}, None, {"source": SOURCE, "notes": "second"}, {"source": SOURCE}, {"source": SOURCE}, {"source": SOURCE}, {"source": SOURCE}, {"source": SOURCE}])
    coach = Coach(s2, "brief", None, BUTTONS, turns=3)
    r = Runner(1, BUTTONS, tmp_path, coach=coach)
    for _ in range(12):
        r.add(SOURCE)
    for j, v in enumerate(r.versions):
        v["attempts"], v["hist"] = 400, {"32.0": 3 if j == 5 else 0}
    rows = compact(r)
    assert len(rows) == 12 and sum("source" in x for x in rows) <= 8 and "source" in rows[5] and "source" in rows[11]
    assert all("batch" not in x and "space" in x and x["params"]["gain"] == [0.5, 0.5] for x in rows)
    coach.request(r)
    coach.pending.result(10)
    coach.poll(r)
    assert coach.notes == "the post needs three pounds" and s2.asked[0][0] == "t1" and "notes from earlier" not in s2.asked[0][1]
    r.writer.shutdown(wait=True)
    r.writer = __import__("concurrent.futures").futures.ThreadPoolExecutor(1)
    assert json.loads((tmp_path / "notes.json").read_text())["notes"] == "the post needs three pounds"
    coach.request(r)
    coach.pending.result(10)
    coach.poll(r)
    assert [a[0] for a in s2.asked[1:3]] == ["t1", "t2"] and "the post needs three pounds" in s2.asked[2][1] and coach.notes == "second"
    assert "Per-version statistics" in s2.asked[1][1] and len(s2.asked[1][1]) < 40000
    for _ in range(3):
        coach.request(r)
        coach.pending.result(10)
        coach.poll(r)
    assert [a[0] for a in s2.asked[3:6]] == ["t2", "t2", "t3"] and coach.error is None
    fresh = Coach(FakeS2([{"source": SOURCE}]), "brief", None, BUTTONS)
    fresh.request(r)
    fresh.pending.result(10)
    assert "the post needs three pounds" not in fresh.s2.asked[0][1] and fresh.notes == "second"
    r.close()


def test_versions_retire_out_of_the_live_pool(tmp_path):
    r = Runner(1, BUTTONS, tmp_path / "program", rho=1)
    for k in range(20):
        r.add(SOURCE)
    assert len(r.versions) == 20 and len(r.live()) == 16 and r.live() == list(range(4, 20))
    r.active[0] = {"version": 0}
    r.retire(r.live())
    assert [bool(v.get("retired")) for v in r.versions[:5]] == [False, True, True, True, False] and r.versions[1]["sandbox"] is None and r.versions[0]["sandbox"] is not None
    r.active[0] = None
    r.retire(r.live())
    assert r.versions[0]["retired"] and r.stats()["retired"] == 4 and len(r.stats()["versions"]) == 16 and sorted(r.top()) == list(range(4, 20)) and r.pool == list(range(4, 20))
    from couch.agent.coach import compact

    assert [row["version"] for row in compact(r)] == list(range(4, 20))
    r.persist()
    r.writer.shutdown(wait=True)
    back = Runner(1, BUTTONS, tmp_path / "program", rho=1)
    assert len(back.versions) == 20 and back.versions[1]["retired"] and "source" not in back.versions[1] and back.live() == list(range(4, 20)) and back.pool == list(range(4, 20))
    assert (tmp_path / "program" / "programs_retired.jsonl").exists() and not (tmp_path / "program" / "program.jsonl").exists()
    r.refit(r.versions[1])
