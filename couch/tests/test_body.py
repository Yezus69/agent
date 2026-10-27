import inspect
import math
import threading
import time
from concurrent.futures import Future

import numpy as np
import pytest
import torch

from couch.agent import body, motor, player, point
from couch.agent.motor import Chunks, Dyn, Head, Proposer
from couch.agent.words import canon

BUTTONS = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"]
CAMERA = ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
FACT = [25] + [2] * 8
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


class Foot:
    def __init__(self, n):
        self.uv, self.air = torch.full((n, 2), 160.0), torch.zeros(n)

    def __call__(self, tok3, img=None):
        return torch.cat([self.uv, torch.ones(len(self.uv), 2), self.air[:, None]], 1)


class Flow:
    def carry(self, px, a, b, prev):
        return px, torch.ones(px.shape[:2])


class Words:
    def __init__(self, delay=0.0):
        self.index, self.texts, self.delay, self.lock = {}, [], delay, threading.Lock()

    def ids(self, texts):
        time.sleep(self.delay)
        with self.lock:
            for k in map(canon, texts):
                if k not in self.index:
                    self.index[k] = len(self.texts)
                    self.texts.append(k)
            return [self.index[canon(x)] for x in texts]

    def vectors(self, ids):
        return torch.stack([torch.nn.functional.normalize(torch.randn(256, generator=torch.Generator().manual_seed(1000 + int(i))), dim=0) for i in ids])

    def state(self):
        return {"texts": list(self.texts), "table": self.vectors(range(len(self.texts))) if self.texts else torch.zeros(0, 256)}

    def restore(self, state):
        self.texts = list(state["texts"])
        self.index = {text: i for i, text in enumerate(self.texts)}


class S2:
    def __init__(self, delay=None, auto=None):
        self.weekly, self.calls, self.delay, self.auto = 0, [], delay, auto

    def ask(self, text, frames=(), schema=None, effort=None, key=None, scale=2, model=None, cap=None, timeout=None, **kw):
        f = Future()
        self.calls.append({"text": text, "key": key, "f": f, "model": model})
        if self.delay is not None:
            threading.Thread(target=lambda: (time.sleep(self.delay), f.set_result(self.auto(key) if self.auto else None)), daemon=True).start()
        return f

    def cooling(self, model=None):
        return False

    def meter(self):
        if self.delay is not None:
            time.sleep(self.delay)
        return self.weekly

    def stats(self):
        return {}

    def close(self):
        pass


def plan(*steps, grades=(), hint=(-1, -1), things=()):
    return {"where": "grass", "grades": [{"step": k, "worked": w, "at_s": s, "did": d} for k, w, s, d in grades],
            "plan": [{"do": st[0], "done_when": "it is done", "within_s": st[1], "target": st[2] if len(st) > 2 else ""} for st in steps], "hint_x": hint[0], "hint_y": hint[1],
            "things": [{"name": nm, "x": x, "y": y} for nm, x, y in things], "note": "", "keep_frame": False}


def make(tmp, n=2, learn=False, shuffle=False, think=True, s2=None, words=None, dev="cpu", **kw):
    torch.manual_seed(0)
    s2, words = s2 or S2(), words or Words()
    th = body.Commands(s2, "BRIEF", n, player.Notebook(tmp / "nb"), tmp, words, read=not learn, cap=50, meter_every=3600.0) if think else None
    a = body.Body(Dyn(FACT).eval(), Foot(n), Flow(), Proposer(Head().eval(), n), n, FACT, dev, samples=16, thinker=th, words=words, learn=learn, shuffle=shuffle, run=tmp, buttons=BUTTONS, camera=CAMERA, **kw)
    return a, s2


TOK = torch.zeros(1, 15, 20, 64, dtype=torch.int8)


def toks(seed, n):
    return torch.randint(-60, 60, (n, 15, 20, 64), dtype=torch.int8, generator=torch.Generator().manual_seed(seed))


def frame(t, n):
    f = torch.zeros(n, 240, 320, 3, dtype=torch.uint8)
    f[:, 0, 0, 0], f[:, 0, 0, 1] = t % 256, t // 256
    return f


def step(a, hud=None, tok=None, first=None):
    n = a.n
    a.see(frame(a.t, n))
    a.observe(TOK.expand(n, -1, -1, -1).clone() if tok is None else tok, None, torch.tensor([[1, 4, 0, 0]] * n) if hud is None else hud, None, np.zeros(n, bool) if first is None else first)
    return a.act(None, None, None, None).sample()


def until(a, cond, limit=3000, **kw):
    while not cond():
        step(a, **kw)
        assert a.t < limit
    return a.t


def flush(a):
    a.disk.submit(lambda: None).result()
    if a.th is not None:
        a.th.disk.submit(lambda: None).result()


def test_one_decision_per_body_per_second_runs_its_chunk_open_loop_and_logs_its_propensity(tmp_path):
    a, _ = make(tmp_path, n=3, learn=True, think=False)
    hist = {}
    for t in range(body.MATURE + body.PH // 2):
        step(a)
        hist[t] = a.last.copy()
    rec = a.data[:a.ndata]
    assert len(rec) > 150 and set(np.unique((rec["t"] - rec["body"]) % body.EVERY)) == {0}
    for r in rec:
        sent = np.stack([hist[u][r["body"]] for u in range(r["t"] + 1, r["t"] + 21)])
        assert (r["exe"] == sent).all() and (r["exe"][:body.EVERY] == r["futs"][r["pick"], :body.EVERY]).all()
        greedy = 0
        assert abs(r["prop"] - (body.EPS / body.K + (1 - body.EPS) * (r["pick"] == greedy))) < 1e-6
    assert 0.2 < rec["xp"].mean() < 0.4 and (rec["pick"][~rec["xp"]] == 0).all() and rec["held"].sum() == (rec["body"] % body.HELD == body.HELD - 1).sum()


def test_consequence_labels_read_the_10_and_20_ticks_after_the_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(body, "MATURE", 60)
    a, _ = make(tmp_path, n=2, learn=True, think=False)
    hist, dark = {}, {}
    for t in range(800):
        a.foot.air[:] = torch.as_tensor([float(hist[t - 2][i, 1]) if t - 2 in hist else 0.0 for i in range(2)])
        dk = (t % 97) in (40, 41, 42, 43)
        dark[t] = dk
        step(a, hud=torch.tensor([[-1 if dk else 1, 4, 0, 0], [1, 4, 0, 0]]))
        hist[t] = a.last.copy()
    rec = a.data[:a.ndata]
    assert len(rec) > 100
    for r in rec:
        i, t0 = int(r["body"]), int(r["t"])
        air = [bool(hist[u - 2][i, 1]) if u - 2 in hist else False for u in range(t0 + 1, t0 + 21)]
        assert r["cons"][body.CONS.index("air10")] == float(any(air[:10])) and r["cons"][body.CONS.index("air20")] == float(any(air))
        fade = [dark[u] and i == 0 for u in range(t0 + 1, t0 + 21)]
        assert r["cons"][body.CONS.index("fade10")] == float(any(fade[:10])) and r["cons"][body.CONS.index("fade20")] == float(any(fade))
        land = [air[k - 1] and not air[k] for k in range(1, 20)] + ([air[0] is False and (bool(hist[t0 - 2][i, 1]) if t0 - 2 in hist else False)])
        assert r["cons"][body.CONS.index("land20")] == float(any(land))


def test_reach_goals_are_the_tokens_10_to_50_ticks_later_and_nothing_trains_before_it_matures(tmp_path, monkeypatch):
    monkeypatch.setattr(body, "MATURE", 80)
    a, _ = make(tmp_path, n=1, learn=True, think=False)
    seen = {}
    for t in range(400):
        tk = toks(t, 1)
        seen[t] = body.quads(tk)[0].half().numpy()
        step(a, tok=tk)
        assert all(a.t - 1 - int(r["t"]) >= 80 for r in a.data[:a.ndata])
    rec = a.data[:a.ndata]
    assert len(rec) > 20
    for r in rec:
        for k, h in enumerate(body.HORIZONS):
            assert r["gmask"][k] and (r["goals"][k] == seen[int(r["t"]) + h]).all() and not (r["goals"][k] == seen[int(r["t"])]).all()


def run_step(a, s2, within=5):
    c = until(a, lambda: len(s2.calls) >= 1) and s2.calls[-1]
    c["f"].set_result(plan(("walk to the red door", within)))
    until(a, lambda: a.step[0] is not None)
    return a.step[0]


def test_a_graded_step_credits_its_decisions_up_to_at_and_the_did_line_relabels_all_of_them(tmp_path, monkeypatch):
    monkeypatch.setattr(body, "MATURE", 400)
    a, s2 = make(tmp_path, n=1, learn=True)
    s = run_step(a, s2)
    sid, start = s["id"], s["start"]
    until(a, lambda: a.step[0] is None)
    end = a.ended[0][-1]["end"]
    assert a.ended[0][-1]["why"] == "time" and end - start == 50
    until(a, lambda: len(s2.calls) >= 2)
    c = s2.calls[-1]
    t_ask = int(c["key"].split(":")[2])
    assert "1. 'walk to the red door'" in c["text"]
    at_s = (t_ask - (start + 25)) / 10
    c["f"].set_result(plan(grades=[(1, "yes", at_s, "ran forward and stopped at the door")]))
    until(a, lambda: sid not in a.steps_by)
    until(a, lambda: a.ndata and a.data[:a.ndata]["t"].max() >= end)
    rec = a.data[:a.ndata]
    mine = rec[rec["step"] == sid]
    t_at = t_ask - round(at_s * 10)
    assert len(mine) == 5 and (mine["y"][mine["t"] <= t_at] == 1.0).all() and (mine["y"][mine["t"] > t_at] == -1.0).all() and (mine["t"] <= t_at).sum() in (2, 3)
    assert (mine["did"] >= 0).all() and len(set(mine["did"])) == 1 and (mine["c"] == mine["c"][0]).all() and mine["did"][0] != mine["c"][0]
    assert a.th.skills.text().startswith("- 'walk to the red door': 1 graded, yes 1")


def test_a_plan_asked_before_a_fade_is_dropped_but_its_grades_count(tmp_path, monkeypatch):
    monkeypatch.setattr(body, "MATURE", 400)
    a, s2 = make(tmp_path, n=1, learn=True)
    s = run_step(a, s2, within=3)
    sid = s["id"]
    until(a, lambda: a.step[0] is None)
    until(a, lambda: len(s2.calls) >= 2)
    c = s2.calls[-1]
    for _ in range(4):
        step(a, hud=torch.tensor([[-1, 4, 0, 0]]))
    for _ in range(3):
        step(a)
    c["f"].set_result(plan(("jump onto the ledge", 4), grades=[(1, "no", 2.0, "walked into the wall")]))
    until(a, lambda: a.counts["answer_void"] >= 1, limit=a.t + 50)
    assert a.step[0] is None and not a.queue[0] and sid not in a.steps_by
    flush(a)
    assert any(r.get("label", {}) and r["label"]["y"] == 0.0 for r in player_rows(tmp_path, "steps.jsonl") if r["id"] == sid)


def player_rows(tmp, name):
    import json
    p = tmp / "body" / name
    return [json.loads(x) for x in open(p)] if p.exists() else []


def synth(a, N, seed=0, goal="early"):
    rng = np.random.default_rng(seed)
    ch = Chunks(1, FACT, seed)
    futs = ch.gseq(N, body.K, torch.device("cpu"))
    pick = rng.integers(0, body.K, N)
    exe = futs[np.arange(N), pick]
    early = exe[:, :5, 1].any(-1).numpy()
    cmd = rng.integers(0, 2, N)
    rec = np.zeros(N, a.DEC)
    rec["t"], rec["body"], rec["step"] = np.arange(N) * 10, np.arange(N) % 8, np.arange(N) // 5
    rec["held"], rec["xp"], rec["pick"], rec["plan"], rec["eps"], rec["prop"] = rec["body"] % 4 == 3, True, pick, -1, body.EPS, body.EPS / body.K
    rec["c"], rec["y"] = cmd, np.where(cmd == 0, early, ~early).astype(np.float32)
    rec["h0"] = (rng.standard_normal((N, 256)) * 0.1).astype(np.float16)
    rec["futs"], rec["exe"] = futs.numpy().astype(np.int8), exe.numpy().astype(np.int8)
    cons = np.full((N, len(body.CONS)), np.nan, np.float32)
    cons[:, body.CONS.index("air10")] = early
    rec["cons"] = cons
    if goal == "early":
        e = np.zeros((2, body.NG), np.float16)
        e[0, 0], e[1, 1] = 1, 1
        rec["goals"][:, 1] = e[early.astype(int)]
        rec["did"] = 2 + early
    else:
        s = body.summary(exe[:, None], FACT)[:, 0].numpy()
        P = np.random.default_rng(99).standard_normal((s.shape[1], body.NG))
        g = (s - s.mean(0)) @ P
        rec["goals"][:, 1] = (g / np.linalg.norm(g, axis=1, keepdims=True)).astype(np.float16)
        rec["did"] = 2 + np.minimum(exe[:, :10, 1].sum(1).numpy(), 10)
    rec["gmask"][:, 1] = True
    a.data[:N], a.ndata, a.t = rec, N, N * 10
    a.words.ids(["jump now", "stay on the ground"] + [f"did {k}" for k in range(11)])


@pytest.mark.parametrize("shuffle", [False, True])
def test_heads_learn_what_the_a_button_does_under_each_command_and_the_shuffled_twin_cannot(tmp_path, shuffle):
    a, _ = make(tmp_path, n=8, learn=True, shuffle=shuffle, think=False, words=Words(), dev=DEV)
    synth(a, 8000)
    while a.update():
        pass
    a.check()
    g = a.gates[-1]
    if not shuffle:
        assert g["c_auc_ctrl"] > 0.8 and g["q_auc_ctrl"] > 0.75 and g["r_auc_ctrl"] > 0.6 and g["gate"], g
    else:
        assert g["c_auc_ctrl"] < 0.65 and g["q_auc_ctrl"] < 0.65 and not g["gate"], g
    assert g["c_auc_base"] < 0.65 and g["q_auc_base"] < 0.65, g


def test_scores_probes_and_heldout_losses_take_a_single_row(tmp_path):
    a, _ = make(tmp_path, n=8, learn=True, think=False, words=Words(), dev=DEV)
    synth(a, 400)
    one = a.data[:a.ndata][a.data[:a.ndata]["held"]][:1]
    assert a.scores(a.base.eval(), one)["q"].shape == (1, body.K)
    a.ndata = 1
    a.data[0] = one[0]
    a.probe()
    assert a.heldout(a.base.eval(), a.data[:1]) == {}


def test_no_per_candidate_term_survives_without_the_goal_or_the_words():
    torch.manual_seed(0)
    h = body.Heads().eval()
    x = torch.randn(1, body.K, body.NX).expand(64, -1, -1)
    r = h.r(x, torch.randn(64, body.NG), torch.rand(64), train=True)
    q = h.q(x, torch.randn(64, body.NC), train=True)
    for s in (r, q):
        assert s.std() > 1e-3 and s.mean(0).abs().max() < 1e-4 * float(s.std()) * 100, (float(s.std()), float(s.mean(0).abs().max()))


def goal_ignoring(self, x, g, hz, train=False):
    return self.fR(x)[..., 0] / math.sqrt(body.E)


@pytest.mark.parametrize("arm", ["learn", "twin", "goal_ignoring"])
def test_reach_and_did_heads_beat_chance_only_by_using_their_goal(tmp_path, monkeypatch, arm):
    if arm == "goal_ignoring":
        monkeypatch.setattr(body.Heads, "r", goal_ignoring)
    if arm == "twin":
        monkeypatch.setattr(body, "RATIO", 16)
    a, _ = make(tmp_path, n=8, learn=True, shuffle=arm == "twin", think=False, words=Words(), dev=DEV)
    synth(a, 8000, goal="chunk")
    while a.update():
        pass
    a.check()
    ho, chance = a.gates[-1]["heldout"], math.log(body.K)
    assert ho["R"]["base"] >= chance - 0.05 and ho["D"]["base"] >= chance - 0.05, ho
    if arm == "learn":
        assert ho["R"]["ctrl"] < chance - 0.5 and ho["D"]["ctrl"] < chance - 0.2, ho
    elif arm == "twin":
        assert all(chance - 0.05 <= ho[h][k] <= chance + 0.1 for h in "RD" for k in ("ctrl", "base")) and not a.gates[-1]["above_chance"], ho
    else:
        assert ho["R"]["ctrl"] >= chance - 0.05, ho


def test_the_twin_steers_exactly_when_the_learn_gate_is_open(tmp_path, monkeypatch):
    (tmp_path / "learn").mkdir()
    gate = tmp_path / "learn" / "gate.json"
    gate.write_text('{"open": false}')
    a, _ = make(tmp_path, n=1, learn=True, shuffle=True, think=False)
    a.yoke = str(gate)
    a.start()
    time.sleep(0.5)
    assert a.w == 0.0
    gate.write_text('{"open": true}')
    t0 = time.time()
    while a.w == 0.0 and time.time() - t0 < 12:
        time.sleep(0.2)
    a.halt = True
    a.thread.join(10)
    assert a.w == 1.0


def held_things(pt, n=40):
    for k in range(n):
        pt.add(toks(k, 1)[0], [{"x": 100.0, "y": 50.0, "c": 0, "did": k, "body": 3, "t": 0}])


def test_the_pointer_gate_opens_steering_in_learn_and_the_twin_follows_it_on_learns_coverage(tmp_path, monkeypatch):
    (tmp_path / "learn").mkdir()
    (tmp_path / "twin").mkdir()
    gate = tmp_path / "learn" / "body" / "point_gate.json"
    learn, _ = make(tmp_path / "learn", n=1, learn=True, think=False)
    learn.pcheck()
    g = body.json.loads(gate.read_text())
    assert learn.pw == 0.0 and not g["open"] and g["coverage"] == 0.0, g
    twin, _ = make(tmp_path / "twin", n=1, learn=True, shuffle=True, think=False, yoke=str(tmp_path / "learn" / "body" / "gate.json"))
    (tmp_path / "learn" / "body" / "gate.json").write_text('{"open": false}')
    monkeypatch.setattr(point, "calibrate", lambda m, h, k=10: (float(np.quantile(m, 0.75)), None, 0.25))
    held_things(twin.pt)
    twin.pt.open = True
    twin.pcheck()
    assert twin.pw == 0.0 and math.isinf(twin.pt.thr), (twin.pw, twin.pt.thr)
    twin.start()
    time.sleep(0.5)
    assert twin.pw == 0.0 and twin.w == 0.0 and math.isinf(twin.pt.thr)
    held_things(learn.pt)
    learn.pt.open = True
    learn.pcheck()
    g = body.json.loads(gate.read_text())
    assert learn.pw == 1.0 and g["open"] and g["coverage"] == 0.25, g
    monkeypatch.setattr(point, "calibrate", lambda m, h, k=10: (math.inf, None, 0.0))
    t0 = time.time()
    while (twin.pw == 0.0 or math.isinf(twin.pt.thr)) and time.time() - t0 < 12:
        time.sleep(0.2)
    twin.halt = True
    twin.thread.join(10)
    assert twin.pw == 1.0 and twin.w == 0.0 and np.isfinite(twin.pt.thr) and (twin.pt.ho >= twin.pt.thr).mean() == 0.25, (twin.pw, twin.pt.thr)
    twin.pcheck()
    assert twin.pw == 1.0 and np.isfinite(twin.pt.thr) and twin.pt.checks[-1]["coverage_at_thr"] == 0.25 and twin.pt.checks[-1]["thr_own"] is None


def test_a_frozen_twin_steers_from_its_saved_yoked_switch_and_threshold(tmp_path, monkeypatch):
    from couch.agent import s2 as s2mod, words as wordsmod
    (tmp_path / "p" / "notebook").mkdir(parents=True)
    parent = tmp_path / "p" / "parent.pt"
    torch.save({"dyn": Dyn(FACT).state_dict(), "foot": motor.Foot().state_dict(), "flow": motor.Flow(FACT).state_dict(), "reflex": Head().state_dict()}, parent)
    twin, _ = make(tmp_path / "twin", n=1, learn=True, shuffle=True, think=False, yoke=str(tmp_path / "gate.json"))
    twin.meta = {"manifest": {"parent_path": str(parent)}}
    twin.pw, twin.pt.open, twin.pt.thr, twin.pt.cover = 1.0, False, 0.37, 0.25
    twin.save(tmp_path / "ckpt.pt")

    class Frozen(S2):
        def __init__(self, **kw):
            super().__init__()
            self.max_weekly = kw.get("max_weekly")

    monkeypatch.setattr(s2mod, "S2", Frozen)
    monkeypatch.setattr(wordsmod, "Words", lambda dev: Words())
    b = body.load(tmp_path / "ckpt.pt", 1, FACT, device="cpu", goals="think", learn=False, run=tmp_path / "read", points=1)
    assert b.pw == 1.0 and b.pt.thr == 0.37 and b.pt.cover == 0.25 and not b.pt.open, (b.pw, b.pt.thr)


def test_the_verdict_contrast_gives_every_candidate_an_equal_weighted_share_the_greedy_one_included(tmp_path, monkeypatch):
    monkeypatch.setattr(body, "RATIO", 8)
    a, _ = make(tmp_path, n=8, learn=True, think=False, words=Words(), dev=DEV)
    synth(a, 6000)
    rng = np.random.default_rng(3)
    rec = a.data[:a.ndata]
    eps = np.where(rng.random(len(rec)) < 0.5, 0.3, 0.5)
    xp = rng.random(len(rec)) < eps
    pick = np.where(xp, rng.integers(0, body.K, len(rec)), 0)
    rec["eps"], rec["xp"], rec["pick"], rec["prop"] = eps, xp, pick, eps / body.K + (1 - eps) * (pick == 0)
    seen, last, n = np.zeros(body.K), None, 0
    while a.update():
        if a.wt is not last:
            last, n = a.wt, n + 1
            np.add.at(seen, *a.wt)
    share = seen / seen.sum()
    assert n > 400
    assert abs(share[0] * body.K - 1) < 0.2 and np.abs(share * body.K - 1).max() < 0.35, share.round(4)


class Sense:
    def __init__(self, n):
        self.open, self.run0, self.queue = [[] for _ in range(n)], np.full(n, -1), []

    def step(self, t, dark, lives, mt, first):
        out = [e for e in self.queue if e["due"] <= t]
        self.queue = [e for e in self.queue if e["due"] > t]
        return out


def faded_step(a, s2, kind, paid):
    a.sense = Sense(a.n)
    s = run_step(a, s2, within=12)
    for _ in range(20):
        step(a)
    for _ in range(5):
        step(a, hud=torch.tensor([[-1, 4, 0, 0]]))
    assert a.step[0] is None and s["why"] == "faded"
    a.sense.queue.append({"body": 0, "a": s["fade"], "b": s["fade"] + 5, "kind": kind, "paid": paid, "dist": 0.5 if paid else 0.01, "life": 1, "gameover": False, "due": a.t + 2})
    for _ in range(4):
        step(a)
    return s


@pytest.mark.parametrize("kind,paid,own", [("arrival", False, "unread"), ("arrival", True, "arrival"), ("death", False, "died")])
def test_only_a_fade_into_a_new_scene_is_an_own_arrival_a_death_fails_and_other_fades_go_to_terra(tmp_path, monkeypatch, kind, paid, own):
    monkeypatch.setattr(body, "MATURE", 600)
    a, s2 = make(tmp_path, n=1, learn=True)
    s = faded_step(a, s2, kind, paid)
    assert s["own"] == own
    if own == "unread":
        assert s["id"] in a.steps_by and not s.get("final")
        until(a, lambda: len(s2.calls) >= 2)
        assert "1. 'walk to the red door'" in s2.calls[-1]["text"] and "ended: the screen faded" in s2.calls[-1]["text"]
    else:
        assert s.get("final") and s["id"] not in a.steps_by
        flush(a)
        lab = [r for r in player_rows(tmp_path, "steps.jsonl") if r["id"] == s["id"]][0]["label"]
        assert lab["y"] == (1.0 if own == "arrival" else 0.0) and lab["at"] == s["fade"] - 1


def test_a_restart_ends_the_running_step_and_nothing_from_before_it_is_offered_for_grading(tmp_path):
    a, s2 = make(tmp_path, n=1, learn=True)
    s = run_step(a, s2, within=3)
    until(a, lambda: a.step[0] is None)
    assert a.ended[0]
    a.held[0] = None
    a.queue[0] = [dict(do="jump onto the ledge", done_when="on it", within=5, c=0, ask=a.t, plan=s["plan"], k=1, hint=None)]
    step(a, first=np.ones(1, bool))
    assert a.step[0] is None and not a.queue[0] and not a.ended[0]
    until(a, lambda: len(s2.calls) >= 2)
    assert "STEPS TO GRADE (ended since your last answer; times are seconds before the NOW frame):\n- none" in s2.calls[-1]["text"]


class Box:
    def __init__(self, run, n, seconds):
        self.run, self.n, self.times, self.end = run, n, [], time.time() + seconds
        self.frame_hw, self.factors, self.buttons = (240, 320), FACT, BUTTONS

    def send(self, pads):
        self.times.append(time.perf_counter())
        if time.time() > self.end:
            (self.run / "STOP").touch()

    def recv(self):
        return frame(len(self.times), self.n).numpy()

    def step(self, pads):
        self.send(pads)
        return self.recv()

    def dones(self):
        return np.zeros(self.n, bool)

    def live(self):
        return np.ones(self.n, bool)


class Eyes:
    def __init__(self, *a, **k):
        pass

    def __call__(self, frames):
        x = frames if torch.is_tensor(frames) else torch.from_numpy(np.asarray(frames))
        return x.float().mean((1, 2, 3)), None


class Tokens:
    ready = True

    def encode(self, p):
        return torch.zeros(len(p), 15, 20, 64, dtype=torch.int8)


class Hud:
    back = 3

    def __call__(self, frames, fr, tok, d):
        n = len(frames)
        return np.tile(np.array([1, 4, 0, 0], np.int16), (n, 1)), np.ones(n, np.uint8), np.zeros((n, 4), np.int16), np.zeros(n, bool)


def test_no_tick_waits_for_a_thinker_or_an_encoder_that_take_seconds(tmp_path, monkeypatch):
    from couch.agent import play
    monkeypatch.setattr(play, "Eyes", Eyes)
    n = 4
    s2 = S2(3.0, auto=lambda key: plan(("walk to the door", 4)) if key.startswith("play") else {"notebook": "MAP: grass.", "keep": [], "assign": []})
    a, _ = make(tmp_path, n=n, learn=True, s2=s2, words=Words(2.0))
    a.loop = lambda: None
    a.th.every = 0.0
    env = Box(tmp_path, n, 14.0)
    play.live(env, tmp_path, 1, Tokens(), a, Hud(), None, None, film=0, device="cpu")
    gaps = np.diff(env.times[30:]) * 1000
    assert len(env.times) > 300 and gaps.max() < 100, (len(env.times), float(gaps.max()))
    assert any(c["key"].startswith("play") for c in s2.calls) and a.counts["steps"] + sum(1 for s in a.steps_by.values()) >= 0


def test_a_step_target_is_one_of_the_named_things_or_nothing():
    a = body.parse(plan(("walk to the red door", 5, "Red Door."), ("jump", 3, "the moon"), things=[("red door", 10, 20), ("bad", 400, 20), ("tree", -1, 5), ("red door", 30, 30)]), (240, 320))
    assert a["things"] == [{"name": "red door", "x": 10.0, "y": 20.0}], a["things"]
    assert (a["plan"][0]["target"], a["plan"][0]["tk"], a["plan"][1]["target"], a["plan"][1]["tk"]) == ("red door", 0, "", -1)
    assert body.parse(plan(("walk", 5)), (240, 320))["things"] == []


def test_terra_things_become_labels_in_pixels_on_the_ask_frame_tokens(tmp_path):
    a, s2 = make(tmp_path, n=1, learn=True)
    seen = {}

    def tick():
        seen[a.t] = toks(a.t, 1)
        step(a, tok=seen[a.t])

    while not s2.calls:
        tick()
        assert a.t < 400
    t0 = int(s2.calls[0]["key"].split(":")[2])
    for _ in range(7):
        tick()
    s2.calls[0]["f"].set_result(plan(("walk to the red door", 5, "red door"), things=[("red door", 296, 40), ("tall tree", 24, 200)]))
    while not a.pt.inbox:
        tick()
        assert a.t < t0 + 100
    tok, rows = a.pt.inbox[0]
    assert torch.equal(tok.cpu(), seen[t0][0]) and not torch.equal(tok.cpu(), seen[a.t - 1][0])
    assert [(r["x"], r["y"], r["t"], r["body"]) for r in rows] == [(296.0, 40.0, t0, 0), (24.0, 200.0, t0, 0)], rows
    a.pt.drain()
    r = a.pt.rows[:a.pt.nr]
    assert (a.pt.frames[0] == seen[t0][0].numpy()).all() and r["x"].tolist() == [296.0, 24.0] and r["y"].tolist() == [40.0, 200.0] and r["k"].tolist() == [2, 2] and r["t"].tolist() == [t0, t0]
    until(a, lambda: a.step[0] is not None)
    assert a.step[0]["target"] == "red door" and a.step[0]["tc"] == rows[0]["c"] != rows[1]["c"]


class Marker(torch.nn.Module):
    def forward(self, x, p):
        return x[:, 0].flatten(1) * 20


def marked(cell, n=1):
    tk = torch.full((n, 15, 20, 64), 30, dtype=torch.int8)
    tk[..., 0] = 0
    tk[:, cell[1], cell[0], 0] = 127
    return tk


def px(cell):
    return np.array([cell[0] * 16 + 8, cell[1] * 16 + 8], np.float32)


def steering(tmp_path, monkeypatch, marker=True, pw=1.0):
    a, s2 = make(tmp_path, n=1, learn=True)
    goals, orig = [], motor.Planner.__call__

    def rec(self, dyn, idx, tok3, prev, foot3, g, *r, **k):
        goals.append((a.t, list(idx), g.cpu().numpy().copy()))
        return orig(self, dyn, idx, tok3, prev, foot3, g, *r, **k)

    monkeypatch.setattr(motor.Planner, "__call__", rec)
    if marker:
        a.pt.net = Marker()
    a.pt.thr, a.pw = 0.0, pw
    until(a, lambda: len(s2.calls) >= 1, tok=marked((5, 3)))
    s2.calls[0]["f"].set_result(plan(("walk to the red door", 15, "red door"), things=[("red door", 88, 56)]))
    until(a, lambda: a.step[0] is not None, tok=marked((5, 3)))
    return a, goals


def test_steering_follows_the_per_tick_estimate_not_the_ask_time_point(tmp_path, monkeypatch):
    a, goals = steering(tmp_path, monkeypatch)
    step(a, tok=marked((5, 3)))
    assert a.son[0] and np.abs(a.sg[0] - px((5, 3))).max() < 2
    step(a, tok=marked((15, 11)))
    assert a.son[0] and np.abs(a.sg[0] - px((5, 3))).max() < 2
    step(a, tok=marked((15, 11)))
    assert np.abs(a.sg[0] - px((15, 11))).max() < 2
    step(a, tok=marked((0, 14)))
    assert np.abs(a.sg[0] - px((15, 11))).max() < 2
    for _ in range(5):
        step(a, tok=marked((16, 11)))
    assert np.abs(a.sg[0] - px((16, 11))).max() < 1
    t0 = a.t
    until(a, lambda: any(t >= t0 and 0 in idx for t, idx, _ in goals), tok=marked((16, 11)))
    g = [x for t, idx, x in goals if t >= t0 and 0 in idx][0]
    assert np.abs(g[0] - px((16, 11))).max() < 1, g
    a.pt.thr = 2.0
    t1 = a.t
    until(a, lambda: a.t - 1 > t1 and (a.t - 1) % body.EVERY == 0, tok=marked((16, 11)))
    g = [x for t, idx, x in goals if t > t1 and 0 in idx][-1]
    assert not a.son[0] and np.abs(g[0] - a.goal[0].numpy()).max() < 1e-3 and np.abs(g[0] - px((16, 11))).max() > 4, (g, a.goal[0])


def test_a_closed_pointer_gate_never_steers(tmp_path, monkeypatch):
    a, goals = steering(tmp_path, monkeypatch, pw=0.0)
    t0 = a.t
    for _ in range(40):
        step(a, tok=marked((15, 11)))
    flush(a)
    on = [r for r in player_rows(tmp_path, "steer.jsonl") if r["t"] >= t0]
    assert on and not any(r["on"] or r["goal"] for r in on) and a.counts["steer_ticks"] == 0 and not a.son.any()
    assert not any(np.abs(g[0] - px((15, 11))).max() < 4 for t, idx, g in goals if t >= t0), goals


class Prefer(torch.nn.Module):
    def q(self, x, c, train=False):
        return torch.nn.functional.one_hot(torch.full((len(x),), 5), body.K).float()


@pytest.mark.parametrize("w", [0.0, 1.0])
def test_greedy_steered_decisions_replan_every_3_ticks_and_experiments_run_their_chunk_open_loop(tmp_path, monkeypatch, w):
    a, _ = steering(tmp_path, monkeypatch)
    a.w, a.ctrl = w, Prefer()
    hist, chunks = {}, {}
    for eps in (0.0, 1.0):
        a.step[0]["eps"] = eps
        for _ in range(35):
            step(a, tok=marked((15, 11)))
            hist[a.t - 1] = a.last[0].tolist()
            chunks |= {d["t"]: d["futs"][d["pick"]].tolist() for d in a.open}
    flush(a)
    rows = player_rows(tmp_path, "steered.jsonl")
    rep = {r["t"]: r for r in rows if r["kind"] == "replan"}
    greedy = [r for r in rows if r["kind"] == "decision" and r["loop"] and r["t"] + 11 <= max(hist)]
    xp = [r for r in rows if r["kind"] == "decision" and r["xp"] and r["t"] + 11 <= max(hist)]
    assert len(greedy) >= 2 and len(xp) >= 2 and all(not r["xp"] and r["pick"] == 0 for r in greedy), rows
    for r in greedy:
        for k, us in ((3, (1, 2, 3)), (6, (1, 2, 3)), (9, (1,))):
            assert r["t"] + k in rep, (r, sorted(rep))
            assert [hist[r["t"] + k + u] for u in us] == rep[r["t"] + k]["pads"][:len(us)]
    for r in xp:
        assert not any(r["t"] + k in rep for k in range(1, body.EVERY))
        assert [hist[r["t"] + u] for u in range(1, body.EVERY + 1)] == chunks[r["t"]][:body.EVERY]


def test_a_replan_skipped_on_a_low_confidence_tick_runs_on_the_next_steered_tick(tmp_path, monkeypatch):
    a, _ = steering(tmp_path, monkeypatch)
    a.pt.thr, a.step[0]["eps"] = 0.5, 0.0
    until(a, lambda: a.closed[0] and a.buf_t[0] == a.t - 1, tok=marked((15, 11)))
    d, hist, n0 = int(a.buf_t[0]), {}, a.counts["steer_exec"]
    unsure = marked((15, 11))
    unsure[:, 2, 2, 0] = unsure[:, 12, 2, 0] = 127
    for k in range(1, 9):
        step(a, tok=unsure if k == 3 else marked((15, 11)))
        hist[a.t - 1] = a.last[0].tolist()
    flush(a)
    rep = {r["t"]: r for r in player_rows(tmp_path, "steered.jsonl") if r["kind"] == "replan" and d < r["t"] < d + body.EVERY}
    assert sorted(rep) == [d + 4, d + 7], sorted(rep)
    assert [hist[d + 4 + u] for u in (1, 2, 3)] == rep[d + 4]["pads"]
    assert a.counts["steer_exec"] - n0 == 7, a.counts["steer_exec"] - n0


def test_the_pad_loop_never_waits_for_pointer_training(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    try:
        pad_loop(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(threads)


def pad_loop(tmp_path, monkeypatch):
    slow = point.xent
    monkeypatch.setattr(point, "xent", lambda lg, y: (time.sleep(0.4), slow(lg, y))[1])
    a, _ = steering(tmp_path, monkeypatch, marker=False)
    for k in range(40):
        a.pt.add(toks(k, 1)[0], [{"x": 100.0, "y": 50.0, "c": 0, "did": 1000 + k, "body": k % 3, "t": 0}, {"x": 200.0, "y": 150.0, "c": 1, "did": 1000 + k, "body": k % 3, "t": 0}])
    a.update = lambda: False
    a.start()
    times, end = [], time.time() + 4.0
    while time.time() < end:
        t1 = time.perf_counter()
        step(a, tok=marked((15, 11)))
        times.append(time.perf_counter() - t1)
    a.halt = True
    a.thread.join(10)
    assert a.pt.steps >= 2 and a.counts["steer_ticks"] >= 20 and max(times) < 0.25, (a.pt.steps, a.counts["steer_ticks"], max(times))


@pytest.mark.parametrize("xp", [None, (0.05, 0.05)])
def test_the_experiment_share_is_set_per_run_and_a_failed_kind_takes_its_own(tmp_path, xp):
    a, s2 = make(tmp_path, n=1, **({"xp": xp} if xp else {}))
    want = xp or (body.EPS, body.EPS_FAIL)
    assert "xp" in inspect.signature(body.load).parameters
    s = run_step(a, s2)
    assert s["eps"] == want[0]
    a.th.skills.failed = lambda do: True
    a.queue[0].append(dict(s, hint=None))
    a.begin(0, a.t)
    assert a.step[0]["eps"] == want[1]
