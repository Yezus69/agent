import json
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent import chain, loop, motor, play
from couch.agent import stub_learner as stub

BUTTONS = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"]
FACT = [25] + [2] * 8


class Env:
    def __init__(self, run, n, stop):
        self.run, self.n, self.stop, self.sent = run, n, stop, []
        self.frame_hw, self.factors, self.buttons = (240, 320), FACT, BUTTONS

    def send(self, pads):
        self.sent.append(np.array(pads).copy())
        if len(self.sent) >= self.stop:
            (self.run / "STOP").touch()

    def recv(self):
        t = len(self.sent)
        return np.stack([np.full((240, 320, 3), (7 * t + 13 * i) % 200 + 20, np.uint8) for i in range(self.n)])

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
        return (p.round() % 100).to(torch.int8)[:, None, None, None].expand(len(p), 15, 20, 64).contiguous()


class Hud:
    back, t = 3, -1

    def __call__(self, frames, fr, tok, d):
        n, self.t = len(frames), self.t + 1
        return np.tile(np.array([1, 4, 0, 0], np.int16), (n, 1)), np.ones(n, np.uint8), np.zeros((n, 4), np.int16), (np.arange(n) == 2) & (self.t == 21)

    def once(self, frames, fr, tok):
        return np.tile(np.array([1, 4, 0, 0], np.int16), (len(frames), 1))


class Foot:
    def __call__(self, tok3, img):
        return torch.zeros(len(tok3), 5)


class Agent(stub.Stub):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.level, self.log, self.shapes = 2.0, [], []

    def encode_goal(self, tok, thumb, hud):
        self.shapes.append((tuple(tok.shape), tuple(thumb.shape), tuple(hud.shape)))
        return super().encode_goal(tok, thumb, hud)

    def act(self, h, z, goal, left):
        dist, sample = super().act(h, z, goal, left), None
        draw = dist.sample

        def keep():
            out = draw()
            self.log.append(out.clone())
            return out
        dist.sample = keep
        return dist


def forbid(monkeypatch):
    def no(*a, **k):
        raise AssertionError("the learner loop constructed a planner, chain, loop or program object")
    for mod, name in ((motor, "Planner"), (motor, "Chunks"), (motor, "Program"), (motor, "Asks"), (chain, "ChainPointer"), (loop, "Loop")):
        monkeypatch.setattr(getattr(mod, name), "__init__", no)


def test_learner_loop_goal_pad_and_store(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    forbid(monkeypatch)
    n = 4
    env, agent = Env(tmp_path, n, 30), Agent(n, FACT, "cpu", 0)
    (tmp_path / "commands.jsonl").write_text(json.dumps({"tick": 5, "body": 1, "goal": "b0-0", "deadline": 8, "source": "script"}) + "\n")
    store = motor.Store(tmp_path / "store", n, FACT, extra=True)
    play.live(env, tmp_path, 1, Tokens(), agent, Hud(), Foot(), store, film=1, device="cpu")
    rows = [json.loads(line) for line in open(tmp_path / "goals.jsonl")]
    assert [(r["kind"], r["body"], r["tick"], r.get("why")) for r in rows] == [("command", 1, 5, None), ("end", 1, 13, "deadline")]
    lefts = [int(l[1]) for _, l in agent.seen]
    assert lefts[6:14] == list(range(8, 0, -1)) and lefts[5] == 0 and lefts[14] == 0
    goals = [g[1] for g, _ in agent.seen]
    assert all(g.abs().sum() > 0 for g in goals[6:14]) and goals[5].abs().sum() == 0 and goals[14].abs().sum() == 0
    assert ((1, 5, 15, 20, 64), (1, 5, 72, 96, 3), (1, 5, 4)) in agent.shapes
    assert rows[0]["ref"]["id"] == "b0-0" and abs(int(play.Keys.get(play.Keys(tmp_path, n), "b0-0").mean()) - 27) <= 1
    sent = np.stack(env.sent[1:])
    assert (sent == torch.stack(agent.log).numpy()).all()
    assert (sent[:, :, 1:].sum((0, 1)) > 0).all()
    pad, prob, ack, hud, thumb = (store.view(c) for c in ("pad", "prob", "ack", "hud", "thumb"))
    k = len(pad)
    assert k == len(sent) and (pad == sent).all() and (ack["ok"][:-1] == 1).all() and (ack["ok"][-1] == 0).all() and (ack["act_ns"] >= ack["obs_ns"]).all()
    arch = [json.loads(line) for line in open(tmp_path / "store" / "commands.jsonl")]
    assert arch == [{"body": 1, "row": 6, "deadline": 8, "goal": {"store": str(tmp_path / "store"), "row": 0, "body": 0}, "tick": 5, "source": "script", "name": ""}]
    blob = (tmp_path / "store" / "thumb.dat").read_bytes()
    flag = store.view("flag")
    assert flag[17, 2] & 4 and (flag & 4).sum() == 4 and json.loads(open(tmp_path / "events.jsonl").readlines()[-1])["kind"] in ("death", "reset", "cut")
    assert thumb.shape == (k, n, 2) and motor.unjpeg(blob, thumb[3, 2]).shape == (72, 96, 3) and (hud[..., 1] == 4).all()
    assert np.isfinite(prob).all() and (prob < 0).all()


class S2:
    weekly, secs, log = 0, [], None

    def __init__(self):
        self.texts = []

    def ask(self, text, pics, **kw):
        from concurrent.futures import Future
        self.texts.append(text)
        ids = text.rsplit(": ", 1)[1].split(", ")
        f = Future()
        f.set_result({"worked": "unclear", "where": "grass", "goal": ids[0], "for": "body", "deadline": 20, "name": "the spot", "expect": "", "note": "", "keep_frame": False,
                      "try": {"segments": [{"stick": "angle", "angle": 90, "tilt": "full", "buttons": ["A"], "ticks_min": 2, "ticks_max": 4}], "point": None}})
        return f

    def meter(self):
        return 0

    def stats(self):
        return {}


def test_thinker_goal_protocol(tmp_path, monkeypatch):
    from couch.agent.player import Commander, Notebook
    monkeypatch.setattr(play, "Eyes", Eyes)
    forbid(monkeypatch)
    n, s2 = 4, S2()
    env, agent = Env(tmp_path, n, 60), Agent(n, FACT, "cpu", 0)
    lib = play.Library(play.Keys(tmp_path, n))
    thinker = Commander(s2, "brief", n, Notebook(tmp_path / "notebook"), lib, every=30, gap=5)
    play.live(env, tmp_path, 1, Tokens(), agent, Hud(), Foot(), None, thinker, lib, film=0, device="cpu")
    rows = [json.loads(line) for line in open(tmp_path / "goals.jsonl")]
    cmds, ends = [r for r in rows if r["kind"] == "command"], [r for r in rows if r["kind"] == "end"]
    assert cmds and all(r["source"] == "thinker" and r["deadline"] == 20 and r["name"] == "the spot" for r in cmds)
    assert cmds[0]["try"] == {"segments": [{"stick": 90.0, "tilt": "full", "buttons": ["A"], "ticks": [2, 4]}], "point": None}
    assert {e["why"] for e in ends} <= {"deadline", "censored"} and any(e["why"] == "deadline" and e["ticks"] == 20 for e in ends)
    has = np.zeros((60, n), int)
    for c in cmds:
        e = next(e for e in ends if e["body"] == c["body"] and e["tick"] >= c["tick"])
        has[c["tick"] + 1:e["tick"] + 1, c["body"]] = 1
    assert has.sum(1).max() <= n // 2
    assert any("deadline" in t.split("HINDSIGHT")[1].split("LAST DECISIONS")[0] for t in s2.texts)


def test_goal_try_family(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    forbid(monkeypatch)
    n = 2
    env, agent = Env(tmp_path, n, 40), Agent(n, FACT, "cpu", 0)
    agent.level, agent.err = -1.0, torch.arange(n, dtype=torch.float32)
    fam = {"segments": [{"stick": 90, "tilt": "full", "buttons": ["A"], "ticks": [3, 3]}, {"stick": "none", "buttons": ["Z"], "ticks": [2, 2]}], "rate": [10.0, 10.0]}
    (tmp_path / "commands.jsonl").write_text(json.dumps({"tick": 2, "body": 1, "goal": "b0-0", "deadline": 30, "try": fam}) + "\n")
    store = motor.Store(tmp_path / "store", n, FACT, extra=True)
    play.live(env, tmp_path, 1, Tokens(), agent, Hud(), Foot(), store, film=0, device="cpu")
    rows = [json.loads(line) for line in open(tmp_path / "goals.jsonl")]
    tries = [r for r in rows if r["kind"] == "try"]
    assert tries[0]["tick"] == 3 and tries[0]["params"]["ticks"] == [3, 2] and [r["why"] for r in rows if r["kind"] == "end"] == ["deadline"]
    sent = np.stack(env.sent[1:])
    assert (sent[4:7, 1, 0] == 14).all() and (sent[4:7, 1, 1] == 1).all() and (sent[7:9, 1, 0] == 12).all() and (sent[7:9, 1, 3] == 1).all() and not sent[4:9, 1][:, [2, 4, 5, 6, 7, 8]].any()
    prob, err = store.view("prob"), store.view("err")
    assert np.isnan(prob[4:9, 1].astype(np.float32)).all() and np.isfinite(prob[4:9, 0].astype(np.float32)).all() and (err[:, 1] == 1).all()
    assert any(json.loads(line).get("kind") == "xp" and json.loads(line)["tick"] == 4 for line in open(tmp_path / "experiments.jsonl"))
    plan = np.fromfile(tmp_path / "plan.bin", play.ROW).reshape(-1, n)
    assert (plan["flag"][:, 1] & play.XP).any() and not (plan["flag"][:, 0] & play.XP).any()
    clips = sorted((tmp_path / "clips").glob("b0_0_b1_a*.npz"))
    assert clips and json.loads((tmp_path / "clips" / "manifest_0001.json").read_text())["clips"]


def test_stub_save_resume_identical(tmp_path):
    a = stub.load("stub", 3, FACT, "cpu", 1)
    tok, th, hud = torch.randint(-50, 50, (3, 15, 20, 64), dtype=torch.int8), torch.randint(0, 255, (3, 72, 96, 3), dtype=torch.uint8), torch.zeros(3, 4)
    pad, first = torch.zeros(3, 9, dtype=torch.long), torch.zeros(3, dtype=torch.bool)
    for _ in range(3):
        a.observe(tok, th, hud, pad, first)
        a.act(*a.observe(tok, th, hud, pad, first), torch.zeros(3, 64), torch.zeros(3, dtype=torch.long)).sample()
    a.save(tmp_path / "s.pt")
    b = stub.load(str(tmp_path / "s.pt"), 3, FACT, "cpu", 9)
    for _ in range(5):
        ha, hb = a.observe(tok, th, hud, pad, first)[0], b.observe(tok, th, hud, pad, first)[0]
        assert torch.equal(ha, hb)
        g = torch.zeros(3, 64)
        assert torch.equal(a.act(ha, None, g, pad[:, 0]).sample(), b.act(hb, None, g, pad[:, 0]).sample())


def test_eval_goals_lag_scoring(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_goals", Path(__file__).resolve().parents[2] / "scripts" / "eval_goals.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    T, n = 200, 2
    pos = np.zeros((T, n, 3), np.float32)
    pos[15:40, 0, 0] = 1000.0
    pos[:, 1, 0] = 1000.0
    (tmp_path / "telem").mkdir()
    hp = np.full((T, n), 0x880, np.int16)
    hp[30, 0] = 0
    np.savez(tmp_path / "telem" / "t00000000.npz", level=np.full((T, n), 16, np.int16), pos=pos, health=hp, action=np.ones((T, n), np.uint32), stars=np.zeros((T, n), np.int16))
    rows = [{"kind": "command", "body": 0, "tick": 20, "goal": "g0", "ref": {"run": "x", "body": 0, "tick": 10, "lag": 10}, "deadline": 40, "target": {"body": 0, "tick": 10}},
            {"kind": "end", "body": 0, "tick": 60, "goal": "g0", "why": "deadline"},
            {"kind": "command", "body": 0, "tick": 100, "goal": "g1", "ref": {"run": "x", "body": 0, "tick": 90, "lag": 10}, "deadline": 20},
            {"kind": "command", "body": 1, "tick": 20, "goal": "g2", "ref": {"run": "x", "body": 0, "tick": 10, "lag": 10}, "deadline": 40, "target": {"body": 0, "tick": 10}}]
    (tmp_path / "goals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ts = ev.trials(tmp_path, "lag", {}, ev.telemetry(tmp_path))
    assert [(t["body"], t["out"], t["success"], t["shortcut"]) for t in ts] == [(0, "opportunity", False, True), (0, "initially", True, False), (1, "opportunity", False, False)]
    args = type("A", (), {"run": [f"a={tmp_path}", f"b={tmp_path}"], "mode": "lag", "sets": "", "candidate": "a", "controls": "b", "ckpt": "", "ckpt_for": "", "sheets": "", "seed": 0})()
    res, _ = ev.cmd_score(args)
    g = res["arms"]["a"]["goals"]["lag10"]
    assert (g["opportunities"], g["success"], g["death_shortcuts"], g["initially_satisfied_excluded"]) == (2, 0, 1, 1) and res["comparisons"]["a vs b"]["macro"]["delta"] == 0.0
