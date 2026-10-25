import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np

from couch.agent import attempts as at
from couch.agent import motor, play
from test_play_learner import FACT, Agent, Env, Eyes, Foot, Hud, Tokens, forbid


class Timed(Env):
    def send(self, pads):
        time.sleep(0.01)
        self.times = getattr(self, "times", []) + [time.time()]
        super().send(pads)


class DeathHud(Hud):
    def __call__(self, frames, fr, tok, d):
        hv, meter, count, _ = super().__call__(frames, fr, tok, d)
        return hv, meter, count, (np.arange(len(frames)) == 1) & (self.t == 40)


class Hop(Foot):
    k = 0

    def __call__(self, tok3, img):
        import torch
        self.k += 1
        out = torch.zeros(len(tok3), 5)
        out[:, 4 if self.k % 10 < 3 else 3], out[:, 2], out[:, 1] = 1, 1, 1000 - 10 * self.k
        return out


class Clock(at.Fake):
    def ask(self, text, frames=(), **kw):
        self.starts = getattr(self, "starts", []) + [time.time()]
        return super().ask(text, frames, **kw)


def test_attempt_rows_deaths_and_async_judge(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    forbid(monkeypatch)
    n = 2
    env, agent = Timed(tmp_path, n, 120), Agent(n, FACT, "cpu", 0)
    agent.level, agent.err = -1.0, torch_err(n)
    fam = {"segments": [{"stick": 90, "tilt": "full", "buttons": ["A"], "ticks": [3, 3]}, {"stick": "none", "buttons": ["Z"], "ticks": [2, 2]}], "rate": [10.0, 10.0]}
    (tmp_path / "commands.jsonl").write_text("".join(json.dumps({"tick": 2, "body": b, "goal": "b0-0", "deadline": 100, "try": fam, "note": "pound the post"}) + "\n" for b in range(n)))
    store = motor.Store(tmp_path / "store", n, FACT, extra=True)
    prim, aud = Clock(0.5), at.Fake(0.5, seed=1)
    judge = at.Judge(prim, "fake", cap=4, random=2, audit=aud, audit_model="fake_audit", audit_hour=100, audit_max=1, flight=2, frames=10)
    t0 = time.time()
    play.live(env, tmp_path, 1, Tokens(), agent, DeathHud(), Hop(), store, film=0, device="cpu", share=1.0, judge=judge)
    rows = at.read(tmp_path)
    base = [json.loads(line) for line in open(tmp_path / "attempts.jsonl") if "end" in json.loads(line)]
    assert len(base) == len(rows) > 10 and all(list(r)[:9] == ["id", "body", "goal", "row0", "row1", "end", "reward", "word", "judge"] and r["judge"] == "own" and r["reward"] == r["own_reward"] for r in base)
    tries = [json.loads(line) for line in open(tmp_path / "goals.jsonl") if json.loads(line)["kind"] == "try"]
    assert sorted(r["id"] for r in rows) == sorted(f"{t['goal']}#{t['attempt']}" for t in tries) and len({r["id"] for r in rows}) == len(rows)
    pad = store.view("pad")
    for r in rows:
        assert r["row1"] - r["row0"] + 1 == len(r["pads"]) and (pad[r["row0"]:r["row1"] + 1, r["body"]] == np.array(r["pads"]).reshape(-1, len(FACT))).all()
        assert r["end"] in ("chunk", "death", "deadline", "censored")
        assert r["end"] != "chunk" or len(r["pads"]) == 5 and "land" in r["flags"] and r["own_landed"] and r["reward"] == 1.0 and r["word"] == "landed_higher" and r["event_row"] == r["event"] > r["tick0"]
    died = [json.loads(line)["tick"] for line in open(tmp_path / "events.jsonl") if json.loads(line)["kind"] == "death"]
    assert died == [39]
    dead = [r for r in rows if r["end"] == "death"]
    assert dead and all(r["body"] == 1 and r["death_tick"] == 36 and r["tick1"] + at.AFTER >= 36 for r in dead)
    assert all(r["tick1"] + at.AFTER < 36 for r in rows if r["body"] == 1 and r["end"] == "chunk") and max(r["tick0"] for r in rows if r["body"] == 1) <= 40
    picked = [r for r in rows if r["lane"]]
    assert 0 < len(picked) <= 4 and sum(r["lane"] == "random" for r in picked) <= 2 and all(r["sampled_random"] == (r["lane"] == "random") for r in rows)
    assert all(r["vlm"]["verdict"] in ("success", "partial", "fail", "abstain") and r["vlm"]["judge"] == "fake" and r["vlm"]["reward"] == at.REWARD.get(r["vlm"]["verdict"]) for r in picked)
    assert not any(r["vlm"] for r in rows if not r["lane"])
    assert sum(r["audit"] is not None for r in rows) == 1 and next(r for r in rows if r["audit"])["audit"]["judge"] == "fake_audit"
    calls = [json.loads(line) for line in open(tmp_path / "judge" / "calls.jsonl")]
    assert len(calls) == len(picked) + 1 and all(1 <= len(c["images"]) <= 6 and all(Path(p).exists() for p in c["images"]) and "GOAL" in c["prompt"] and "pound the post" in c["prompt"] for c in calls)
    loop = env.times[-1] - env.times[0]
    assert any(s < t < s + 0.5 for s in prim.starts for t in env.times) and loop < 0.5 * len(picked) + 2.0


def torch_err(n):
    import torch
    return torch.arange(n, dtype=torch.float32)


def feed(att, tick, p, cmd=True, meter=1, died=False, own=False, busy=False, pad=(12, 0)):
    att.sense(tick, np.array([tick == 0]), np.array([died]), np.array([meter]))
    att.step(tick, np.array([own]), np.array([busy]), np.array([pad]), np.array([0.0]), None, np.array([[1, 4, int(tick >= 155), 0]]), np.array([p]), np.array([cmd]), ["g"])


def test_death_dating_window_and_return(tmp_path):
    att = at.Attempts(tmp_path, 1, base=5, tick0=0, late=29)
    att.goal(0, "g", "spot", "note", np.zeros((240, 320, 3), np.uint8))
    p = lambda t: 0.1 + 0.001 * (t % 100) if t < 170 else (0.95 if t >= 400 else 0.0)
    for t in range(0, 460):
        if t in (150, 300):
            att.begin(0, t, "g", 1 + (t == 300), p(t), tmp_path / "c.npz", 10)
        feed(att, t, p(t), meter=255 if 170 <= t <= 200 or 335 <= t <= 340 else 1, died=t in (240, 380), own=151 <= t <= 160 or 301 <= t <= 310, busy=150 <= t <= 159 or 300 <= t <= 309)
    rows = sorted(at.read(tmp_path), key=lambda r: r["tick0"])
    assert [(r["end"], r.get("death_tick"), r["row0"], r["row1"], len(r["pads"]), r["near"]) for r in rows] == [("death", 170, 156, 165, 10, False), ("chunk", None, 306, 315, 10, False)]
    assert [(r["own_hud"], r["event"], r["event_row"], r["word"], r["reward"], "hud" in r["flags"]) for r in rows] == [({"coin_rise": 155}, 155, 160, "grounded", 0.0, True), ({}, None, None, "grounded", 0.0, False)]
    back = [json.loads(line) for line in open(tmp_path / "returns.jsonl")]
    assert [(r["death_tick"], r["arrive_tick"], r["secs"]) for r in back] == [(170, 400, 23.0), (335, 400, 6.5)]


def test_judge_lanes_and_cap(tmp_path):
    now = [1000.0]
    j = at.Judge(at.Fake(0), "fake", cap=5, random=3, clock=lambda: now[0], flight=1)
    j.start(tmp_path)
    lanes = []
    for k in range(200):
        now[0] += 5
        lanes.append(j.select({"near": k % 3 == 0}, ["err"] if k % 5 == 0 else [])[0])
    assert lanes.count("random") == 3 and lanes.count("near") + lanes.count("flag") == 2
    now[0] += 3601
    assert j.select({"near": True}, [])[0] in ("random", "near")
    j.close(0)


def test_attempts_eval_numbers(tmp_path):
    spec = importlib.util.spec_from_file_location("attempts_eval", Path(__file__).resolve().parents[2] / "scripts" / "attempts_eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    T, n = 2000, 2
    pos = np.tile(np.array([560.0, 768.0, 1920.0], np.float32), (T, n, 1))
    pos[:, 1, 0] = 5000.0
    pos[900:, 1, 0] = 760.0
    act, hp = np.full((T, n), 0x04000440, np.uint32), np.full((T, n), 0x880, np.int16)
    for t in (115, 330, 505):
        pos[t, 0], act[t, 0] = (260.0, 800.0, 1920.0), ev.GP_LAND
    pos[415, 1] = (300.0, 960.0, 1920.0)
    hp[600:700, 1] = 0
    (tmp_path / "telem").mkdir()
    np.savez(tmp_path / "telem" / "t00000000.npz", level=np.full((T, n), 9, np.int16), pos=pos, health=hp, action=act, stars=np.zeros((T, n), np.int16))
    spec = [(0, 100, "random", "success", "success", 1.0), (0, 200, "random", "fail", "success", 0.0), (0, 300, "random", "fail", None, 1.0), (1, 100, "flag", "success", None, 0.0),
            (1, 200, "random", "abstain", None, 0.0), (1, 300, "random", "partial", None, 0.0), (1, 400, None, None, None, 1.0), (0, 500, "random", "success", "success", 0.0)]
    (tmp_path / "clips").mkdir()
    jp = [cv2.imencode(".jpg", np.full((240, 320, 3), 40 * k, np.uint8))[1].tobytes() for k in range(6)]
    with open(tmp_path / "attempts.jsonl", "w") as fh:
        for k, (b, t, lane, v, au, own) in enumerate(spec):
            clip = tmp_path / "clips" / f"a{k}.npz"
            if k < 2:
                np.savez(clip, tick=np.arange(t - 30, t + 61, 18), jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]))
            fh.write(json.dumps({"id": f"g#{k}", "body": b, "goal": "g", "row0": t, "row1": t + 10, "end": "death" if k == 5 else "chunk", "reward": own, "word": "w", "judge": "own", "own_reward": own,
                                 "own_word": "landed_higher" if own else "grounded", "own_hud": {}, "tick0": t, "tick1": t + 10, "clip": str(clip), "lane": lane, "sampled_random": lane == "random", "q": 1.0,
                                 "vlm": None, "audit": None}) + "\n")
            if v:
                fh.write(json.dumps({"id": f"g#{k}", "vlm": {"verdict": v, "reward": at.REWARD.get(v), "word": "w", "judge": "local"}}) + "\n")
            if au:
                fh.write(json.dumps({"id": f"g#{k}", "audit": {"verdict": au, "judge": "sol"}}) + "\n")
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / "calls.jsonl").write_text("".join(json.dumps({"tag": tag, "secs": 1.0, "meter0": m0, "meter1": m1}) + "\n" for tag, m0, m1 in [("vlm", None, None)] * 7 + [("audit", 10, 10), ("audit", 10, 11), ("audit", 11, 11)]))
    (tmp_path / "returns.jsonl").write_text("".join(json.dumps({"body": 1, "secs": s}) + "\n" for s in (20.0, 40.0, None)))
    (tmp_path / "log.jsonl").write_text(json.dumps({"minutes": 30.0, "tick": T, "start_tick": 0}) + "\n")
    res = ev.main(["--run", f"x={tmp_path}", "--boot", "200"])
    r = res["arms"]["x"]
    assert (r["attempts"], r["vlm"]["judged"], r["deaths_per_attempt"][0], r["vlm"]["abstain_rate"], r["vlm"]["judged_per_hour"], r["own"]["success_rate"][0]) == (8, 7, 0.125, round(1 / 7, 4), 14.0, 0.375)
    v = r["vlm"]["random"]
    assert (v["judged"], v["answered"], v["success_rate"][0]) == (6, 5, 0.4) and abs(r["attempts_per_body_hour"] - 8 / (2 * T / 36000)) < 0.01
    P, Q = r["telemetry"]["pound"], r["telemetry"]["top"]
    third = round(2 / 3, 4)
    assert (P["vlm"]["precision"], P["vlm"]["recall"], P["vlm_random"]["precision"], P["vlm_random"]["recall"], P["own"]["precision"], P["own"]["recall"]) == (third, third, 1.0, third, third, third)
    assert (Q["own"]["precision"], Q["own"]["recall"], Q["own"]["claimed"], Q["own"]["positives"]) == (round(1 / 3, 4), 1.0, 3, 1)
    assert P["random_negatives"] == {"own": [1, 4], "vlm": [1, 2]} and P["per_body"]["vlm"]["1"]["claimed"] == 1 and P["per_hour"]["own"]["0"]["n"] == 8
    assert (P["audit"]["precision"], P["audit"]["recall"], P["own_on_audited"]["n"]) == (third, 1.0, 3)
    g = r["agreement"]
    assert (g["own_vs_vlm"]["n"], g["own_vs_vlm"]["agree"], g["vlm_vs_audit"]["agree"], g["own_vs_audit"]["agree"]) == (6, round(2 / 6, 4), third, round(1 / 3, 4))
    assert r["meter"]["audit"]["used"] == 1 and r["meter"]["vlm"]["used"] is None and r["meter"]["vlm"]["calls"] == 7
    assert r["return"]["own"] == {"deaths": 3, "returned": 2, "censored": 1, "median_s": 30.0} and r["return"]["telemetry"]["median_s"] == 30.0 and r["return"]["telemetry"]["deaths"] == 1
    assert res["sheet_rows"] == 2 and Path(res["sheet"]).exists()
