import json
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch

from couch.agent import player, two
from couch.agent.motor import Dyn, Head, Proposer

BUTTONS = ["A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START"]
CAMERA = ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
FACT = [25] + [2] * 8


class Foot:
    def __init__(self, n):
        self.uv, self.air = torch.full((n, 2), 160.0), torch.zeros(n)

    def __call__(self, tok3, img=None):
        return torch.cat([self.uv, torch.ones(len(self.uv), 2), self.air[:, None]], 1)


class Flow:
    def __init__(self):
        self.shift, self.vis = torch.zeros(2), 1.0

    def carry(self, px, a, b, prev):
        return px + self.shift, torch.full(px.shape[:2], float(self.vis))


class S2:
    def __init__(self, delay=None):
        self.weekly, self.calls, self.delay, self.secs = 0, [], delay, []

    def ask(self, text, frames=(), schema=None, effort=None, key=None, scale=2, model=None, cap=None, timeout=None, **kw):
        f = Future()
        self.calls.append({"text": text, "frames": [np.array(x) for x in frames], "model": model, "effort": effort, "key": key, "f": f, "schema": schema})
        if self.delay is not None:
            threading.Thread(target=self.later, args=(f, key), daemon=True).start()
        return f

    def later(self, f, key):
        time.sleep(self.delay)
        f.set_result({"notebook": "MAP: grass.", "keep": [], "assign": []} if key.startswith("reflect") else answer(100, 100, tries=2))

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


def answer(x, y, kind="point", tries=1, buttons=(), edge="none", target="the spot", note=""):
    return {"worked": "unclear", "where": "grass", "kind": kind, "x": x, "y": y, "edge": edge, "target": target, "buttons": list(buttons), "tries": tries, "expect": "", "note": note, "keep_frame": False}


def make(tmp, n=2, learn=False, delay=None, samples=16, shuffle=False):
    torch.manual_seed(0)
    s2 = S2(delay)
    th = player.Thinker(s2, "BRIEF", n, two.hint_buttons(BUTTONS), player.Notebook(tmp / "nb"), tmp, read=not learn, cap=50, meter_every=3600.0)
    a = two.Two(Dyn(FACT).eval(), Foot(n), Flow(), Proposer(Head().eval(), n), n, FACT, "cpu", samples=samples, thinker=th, learn=learn, shuffle=shuffle, run=tmp, buttons=BUTTONS, camera=CAMERA)
    MADE.append(a)
    return a, s2


MADE = []
TOK = torch.zeros(1, 15, 20, 64, dtype=torch.int8)


def frame(t, n):
    f = torch.zeros(n, 240, 320, 3, dtype=torch.uint8)
    f[..., 0], f[..., 1] = t % 256, t // 256
    return f


def step(a, hud=None, first=None, tok=None):
    n = a.n
    a.see(frame(a.t, n))
    a.observe(TOK.expand(n, -1, -1, -1).clone() if tok is None else tok, None, torch.tensor([[1, 4, 0, 0]] * n) if hud is None else hud, None, np.zeros(n, bool) if first is None else first)
    return a.act(None, None, None, None).sample()


def until_asked(a, s2, k=1, i=0):
    while len(mine := [c for c in s2.calls if c["key"].startswith(f"play:{i}:")]) < k:
        step(a)
        assert a.t < 3000
    return mine[k - 1]


def rows(tmp, name):
    for x in MADE:
        for pool in (x.disk, x.th.disk if x.th is not None else None):
            try:
                pool.submit(lambda: None).result() if pool is not None else None
            except RuntimeError:
                pass
    p = Path(tmp) / "two" / name
    return [json.loads(x) for x in open(p)] if p.exists() else []


def test_frames_are_15_10_5_and_0_s_old_and_the_grid_is_seeded_at_the_ask(tmp_path):
    a, s2 = make(tmp_path)
    while a.t < 148:
        step(a)
    while a.t < 153:
        step(a, hud=torch.tensor([[-1, 4, 0, 0], [1, 4, 0, 0]]))
    c = until_asked(a, s2)
    t = a.t - 1
    ticks = [int(f[0, 0, 0]) + 256 * int(f[0, 0, 1]) for f in c["frames"]]
    assert t % 10 and ticks[-1] == t and all(abs(got - (t - back)) <= 5 for got, back in zip(ticks[:3], two.BACK))
    assert a.asks.live[0] and torch.allclose(a.asks.pts[0], a.asks.grid)
    assert "LAST DECISIONS for this body" in c["text"] and c["model"] == two.MODEL and c["effort"] == two.EFFORT


def test_the_answer_is_carried_from_the_asked_frame_not_aimed_at_its_raw_pixel(tmp_path):
    a, s2 = make(tmp_path)
    c = until_asked(a, s2)
    a.flow.shift = torch.tensor([1.0, 0.0])
    for _ in range(7):
        step(a)
    c["f"].set_result(answer(100, 100))
    step(a)
    assert a.mode[0] == two.TRY and abs(float(a.goal[0, 0]) - 108.0) < 1e-3 and abs(float(a.goal[0, 1]) - 100.0) < 1e-3


def test_an_answer_from_before_a_fade_cut_or_restart_is_dropped(tmp_path):
    a, s2 = make(tmp_path)
    c = until_asked(a, s2)
    dark = torch.tensor([[-1, 4, 0, 0], [1, 4, 0, 0]])
    for _ in range(4):
        step(a, hud=dark)
    for _ in range(2):
        step(a)
    c["f"].set_result(answer(100, 100))
    step(a)
    assert a.mode[0] != two.TRY and a.th.last[0][-1]["reports"] == ["dropped: the screen faded after the frames you saw"]


def test_a_running_try_is_never_preempted_and_the_waiting_answer_lands_after_it(tmp_path):
    a, s2 = make(tmp_path)
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100, tries=1))
    step(a)
    assert a.mode[0] == two.TRY
    c2 = until_asked(a, s2, 2)
    assert a.mode[0] == two.TRY and int(c2["key"].split(":")[2]) - int(c["key"].split(":")[2]) == two.GAP
    c2["f"].set_result(answer(250, 50, tries=1))
    for _ in range(30):
        step(a)
        assert abs(float(a.goal[0, 0]) - 100.0) < 1e-3 and a.held[0] is not None
    while a.cur[0] is not None and a.cur[0]["x"] == 100.0:
        step(a)
    assert a.mode[0] == two.TRY and abs(float(a.goal[0, 0]) - 250.0) < 1e-3
    tr = rows(tmp_path, "tries.jsonl")
    assert tr[0]["why"] == "gave_up" and tr[0]["end"] - tr[0]["start"] == two.DEADLINE


def test_off_frame_points_become_edges_lost_points_are_dropped_and_feet_points_start_no_try(tmp_path):
    a, s2 = make(tmp_path, n=1)
    c = until_asked(a, s2)
    a.flow.shift = torch.tensor([60.0, 0.0])
    for _ in range(5):
        step(a)
    c["f"].set_result(answer(100, 100))
    a.flow.shift = torch.zeros(2)
    step(a)
    assert a.mode[0] == two.EDGE and two.hands.SIDES[a.edge[0]] == "right" and "moved off screen" in a.th.last[0][-1]["reports"][0]
    c = until_asked(a, s2, 2)
    a.flow.vis = 0.0
    step(a)
    a.flow.vis = 1.0
    step(a)
    assert a.asks.map(0, 100, 100) is not None
    a.flow.vis = 0.0
    c["f"].set_result(answer(100, 100))
    step(a)
    a.flow.vis = 1.0
    assert a.mode[0] != two.TRY and "left the view before your answer arrived" in a.th.last[0][-1]["reports"][0]
    c = until_asked(a, s2, 3)
    c["f"].set_result(answer(161, 162))
    step(a)
    assert a.mode[0] != two.TRY and "already stood on the point" in a.th.last[0][-1]["reports"][0]


def test_try_outcomes_success_stall_and_queued_retries_ask_only_at_the_last_try(tmp_path):
    a, s2 = make(tmp_path, n=1)
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100, tries=3))
    a.foot.uv[0] = torch.tensor([100.0, 125.0])
    step(a)
    assert a.mode[0] == two.TRY and a.qleft[0] == 2
    while a.cur[0]["k"] == 1:
        step(a)
        assert len(s2.calls) == 1
    first = rows(tmp_path, "tries.jsonl")[0]
    assert first["why"] == "stalled" and first["end"] - first["start"] == two.STILL
    while a.cur[0]["k"] == 2:
        step(a)
        assert len(s2.calls) == 1
    assert a.cur[0]["k"] == 3
    a.foot.uv[0] = torch.tensor([160.0, 160.0])
    c2 = until_asked(a, s2, 2)
    assert int(c2["key"].split(":")[2]) - int(c["key"].split(":")[2]) == two.GAP and a.cur[0]["k"] == 3 and "NOW: try 3 of 3 at 'the spot' running for" in c2["text"]
    assert "try 1 of 3: stalled" in c2["text"] and "try 2 of 3: stalled" in c2["text"]
    a.foot.uv[0] = torch.tensor([101.0, 102.0])
    for _ in range(4):
        step(a)
    tr = rows(tmp_path, "tries.jsonl")
    assert [r["outcome"] for r in tr] == ["stalled", "stalled", "success"] and a.mode[0] == two.REFLEX
    assert a.th.last[0][-1]["reports"][-1].startswith("try 3 of 3: reached the point")


def test_a_camera_press_in_the_last_2_s_makes_a_success_pay_nothing(tmp_path):
    a, s2 = make(tmp_path, n=1)
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100))
    step(a)
    a.next[0, 1 + BUTTONS.index("C_LEFT")] = 1
    step(a)
    a.foot.uv[0] = torch.tensor([100.0, 100.0])
    for _ in range(4):
        step(a)
    assert rows(tmp_path, "tries.jsonl")[0]["outcome"] == "camera"


def test_a_fade_ends_the_try_and_own_sense_decides_death_or_arrival(tmp_path):
    a, s2 = make(tmp_path, n=1)
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100))
    step(a)
    lit, low, dark = torch.tensor([[1, 4, 0, 0]]), torch.tensor([[1, 3, 0, 0]]), torch.tensor([[-1, -1, 0, 0]])
    for _ in range(40):
        step(a, hud=lit)
    for _ in range(5):
        step(a, hud=dark)
    assert a.cur[0] is None and a.pend[0]
    for _ in range(70):
        step(a, hud=low)
    tr = rows(tmp_path, "tries.jsonl")
    assert tr and tr[-1]["outcome"] == "died" and tr[-1]["fade"] > tr[-1]["start"]
    assert "died after" in a.th.last[0][-1]["reports"][-1]


def test_asks_keep_one_call_in_flight_12_s_apart_and_staggered(tmp_path):
    a, s2 = make(tmp_path, n=3)
    for _ in range(600):
        step(a)
    by = {}
    for c in s2.calls:
        i, t = map(int, c["key"].split(":")[1:3])
        by.setdefault(i, []).append(t)
    assert sorted(by) == [0, 1, 2] and all(len(v) == 1 for v in by.values())
    assert by[0][0] >= 150 and by[2][0] >= 30
    s2.calls[0]["f"].set_result(None)
    for _ in range(200):
        step(a)
    calls = [c for c in s2.calls if c["key"].startswith("play:0:")]
    t0 = [int(c["key"].split(":")[2]) for c in calls]
    assert len(t0) == 2 and t0[1] - t0[0] >= two.GAP and "your previous answer did not arrive" in calls[1]["text"]


def test_a_read_writes_nothing_and_never_mixes_bodies(tmp_path):
    nb = tmp_path / "nb"
    book = player.Notebook(nb)
    book.rewrite("MAP: a start.", [], [], 0, ["go right", "go left"])
    before = two.book_sha(nb)
    a, s2 = make(tmp_path, n=2)
    for k, (i, phrase) in enumerate(((0, "red thing"), (1, "blue thing"))):
        while not any(c["key"].startswith(f"play:{i}:") for c in s2.calls):
            step(a)
        c = next(c for c in s2.calls if c["key"].startswith(f"play:{i}:"))
        c["f"].set_result(answer(100, 100, target=phrase, note="a durable fact"))
        step(a)
    for _ in range(400):
        step(a)
    a.stop()
    assert two.book_sha(nb) == before and not (nb / "notes.jsonl").exists()
    texts = {i: [c["text"] for c in s2.calls if c["key"].startswith(f"play:{i}:")] for i in (0, 1)}
    assert len(texts[0]) >= 2 and len(texts[1]) >= 2
    assert all("blue thing" not in t for t in texts[0]) and all("red thing" not in t for t in texts[1]) and "red thing" in texts[0][-1]
    assert "OBJECTIVE FOR THIS BODY (from your last notebook rewrite): go right" in texts[0][-1]


def test_every_call_plays_and_reflects_with_the_one_model(tmp_path):
    a, s2 = make(tmp_path, n=1, learn=True)
    a.th.every = 0.0
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100, note="the door opens"))
    for _ in range(60):
        step(a)
        if any(x["key"].startswith("reflect") for x in s2.calls):
            break
    time.sleep(1.0)
    keys = [c["key"].split(":")[0] for c in s2.calls]
    assert "reflect" in keys and {c["model"] for c in s2.calls} == {two.MODEL} and {c["effort"] for c in s2.calls} == {two.EFFORT}
    a.halt = True


def test_hint_buttons_raise_half_the_pool_and_forced_picks_come_from_the_other_half(tmp_path):
    a, s2 = make(tmp_path, n=1, samples=64)
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100, buttons=["A"]))
    step(a)
    idx = [0]
    futs = a.plan.score.pool(a.plan, idx, a.foot3, a.goal, None, a.tok3, None)
    hot, plain = futs[0, 32:, :, 1].float().mean(), futs[0, :32, :, 1].float().mean()
    assert hot > plain + 0.05
    for b in range(7):
        assert futs[0, :32, :, 1 + b].sum() > 0 and futs[0, 32:, :, 1 + b].sum() > 0
    m = a.plan.score.plain(idx, torch.zeros(1, 64))
    assert m[0, :32].all() and not m[0, 32:].any()


def test_learner_rows_are_positive_only_in_the_2_2_s_before_a_success_and_held_bodies_stay_out(tmp_path):
    a, s2 = make(tmp_path, n=4, learn=True)
    a.cam = []
    for i in range(4):
        while not any(c["key"].startswith(f"play:{i}:") for c in s2.calls):
            step(a)
        next(c for c in s2.calls if c["key"].startswith(f"play:{i}:"))["f"].set_result(answer(100, 100))
        step(a)
    for _ in range(40):
        step(a)
    a.foot.uv[:] = torch.tensor([100.0, 100.0])
    for _ in range(30):
        step(a)
    tr = {r["body"]: r for r in rows(tmp_path, "tries.jsonl")}
    assert all(tr[i]["outcome"] == "success" for i in range(4))
    b = np.fromfile(tmp_path / "two" / "rows.bin", two.ROW)
    for i in range(4):
        r, s = b[b["body"] == i], tr[i]["end"]
        assert len(r) and set(r["y"][r["t"] >= s - two.PRE]) == {1} and set(r["y"][r["t"] < s - two.PRE]) <= {0}
        assert (r["pads"][0] == a.ph[np.arange(r["t"][0] + 1, r["t"][0] + 21) % two.PH, i]).all()
    assert sum(len(x) for x in a.train) == int((b["body"] != 3).sum()) and all((x["body"] == 3).all() for x in a.evals)


def test_the_shuffled_twin_borrows_outcomes_and_the_update_changes_the_ranking(tmp_path):
    a, s2 = make(tmp_path, n=1, learn=True, shuffle=True)
    a.recent.extend([(0, True)] * 50)
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100))
    step(a)
    for _ in range(two.DEADLINE + 25):
        step(a)
    b = np.fromfile(tmp_path / "two" / "rows.bin", two.ROW)
    assert rows(tmp_path, "tries.jsonl")[0]["outcome"] == "gave_up" and b["y"].sum() > 0


def test_gate_passes_a_head_that_ranks_the_executed_chunk_by_its_outcome_and_fails_a_constant_one(monkeypatch):
    monkeypatch.setattr(two, "pooled", lambda dyn, h0, futs, h=None: futs[..., 1].float().mean(-1, keepdim=True).expand(*futs.shape[:2], 768))
    torch.manual_seed(0)
    dyn, rng = Dyn(FACT).eval(), np.random.default_rng(0)
    rows = []
    for k in range(120):
        futs = rng.integers(0, 2, (256, 20, 9)).astype(np.int8)
        futs[..., 0] = rng.integers(0, 25, (256, 20))
        pick, y = int(rng.integers(256)), k % 2
        futs[pick, :, 1] = y
        rows.append({"futs": futs, "h0": rng.standard_normal(256).astype(np.float16), "g": np.zeros(4, np.float32), "d": rng.standard_normal(256).astype(np.float16), "pick": pick, "y": y, "try": k, "hint": [1]})

    class Knows(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, z, g):
            return z[..., 0] * self.k

    knows, flat = Knows(20.0), Knows(0.0)
    out = two.gate(rows, knows, flat, dyn, torch.device("cpu"), w=10.0)
    assert out["pass"] and out["auc_head"] > 0.9 and abs(out["auc_d"] - 0.5) < 0.15 and out["hint_forced_share"] > 0.4
    out = two.gate(rows, flat, flat, dyn, torch.device("cpu"), w=10.0)
    assert not out["pass"] and abs(out["gain_twin"]) < 1e-9
    out = two.gate(rows, knows, knows, dyn, torch.device("cpu"), w=10.0)
    assert not out["pass"] and abs(out["gain_twin"]) < 1e-9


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


class Slow(S2):
    def later(self, f, key):
        time.sleep(self.delay)
        f.set_result({"notebook": "MAP: grass.", "keep": [1], "assign": ["go"]} if key.startswith("reflect") else answer(100, 100, tries=2, note="a door here") | {"keep_frame": True})


def test_no_tick_waits_for_a_thinker_whose_calls_and_meter_take_5_s(tmp_path, monkeypatch):
    from couch.agent import play
    monkeypatch.setattr(play, "Eyes", Eyes)
    n = 4
    torch.manual_seed(0)
    s2 = Slow(5.0)
    th = player.Thinker(s2, "BRIEF", n, two.hint_buttons(BUTTONS), player.Notebook(tmp_path / "nb"), tmp_path, read=False, cap=50, meter_every=1.0)
    th.every = 0.0
    a = two.Two(Dyn(FACT).eval(), Foot(n), Flow(), Proposer(Head().eval(), n), n, FACT, "cpu", samples=16, thinker=th, learn=True, run=tmp_path, buttons=BUTTONS, camera=CAMERA)
    a.loop = lambda: None
    env = Box(tmp_path, n, 16.0)
    play.live(env, tmp_path, 1, Tokens(), a, Hud(), None, None, film=0, device="cpu")
    gaps = np.diff(env.times[30:]) * 1000
    keys = [c["key"].split(":")[0] for c in s2.calls]
    assert len(env.times) > 400 and gaps.max() < 100, (len(env.times), float(gaps.max()))
    assert keys.count("play") >= n and "reflect" in keys and rows(tmp_path, "applied.jsonl") and len(rows(tmp_path, "meter.jsonl")) >= 2
    assert (tmp_path / "nb" / "notebook.md").read_text() == "MAP: grass."


def test_a_checkpoint_frozen_under_another_prompt_or_brief_is_refused(tmp_path):
    torch.manual_seed(0)
    sd = {"dyn": Dyn(FACT).state_dict(), "foot": {}, "flow": {}, "reflex": Head().state_dict(), "head": two.Chunk().state_dict(), "twin": two.Chunk().state_dict(), "w": 0.0,
          "manifest": two.frozen(two.hint_buttons(BUTTONS)) | {"brief": two.digest("BRIEF")}}
    torch.save(sd | {"manifest": sd["manifest"] | {"play": "0" * 64}}, tmp_path / "a.pt")
    with pytest.raises(ValueError, match="frozen with other"):
        two.load(str(tmp_path / "a.pt"), 1, FACT, "cpu", goals="reflex", run=str(tmp_path), brief="BRIEF", buttons=BUTTONS)
    torch.save(sd, tmp_path / "b.pt")
    with pytest.raises(ValueError, match="frozen with other"):
        two.load(str(tmp_path / "b.pt"), 1, FACT, "cpu", goals="reflex", run=str(tmp_path), brief="ANOTHER BRIEF", buttons=BUTTONS)


def toks(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-60, 60, (1, 15, 20, 64), dtype=torch.int8, generator=g)


def test_thinker_off_plays_exactly_like_the_hands_it_wraps(tmp_path):
    from couch.agent import hands
    n, T = 4, 400
    torch.manual_seed(0)
    dyn, head = Dyn(FACT).eval(), Head().eval()
    h = hands.Hands(dyn, Foot(n), Flow(), Proposer(head, n), n, FACT, "cpu", samples=16, seed=5)
    w = two.Two(dyn, Foot(n), Flow(), Proposer(head, n), n, FACT, "cpu", samples=16, seed=5, thinker=None, run=None, buttons=BUTTONS, camera=CAMERA)
    for t in range(T):
        tok = toks(t // 37).expand(n, -1, -1, -1).clone()
        outs = []
        for a in (h, w):
            a.see(frame(t, n))
            a.observe(tok, None, torch.tensor([[1, 4, 0, 0]] * n), None, np.full(n, t == 0))
            outs.append(a.act(None, None, None, None).sample().numpy())
            short = (torch.arange(n) % 2 == 1) & ((a.goal - a.foot.uv).norm(dim=-1) < 25)
            a.foot.uv += (a.goal - a.foot.uv).clamp(-4, 4) * (torch.as_tensor(a.has) & ~short).float()[:, None]
        assert (outs[0] == outs[1]).all() and (h.has == w.has).all() and torch.equal(h.goal, w.goal) and (h.left == w.left).all(), t
    assert h.counts["arrived"] > 0 and w.counts["cuts"] > 0


def test_an_answer_landing_on_a_dark_tick_waits_and_is_dropped_if_the_dark_becomes_a_fade(tmp_path):
    a, s2 = make(tmp_path, n=1)
    dark = torch.tensor([[-1, 4, 0, 0]])
    c = until_asked(a, s2)
    step(a, hud=dark)
    c["f"].set_result(answer(100, 100))
    step(a, hud=dark)
    assert a.held[0] is not None and a.mode[0] != two.TRY
    step(a, hud=dark)
    step(a, hud=dark)
    step(a)
    assert a.held[0] is None and a.mode[0] != two.TRY and a.th.last[0][-1]["reports"] == ["dropped: the screen faded after the frames you saw"]
    c = until_asked(a, s2, 2)
    step(a, hud=dark)
    c["f"].set_result(answer(100, 100))
    step(a, hud=dark)
    assert a.held[0] is not None
    step(a)
    assert a.mode[0] == two.TRY


def test_no_ask_goes_out_while_a_fade_is_unread_and_a_camera_turn_is_not_a_cut(tmp_path):
    a, s2 = make(tmp_path, n=1)
    A, B, Cc = toks(1), toks(2), toks(3)
    c = until_asked(a, s2)
    c["f"].set_result(None)
    while a.t - a.th.asked[0] < two.GAP - 5:
        step(a, tok=A)
    for _ in range(4):
        step(a, tok=A, hud=torch.tensor([[-1, -1, 0, 0]]))
    calls = len(s2.calls)
    step(a, tok=A)
    assert a.sense.open[0] and a.t - a.th.asked[0] >= two.GAP
    while a.sense.open[0]:
        assert len(s2.calls) == calls
        step(a, tok=A)
    c = until_asked(a, s2, 2)
    before = int(a.cut_at[0])
    a.next[0, 1 + BUTTONS.index("C_RIGHT")] = 1
    step(a, tok=A)
    step(a, tok=B)
    step(a, tok=B)
    assert a.counts["cuts_turn"] == 1 and a.cut_at[0] == before
    c["f"].set_result(answer(100, 100))
    step(a, tok=B)
    assert a.mode[0] == two.TRY
    a.end(0, a.t, "gave_up")
    c = until_asked(a, s2, 3)
    for _ in range(two.TURN + 2):
        step(a, tok=B)
    step(a, tok=Cc)
    step(a, tok=Cc)
    c["f"].set_result(answer(100, 100))
    step(a, tok=Cc)
    assert a.mode[0] != two.TRY and "the camera cut to another view" in a.th.last[0][-1]["reports"][0]


def test_stats_stay_json_after_rows_pending_tries_are_logged_at_stop_and_reads_meter(tmp_path):
    a, s2 = make(tmp_path, n=4, learn=True)
    a.cam = []
    step(a)
    assert a.th.meterer is not None and a.th.meterer.is_alive()
    for i in range(4):
        until_asked(a, s2, 1, i)["f"].set_result(answer(100, 100))
        step(a)
    a.foot.uv[:3] = torch.tensor([100.0, 100.0])
    for _ in range(30):
        step(a)
    json.dumps(a.stats())
    assert a.nrows > 0 and isinstance(a.nrows, int)
    for _ in range(4):
        step(a, hud=torch.tensor([[1, 4, 0, 0]] * 3 + [[-1, -1, 0, 0]]))
    assert a.pend[3]
    a.halt = True
    a.stop()
    assert any(r["body"] == 3 and r["outcome"] == "censored" and "fade" in r for r in rows(tmp_path, "tries.jsonl"))


class Refuse(S2):
    def ask(self, text, frames=(), key=None, **kw):
        f = super().ask(text, frames, key=key, **kw)
        if key.startswith("reflect"):
            f.set_result({"notebook": "", "keep": [], "assign": []})
        return f


def test_a_failed_rewrite_is_not_asked_again_at_once(tmp_path):
    th = player.Thinker(Refuse(), "BRIEF", 1, two.hint_buttons(BUTTONS), player.Notebook(tmp_path / "nb"), tmp_path, read=False, cap=50, meter_every=3600.0)
    for k in range(61):
        th.book.note(0, k, f"fact {k}")
    th.reflected -= 1000.0
    for _ in range(200):
        th(0)
        time.sleep(0.005)
    assert sum(c["key"].startswith("reflect") for c in th.s2.calls) == 1


def test_the_shuffled_twin_trains_on_borrowed_outcomes_but_its_gate_rows_keep_true_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(two, "EPS", 50.0)
    a, s2 = make(tmp_path, n=4, learn=True, shuffle=True)
    a.cam = []
    a.recent.extend([(0, False)] * 400)
    for i in range(4):
        until_asked(a, s2, 1, i)["f"].set_result(answer(100, 100))
        step(a)
    for _ in range(25):
        step(a)
    a.foot.uv[:] = torch.tensor([100.0, 100.0])
    for _ in range(30):
        step(a)
    f = [x for x in a.hforced if x["body"] == 3]
    assert f and any(x["y"] == 1 for x in f)
    lab = rows(tmp_path, "forced_labels.jsonl")
    assert any(r["y"] == 1 and r["trained_y"] == 0 for r in lab)


def test_a_learning_run_refuses_to_resume_and_reads_show_notes_without_ages(tmp_path):
    torch.manual_seed(0)
    sd = {"dyn": Dyn(FACT).state_dict(), "foot": {}, "flow": {}, "reflex": Head().state_dict(), "head": two.Chunk().state_dict(), "twin": two.Chunk().state_dict(), "w": 0.0,
          "manifest": two.frozen(two.hint_buttons(BUTTONS)) | {"brief": two.digest("BRIEF")}}
    torch.save(sd, tmp_path / "p.pt")
    (tmp_path / "two").mkdir()
    (tmp_path / "two" / "tries.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="cannot resume"):
        two.load(str(tmp_path / "p.pt"), 1, FACT, "cpu", goals="reflex", learn=True, run=str(tmp_path), brief="BRIEF", buttons=BUTTONS)
    book = player.Notebook(tmp_path / "nb")
    book.note(2, 9000, "the door opens inward")
    th = player.Thinker(S2(), "BRIEF", 1, two.hint_buttons(BUTTONS), book, tmp_path, read=True, cap=50)
    assert "- body 2: the door opens inward" in th.text(0, 10)


def test_calls_in_flight_are_capped_across_thinkers_and_spaced(tmp_path):
    from couch.agent.s2 import Slots
    a, b = S2(), S2()
    ta, tb = (player.Thinker(s, "BRIEF", 2, two.hint_buttons(BUTTONS), player.Notebook(tmp_path / f"nb{k}"), tmp_path / f"r{k}", read=True, cap=50, slots=Slots(1, tmp_path / "slots"), space=0.0) for k, s in enumerate((a, b)))
    fr = [np.zeros((240, 320, 3), np.uint8)] * 4
    assert ta.ask(0, 10, fr) and not tb.ask(0, 10, fr) and not ta.ask(1, 10, fr)
    a.calls[0]["f"].set_result(answer(100, 100))
    assert tb.ask(0, 11, fr) and len(b.calls) == 1
    tc = player.Thinker(S2(), "BRIEF", 2, two.hint_buttons(BUTTONS), player.Notebook(tmp_path / "nb2"), tmp_path / "r2", read=True, cap=50, space=60.0)
    assert tc.ask(0, 10, fr) and not tc.ask(1, 10, fr) and tc.counts["asked"] == 1


def test_a_try_ending_on_a_dark_tick_starts_nothing_until_light_and_cut_counts_reach_the_log(tmp_path):
    a, s2 = make(tmp_path, n=1)
    dark = torch.tensor([[-1, 4, 0, 0]])
    c = until_asked(a, s2)
    c["f"].set_result(answer(100, 100, tries=3))
    a.foot.uv[0] = torch.tensor([100.0, 125.0])
    step(a)
    assert a.mode[0] == two.TRY and a.qleft[0] == 2
    while a.t - a.tstart[0] < two.STILL:
        step(a)
    step(a, hud=dark)
    assert a.mode[0] != two.TRY and a.cur[0] is None and a.qleft[0] == 0
    step(a)
    assert a.mode[0] != two.TRY
    st = a.stats()
    assert "cuts" in st and "cuts_turn" in st


def test_the_thinker_model_comes_from_the_parents_manifest(tmp_path):
    from couch.agent.motor import Flow as RealFlow, Foot as RealFoot
    torch.manual_seed(0)
    sd = {"dyn": Dyn(FACT).state_dict(), "foot": RealFoot().state_dict(), "flow": RealFlow(FACT).state_dict(), "reflex": Head().state_dict(), "head": two.Chunk().state_dict(), "twin": two.Chunk().state_dict(), "w": 0.0}
    torch.save(sd | {"manifest": two.frozen(two.hint_buttons(BUTTONS), "gpt-6-luna") | {"brief": two.digest("BRIEF")}}, tmp_path / "luna.pt")
    torch.save(sd | {"manifest": two.frozen(two.hint_buttons(BUTTONS)) | {"model": "gpt-5", "brief": two.digest("BRIEF")}}, tmp_path / "other.pt")
    a = two.load(str(tmp_path / "luna.pt"), 1, FACT, "cpu", goals="reflex", learn=False, run=str(tmp_path / "r"), brief="BRIEF", buttons=BUTTONS)
    assert isinstance(a, two.Two) and a.meta["manifest"]["model"] == "gpt-6-luna"
    with pytest.raises(ValueError, match="not one of"):
        two.load(str(tmp_path / "other.pt"), 1, FACT, "cpu", goals="reflex", learn=False, run=str(tmp_path / "r"), brief="BRIEF", buttons=BUTTONS)
