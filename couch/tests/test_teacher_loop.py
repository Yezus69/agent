import json
import time
import zlib
from types import SimpleNamespace

import cv2
import numpy as np

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.replay import Replay, Table
from couch.memory.topomap import TopoMap
from couch.runtime import teacher_loop as tl
from couch.teacher.admission import Admission
from couch.teacher.guards import OUTCOME
from couch.teacher.schema import valid
from couch.tests.test_replay import L, P, S, step

CFG = load("sm64")
HZ = CFG["runtime"]["tick_hz"]
N, W, H = 200 * HZ, 96, 80
LIVES, STARS, DOOR = [68, 118, 133, 178], [58, 748, 133, 893], [300, 300, 700, 700]
CHANGE_T, MAP_T = 120 * HZ, 150 * HZ
SERVICE = dict(
    LIVE=4.0,
    RETRO=3.0,
    HUD_CHANGE=0.4,
    HUD_SCHEMA=2.5,
    VERIFY=1.5,
    STRATEGY=20.0,
    STRATEGY_ROOT=1.0,
    CONTROLS=1.5,
    POINT=0.6,
)


def frame(changed):
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0], img[..., 1] = np.linspace(0, 255, W).astype(np.uint8)[None], 80
    if changed:
        img[STARS[0] * H // 1000 : STARS[2] * H // 1000, STARS[1] * W // 1000 : STARS[3] * W // 1000] = 255
    return cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def unit(k):
    v = np.zeros(256, np.float32)
    v[k] = 1
    return v


def make_run(root):
    rng = np.random.default_rng(0)
    r = Replay(root / "replay", P, S, L, N + 16)
    ja, jb = frame(False), frame(True)
    R, C = H // 16, W // 16
    F0 = rng.standard_normal((P, 128)).astype(np.float32)
    yy, xx = np.meshgrid((np.arange(R) + 0.5) / R * 1000, (np.arange(C) + 0.5) / C * 1000, indexing="ij")
    inside = ((yy >= DOOR[0]) & (xx >= DOOR[1]) & (yy <= DOOR[2]) & (xx <= DOOR[3])).ravel()
    F0[inside] = rng.standard_normal(128) + 0.1 * F0[inside]
    for i in range(N):
        d = step(rng, i)
        d["F"], d["node_id"] = F0, -1 if i < MAP_T else (i - MAP_T) // 100
        d["new_node"] = int(i >= MAP_T and (i - MAP_T) % 100 == 0)
        r.append_jpeg(i, jb if i >= CHANGE_T else ja)
        r.append(**d)
    m = TopoMap(CFG["map"], HZ)
    m.calibrate(np.linspace(0.5, 1.0, 101), unit(0), MAP_T)
    for k in (1, 2, 3):
        for j in range(CFG["map"]["candidate_ticks"] + 1):
            m.localize(unit(k), None, MAP_T + 100 * k + j)
    (root / "map").mkdir()
    m.save(root / "map" / "snapshot.npz")
    return r


def contract(text, type_, success, ttl):
    return {
        "situation": "on the lawn",
        "progress": "none",
        "damage": "none",
        "contract": {"action": "new", "text": text, "type": type_, "success": success, "timeout_s": ttl},
        "targets": [{"label": "door", "box_2d": DOOR}],
        "hazards": [],
        "macro": [{"control": "forward", "value": "hold", "ms": 1000}],
        "hud_reads": {},
        "hud_changed": False,
        "narrative_delta": {
            "places_add": [{"node": 0, "name": "lawn", "notes": ""}],
            "hazards_add": [],
            "beliefs": "castle",
        },
    }


KEEP = {
    "situation": "walking",
    "progress": "partial",
    "damage": "none",
    "contract": {"action": "keep"},
    "narrative_delta": {},
}
ELEMENTS = [
    dict(name="lives", box_2d=LIVES, type="counter", polarity="+", progress=False, lives=True, value=4),
    dict(name="stars", box_2d=STARS, type="counter", polarity="+", progress=True, lives=False, value=0),
]
NARRATIVE = dict(game="SM64", controls="A jumps", hud="lives, stars", root_schema="stars", beliefs="door ahead")
PLAN = [{"text": "enter the castle", "success_type": "place_transition"}] * 3


def live(k):
    if k == 1:
        return contract(
            "walk to the castle door", "navigate", {"type": "place_transition", "completion_evidence": "in"}, 20
        )
    if k == 3:
        return contract("collect a star", "collect", {"type": "counter", "elem": "stars", "k": 1}, 60)
    return KEEP


def clip(end_state, within, camera_only, caption):
    return dict(end_state=end_state, within=within, camera_only=camera_only, damage="none", caption=caption)


REPLY = {
    "LIVE": live,
    "HUD_SCHEMA": lambda k: {"elements": ELEMENTS, "hud_changed": False},
    "STRATEGY_ROOT": lambda k: {"root_elems": ["stars"], "root_verify_text": None},
    "CONTROLS": lambda k: {
        "controls": [{"control": "A", "effect": "jump"}, {"control": "forward", "effect": "run forward"}],
        "confirm": "A",
        "pause": "START",
        "camera": ["C_LEFT", "C_RIGHT"],
    },
    "POINT": lambda k: {"label": "door", "box_2d": DOOR},
    "HUD_CHANGE": lambda k: {"value": 1},
    "VERIFY": lambda k: {"achieved": "yes", "evidence": "inside"},
    "RETRO": lambda k: {"A": clip(2, "closer", False, "walks"), "B": clip(1, "same", True, "pans"), "preferred": "A"},
    "STRATEGY": lambda k: {
        "narrative": {**NARRATIVE, "places": [{"node": 0, "name": "lawn", "notes": "start"}], "hazards": []},
        "plan": PLAN,
        "shelve": [{"schema_text": "collect a star", "reason": "no star reachable yet"}],
        "no_progress": False,
        "restart": False,
    },
}


ABORTED = SimpleNamespace(
    text="", obj=None, ok=False, finish="aborted", prompt_tokens=0, completion_tokens=0, seconds=0.0, aborted=True
)


class FakeClient:
    def __init__(self, clk):
        self.clk, self.n, self.kinds, self.loop, self.aborts = clk, {}, [], None, 0

    def chat(self, messages, kind, schema=None):
        assert messages[0]["role"] == "system" and messages[1]["content"]
        assert (schema is not None) == (
            kind == "STRATEGY_ROOT" or (kind == "CONTROLS" and len(messages[1]["content"]) > 1)
        )
        self.kinds.append(kind)
        k = self.n[kind] = self.n.get(kind, 0) + 1
        if kind == "HUD_SCHEMA" and k == 1:
            return ABORTED
        if kind == "RETRO" and k == 1:
            self.loop.pending.append(dict(kind="LIVE", forced=True, t=-1, tag=None, payload=dict(reason="preempt")))
            t0 = time.time()
            while not self.aborts and time.time() - t0 < 5:
                time.sleep(0.01)
            assert self.aborts == 1
            return ABORTED
        self.clk[0] += SERVICE[kind]
        obj = REPLY[kind](k)
        assert valid(kind, obj), (kind, obj)
        return SimpleNamespace(
            text=json.dumps(obj),
            obj=obj,
            ok=True,
            finish="stop",
            prompt_tokens=500,
            completion_tokens=40,
            seconds=SERVICE[kind],
            aborted=False,
        )

    def abort(self):
        self.aborts += 1


def embed(texts):
    out = np.stack([np.random.default_rng(zlib.crc32(t.encode())).standard_normal(256) for t in texts]).astype(
        np.float32
    )
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def build(root):
    make_run(root)
    clk = [0.0]
    now = lambda: clk[0]  # noqa: E731
    source = tl.Source(root, HZ, playback=True, clock=now)
    pairs = [((700, 780), (800, 880), "approach and enter the castle")]
    loop = tl.TeacherLoop(
        CFG,
        source,
        FakeClient(clk),
        embed,
        Admission(CFG["teacher"], now),
        CFG["brief"],
        SPEC,
        root,
        pairs,
        sleep=lambda s: clk.__setitem__(0, clk[0] + s),
    )
    loop.client.loop = loop
    return source, loop


def test_loop_on_synthetic_replay(tmp_path):
    source, loop = build(tmp_path)
    ev = "the character is inside the castle"
    loop.push(
        dict(kind="VERIFY", t=1500, payload=dict(before_t=100, after_t=1500, goal="enter the castle", evidence=ev))
    )
    loop.run(lambda: source.t >= N - 1)
    log = [json.loads(x) for x in (tmp_path / "teacher.log").read_text().splitlines()]
    assert {
        "kind",
        "tag",
        "t_query",
        "seconds",
        "prompt_tokens",
        "completion_tokens",
        "ok",
        "finish",
        "aborted",
        "verdict",
        "result",
    } <= set(log[0])
    assert log[0]["verdict"] == "new" and [v for _, v in loop.verdicts].count("new") == 2
    first = {
        k: next(r["t_query"] for r in log if r["kind"] == k)
        for k in ("LIVE", "HUD_SCHEMA", "STRATEGY_ROOT", "CONTROLS")
    }
    assert 50 <= first["LIVE"] < 100 and 200 <= first["HUD_SCHEMA"] < 300
    assert 300 <= first["STRATEGY_ROOT"] < 400 and first["HUD_SCHEMA"] < first["STRATEGY_ROOT"]
    assert loop.controls_t == 1108 and 1108 <= first["CONTROLS"] < 1200
    points = [r for r in log if r["kind"] == "POINT"]
    assert len(points) == 20 and all(600 <= r["tag"]["t"] <= 1500 for r in points)
    assert loop.report()["pointing"]["pass_rate"] == 1.0 and loop.mode == "box"
    lives = [r for r in log if r["kind"] == "LIVE"]
    assert lives[2]["t_query"] > first["STRATEGY_ROOT"]
    con = Table.open(tmp_path / "replay", "contracts", "r").rows
    assert len(con) >= 2 and con["text"][0] == b"walk to the castle door" and con["instance_id"][0] == 1
    assert (
        con["outcome"][0] == OUTCOME.index("timeout") and 280 <= con["t_end"][0] <= 300 and con["macro_ms"][0] == 1000
    )
    assert con["success"][1] == 0 and con["elem"][1] == 1 and con["k"][1] == 1 and con["box"][0].tolist() == DOOR
    assert sum(loop.attempts.values()) >= 2 and any(290 <= r["t_query"] <= 300 for r in lives[1:])
    assert loop.n["committed"] == 2 and loop.n["stale"] == 0
    clips = Table.open(tmp_path / "replay", "clip_labels", "r").rows
    pairs = Table.open(tmp_path / "replay", "pair_labels", "r").rows
    retro = clips[clips["kind"] == 0]
    assert len(retro) >= 4 and len(pairs) >= 2 and pairs["preferred"][0] == 0
    assert clips["kind"][pairs["clip_a"][0]] == 0 and (retro["t_end"] - retro["t_start"] == 80).all()
    assert (clips[clips["kind"] == 1]["instance"] == 2).all() and len(clips[clips["kind"] == 1]) >= 1
    assert loop.retro_pairs == [] and retro["camera_only"].tolist()[:2] == [0, 1] and retro["within"][0] == 1
    assert retro["t_start"].tolist()[:2] == [700, 800] and loop.client.aborts == 1
    assert loop.report()["admission_counts"]["RETRO"]["preempted"] == 1 and loop.counts["RETRO"]["aborted"] == 1
    kinds = [r["kind"] for r in log]
    assert kinds.count("HUD_CHANGE") >= 1 and kinds.count("HUD_FOLLOWUP") == 2
    fu = sorted(r["tag"]["t"] for r in log if r["kind"] == "HUD_FOLLOWUP")
    hc = next(r["tag"]["t"] for r in log if r["kind"] == "HUD_CHANGE")
    assert CHANGE_T <= hc < CHANGE_T + 50 and fu == [hc + 20, hc + 60]
    hl = Table.open(tmp_path / "replay", "hud_labels", "r").rows
    assert len(hl) >= 4 and hl["mask"][0].tolist()[:2] == [1, 1] and hl["vals"][0][0] == 4
    assert (hl["t"][1:] >= CHANGE_T).all() and hl["mask"][1][1] == 1 and hl["vals"][1][1] == 1
    assert len(Table.open(tmp_path / "replay", "hud_crops", "r").rows) == len(set(hl["t"].tolist()))
    assert loop.n["root_increments"] == 1 and loop.root["slots"] == [1] and loop.root["elems"] == ["stars"]
    vl = Table.open(tmp_path / "replay", "verify_labels", "r").rows
    assert len(vl) == 1 and vl["answer"][0] == 1 and vl["before_t"][0] == 100 and vl["after_t"][0] == 1500
    assert loop.controls["confirm"] == "A" and "confirm: A" in loop.controls_str()
    assert (tmp_path / "narrative.json").exists() and (tmp_path / "schemas.npz").exists()
    assert loop.narrative.d["places"] == [{"node": 0, "name": "lawn", "notes": ""}]
    rep = loop.report()
    for k in (
        "counts",
        "json_validity",
        "service_s",
        "delta_live",
        "utilization",
        "raise_events",
        "contracts",
        "pointing",
        "root_schema",
        "controls",
        "agreement",
    ):
        assert k in rep
    assert (
        rep["json_validity"] == 1.0
        and rep["counts"]["LIVE"]["attempted"] == len(lives)
        and len(rep["agreement"]["cos"]) == 1
    )
    assert rep["service_s"]["LIVE"]["p50"] == 4.0
    assert rep["counts"]["HUD_SCHEMA"] == dict(attempted=2, ok=1, aborted=1) and log[1]["aborted"]
    assert log[1]["kind"] == "HUD_SCHEMA" and 200 <= first["HUD_SCHEMA"] < 300
    js = contract("go to the moat", "navigate", {"type": "place_transition", "completion_evidence": "wet"}, 30)
    job = dict(kind="LIVE", forced=True, t=N - 1, tag=dict(instance=1, epoch=0, t=N - 1), payload={}, t_query=N - 1)
    loop.handle("LIVE", js, job)
    con = Table.open(tmp_path / "replay", "contracts", "r").rows
    assert con["stale"][-1] == 1 and con["text"][-1] == b"go to the moat" and loop.n["stale"] == 1
    assert loop.active is None or loop.active.text != "go to the moat"
    sj = dict(kind="STRATEGY", forced=False, t=N - 1, tag=dict(instance=0, epoch=0, t=N - 1), payload={}, t_query=N - 1)
    loop.handle("STRATEGY", REPLY["STRATEGY"](1), sj)
    assert loop.narrative.d["plan"] == PLAN and loop.narrative.d["places"][0]["notes"] == "start"
    sid = loop.schemas.nearest(embed(["collect a star"])[0], 1)[0][0]
    assert (sid, ("stars", 1, None)) in loop.shelved and loop.restart == [(N - 1, False)]


def test_narrative_trim_and_clip_spacing(tmp_path):
    n = tl.Narrative()
    n.patch({"places_add": [{"node": i, "name": f"place {i}", "notes": "x" * 60} for i in range(60)], "beliefs": "b"})
    n.patch({"places_add": [{"node": 3, "name": "renamed", "notes": ""}], "hazards_add": [{"node": 1, "text": "moat"}]})
    assert len(n.d["places"]) == 60 and n.d["places"][-1]["name"] == "renamed"
    s = json.loads(n.text())
    assert len(json.dumps(s)) <= tl.NARRATIVE_CHARS and s["hazards"] == [] and s["places"][-1]["name"] == "renamed"
    assert len(n.d["places"]) == 60 and len(n.d["hazards"]) == 1
    n.save(tmp_path / "n.json")
    m = tl.Narrative()
    m.load(tmp_path / "n.json")
    assert m.d == n.d
    make_run(tmp_path)
    src = tl.Source(tmp_path, HZ, playback=True, clock=lambda: 1000.0)
    src.start()
    assert src.t == 0 and src.grid == (5, 6)
    assert src.clip(100, 6, 6) == [src.jpeg(i) for i in (50, 60, 70, 80, 90, 100)]
    assert src.clip(880, 8, 8) == [src.jpeg(i) for i in range(810, 881, 10)]
    F = src.F(0)
    assert tl.coherence(F, DOOR, 5, 6)["passed"] and not tl.coherence(F, [0, 0, 200, 200], 5, 6)["passed"]
    assert tl.coherence(F, [0, 0, 1000, 1000], 5, 6) == dict(n_in=30, cos_in=0.0, cos_out=0.0, passed=False)
    assert src.landmarks(8) == [] and src.landmarks(8, named=(2,)) == []
    src.clock = lambda: 1000.0 + 199.9
    assert src.t == N - 1 and src.landmarks(8, named=(2,))[0] == 2 and len(src.landmarks(8)) == 4
