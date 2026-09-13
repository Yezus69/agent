import base64
import json
import time
import zlib
from types import SimpleNamespace

import cv2
import numpy as np

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.ledger import Ledger
from couch.memory.replay import LIVE_REASON, REQUEST_KIND, VERIFY_REASON, Replay, Table
from couch.memory.topomap import TopoMap
from couch.runtime import teacher_loop as tl
from couch.teacher.admission import Admission
from couch.teacher.client import WIDTH
from couch.teacher.guards import OUTCOME, SOURCE, SUCCESS
from couch.teacher.schema import valid
from couch.tests.test_replay import L, P, S, step

CFG = load("sm64")
HZ = CFG["runtime"]["tick_hz"]
IMG = CFG["teacher"]["image_tokens"]
N, W, H = 200 * HZ, 96, 80
LIVES, STARS, DOOR = [68, 118, 133, 178], [58, 748, 133, 893], [300, 300, 700, 700]
CHANGE_T, MAP_T = 120 * HZ, 150 * HZ
STATS = dict(psi=0.3, ctrl=0.5, nocontrol=0, v_disagree=0.1, p_succ=0.4, macro_active=1, births_per_min=1.5, nodes=4)
SERVICE = dict(
    LIVE=4.0,
    RETRO=3.0,
    HUD_CHANGE=0.4,
    HUD_FOLLOWUP=0.5,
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
    (root / "actor_stats.json").write_text(json.dumps(dict(STATS, t=0, active_instance=0)))
    return r


def contract(text, type_, success, ttl):
    return {
        "situation": "on the lawn",
        "progress": "none",
        "damage": "none",
        "contract": {"action": "new", "text": text, "type": type_, "success": success, "timeout_s": ttl},
        "targets": [{"label": "door", "box_2d": DOOR}],
        "hazards": [{"label": "moat", "box_2d": [700, 0, 1000, 300]}],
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
    "targets": [],
    "macro": None,
    "narrative_delta": {},
}
DOOR_JS = contract("walk to the castle door", "navigate", {"type": "place_transition", "completion_evidence": "in"}, 20)
STAR = {"type": "counter", "elem": "stars", "k": 1, "completion_evidence": "+1"}
STAR_JS = contract("collect a star", "collect", STAR, 60)
SIGN_JS = contract("read the sign", "other", {"type": "teacher_verify", "completion_evidence": "text shown"}, 30)
ELEMENTS = [
    dict(name="lives", box_2d=LIVES, type="counter", polarity="+", progress=False, lives=True, value=4),
    dict(name="stars", box_2d=STARS, type="counter", polarity="+", progress=True, lives=False, value=0),
]
NARRATIVE = dict(game="SM64", controls="A jumps", hud="lives, stars", root_schema="stars", beliefs="door ahead")
PLAN = [{"text": "enter the castle", "success_type": "place_transition"}] * 3


def clip(end_state, within, camera_only, caption):
    return dict(end_state=end_state, within=within, camera_only=camera_only, damage="none", caption=caption)


REPLY = {
    "HUD_SCHEMA": {"elements": ELEMENTS, "hud_changed": False},
    "STRATEGY_ROOT": {"root_elems": ["stars"], "root_verify_text": None},
    "CONTROLS": {
        "controls": [{"control": "A", "effect": "jump"}, {"control": "forward", "effect": "run forward"}],
        "confirm": "A",
        "pause": "START",
        "camera": ["C_LEFT", "C_RIGHT"],
    },
    "POINT": {"label": "door", "box_2d": DOOR},
    "HUD_CHANGE": {"value": 1},
    "HUD_FOLLOWUP": {"before": 0, "after": 1, "changed": True},
    "VERIFY": {"achieved": "yes", "evidence": "inside"},
    "RETRO": {"A": clip(2, "closer", False, "walks"), "B": clip(1, "same", True, "pans"), "preferred": "A"},
    "STRATEGY": {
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


def width(part):
    data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[1]


class Manager:
    def __init__(self, root, source):
        self.att = Table.open(root / "replay", "attempts", "w")
        self.req = Table.open(root / "replay", "requests", "w")
        self.ledger = Ledger(Table.open(root / "replay", "ledger", "w"), HZ)
        self.con = Table.open(root / "replay", "contracts", "r")
        self.vl = Table.open(root / "replay", "verify_labels", "r")
        self.source, self.verify_t = source, -1

    def request(self, t, kind, reason, inst, text, **kw):
        row = dict(t=t, kind=REQUEST_KIND.index(kind), instance=inst, before_t=-1, after_t=-1, n_attempts=0, shelved=0)
        reasons = VERIFY_REASON if kind == "VERIFY" else LIVE_REASON
        self.req.append(**row | kw, reason=reasons.index(reason), text=text, evidence=b"")

    def close(self, i, outcome, t):
        a = self.att.rows
        a["t_end"][i], a["outcome"][i], a["node_end"][i] = t, OUTCOME.index(outcome), self.source.node(t)

    def tick(self, t):
        con, a = self.con.rows, self.att.rows
        open_ = a[-1] if len(a) and a["t_end"][-1] < 0 else None
        if len(con) > len(a):
            r, inst = con[len(a)], len(a) + 1
            if open_ is not None:
                self.close(len(a) - 1, "superseded", t)
                a["successor"][len(a) - 1] = inst
            keys = "proposal_id schema_id source family type success elem elem_name k node target_node hops_at_start"
            keys += " stale ttl_s justification text evidence e_g encoder_inputs"
            self.att.append(
                instance=inst,
                t_start=t,
                t_end=-1,
                outcome=-1,
                node_start=self.source.node(t),
                n_attempts=0,
                successor=-1,
                **{k: r[k] for k in keys.split()},
            )
            return
        if open_ is None:
            return
        i, age, inst = len(a) - 1, t - int(open_["t_start"]), int(open_["instance"])
        if inst == 1:
            if age >= 5 * HZ and self.verify_t < 0:
                self.verify_t = t
                ev = dict(before_t=int(open_["t_start"]), after_t=t)
                self.request(t, "VERIFY", "necessary", 1, open_["text"], **ev)
            vl = self.vl.rows
            hit = vl[(vl["instance"] == 1) & (vl["after_t"] == self.verify_t)]
            if len(hit) and hit["answer"][0] == 1:
                self.close(i, "success", t)
                args = tl.args_of(open_)
                e_g = np.zeros(256, np.float32)
                self.ledger.completion(t, 1, int(open_["schema_id"]), args, 2, 1, 0, 1, 0, open_["text"].decode(), e_g)
                self.request(t, "LIVE", "proposal", 0, b"")
        elif age >= open_["ttl_s"] * HZ:
            self.close(i, "timeout", t)
            a["n_attempts"][i] = 1
            self.request(t, "LIVE", "timeout", inst, open_["text"], n_attempts=1)


class FakeClient:
    def __init__(self, clk):
        self.clk, self.n, self.kinds, self.loop, self.aborts = clk, {}, [], None, 0
        self.mgr, self.live_texts, self.achieved, self.redoor = None, [], False, False

    def live(self, txt):
        self.live_texts.append(txt)
        a, con, t = self.mgr.att.rows, self.mgr.con.rows, self.loop.source.t
        if "rejected (dedup" in txt or "timed out" in txt:
            return STAR_JS
        if len(con) == 0:
            return DOOR_JS
        if len(con) == 1 and self.mgr.ledger.done() and not self.redoor:
            self.redoor = True
            return DOOR_JS
        if len(a) and a["t_end"][-1] < 0:
            inst, age = int(a["instance"][-1]), t - int(a["t_start"][-1])
            if inst == 2 and age >= 20 * HZ:
                return SIGN_JS
            if inst == 3 and age >= 2 * HZ and not self.achieved:
                self.achieved = True
                return {**KEEP, "progress": "achieved"}
        return KEEP

    def chat(self, messages, kind, schema=None):
        content = messages[1]["content"]
        assert messages[0]["role"] == "system" and content
        assert (schema is not None) == (kind == "STRATEGY_ROOT" or (kind == "CONTROLS" and len(content) > 1))
        self.kinds.append(kind)
        self.mgr.tick(self.loop.source.t)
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
        if kind == "HUD_FOLLOWUP":
            assert [p["type"] for p in content] == ["text", "image_url", "text", "image_url", "text"]
            assert width(content[1]) == width(content[3]) == WIDTH[IMG["schema"]]
            assert "stars" in content[4]["text"] and "image 1" in content[4]["text"]
        if kind == "HUD_CHANGE":
            assert content[0]["type"] == "image_url" and width(content[0]) == WIDTH[IMG["thumb"]]
        self.clk[0] += SERVICE[kind]
        txt = " ".join(p["text"] for p in content if p["type"] == "text")
        obj = self.live(txt) if kind == "LIVE" else REPLY[kind]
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
    loop.client.loop, loop.client.mgr = loop, Manager(root, source)
    return source, loop


def test_loop_on_synthetic_replay(tmp_path):
    source, loop = build(tmp_path)
    mgr = loop.client.mgr
    ev = "the character is inside the castle"
    loop.push(
        dict(kind="VERIFY", t=1500, payload=dict(before_t=100, after_t=1500, goal="enter the castle", evidence=ev))
    )
    loop.run(lambda: source.t >= N - 1)
    log = [json.loads(x) for x in (tmp_path / "teacher.log").read_text().splitlines()]
    keys = "kind tag t_query seconds prompt_tokens completion_tokens ok finish aborted verdict result"
    assert set(keys.split()) <= set(log[0])
    verdicts = [v for _, v in loop.verdicts]
    assert (
        log[0]["verdict"] == "new" and verdicts.count("new") == 5 and sum(v.startswith("dedup") for v in verdicts) == 1
    )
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
    att = mgr.att.rows
    assert con["proposal_id"].tolist() == list(range(len(con))) and len(con) == 5 and loop.n["proposed"] == 5
    texts = [b"walk to the castle door", b"collect a star", b"read the sign", b"collect a star", b"collect a star"]
    assert con["text"].tolist() == texts
    assert con["macro"][0] == b'[{"control":"forward","value":"hold","ms":1000}]' and con["stale"].sum() == 0
    assert con["boxes"][0][0].tolist() == DOOR and con["boxes"][0][3].tolist() == [700, 0, 1000, 300]
    assert con["tgt_valid"][0].tolist() == [1, 0, 0, 1, 0, 0] and con["tgt_feats"][0][0].any()
    assert con["success"][1] == 0 and con["elem"][1] == 1 and con["elem_name"][1] == b"stars" and con["k"][1] == 1
    assert con["success"][2] == SUCCESS.index("teacher_verify") and con["tag_instance"].tolist() == [0, 0, 2, 0, 0]
    assert con["source"][0] == SOURCE.index("teacher") and con["sent_frame_t"][0] == lives[0]["tag"]["t"]
    assert "outcome" not in con.dtype.names and "issued_t" in con.dtype.names
    assert att["outcome"].tolist() == [OUTCOME.index(o) for o in ("success", "superseded", "timeout", "timeout")] + [-1]
    assert att["successor"][1] == 3 and att["proposal_id"].tolist() == [0, 1, 2, 3, 4]
    assert source.request_cursor == len(mgr.req.rows) == 4 and att["n_attempts"].tolist() == [0, 0, 1, 1, 0]
    texts = loop.client.live_texts
    assert any("the previous goal 'collect a star' timed out (attempt 1 of 3)" in s for s in texts)
    assert any(
        "goal #2: 'collect a star' (collect; success counter elem=stars k=1; source teacher); age" in s for s in texts
    )
    assert any(
        "Active contract: none\nthe previous goal 'read the sign' timed out (attempt 1 of 3)" in s for s in texts
    )
    assert any("Completed goals (ledger): walk to the castle door: completed at t=" in s for s in texts)
    assert any("rejected (dedup: completed at t=" in s for s in texts) and any(
        "ledger: completion 1," in s for s in texts
    )
    assert all("P_succ 0.40" in s and "macro executed: True" in s and "births/min 1.5" in s for s in texts)
    assert any(
        "contracts committed 3: success 1, timeout 0, death 0, superseded 1, reset 0, open 1" in s for s in texts
    )
    vl = Table.open(tmp_path / "replay", "verify_labels", "r").rows
    assert vl["instance"].tolist() == [1, 3, 4] and vl["answer"].tolist() == [1, 1, 1]
    assert vl["before_t"][0] == att["t_start"][0] and vl["after_t"][0] == mgr.verify_t
    assert vl["before_t"][1] == att["t_start"][2] and vl["after_t"][1] - vl["before_t"][1] >= 2 * HZ
    assert vl["before_t"][2] == 100 and vl["after_t"][2] == 1500
    clips = Table.open(tmp_path / "replay", "clip_labels", "r").rows
    pairs = Table.open(tmp_path / "replay", "pair_labels", "r").rows
    retro = clips[clips["kind"] == 0]
    assert len(retro) >= 6 and len(pairs) >= 3 and pairs["preferred"][0] == 0
    assert clips["kind"][pairs["clip_a"][0]] == 0 and (retro["t_end"] - retro["t_start"] == 80).all()
    assert retro["t_start"].tolist()[:2] == [700, 800]
    assert (
        retro["instance"][:2].tolist() == [source.instance_at(780), source.instance_at(880)]
        and retro["instance"][0] > 0
    )
    assert (retro["instance"][2:] > 0).all() and set(retro["instance"][2:].tolist()) <= {2, 3}
    live_clips = clips[clips["kind"] == 1]
    assert (
        len(live_clips) >= 4
        and (live_clips["instance"] > 0).all()
        and {2, 3, 4} <= set(live_clips["instance"].tolist())
    )
    assert loop.retro_pairs == [] and retro["camera_only"].tolist()[:2] == [0, 1] and retro["within"][0] == 1
    assert loop.client.aborts == 1
    assert loop.report()["admission_counts"]["RETRO"]["preempted"] == 1 and loop.counts["RETRO"]["aborted"] == 1
    kinds = [r["kind"] for r in log]
    assert kinds.count("HUD_CHANGE") >= 1 and kinds.count("HUD_FOLLOWUP") == 2
    fu = sorted(r["tag"]["t"] for r in log if r["kind"] == "HUD_FOLLOWUP")
    hc = next(r["tag"]["t"] for r in log if r["kind"] == "HUD_CHANGE")
    assert CHANGE_T <= hc < CHANGE_T + 50 and fu == [hc + 20, hc + 60]
    hl = Table.open(tmp_path / "replay", "hud_labels", "r").rows
    assert len(hl) >= 4 and hl["mask"][0].tolist()[:2] == [1, 1] and hl["vals"][0][0] == 4
    assert (hl["t"][1:] >= CHANGE_T).all() and hl["mask"][1][1] == 1 and hl["vals"][1][1] == 1
    assert sorted(hl["t"][1:].tolist()) == [hc, hc + 20, hc + 60]
    assert len(Table.open(tmp_path / "replay", "hud_crops", "r").rows) == len(set(hl["t"].tolist()))
    assert loop.n["root_increments"] == 1 and loop.root["slots"] == [1] and loop.root["elems"] == ["stars"]
    hs = json.loads((tmp_path / "hud_schema.json").read_text())
    assert hs["root_elems"] == ["stars"] and hs["root_slots"] == [1] and hs["root_verify_text"] is None
    assert [e["box_2d"] for e in hs["elements"]] == [LIVES, STARS]
    assert hs["t"] == next(r["t_query"] for r in log if r["kind"] == "HUD_SCHEMA" and r["ok"])
    assert (
        json.loads((tmp_path / "controls.json").read_text())["confirm"] == "A" and "confirm: A" in loop.controls_str()
    )
    assert (tmp_path / "narrative.json").exists() and (tmp_path / "schemas.npz").exists()
    assert not (tmp_path / "narrative.tmp").exists() and not (tmp_path / "hud_schema.tmp").exists()
    assert loop.narrative.d["places"] == [{"node": 0, "name": "lawn", "notes": ""}]
    rep = loop.report()
    for (
        k
    ) in "counts json_validity service_s delta_live utilization raise_events contracts pointing root_schema".split():
        assert k in rep
    assert "controls" in rep and "agreement" in rep and rep["contracts"]["stale"] == 0
    assert rep["json_validity"] == 1.0 and rep["counts"]["LIVE"]["attempted"] == len(lives)
    assert len(rep["agreement"]["cos"]) == 4 and rep["service_s"]["LIVE"]["p50"] == 4.0
    assert rep["counts"]["HUD_SCHEMA"] == dict(attempted=2, ok=1, aborted=1) and log[1]["aborted"]
    assert log[1]["kind"] == "HUD_SCHEMA" and 200 <= first["HUD_SCHEMA"] < 300
    js = contract("go to the moat", "navigate", {"type": "place_transition", "completion_evidence": "wet"}, 30)
    job = dict(kind="LIVE", forced=True, t=N - 1, tag=dict(instance=1, epoch=0, t=N - 1), payload={}, t_query=N - 1)
    loop.handle("LIVE", js, job)
    con = Table.open(tmp_path / "replay", "contracts", "r").rows
    assert con["stale"][-1] == 1 and con["text"][-1] == b"go to the moat" and loop.n["stale"] == 1
    assert con["tag_instance"][-1] == 1 and con["proposal_id"][-1] == 5 and len(mgr.att.rows) == 5
    sj = dict(kind="STRATEGY", forced=False, t=N - 1, tag=dict(instance=0, epoch=0, t=N - 1), payload={}, t_query=N - 1)
    loop.handle("STRATEGY", REPLY["STRATEGY"], sj)
    assert loop.narrative.d["plan"] == PLAN and loop.narrative.d["places"][0]["notes"] == "start"
    assert json.loads((tmp_path / "narrative.json").read_text())["plan"] == PLAN
    sid = loop.schemas.nearest(embed(["collect a star"])[0], 1)[0][0]
    assert (sid, ("stars", 1, None)) in loop.shelved and loop.restart == [(N - 1, False)]


def test_requests_and_shelves(tmp_path):
    source, loop = build(tmp_path)
    mgr = loop.client.mgr
    mgr.request(40, "LIVE", "timeout", 9, b"enter the castle", n_attempts=3, shelved=1)
    mgr.request(41, "LIVE", "stuck", 0, b"")
    mgr.request(42, "STRATEGY", "boot", 0, b"")
    mgr.request(43, "VERIFY", "psi_cross", 9, b"enter the castle", before_t=10, after_t=40)
    source.clock = lambda: 5.0
    loop.triggers()
    jobs = {(j["kind"], j.get("forced", False)): j for j in loop.admission.queue}
    assert source.request_cursor == 4 and set(jobs) >= {("LIVE", True), ("STRATEGY", True), ("VERIFY", False)}
    reasons = [j["payload"]["reason"] for j in loop.admission.queue if j["kind"] == "LIVE"]
    assert any(r.endswith(tl.SHELVED_LINE) and "'enter the castle' timed out (attempt 3 of 3)" in r for r in reasons)
    assert any(r == tl.REASON_LINE["stuck"] for r in reasons) and any(r == tl.REASON_LINE["boot"] for r in reasons)
    assert [j["payload"].get("stuck") for j in loop.admission.queue if j["kind"] == "LIVE"].count(True) == 1
    assert jobs[("STRATEGY", True)]["payload"] == dict(stuck=True)
    assert jobs[("VERIFY", False)]["payload"] == dict(
        instance=9, before_t=10, after_t=40, goal="enter the castle", evidence="enter the castle"
    )
    mgr.att.append(
        instance=9,
        proposal_id=0,
        schema_id=5,
        source=0,
        elem_name=b"stars",
        k=2,
        node=-1,
        t_start=0,
        t_end=30,
        outcome=1,
        ttl_s=20,
        shelved_until=9000,
        text=b"enter the castle",
    )
    mgr.att.append(
        instance=10,
        proposal_id=1,
        schema_id=6,
        source=1,
        elem_name=b"",
        k=0,
        node=3,
        t_start=30,
        t_end=-1,
        outcome=-1,
        ttl_s=20,
        shelved_until=0,
        text=b"reach place 3",
    )
    assert loop.shelved_now(50) == {(5, ("stars", 2, None)): 9000} and loop.shelved_now(9000) == {
        (5, ("stars", 2, None)): 9000
    }
    assert source.instance_at(20) == 9 and source.instance_at(31) == 10 and source.instance_at(30) == 10
    assert source.active(20) is None and source.active(50)["instance"] == 10
    ctx = loop.guard_ctx(dict(kind="LIVE", payload={}, t=50, tag=dict(instance=10, epoch=2, t=50)), 50)
    assert ctx["active"] is None and ctx["done"] == [] and ctx["next_instance_id"]() == 0
    assert loop.active_str(50, {}).startswith(
        "goal #10: 'reach place 3' (navigate; success counter node=3; source self); age 2 s of 20 s"
    )
    assert loop.ledger_str().startswith(
        "contracts committed 2: success 0, timeout 1, death 0, superseded 0, reset 0, open 1; ledger: completion 0"
    )


def test_overlay_box_fails_pointing_and_requeries_once(tmp_path):
    source, loop = build(tmp_path)
    icon = dict(ELEMENTS[0], name="camera", box_2d=DOOR, type="icon", lives=False, value=None)
    schema = dict(elements=[icon], hud_changed=False)
    assert valid("HUD_SCHEMA", schema)
    job = dict(kind="LIVE", payload=dict(t=0), tag=dict(instance=0, epoch=0, t=0))
    loop.handle("HUD_SCHEMA", schema, job)
    assert tl.coherence(source.F(0), DOOR, *source.grid)["passed"]
    loop.handle("POINT", REPLY["POINT"], job)
    assert loop.points[-1]["overlay"] and not loop.points[-1]["passed"]
    loop.live(DOOR_JS, job, 0)
    assert len(loop.tables["contracts"]) == 0 and loop.n["requeried"] == 1
    retry = loop.admission.queue[-1]
    assert retry["payload"]["requery"] and "not a screen overlay" in retry["payload"]["reason"]
    loop.live(DOOR_JS, {**job, "payload": retry["payload"]}, 0)
    assert len(loop.tables["contracts"]) == 0 and loop.n["requeried"] == 1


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
    assert m.d == n.d and not (tmp_path / "n.tmp").exists()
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
    assert len(src.rows("attempts")) == 0 and src.active(0) is None and src.instance_at(0) == 0
    assert src.ledger() is None and len(src.requests()) == 0 and src.stats()["psi"] == 0.3
    src.clock = lambda: 1000.0 + 199.9
    assert src.t == N - 1 and src.landmarks(8, named=(2,))[0] == 2 and len(src.landmarks(8)) == 4
