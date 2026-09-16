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
from couch.memory.schemas import SchemaTable
from couch.memory.topomap import TopoMap
from couch.runtime import teacher_loop as tl
from couch.teacher.admission import Admission
from couch.teacher.client import WIDTH, image_part, som, som_box
from couch.teacher.guards import OUTCOME, SOURCE
from couch.teacher.schema import valid
from couch.tests.test_replay import L, P, S, step
from couch.verifier.root import Root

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
    HUD_READ=0.5,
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
        d["hud_val_mask"][:] = 0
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
    "hud_changed": False,
}
DOOR_JS = contract(
    "walk to the castle door", "navigate", {"type": "place_transition", "completion_evidence": "inside the doorway"}, 20
)
STAR = {"type": "counter", "elem": "stars", "k": 1, "completion_evidence": "star count increases"}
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
    "HUD_CHANGE": {"changed": True},
    "HUD_READ": {"before": 0, "after": 1, "changed": True},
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
        assert (schema is not None) == (kind in ("LIVE", "STRATEGY_ROOT", "CONTROLS"))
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
        if kind in ("HUD_READ", "HUD_FOLLOWUP"):
            assert [p["type"] for p in content] == ["text", "image_url", "text", "image_url", "text"]
            assert width(content[1]) == width(content[3]) == WIDTH[IMG["schema"]]
            assert "image 1" in content[4]["text"]
        if kind == "HUD_CHANGE":
            assert content[0]["type"] == "image_url" and width(content[0]) == WIDTH[IMG["thumb"]]
        self.clk[0] += SERVICE[kind]
        txt = " ".join(p["text"] for p in content if p["type"] == "text")
        obj = self.live(txt) if kind == "LIVE" else REPLY[kind]
        if kind == "HUD_READ":
            value = 4 if "For lives" in txt else int(self.loop.in_flight["payload"]["t"] >= CHANGE_T)
            obj = dict(before=4 if "For lives" in txt else 0, after=value, changed=value == 1)
        if kind == "RETRO" and "first" in self.loop.in_flight["payload"]:
            obj = dict(A=REPLY[kind]["B"], B=REPLY[kind]["A"], preferred="B")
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


def build(root, control_hints=None):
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
        control_hints=control_hints,
    )
    loop.client.loop, loop.client.mgr = loop, Manager(root, source)
    return source, loop


def test_loop_on_synthetic_replay(tmp_path):
    source, loop = build(tmp_path)
    loop.run(lambda: source.t >= N - 1)
    log = [json.loads(x) for x in (tmp_path / "teacher.log").read_text().splitlines()]
    con, att = loop.tables["contracts"].rows, loop.client.mgr.att.rows
    assert con["text"].tolist() == [
        b"walk to the castle door",
        b"collect a star",
        b"read the sign",
        b"collect a star",
        b"collect a star",
    ]
    assert con["encoder_inputs"].shape == (5, 945) and con["encoder_inputs"][1, 274] == 1
    assert con["boxes"][0, 0].tolist() == DOOR and con["tgt_valid"][0].tolist() == [1, 0, 0, 1, 0, 0]
    assert con["source"].tolist() == [SOURCE.index("teacher")] * 5 and not con["stale"].any()
    assert att["outcome"].tolist() == [OUTCOME.index(o) for o in ("success", "superseded", "timeout", "timeout")] + [-1]
    assert att["successor"][1] == 3 and att["proposal_id"].tolist() == list(range(5))
    assert any(v.startswith("dedup:") for _, v in loop.verdicts)
    assert any("the previous goal 'collect a star' timed out (attempt 1 of 3)" in t for t in loop.client.live_texts)
    ver = loop.tables["verify_labels"].rows
    assert ver["instance"].tolist() == [1, 3] and ver["answer"].tolist() == [1, 1]
    assert ver["before_t"].tolist() == att["t_start"][[0, 2]].tolist()
    first = {
        k: next(x["t_query"] for x in log if x["kind"] == k)
        for k in ("LIVE", "HUD_SCHEMA", "STRATEGY_ROOT", "CONTROLS")
    }
    assert 50 <= first["LIVE"] < first["HUD_SCHEMA"] < first["STRATEGY_ROOT"] < first["CONTROLS"]
    assert first["CONTROLS"] >= 150 * HZ
    assert loop.counts["RETRO"]["aborted"] == 1 and loop.client.aborts == 1
    clips, pairs = loop.tables["clip_labels"].rows, loop.tables["pair_labels"].rows
    assert len(pairs) >= 4 and len(pairs) % 2 == 0
    assert pairs["order"].tolist() == [0, 1] * (len(pairs) // 2) and pairs["consistent"].all()
    assert pairs["preferred"].tolist() == [0, 1] * (len(pairs) // 2)
    for left, right in zip(pairs[::2], pairs[1::2], strict=True):
        assert clips["t_start"][left["clip_a"]] == clips["t_start"][right["clip_b"]]
        assert clips["within"][left["clip_a"]] == clips["within"][right["clip_b"]] == 1
    live = clips[clips["kind"] == 1]
    assert len(live) > 0 and (live["within"] == -2).all() and (live["weight"] == 0.5).all()
    labels = loop.tables["hud_labels"].rows
    follows = labels[labels["hud_changed"] == 2]
    assert len(follows) == 2 and follows["t"][1] - follows["t"][0] == 4 * HZ
    assert (follows["vals"][:, 1] == 1).all() and (follows["mask"][:, 1] == 1).all()
    changed = labels[(labels["hud_changed"] == 0) & (labels["vals"][:, 1] == 1)]
    assert CHANGE_T <= changed["t"][0] <= CHANGE_T + 5 * HZ
    assert loop.admission.stats()["counts"]["HUD_CHANGE"]["popped"] == 1
    assert len(changed) == 1 and changed["t"][0] + 2 * HZ == follows["t"][0]
    assert any((labels["t"] == changed["t"][0] - 2 * HZ) & (labels["mask"][:, 1] > 0))
    assert labels["vals"][0, 0] == 4 and labels["mask"][0].tolist() == [1] + [0] * 7
    assert "hud_crops" not in loop.tables and not (tmp_path / "replay" / "hud_crops.bin").exists()
    assert loop.n["root_increments"] == 1 and loop.report()["comparative_hud_reads"] >= 5
    assert loop.root["elems"] == ["stars"] and loop.root["slots"] == [1]
    hs = json.loads((tmp_path / "hud_schema.json").read_text())
    assert hs["root_elems"] == ["stars"] and [e["box_2d"] for e in hs["elements"]] == [LIVES, STARS]
    assert loop.report()["json_validity"] == 1.0 and loop.report()["pointing"]["pass_rate"] == 1.0
    assert (tmp_path / "narrative.json").exists() and (tmp_path / "schemas.npz").exists()
    later = contract(
        "go to the moat",
        "navigate",
        {"type": "place_transition", "completion_evidence": "the character crosses the moat"},
        30,
    )
    job = dict(kind="LIVE", tag=dict(instance=1, epoch=0, t=N - 1), payload={})
    loop.handle("LIVE", later, job)
    assert loop.tables["contracts"].rows["stale"][-1] == 1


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
        "goal #10: 'reach place 3' (navigate; success counter node=3; source self); "
        "completion evidence: ; age 2 s of 20 s; attempts 0"
    )
    assert loop.ledger_str().startswith(
        "contracts committed 2: success 0, timeout 1, death 0, superseded 0, reset 0, unconfirmed 0, open 1; "
        "ledger: completion 0"
    )


def test_controls_requests_keep_brief_hints_and_summary_vocabulary(tmp_path):
    hints = dict(pause_controls=["START"], confirm_control="A", camera_controls=["C_LEFT", "C_RIGHT"])
    source, loop = build(tmp_path, hints)
    source.clock = lambda: 190.0
    loop.triggers = lambda: None
    sent = []

    def chat(messages, kind, schema=None):
        sent.append((messages, schema))
        reply = dict(
            controls=[dict(control="B", effect="no visible effect")], confirm="A", pause="START", camera=["C_LEFT"]
        )
        assert kind == "CONTROLS" and valid(kind, reply, schema)
        return SimpleNamespace(
            text=json.dumps(reply),
            obj=reply,
            ok=True,
            finish="stop",
            prompt_tokens=1,
            completion_tokens=1,
            seconds=0,
            aborted=False,
        )

    loop.client.chat = chat
    control = next(c for c in loop.control_frames if c[0] == "B")
    for payload in (dict(controls=[control]), dict(summary=True)):
        loop.push(dict(kind="CONTROLS", forced=True, payload=payload))
        assert loop.step()
    names = [n for n, _ in loop.control_frames]
    for i, (messages, schema) in enumerate(sent):
        parts = messages[1]["content"]
        assert parts[0] == dict(type="text", text="Brief: " + CFG["brief"])
        assert json.loads(parts[1]["text"].split(": ", 1)[1]) == hints
        assert sum(p["type"] == "image_url" for p in parts) == (8 if i == 0 else 0)
        assert ", ".join(names) in parts[-1]["text"]
        props = schema["properties"]
        assert props["controls"]["items"]["properties"]["control"]["enum"] == (["B"] if i == 0 else names)
        assert props["confirm"]["enum"] == names + [None]
    assert json.loads((tmp_path / "controls.json").read_text())["confirm"] == "A"


def test_self_mode_records_ema_history_and_tagged_self_audits(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    job = dict(
        kind="LIVE",
        payload={},
        tag=dict(instance=0, epoch=0, t=1500, intent=embed([DOOR_JS["contract"]["text"]])[0].tolist()),
    )
    for _ in range(30):
        loop.live(DOOR_JS, job, 1900)
    state = json.loads((tmp_path / "self_mode.json").read_text())
    assert len(state["agreement"]) == 10 and min(state["agreement"]) > 0.8 and not state["audits"]
    assert state["agreement"][-1] == loop.admission.agree and state["agreement"][-1] < 1
    loop.client.mgr.att.append(instance=1, source=SOURCE.index("self"), t_start=100, t_end=1500)
    loop.client.mgr.att.append(instance=2, source=SOURCE.index("teacher"), t_start=1501, t_end=-1)
    job["tag"].update(instance=1, t=1400)
    loop.live(KEEP | dict(progress="regressed"), job, 1900)
    job["tag"].update(instance=2, t=1600)
    loop.live(KEEP | dict(progress="regressed"), job, 1900)
    state = json.loads((tmp_path / "self_mode.json").read_text())
    assert state["audits"] == [[1, 1400, "regressed"]]
    assert state["agreement"] == loop.self_status["agreement"]
    job["tag"].update(instance=1, t=1450)
    loop.live(KEEP | dict(progress="regressed"), job, 1900)
    job["tag"].update(t=1490)
    loop.live(KEEP | dict(progress="partial"), job, 1900)
    assert json.loads((tmp_path / "self_mode.json").read_text())["audits"] == [
        [1, 1400, "regressed"],
        [2, 1450, "regressed"],
        [3, 1490, "partial"],
    ]


def test_strategy_rejects_recent_schema_and_publishes_shelving(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    text = PLAN[0]["text"]
    loop.client.mgr.att.append(instance=1, schema_id=0, text=text.encode(), e_g=embed([text])[0], t_end=-1)
    job = dict(kind="STRATEGY", forced=True, payload=dict(stuck=True))
    ctx = loop.ctx(job)
    assert ctx["avoid"] == text
    loop.handle("STRATEGY", REPLY["STRATEGY"], job)
    assert job["verdict"] == "strategy repeats a recent schema"
    assert not (tmp_path / "strategy.json").exists() and loop.admission.queue[-1]["payload"]["retry"]
    new = dict(REPLY["STRATEGY"], plan=[dict(text="find another entrance", success_type="place_transition")] + PLAN[1:])
    sid = loop.schemas.assign(embed(["collect a star"])[0], "collect a star", 2, 0, ("stars", 1, None))
    loop.handle("STRATEGY", new, job)
    result = json.loads((tmp_path / "strategy.json").read_text())
    assert result == dict(t=1900, restart=False, shelved=[[sid, ["stars", 1, None], 10900]])
    assert loop.narrative.d["plan"][0]["text"] == "find another entrance"


def test_root_verify_queues_fresh_frames_without_counter(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    job = dict(kind="LIVE", payload={}, tag=dict(instance=0, epoch=0, t=1500))
    loop.root.update(verify_text="mission completion screen appears", elems=[])
    loop.live(KEEP, job, 1900)
    query = next(j for j in loop.admission.queue if j["kind"] == "VERIFY")
    assert query["payload"] == dict(
        instance=-1, before_t=0, after_t=1500, goal="Root objective", evidence=loop.root["verify_text"]
    )
    loop.handle("VERIFY", dict(achieved="no"), query | {"tag": job["tag"]})
    assert loop.root_before == 1500 and loop.tables["verify_labels"].rows[0]["instance"] == -1
    loop.admission.queue.clear()
    loop.root["elems"] = ["stars"]
    loop.live(KEEP, job, 1900)
    assert not any(j["kind"] == "VERIFY" for j in loop.admission.queue)


def test_hud_values_only_from_comparative_reads(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    job = dict(kind="HUD_SCHEMA", payload={}, tag=dict(instance=0, epoch=0, t=100))
    loop.handle("HUD_SCHEMA", REPLY["HUD_SCHEMA"], job)
    labels = loop.tables["hud_labels"]
    assert len(labels) == 0 and {j["payload"]["slot"] for j in loop.admission.queue if j["kind"] == "HUD_READ"} == {
        0,
        1,
    }
    loop.handle("LIVE", KEEP | {"hud_reads": {"stars": 99}}, job)
    change = dict(job, payload=dict(t=300, slot=1))
    loop.handle("HUD_CHANGE", dict(changed=True), change)
    assert len(labels) == 0 and not loop.hud.current(300)[1].any()
    loop.root["slots"] = [1]
    loop.handle("HUD_READ", dict(before=7, after=8, changed=True), change)
    assert labels.rows["t"].tolist() == [280, 300] and labels.rows["vals"][:, 1].tolist() == [7, 8]
    assert loop.hud.deltas(1, 0, 300) == 1 and [f[0] for f in loop.followups] == [320, 360]
    follow = dict(job, payload=dict(t=320, t_inc=300, slot=1))
    loop.handle("HUD_FOLLOWUP", dict(before=7, after=99, changed=False), follow)
    assert labels.rows[-1]["hud_changed"] == 0 and labels.rows[-1]["t"] == 280
    assert labels.rows[-1]["vals"][1] == 7 and 320 not in labels.rows["t"]
    assert not (labels.rows["vals"] == 99).any()
    loop.handle("HUD_READ", dict(before=7, after=99, changed=False), dict(job, payload=dict(t=400, slot=1)))
    assert labels.rows["t"][-2:].tolist() == [380, 400] and (labels.rows["vals"][-2:, 1] == 7).all()
    assert not (labels.rows["vals"] == 99).any() and loop.hud.label_t[1] == 400


def test_comparative_followups_do_not_confirm_other_increments(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    job = dict(kind="HUD_SCHEMA", payload={}, tag=dict(instance=0, epoch=0, t=900))
    loop.handle("HUD_SCHEMA", REPLY["HUD_SCHEMA"], job)
    loop.root["slots"] = [1]
    ledger, labels = loop.client.mgr.ledger, loop.tables["hud_labels"]
    root = Root(CFG["ledger"]["root"], HZ, loop.hud, ledger)
    root.register(1000, 1, "stars", 0, 4, 0)
    read = dict(job, payload=dict(t=1020, slot=1))
    loop.handle("HUD_READ", dict(before=4, after=6, changed=True), read)
    assert labels.rows["t"].tolist() == [1000, 1020]
    assert labels.rows["vals"][:, 1].tolist() == [4, 6]
    root.register(1020, 1, "stars", 4, 6, 0)
    for t in (1040, 1080):
        follow = dict(job, payload=dict(t=t, t_inc=1020, slot=1))
        loop.handle("HUD_FOLLOWUP", dict(before=0, after=0, changed=False), follow)
        assert root.followups(labels.rows, t, source=0, teacher_on=True) == []
    assert not np.isin(labels.rows["t"], [1040, 1080]).any()
    assert not ledger.events("root_event")
    loop.handle("HUD_READ", dict(before=6, after=7, changed=True), dict(job, payload=dict(t=1100, slot=1)))
    root.register(1100, 1, "stars", 6, 7, 0)
    for t in (1120, 1160):
        follow = dict(job, payload=dict(t=t, t_inc=1100, slot=1))
        loop.handle("HUD_FOLLOWUP", dict(before=6, after=7, changed=True), follow)
        root.followups(labels.rows, t, source=0, teacher_on=True)
    events = ledger.events("root_event")
    assert len(events) == 1 and events[0]["t"] == 1100
    assert (events[0]["value_before"], events[0]["value_after"]) == (6, 7)


def test_hud_schema_epoch_discards_old_jobs_and_read_chains(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.hud_schema(REPLY["HUD_SCHEMA"], 100)
    loop.label(100, 1, 0, 100)
    old = next(j for j in loop.admission.queue if j["kind"] == "HUD_READ" and j["payload"]["slot"] == 1)
    loop.ctx(old)
    assert old["payload"]["schema_t"] == old["tag"]["schema_t"] == 100
    loop.followups = [(220, 1, 200)]
    loop.stale_read[1] = 90
    loop.push(dict(kind="HUD_FOLLOWUP", t=3000, payload=dict(t=3000, slot=1, t_inc=200)))
    loop.hud_schema(REPLY["HUD_SCHEMA"], 200)
    assert not loop.followups and not loop.stale_read and not loop.pending
    assert (loop.hud.label_t == -1).all() and all(not any(c) for c in loop.hud.chain)
    assert loop.ctx(old) is None
    loop.handle("HUD_READ", dict(before=0, after=99, changed=True), old)
    assert old["verdict"] == "stale HUD schema" and len(loop.tables["hud_labels"]) == 1
    reads = [j for j in loop.admission.queue if j["kind"] == "HUD_READ"]
    assert len(reads) == 2 and all(j["payload"]["schema_t"] == 200 for j in reads)
    new = next(j for j in reads if j["payload"]["slot"] == 1)
    loop.ctx(new)
    loop.handle("HUD_READ", dict(before=3, after=3, changed=False), new)
    labels = loop.tables["hud_labels"].rows
    assert labels["schema_t"].tolist() == [100, 200, 200]
    assert loop.hud.chain[1][0][-1][1] == 3
    live = dict(kind="LIVE", payload={})
    loop.ctx(live)
    assert live["tag"]["schema_t"] == 200
    loop.handle("LIVE", KEEP | dict(hud_reads={"stars": 99}), live)
    assert len(loop.tables["hud_labels"]) == 3
    loop.write_hud_schema()
    saved = json.loads((tmp_path / "hud_schema.json").read_text())
    assert saved["t"] == saved["schema_t"] == 200


def test_retro_order_swap_consistency(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    first = dict(A=clip(3, "closer", False, "approaches"), B=clip(1, "same", True, "camera turns"), preferred="equal")
    for c in (first["A"], first["B"]):
        c.pop("camera_only")
    assert valid("RETRO", first)
    second = dict(A=first["B"], B=clip(2, "farther", False, "moves away"), preferred="equal")
    job = dict(kind="RETRO", payload=dict(a=(600, 680), b=(800, 880), goal="enter the doorway"), tag=dict(t=880))
    loop.handle("RETRO", first, job)
    assert not len(loop.tables["clip_labels"]) and not len(loop.tables["pair_labels"])
    swapped = next(j for j in loop.admission.queue if j["kind"] == "RETRO")
    assert swapped["payload"]["a"] == (800, 880) and swapped["payload"]["b"] == (600, 680)
    loop.handle("RETRO", second, swapped)
    clips, pairs = loop.tables["clip_labels"].rows, loop.tables["pair_labels"].rows
    assert pairs["preferred"].tolist() == [2, 2] and pairs["order"].tolist() == [0, 1]
    assert pairs["consistent"].tolist() == [[1, 0, 1, 0, 1], [1, 1, 0, 1, 0]]
    assert clips["within"].tolist() == [-2, 0, 0, -2] and clips["end_state"].tolist() == [-1, 1, 1, -1]
    assert clips["camera_only"].tolist() == [-1] * 4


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


def test_failed_pointing_probe_marks_live_and_converts_cells_before_guards(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.triggers = lambda: None
    for t in range(CFG["teacher"]["pointing_probe"]["frames"]):
        loop.handle("POINT", dict(label="object", box_2d=[0, 0, 20, 20]), dict(payload=dict(t=t), tag=dict(t=t)))
    assert loop.mode == "som" and not any(p["passed"] for p in loop.points)
    reply = DOOR_JS | dict(targets=[dict(label="passage", cell="D3")], hazards=[dict(label="hazard", cell="E3")])

    def chat(messages, kind, schema=None):
        assert kind == "LIVE" and valid(kind, reply, schema)
        parts = messages[1]["content"]
        images = [p for p in parts if p["type"] == "image_url"]
        assert images[-1] == image_part(som(source.jpeg(source.t)), IMG["current"])
        assert images[-2] == image_part(source.jpeg(source.t), IMG["clip"])
        assert (
            "bounding box" not in messages[0]["content"] and "cell holding most of the target" in messages[0]["content"]
        )
        assert "dialog box" in parts[-1]["text"] and "targets: cell labels" in parts[-1]["text"]
        assert "columns A to H" in parts[-1]["text"] and "rows 1 to 5" in parts[-1]["text"]
        assert not valid(kind, reply | dict(targets=[dict(cell="I1")]), schema)
        assert not valid(kind, reply | dict(hazards=[dict(box_2d=DOOR)]), schema)
        assert not valid(kind, reply | dict(macro=[dict(control="confirm", value="tap", ms=500)]), schema)
        loop.mode = "box"
        return SimpleNamespace(
            text=json.dumps(reply),
            obj=reply,
            ok=True,
            finish="stop",
            prompt_tokens=1,
            completion_tokens=1,
            seconds=0,
            aborted=False,
        )

    loop.client.chat = chat
    loop.push(dict(kind="LIVE", forced=True))
    assert loop.step()
    row = loop.tables["contracts"].rows[0]
    assert row["boxes"][0].tolist() == som_box("D3") and row["boxes"][3].tolist() == som_box("E3")
    assert row["tgt_valid"][[0, 3]].tolist() == [1, 1]
    assert reply["targets"] == [dict(label="passage", cell="D3")]
    ctx = loop.ctx(dict(kind="LIVE", payload={}))
    assert not ctx["som"]


def test_live_macro_vocabulary_and_keep_require_the_active_tag(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.triggers = lambda: None
    reply = KEEP | dict(macro=[dict(control="A", value="tap", ms=500)])

    def chat(messages, kind, schema=None):
        assert kind == "LIVE" and valid(kind, reply, schema)
        line = messages[1]["content"][-1]["text"]
        assert "Allowed macro control names: " in line and "stick_l" in line and "C_LEFT" in line
        assert schema["properties"]["macro"]["items"]["properties"]["control"]["enum"] == loop.macro_controls
        assert not valid(kind, reply | dict(macro=[dict(control="confirm", value="tap", ms=500)]), schema)
        return SimpleNamespace(
            text=json.dumps(reply),
            obj=reply,
            ok=True,
            finish="stop",
            prompt_tokens=1,
            completion_tokens=1,
            seconds=0,
            aborted=False,
        )

    loop.client.chat = chat
    loop.push(dict(kind="LIVE", forced=True))
    assert loop.step() and loop.n["requeried"] == 1 and not len(loop.tables["macros"])
    retry = next(j for j in loop.admission.queue if j["kind"] == "LIVE")
    assert "no active contract" in retry["payload"]["reason"]
    assert loop.step() and loop.n["requeried"] == 1 and not len(loop.tables["contracts"])
    att = loop.client.mgr.att
    att.append(instance=1, source=SOURCE.index("self"), t_start=100, t_end=-1)
    job = dict(kind="LIVE", payload={})
    loop.ctx(job)
    assert loop.guard_ctx(job, source.t)["active"] is None
    loop.live(reply, job, source.t)
    assert job["verdict"] == "keep" and len(loop.tables["macros"]) == 1
    att.rows["t_end"][0] = 1800
    loop.live(reply, job, source.t)
    assert job["verdict"].startswith("requery: no active contract") and len(loop.tables["macros"]) == 1
    att.append(instance=2, source=SOURCE.index("frontier"), t_start=1801, t_end=-1)
    loop.live(reply, job, source.t)
    assert job["verdict"].startswith("requery: the tagged contract") and len(loop.tables["macros"]) == 1
    loop.ctx(job)
    loop.live(reply, job, source.t)
    assert job["verdict"] == "keep" and loop.tables["macros"].rows["instance"].tolist() == [1, 2]
    loop.live(reply | dict(macro=[dict(control="confirm", value="tap", ms=500)]), job, source.t)
    assert job["verdict"].startswith("requery: unknown macro control") and len(loop.tables["macros"]) == 2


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


def test_live_memory_published_before_strategy_or_shutdown(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 180.0
    job = dict(kind="LIVE", tag=dict(instance=0, epoch=0, t=1800), payload={})
    reply = DOOR_JS | dict(
        narrative_delta=dict(
            places_add=[dict(node=0, name="lawn", notes="start")],
            hazards_add=[dict(node=1, text="deep water")],
        )
    )
    loop.live(reply, job, source.t)
    published = json.loads((tmp_path / "narrative.json").read_text())
    actor_ledger = loop.client.mgr.ledger
    topomap = SimpleNamespace(next_id=4, names={}, flags=np.zeros(4, np.uint8))
    actor_ledger.narrative(source.t, published, topomap)
    assert topomap.names == {0: "lawn"} and topomap.flags[1] == 4
    assert actor_ledger.events("place_name")[0]["t"] == source.t
    assert actor_ledger.events("hazard_tag")[0]["text"] == "deep water"
    schemas = SchemaTable(CFG["schemas"]).load(tmp_path / "schemas")
    sid = int(loop.tables["contracts"].rows["schema_id"][0])
    assert schemas.row(sid)["text"] == DOOR_JS["contract"]["text"]
    loop.client.mgr.att.append(instance=1, schema_id=sid, t_start=1800, t_end=1820, outcome=0)
    loop.memory(1820)
    schemas.load(tmp_path / "schemas")
    assert schemas.row(sid)["attempts"] == schemas.row(sid)["successes"] == 1
    assert schemas.row(sid)["mean_duration"] == 2
    actor_ledger.root_event(1900, 1, "stars", 0, 1, 1, 2)
    loop.memory(1900)
    schemas.load(tmp_path / "schemas")
    assert schemas.row(sid)["mean_r_root"] == 1


def test_teacher_log_preserves_full_non_live_response(tmp_path):
    _, loop = build(tmp_path)
    obj = dict(narrative="evidence " * 400, plan=[dict(text="a new plan")])
    reply = SimpleNamespace(
        obj=obj,
        text=json.dumps(obj),
        seconds=1,
        prompt_tokens=5,
        completion_tokens=6,
        ok=True,
        finish="stop",
        aborted=False,
    )
    job = dict(kind="STRATEGY", tag=dict(t=10), t_query=10, verdict="strategy repeats a recent schema")
    loop.write_log(job, reply)
    record = json.loads((tmp_path / "teacher.log").read_text().splitlines()[-1])
    assert json.loads(record["result"]) == obj and record["verdict"] == job["verdict"]
