import hashlib
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from couch.adapter.base import STICK
from couch.configs import load
from couch.memory.replay import LEDGER_KIND, LIVE_REASON, REQUEST_KIND, TABLES, VERIFY_REASON, Replay, Table
from couch.memory.schemas import SchemaTable
from couch.memory.topomap import Snapshot
from couch.perception import hud
from couch.runtime import probe
from couch.runtime.publish import replace
from couch.teacher import guards, prompts
from couch.teacher.admission import HUD, Admission
from couch.teacher.client import Reply, som_box
from couch.teacher.guards import OUTCOME, SOURCE, SUCCESS, TYPE
from couch.teacher.schema import enum_schema

PATCH, CONTROLS_CHUNK = 16, 1
LIVE0_S, HUD0_S, HUD_EVERY_S, CONTROLS_S, POINT_SPAN_S, RETRO_RECENT_S = 5, 20, 600, 150, (60, 150), 600
NARRATIVE_CHARS = 2400
STALE_READ_S = 60
POINT_MARGIN, POINT_MIN = 0.15, 2
STICK_NAME = {v: k for k, v in STICK.items()}
END_STATE = {"regressed": 0, "none": 1, "partial": 2, "achieved": 3}
WITHIN = {"closer": 1, "same": 0, "farther": -1}
DAMAGE = {"none": 0, "damage": 1, "death": 2}
ANSWER = {"no": 0, "yes": 1, "unknown": 2}
PREFERRED = {"A": 0, "B": 1, "equal": 2}
VERIFY_IDX, TEACHER = SUCCESS.index("teacher_verify"), SOURCE.index("teacher")
TEACHER_TABLES = ("contracts", "verify_labels", "hud_labels", "clip_labels", "pair_labels", "macros")
REASON_LINE = {
    "boot": "the run has just started; propose the first goal",
    "stuck": "the policy is stuck: no new place and no progress for 90 s",
    "timeout": "the previous goal '{text}' timed out (attempt {n} of {max})",
    "life_lost": "a life was lost during '{text}'",
    "nocontrol": "the agent has had no control for over 3 s (a menu or a cutscene)",
    "psi_cross": "progress on '{text}' looks high (Psi crossed 0.8)",
    "target_lost": "the tracked target of '{text}' was lost",
    "proposal": "the manager requests a proposal",
    "precondition": "a precondition of '{text}' failed; propose a goal that establishes it or a different goal",
}
SHELVED_LINE = "; that schema is now shelved: the next goal must be a different schema"


def jpeg_bytes(rgb):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def write_json(path, obj):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=float))
    replace(tmp, path)


def args_of(r):
    args = (r["elem_name"].decode() or None, int(r["k"]) or None, int(r["node"]) if r["node"] >= 0 else None)
    return args + (int(r["target_track"]),) if r["success"] == SUCCESS.index("state_change") else args


def coherence(F, box, R, C):
    y, x = (np.arange(R) + 0.5) / R * 1000, (np.arange(C) + 0.5) / C * 1000
    inside = (((y >= box[0]) & (y < box[2]))[:, None] & ((x >= box[1]) & (x < box[3]))).ravel()
    n_in = int(inside.sum())
    if n_in < POINT_MIN or n_in == len(inside):
        return dict(n_in=n_in, cos_in=0.0, cos_out=0.0, passed=False)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    m = np.asarray(F, np.float32)[inside].mean(0)
    m /= np.linalg.norm(m) + 1e-6
    cin, cout = float((Fn[inside] @ m).mean()), float((Fn[~inside] @ m).mean())
    return dict(n_in=n_in, cos_in=cin, cos_out=cout, passed=bool(cin - cout >= POINT_MARGIN))


class Source:
    def __init__(self, run_dir, hz, playback=False, clock=time.monotonic):
        self.run_dir, self.hz, self.playback, self.clock = Path(run_dir), hz, playback, clock
        self.replay = Replay.open(self.run_dir / "replay", "r")
        self.t0, self.snap, self.snap_mtime, self.R, self.C = clock(), None, None, None, None
        self.tables, self.led, self.request_cursor = {}, None, 0

    def start(self):
        self.t0 = self.clock()

    @property
    def t(self):
        n = len(self.replay)
        return min(int((self.clock() - self.t0) * self.hz), n - 1) if self.playback else n - 1

    @property
    def grid(self):
        if self.R is None:
            self.rgb(0)
        return self.R, self.C

    def jpeg(self, i):
        return self.replay.jpeg(i)

    def rgb(self, i):
        x = cv2.imdecode(np.frombuffer(self.jpeg(i), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        self.R, self.C = x.shape[0] // PATCH, x.shape[1] // PATCH
        return x

    def F(self, i):
        return np.asarray(self.replay.m["F"][i], np.float32)

    def node(self, i):
        return int(self.replay.m["node_id"][i])

    def rows(self, name):
        if name not in self.tables:
            if not (self.run_dir / "replay" / f"{name}_layout.json").exists():
                return np.zeros(0, np.dtype(TABLES[name]))
            self.tables[name] = Table.open(self.run_dir / "replay", name, "r")
        return self.tables[name].rows

    def ledger(self):
        if self.led is None and (self.run_dir / "replay" / "ledger_layout.json").exists():
            from couch.memory.ledger import Ledger

            self.led = Ledger(Table.open(self.run_dir / "replay", "ledger", "r"), self.hz)
        if self.led is not None:
            self.led.sync()
        return self.led

    def stats(self):
        try:
            return json.loads((self.run_dir / "actor_stats.json").read_text())
        except (OSError, ValueError):
            return {}

    def active(self, t):
        a = self.rows("attempts")
        ok = np.flatnonzero((a["t_end"] == -1) & (a["t_start"] <= t))
        return None if not len(ok) else a[ok[-1]]

    def instance_at(self, t):
        a = self.rows("attempts")
        ok = np.flatnonzero((a["t_start"] <= t) & ((t <= a["t_end"]) | (a["t_end"] == -1)))
        return 0 if not len(ok) else int(a["instance"][ok[-1]])

    def requests(self):
        r = self.rows("requests")
        new, self.request_cursor = r[self.request_cursor :], len(r)
        return new

    def snapshot(self):
        p = self.run_dir / "map" / "snapshot.npz"
        if p.exists() and p.stat().st_mtime_ns != self.snap_mtime:
            self.snap_mtime = p.stat().st_mtime_ns
            self.snap = Snapshot.load(p)
        return self.snap

    def thumbs(self, ids):
        s = self.snapshot()
        return [(int(i), self.jpeg(int(s.created_t[i]))) for i in ids]

    def clip(self, t_end, n, span_s):
        return [self.jpeg(max(0, t_end - round((n - 1 - i) * span_s * self.hz / n))) for i in range(n)]

    def crops(self, t, boxes):
        return hud.crops(self.rgb(t), boxes)

    def landmarks(self, n, named=()):
        s = self.snapshot()
        if s is None:
            return []
        alive = set(np.flatnonzero((s.merged_into == -1) & (s.created_t <= self.t)).tolist())
        ids = [int(i) for i in named if i in alive]
        ids += sorted(alive - set(ids), key=lambda i: (-s.visits[i], i))
        return ids[:n]


class Narrative:
    def __init__(self):
        self.d = {k: "" for k in ("game", "controls", "hud", "root_schema", "beliefs")}
        self.d.update(places=[], plan=[], failed=[], hazards=[])

    def patch(self, delta):
        for p in delta.get("places_add") or []:
            self.d["places"] = [q for q in self.d["places"] if q["node"] != p["node"]] + [p]
        self.d["hazards"] += delta.get("hazards_add") or []
        if delta.get("beliefs"):
            self.d["beliefs"] = delta["beliefs"]

    def replace(self, js, shelved_until):
        n = js["narrative"]
        self.d.update({k: n.get(k, v) for k, v in self.d.items() if k not in ("plan", "failed")})
        self.d["plan"] = js.get("plan") or []
        self.d["failed"] = [
            dict(schema=s["schema_text"], reason=s["reason"], shelved_until=shelved_until)
            for s in js.get("shelve") or []
        ]

    def plan(self, t, hz, events, max_age_s=240):
        source, goals = self.d.get("plan_source") or {}, self.d["plan"]
        query, result = source.get("query_t", -1), source.get("result_t", -1)
        if not goals or source.get("kind") != "STRATEGY" or not 0 <= query <= result <= t:
            return None
        if (
            t - result >= max_age_s * hz
            or source.get("sha256") != hashlib.sha256(json.dumps(goals, sort_keys=True).encode()).hexdigest()
        ):
            return None
        boundary = np.isin(events["kind"], [LEDGER_KIND.index(k) for k in ("reset", "life_lost")])
        if np.any(boundary & (events["t"] > query) & (events["t"] <= t)):
            return None
        return dict(source=dict(source), goals=list(goals))

    def text(self, include_plan=True):
        d = {**self.d, "places": list(self.d["places"]), "hazards": list(self.d["hazards"])}
        if not include_plan:
            d.pop("plan", None)
            d.pop("plan_source", None)
        while len(s := json.dumps(d)) > NARRATIVE_CHARS and (d["hazards"] or d["places"]):
            (d["hazards"] or d["places"]).pop(0)
        return s

    def save(self, path):
        write_json(path, self.d)

    def load(self, path):
        self.d.update(json.loads(Path(path).read_text()))


class TeacherLoop:
    def __init__(
        self,
        cfg,
        source,
        client,
        embedder,
        admission,
        brief,
        action_spec,
        run_dir,
        retro_pairs=None,
        sleep=time.sleep,
        control_hints=None,
    ):
        self.cfg, self.tc, self.hz = cfg, cfg["teacher"], cfg["runtime"]["tick_hz"]
        self.source, self.client, self.embed, self.admission, self.sleep = source, client, embedder, admission, sleep
        self.brief, self.spec, self.run_dir = brief, action_spec, Path(run_dir)
        self.macro_controls = guards.macro_controls(action_spec)
        self.control_hints = control_hints or {}
        self.retro_pairs = list(retro_pairs or [])
        self.tables = {k: Table.open(self.run_dir / "replay", k, "w") for k in TEACHER_TABLES}
        if cfg["student"]["grounder"].get("explicit_visibility_labels", False):
            self.tables["ground_labels"] = Table.open(self.run_dir / "replay", "ground_labels", "w")
        self.narrative, self.schemas = Narrative(), SchemaTable(cfg["schemas"])
        self.memory_t = -1
        self.track_counts = {}
        self.motor_reviewed_end, self.motor_history = -1, []
        self.observer, self.mechanics_at = None, -np.inf
        self.motor_reviewed_source = dict(macro=-1, student=-1)
        self.motor_review_next = "macro"
        self.menu_history = []
        self.motor_strategy_at, self.motor_strategy_done = -np.inf, -1
        self.hud = hud.HudSource(cfg["perception"]["hud"]["source"], self.hz)
        self.elements, self.boxes, self.hud_t, self.stale_read = [], [], -1, {}
        self.hud_change = hud.Change()
        self.hud_reads = 0
        self.hud_schema_t, self.hud_push_t = None, None
        self.root = {"elems": [], "slots": [], "verify_text": None, "done": False}
        self.root_before = 0
        self.controls, self.controls_done, self.restart = None, 0, []
        self.proposals, self.shelved = {}, {}
        self.agree, self.verdicts = [], []
        self.self_status, self.self_audit = dict(agreement=[], audits=[]), 0
        self.mode, self.points = "box", []
        self.log = open(self.run_dir / "teacher.log", "w")
        self.counts, self.n = {}, dict(proposed=0, stale=0, rejected=0, requeried=0, root_increments=0)
        self.queued, self.pending, self.followups, self.in_flight, self.preempted = set(), [], [], None, False
        self.lock = threading.Lock()
        self.booted = set()
        self.rng = np.random.default_rng(0)
        pp = self.tc["pointing_probe"]
        self.point_ts, self.point_k = (np.linspace(*POINT_SPAN_S, pp["frames"]) * self.hz).round().astype(int), 0
        self.control_frames = self.probe_frames()
        self.controls_t = max(CONTROLS_S * self.hz, self.control_frames[-1][1][-1] + 1)
        pc = self.cfg["runtime"]["probe"]
        step = (pc["hold_ms"] + pc["release_ms"]) * self.hz // 1000
        gap = (len(self.control_frames) + pc["random_s"] * self.hz // step) * step, pc["repeat_at_s"] * self.hz
        self.reference_ticks = np.linspace(gap[0] + 3 * self.hz, gap[1] - 5, 4).round().astype(int).tolist()

    def probe_frames(self):
        pc, spec = self.cfg["runtime"]["probe"], self.spec
        hold, rel = pc["hold_ms"] * self.hz // 1000, pc["release_ms"] * self.hz // 1000
        base, slots, out = probe.neutral(spec), [], []
        for f, kind, n in spec.factors:
            slots += [(kind, f, j) for j in range(1 if kind == "grid" else n)]
        for i, c in enumerate(probe.controls(spec)):
            k = int(np.flatnonzero(c != base)[0])
            kind, f, j = slots[k]
            name = STICK_NAME[int(c[k])] if kind == "grid" else spec.names[f][j]
            t0 = pc["repeat_at_s"] * self.hz + i * (hold + rel)
            out.append((name, np.linspace(t0, t0 + hold + 1, 4).round().astype(int).tolist()))
        return out

    def push(self, job):
        job = {"forced": False, "t": self.source.t, "tag": None, "payload": {}, **job}
        if job["kind"] == "STRATEGY" and self.tc.get("motor", {}).get("strategy_interval_s", 0) > 0:
            if (
                any(j["kind"] == "STRATEGY" for j in self.admission.queue)
                or self.in_flight is not None
                and self.in_flight["kind"] == "STRATEGY"
            ):
                return False
        if job["kind"] in HUD:
            job["payload"].setdefault("schema_t", self.hud_schema_t)
            if self.tc.get("motor", {}).get("strategy_interval_s", 0) > 0:
                job["root_hud"] = job.get("root_hud", False) or job["payload"].get("slot") in self.root["slots"]
        if job["t"] > self.source.t:
            self.pending.append(job)
            return True
        ok = self.admission.push(job)
        if ok:
            self.queued.add(job["kind"])
            with self.lock:
                if self.in_flight is not None and self.admission.preempts(job, self.in_flight):
                    self.preempted = True
                    self.client.abort()
        return ok

    def slot(self, name):
        return next((i for i, e in enumerate(self.elements) if e["name"] == name), -1)

    def request(self, r):
        kind, text = REQUEST_KIND[r["kind"]], r["text"].decode(errors="replace")
        if kind == "LIVE":
            reason = LIVE_REASON[r["reason"]]
            line = REASON_LINE[reason].format(text=text, n=int(r["n_attempts"]), max=self.tc["guards"]["max_attempts"])
            line += SHELVED_LINE if r["shelved"] else ""
            payload = dict(reason=line, stuck=reason == "stuck", lost=reason == "target_lost")
            self.push(dict(kind="LIVE", forced=True, payload=payload))
        elif kind == "VERIFY":
            ev = r["evidence"].decode(errors="replace") or text
            pl = dict(instance=int(r["instance"]), before_t=int(r["before_t"]), after_t=int(r["after_t"]))
            reason = VERIFY_REASON[r["reason"]]
            if reason == "goal_switch":
                pl["transition"] = True
            urgent = reason in ("achieved", "scene_change", "goal_switch") or (
                reason != "sample" and self.tc["verify"].get("transition_review_s", 0) > 0
            )
            self.push(dict(kind="VERIFY", forced=urgent, payload=dict(pl, goal=text, evidence=ev)))
        else:
            self.push(dict(kind="STRATEGY", forced=True, payload=dict(stuck=True)))

    def triggers(self):
        t = self.source.t
        if t < 0:
            return
        self.memory(t)
        s, hz = t / self.hz, self.hz
        self.admission.tick()
        held, self.pending = self.pending, []
        for j in held:
            self.push(j)
        for r in self.source.requests():
            self.request(r)
        if "LIVE" not in self.booted and s >= LIVE0_S:
            self.booted.add("LIVE")
            self.push(dict(kind="LIVE", forced=True, payload=dict(reason=REASON_LINE["boot"])))
        if "HUD_SCHEMA" not in self.queued and s >= HUD0_S:
            if self.hud_push_t is None or t - self.hud_push_t >= HUD_EVERY_S * hz:
                self.hud_push_t = t
                self.push(dict(kind="HUD_SCHEMA", forced=True))
        if "STRATEGY_ROOT" not in self.booted and self.hud_schema_t is not None:
            if s >= self.tc["strategy"]["root_bootstrap_at_s"]:
                self.booted.add("STRATEGY_ROOT")
                self.push(dict(kind="STRATEGY_ROOT", forced=True))
        if "CONTROLS" not in self.booted and t >= self.controls_t:
            self.booted.add("CONTROLS")
            for k in range(0, len(self.control_frames), CONTROLS_CHUNK):
                chunk = self.control_frames[k : k + CONTROLS_CHUNK]
                self.push(dict(kind="CONTROLS", forced=True, payload=dict(controls=chunk)))
        while self.point_k < len(self.point_ts) and t >= self.point_ts[self.point_k]:
            self.push(dict(kind="POINT", forced=True, payload=dict(t=int(self.point_ts[self.point_k]))))
            self.point_k += 1
        due, self.followups = [f for f in self.followups if f[0] <= t], [f for f in self.followups if f[0] > t]
        for td, slot, t_inc in due:
            pl = dict(t=td, slot=slot, t_inc=t_inc)
            self.push(dict(kind="HUD_FOLLOWUP", forced=True, payload=pl))
        self.hud_check(t)
        if self.root["done"] and "LIVE" not in self.queued:
            self.push(dict(kind="LIVE"))
        if "STRATEGY" not in self.queued and (self.in_flight is None or self.in_flight["kind"] != "STRATEGY"):
            self.push(dict(kind="STRATEGY"))
        self.reserve_strategy(t)
        if "RETRO" not in self.queued and self.retro_pair(t, False) is not None:
            self.push(dict(kind="RETRO"))

    def reserve_strategy(self, t):
        motor = self.tc.get("motor", {})
        interval = motor.get("strategy_interval_s", 0)
        if not motor.get("enabled") or interval <= 0 or t < self.controls_t:
            return
        if self.in_flight is not None and self.in_flight["kind"] == "STRATEGY":
            return
        now = self.admission.now()
        if now - self.motor_strategy_at < interval:
            return
        rows = self.source.rows("ledger")
        confirmed = rows[
            (rows["kind"] == LEDGER_KIND.index("completion"))
            & (rows["confirmation"] == 1)
            & (rows["soft"] == 0)
            & (rows["t"] <= t)
        ]
        latest = int(confirmed["t"].max()) if len(confirmed) else -1
        if (
            latest <= self.motor_strategy_done
            and t - max(latest, self.controls_t) < motor.get("strategy_no_completion_s", 90) * self.hz
        ):
            return
        job = next((j for j in self.admission.queue if j["kind"] == "STRATEGY"), None)
        if job is None or job["payload"].get("motor_plan"):
            return
        job["forced"], job["payload"]["motor_plan"] = True, True
        self.motor_strategy_at, self.motor_strategy_done = now, latest

    def hud_check(self, t):
        if not self.elements or t == self.hud_t:
            return
        cur, mask = self.source.crops(t, self.boxes)
        for s in np.flatnonzero(self.hud_change(cur, mask, t)):
            self.push(dict(kind="HUD_CHANGE", payload=dict(t=t, slot=int(s))))
        for s in {*self.root["slots"], *(i for i, e in enumerate(self.elements) if e.get("lives"))}:
            lt = int(self.hud.label_t[s])
            m, chain = self.source.replay.m, self.hud.chain[s][0]
            known = lt >= (self.hud_schema_t or 0) and bool(chain) and m["hud_val_mask"][t, s]
            suspected = bool(
                known
                and m["hud_source"][t, s] == 1
                and (
                    self.elements[s].get("lives")
                    and m["hud_vals"][t, s] < chain[-1][1]
                    or s in self.root["slots"]
                    and m["hud_vals"][t, s] > chain[-1][1]
                )
            )
            gap = max(self.cfg["ledger"]["root"]["followup_reads_s"]) * self.hz
            if suspected and t - self.stale_read.get(s, -1) >= gap:
                self.stale_read[s] = t
                self.push(dict(kind="HUD_READ", root_hud=True, payload=dict(t=t, slot=int(s), before_t=lt)))
                continue
            if lt >= 0 and t - max(lt, self.stale_read.get(s, -1)) >= STALE_READ_S * self.hz:
                self.stale_read[s] = t
                self.push(dict(kind="HUD_READ", payload=dict(t=t, slot=int(s), before_t=lt)))
        self.hud_t = t

    def memory(self, t):
        if t // self.hz == self.memory_t:
            return
        self.memory_t = t // self.hz
        ledger = self.source.ledger()
        roots = [] if ledger is None else [e["t"] for e in ledger.events("root_event") if not e["soft"]]
        if self.schemas.observe(self.source.rows("attempts"), roots, self.hz, t):
            self.schemas.save(self.run_dir / "schemas")

    def retro_pair(self, t, take):
        L = self.tc["retro"]["clip_s"] * self.hz
        if self.retro_pairs:
            a, b, goal = p = self.retro_pairs[0]
            if max(a[1], b[1]) > t:
                return None
            if take:
                self.retro_pairs.pop(0)
            return a, b, goal, p
        rows = self.source.rows("attempts")
        ok = np.flatnonzero((rows["t_end"] >= 0) & (rows["t_end"] - rows["t_start"] >= 2 * L))
        if not len(ok):
            return None
        recent = ok[rows["t_start"][ok] >= t - RETRO_RECENT_S * self.hz]
        pool = recent if len(recent) and self.rng.random() < self.tc["retro"]["recent_frac"] else ok
        i = int(self.rng.choice(pool))
        a = int(self.rng.integers(rows["t_start"][i], rows["t_end"][i] - 2 * L + 1))
        b = int(self.rng.integers(a + L, rows["t_end"][i] - L + 1))
        spans = [(a, a + L), (b, b + L)]
        self.rng.shuffle(spans)
        return spans[0], spans[1], rows["text"][i].decode(errors="replace"), None

    def hud_str(self, t, values=True):
        if not self.elements:
            return ""
        vals, mask, _ = self.hud.current(t)
        out = []
        for i, e in enumerate(self.elements):
            tags = [e["type"], e["polarity"]] + [k for k in ("progress", "lives") if e.get(k)]
            tags += ["root"] if i in self.root["slots"] else []
            v = f": {vals[i]:g}" if mask[i] else ": ?"
            out.append(f"{e['name']} ({', '.join(tags)}){v if values else ''}")
        return "; ".join(out)

    def done_str(self, done):
        out = []
        if not done:
            return out
        attempts, labels, events = (self.source.rows(name) for name in ("attempts", "verify_labels", "ledger"))
        for d in done:
            text = d.get("text") or self.schemas.text.get(d["schema_id"], f"schema {d['schema_id']}")
            text = text.decode(errors="replace") if isinstance(text, bytes) else text
            state = "tentative completion" if d.get("soft") else "completion recorded"
            line = f"{text}: {state} at t={d['t'] / self.hz:g} s, node {d['node']}"
            instance = d.get("instance", -1)
            verified = events[
                (events["kind"] == LEDGER_KIND.index("completion"))
                & (events["instance"] == instance)
                & (events["t"] == d["t"])
                & (events["schema_id"] == d["schema_id"])
                & (events["confirmation"] == 1)
                & (events["soft"] == 0)
            ]
            source = attempts[
                (attempts["instance"] == instance)
                & (attempts["t_end"] == d["t"])
                & (attempts["schema_id"] == d["schema_id"])
                & (attempts["outcome"] == OUTCOME.index("success"))
            ]
            if not d.get("soft") and len(verified) and len(source):
                a = source[-1]
                evidence = a["evidence"].decode(errors="replace")
                matches = labels[
                    (labels["instance"] == instance)
                    & (labels["before_t"] == a["t_start"])
                    & (labels["after_t"] > a["t_start"])
                    & (labels["after_t"] <= d["t"])
                    & (labels["query_t"] >= labels["after_t"])
                    & (labels["query_t"] <= d["t"])
                    & (labels["answer"] == ANSWER["yes"])
                ]
                if evidence and len(matches):
                    r = matches[-1]
                    line += (
                        f"; independent VERIFY confirmed this historical criterion in frames "
                        f"t={r['before_t'] / self.hz:g} and t={r['after_t'] / self.hz:g} s: " + json.dumps(evidence)
                    )
            out.append(line + ("; undone" if d.get("undone") else ""))
        return out

    def controls_str(self):
        names = [n for n, _ in self.control_frames]
        if self.controls is None:
            return "control names (effects unknown yet): " + ", ".join(names)
        c = self.controls
        s = "; ".join(f"{x['control']}: {x['effect']}" for x in c["controls"])
        return f"{s}. confirm: {c['confirm']}; pause: {c['pause']}; camera: {', '.join(c['camera'])}"

    def active_str(self, t, p):
        a = self.source.active(t)
        if a is None:
            s = "none"
        else:
            parts = [SUCCESS[a["success"]]]
            parts += [f"elem={a['elem_name'].decode()}"] if a["elem_name"] else []
            parts += [f"k={a['k']}"] if a["k"] > 0 else []
            parts += [f"node={a['node']}"] if a["node"] >= 0 else []
            s = f"goal #{a['instance']}: '{a['text'].decode(errors='replace')}' ({TYPE[a['type']]}; "
            s += f"success {' '.join(parts)}; source {SOURCE[a['source']]}); "
            s += f"completion evidence: {a['evidence'].decode(errors='replace')}; "
            s += f"age {(t - a['t_start']) / self.hz:.0f} s of {a['ttl_s']:.0f} s; attempts {a['n_attempts']}"
        return s + (f"\n{p['reason']}" if p.get("reason") else "")

    def stats_str(self, t):
        snap, cur, st = self.source.snapshot(), self.source.node(t), self.source.stats()
        nodes = 0 if snap is None else int(((snap.merged_into == -1) & (snap.created_t <= t)).sum())
        a = "n/a" if not self.agree else f"{float(np.mean(self.agree[-10:])):.2f}"
        q = self.counts.get("LIVE", {}).get("attempted", 0)
        parts = [
            f"t={t / self.hz:.0f} s",
            f"map nodes {st.get('nodes', nodes)}, current node {cur}, births/min {st.get('births_per_min', 0.0):.1f}",
            f"LIVE queries {q}",
            f"agreement {a}",
            self.ledger_str(),
        ]
        for k, name in (("ctrl", "ctrl"), ("psi", "Psi"), ("v_disagree", "critic disagreement"), ("p_succ", "P_succ")):
            parts += [f"{name} {st[k]:.2f}"] if k in st else []
        parts += [f"macro executed: {bool(st['macro_active'])}"] if "macro_active" in st else []
        parts += ["no control"] if st.get("nocontrol") else []
        return "; ".join(parts)

    def ledger_str(self):
        a = self.source.rows("attempts")
        by = ", ".join(f"{k} {int((a['outcome'] == i).sum())}" for i, k in enumerate(OUTCOME))
        s = f"contracts committed {len(a)}: {by}, open {int((a['outcome'] < 0).sum())}"
        led = self.source.ledger()
        if led is not None:
            kinds = ("completion", "crossing", "root_event", "life_lost")
            s += "; ledger: " + ", ".join(f"{k} {len(led.events(k))}" for k in kinds)
        return s + f"; root increments seen {self.n['root_increments']}"

    def failure_clips(self):
        a, lv = self.source.rows("attempts"), self.tc["live"]
        ends = a["t_end"][a["outcome"] == OUTCOME.index("timeout")][-3:]
        return [self.source.clip(int(e), lv["clip_frames"], lv["clip_span_s"]) for e in ends]

    def named(self):
        return [q["node"] for q in self.narrative.d["places"]]

    def ctx(self, job):
        k, p, t = job["kind"], job["payload"], self.source.t
        if k in HUD and p.get("schema_t", self.hud_schema_t) != self.hud_schema_t:
            return None
        a = self.source.active(t)
        job["tag"] = dict(instance=0 if a is None else int(a["instance"]), epoch=len(self.source.rows("attempts")))
        job["tag"]["t"], job["t_query"] = p.get("t", t), t
        if k in (*HUD, "LIVE"):
            job["tag"]["schema_t"] = p.get("schema_t", self.hud_schema_t)
        if k == "LIVE":
            experiment = None
            if self.tc.get("motor", {}).get("enabled", False):
                from couch.teacher.motor import action_text, episode

                balanced = self.tc.get("motor", {}).get("student_repeat_s", 0) > 0
                experiment = episode(
                    self.source,
                    t,
                    self.hz,
                    self.motor_reviewed_source if balanced else self.motor_reviewed_end,
                    self.motor_review_next if balanced else None,
                )
                if experiment is not None:
                    experiment["actions"] = action_text(
                        self.source.replay.m["a"][experiment["start"] : experiment["end"]], self.spec, self.hz
                    )
                    job["motor_episode"] = experiment
            job["som"] = self.mode == "som"
            job["tag"]["intent"] = self.source.stats().get("intent_next")
            job["active_contract"] = (
                None if a is None else dict(type=TYPE[int(a["type"])], success=dict(type=SUCCESS[int(a["success"])]))
            )
            cur, lv, n = self.source.node(t), self.tc["live"], self.cfg["map"]["landmarks"]["live"]
            snap = self.source.snapshot()
            ids = [cur] if snap is not None and 0 <= cur < snap.next_id else []
            ids += [i for i in self.source.landmarks(n + 1, self.named()) if i != cur][:n]
            return dict(
                narrative=self.narrative.text(),
                brief=self.brief,
                controls=self.controls_str(),
                macro_controls=self.macro_controls,
                hud=self.hud_str(t),
                done=self.done_str(self.done(cur)),
                active=self.active_str(t, p),
                active_contract=job["active_contract"],
                stats=self.stats_str(t),
                thumbs=self.source.thumbs(ids),
                clip=self.source.clip(t, lv["clip_frames"], lv["clip_span_s"]),
                current=self.source.jpeg(t),
                som=job["som"],
                stuck=bool(p.get("stuck")),
                failure_clips=self.failure_clips() if p.get("stuck") else [],
                motor=self.tc.get("motor", {}).get("enabled", False),
                motor_history=self.motor_history[-6:],
                dialogue_history=self.menu_history,
                strategy_plan=self.narrative.plan(
                    t, self.hz, self.source.rows("ledger"), self.tc.get("motor", {}).get("strategy_plan_s", 240)
                ),
                experiment=experiment,
                experiment_frames=[]
                if experiment is None
                else [self.source.jpeg(experiment[key]) for key in ("start", "end")],
            )
        if k == "RETRO":
            if "a" not in p:
                pair = self.retro_pair(t, True)
                if pair is None:
                    return None
                a, b, goal, src = pair
                p.update(a=a, b=b, goal=goal, pair=src)
            a, b, goal, rt = p["a"], p["b"], p["goal"], self.tc["retro"]
            clips = [self.source.clip(int(x[1]), rt["frames"], rt["clip_s"]) for x in (a, b)]
            return dict(goal=goal, A=clips[0], B=clips[1])
        if k == "VERIFY":
            p.setdefault("instance", self.source.instance_at(p["after_t"]))
            before, after = self.source.jpeg(p["before_t"]), self.source.jpeg(p["after_t"])
            attempts = self.source.rows("attempts")
            source = attempts[attempts["instance"] == p["instance"]]
            transition = bool(
                len(source)
                and source[-1]["success"]
                in [SUCCESS.index(kind) for kind in ("place_transition", "state_change", "menu_cleared")]
            )
            criterion_change = bool(p.get("transition") or (len(source) and source[-1]["success"] == VERIFY_IDX))
            return dict(
                goal=p["goal"],
                evidence=p["evidence"],
                before=before,
                after=after,
                transition=transition,
                criterion_change=criterion_change,
            )
        if k == "STRATEGY":
            ids = self.source.landmarks(self.cfg["map"]["landmarks"]["strategy"], self.named())
            rows = self.source.rows("attempts")
            events = self.source.rows("ledger")
            confirmed = events[
                (events["kind"] == LEDGER_KIND.index("completion"))
                & (events["confirmation"] == 1)
                & (events["soft"] == 0)
                & (events["t"] <= t)
            ]
            completed = [
                d
                for d in self.done(self.source.node(t))
                if np.any(
                    (confirmed["instance"] == d["instance"])
                    & (confirmed["schema_id"] == d["schema_id"])
                    & (confirmed["t"] == d["t"])
                )
            ]
            p["avoid"] = (
                [
                    dict(text=r["text"].decode(errors="replace"), e_g=r["e_g"].tolist())
                    for r in rows[rows["schema_id"] >= 0][-3:]
                ]
                if p.get("stuck")
                else []
            )
            return dict(
                narrative=self.narrative.text(
                    include_plan=bool(
                        self.narrative.plan(
                            t, self.hz, self.source.rows("ledger"), self.tc.get("motor", {}).get("strategy_plan_s", 240)
                        )
                    )
                ),
                brief=self.brief,
                ledger_summary=self.ledger_str(),
                avoid="; ".join(r["text"] for r in p["avoid"]),
                thumbs=self.source.thumbs(ids),
                failure_clips=self.failure_clips() if p.get("stuck") else [],
                current=self.source.jpeg(t) if p.get("motor_plan") else None,
                done=self.done_str(self.done(self.source.node(t))) if p.get("motor_plan") else [],
                verified_done=self.done_str(completed),
                clean_current=bool(
                    p.get("motor_plan") and self.tc.get("motor", {}).get("strategy_clean_current", False)
                ),
                strategy_plan=self.narrative.plan(
                    t, self.hz, events, self.tc.get("motor", {}).get("strategy_plan_s", 240)
                ),
            )
        if k == "STRATEGY_ROOT":
            return dict(brief=self.brief, current=self.source.jpeg(t), hud=self.hud_str(t))
        if k == "HUD_SCHEMA":
            return dict(current=self.source.jpeg(t), hud=self.hud_str(t, values=False))
        if k in ("HUD_CHANGE", "HUD_READ", "HUD_FOLLOWUP"):
            if p["slot"] >= len(self.elements):
                return None
            e = self.elements[p["slot"]]
            if k != "HUD_CHANGE":
                gap = self.cfg["perception"]["hud"]["read_before_s"]
                t0 = p.setdefault("before_t", max(0, p.get("t_inc", p["t"]) - round(gap * self.hz)))
                before, hl = self.source.jpeg(t0), self.hud_str(p["t"], values=False)
                cur = self.source.jpeg(p["t"])
                job["hud_source"] = dict(
                    slot=p["slot"],
                    before_t=t0,
                    after_t=p["t"],
                    schema_t=p.get("schema_t"),
                    before_sha256=hashlib.sha256(before).hexdigest(),
                    after_sha256=hashlib.sha256(cur).hexdigest(),
                )
                return dict(
                    before=before, current=cur, name=e["name"], type=e["type"], hud=hl, gap=(p["t"] - t0) / self.hz
                )
            crops, _ = self.source.crops(p["t"], self.boxes)
            return dict(crop=jpeg_bytes(crops[p["slot"]]), name=e["name"], type=e["type"])
        if k == "CONTROLS":
            prior = dict(
                brief=self.brief, control_hints=self.control_hints, role_names=[n for n, _ in self.control_frames]
            )
            if p.get("summary"):
                eff = "; ".join(f"{x['control']}: {x['effect']}" for x in self.controls["controls"])
                return dict(prior, controls=[], effects=eff, names=prior["role_names"])
            ref = [self.source.jpeg(i) for i in self.reference_ticks]
            return dict(
                prior,
                controls=[(name, [self.source.jpeg(i) for i in ticks]) for name, ticks in p["controls"]],
                reference=ref,
            )
        if k == "POINT":
            return dict(current=self.source.jpeg(p["t"]), som=self.mode == "som")
        raise ValueError(k)

    def query_kind(self, kind):
        return "POINT_SOM" if kind == "POINT" and self.mode == "som" else kind

    def mechanics(self, ctx, job):
        cfg = self.tc.get("motor", {}).get("mechanics", {})
        if not cfg.get("observer_path") or self.admission.now() - self.mechanics_at < cfg.get("interval_s", 30):
            return None
        events = self.source.rows("ledger")
        resets = events["t"][events["kind"] == LEDGER_KIND.index("reset")]
        since = max(int(resets[-1]) if len(resets) else -1, job["t_query"] - 60 * self.hz)
        recent = [row for row in self.motor_history if row.get("end", -1) > since]
        if len(recent) < 2 or any(row["result"] == "closer" for row in recent[-2:]):
            return None
        from couch.teacher.observer import Observer, eligible, query

        self.mechanics_at = self.admission.now()
        started = time.perf_counter()
        try:
            if self.observer is None:
                self.observer = Observer(cfg["observer_path"], "cuda:0")
            observation = self.observer.observe(ctx["current"], job["t_query"])
            job["mechanics"] = dict(observation=observation, selected=False)
            if not eligible(observation, cfg.get("margin", 1.0)) or self.preempted or job.get("budget_abort"):
                return None
            elapsed = time.perf_counter() - started
            job["mechanics"].update(selected=True, started=time.monotonic())
            reply, audit = query(
                self.client, observation, dict(ctx, motor_history=recent[-6:], tick_hz=self.hz), self.spec
            )
            job["mechanics"].update(selected=True, query=audit)
            reply.seconds += elapsed
            return reply
        except (AssertionError, OSError, ValueError, RuntimeError) as error:
            job["mechanics"] = dict(selected=False, error=str(error), seconds=time.perf_counter() - started)
            return None

    def step(self):
        job = self.admission.pop()
        if job is None:
            return False
        kind = job["kind"]
        self.queued.discard(kind)
        ctx = self.ctx(job)
        if ctx is None:
            return True
        qk, out = self.query_kind(kind), []
        ctx["image_model"] = getattr(self.client, "image_model", None)
        ctx["current_only"] = self.tc.get("live_current_only", False)
        ctx["full_contract"] = self.tc.get("live_full_contract", False)
        ctx["current_image_tokens"] = self.tc.get(
            "live_current_image_tokens", 560 if ctx["current_only"] else self.tc["image_tokens"]["current"]
        )
        msgs = prompts.messages(qk, ctx)
        if qk == "LIVE":
            names = ctx["macro_controls"]
        elif qk == "STRATEGY_ROOT":
            names = [e["name"] for e in self.elements]
        elif qk == "CONTROLS":
            names = ctx.get("names") or [n for n, _ in ctx["controls"]]
        else:
            names = []
        schema = (
            enum_schema(
                qk,
                names,
                ctx.get("role_names"),
                job.get("som", False),
                ctx["full_contract"],
                [] if ctx["current_only"] else [node for node, _ in ctx.get("thumbs", [])],
            )
            if names or (qk == "LIVE" and ctx["full_contract"])
            else None
        )
        if qk == "LIVE" and schema is not None and self.tc.get("grounding", {}).get("enabled", False):
            schema["properties"]["targets"]["items"]["required"] = [
                "label",
                "cell" if job.get("som", False) else "box_2d",
            ]
        if qk == "LIVE" and ctx.get("motor"):
            schema["properties"]["macro"]["maxItems"] = 1
            schema["properties"]["macro"]["items"]["properties"]["ms"]["maximum"] = 2000
            schema["properties"]["macro"]["items"]["properties"]["with"] = {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "required": ["control", "value"],
                    "properties": {
                        "control": {"enum": names},
                        "value": {"enum": ["tap", "hold", "release"]},
                    },
                    "additionalProperties": False,
                },
            }

        def work():
            thinking = (
                dict(thinking=True)
                if job["payload"].get("motor_plan") and self.tc.get("motor", {}).get("strategy_thinking", False)
                else {}
            )
            if self.preempted or job.get("budget_abort"):
                r = Reply("", None, False, "aborted", 0, 0, 0.0, True)
            else:
                r = self.mechanics(ctx, job) if qk == "LIVE" and ctx.get("motor") else None
                if r is None:
                    r = (
                        Reply("", None, False, "aborted", 0, 0, 0.0, True)
                        if self.preempted or job.get("budget_abort")
                        else self.client.chat(msgs, qk, schema, **thinking)
                    )
            if (
                r.ok
                and not self.preempted
                and not job.get("budget_abort")
                and qk == "LIVE"
                and self.tc.get("grounding", {}).get("enabled", False)
            ):
                from couch.teacher.grounding import refine

                r.obj, job["grounding"] = refine(
                    self.client, r.obj, ctx["current"], self.tc["grounding"], ctx["image_model"], ctx["active_contract"]
                )
                r.seconds += sum(record["reply"]["seconds"] for record in job["grounding"])
                r.prompt_tokens += sum(record["reply"]["prompt_tokens"] for record in job["grounding"])
                r.completion_tokens += sum(record["reply"]["completion_tokens"] for record in job["grounding"])
            with self.lock:
                if self.preempted or job.get("budget_abort"):
                    r.ok, r.aborted, r.finish = False, True, "aborted"
                self.in_flight = None
                out.append(r)

        th = threading.Thread(target=work, daemon=True)
        self.in_flight, self.preempted = job, False
        started = time.monotonic()
        if job["payload"].get("motor_plan"):
            self.motor_strategy_at = self.admission.now()
        th.start()
        while th.is_alive():
            self.triggers()
            mechanics = job.get("mechanics", {})
            if (
                mechanics.get("selected")
                and not job.get("budget_abort")
                and time.monotonic() - mechanics["started"]
                >= self.tc.get("motor", {}).get("mechanics", {}).get("service_s", 15)
            ):
                job["budget_abort"], job["verdict"] = True, "mechanics service budget exceeded"
                self.client.abort()
            if (
                job["payload"].get("motor_plan")
                and not job.get("budget_abort")
                and time.monotonic() - started >= self.tc.get("motor", {}).get("strategy_service_s", 30)
            ):
                job["budget_abort"], job["verdict"] = True, "motor strategy service budget exceeded"
                self.client.abort()
            th.join(0.05)
        reply = out[0]
        c = self.counts.setdefault(kind, dict(attempted=0, ok=0, aborted=0))
        c["attempted"], c["ok"], c["aborted"] = (
            c["attempted"] + 1,
            c["ok"] + int(reply.ok),
            c["aborted"] + int(reply.aborted),
        )
        if reply.aborted:
            if job["payload"].get("motor_plan") or job.get("budget_abort"):
                self.queued.discard(kind)
            elif self.preempted:
                self.queued.add(kind)
            elif not job.get("retried"):
                self.push({**job, "retried": True})
            self.write_log(job, reply)
            return True
        self.admission.record(kind, reply.seconds)
        if kind == "CONTROLS" and not job["payload"].get("summary"):
            self.controls_done += 1
            if self.controls_done == len(self.control_frames):
                self.push(dict(kind="CONTROLS", forced=True, payload=dict(summary=True)))
        if reply.ok:
            self.handle(kind, reply.obj, job)
            if kind == "LIVE" and job.get("motor_episode") is not None:
                from couch.teacher.motor import review

                result = review(self.client, self.source, job["motor_episode"])
                self.admission.record("CONTROL_REVIEW", sum(r["seconds"] for r in result["reviews"]))
                job["motor_review"] = result
                self.motor_reviewed_end = result["end"]
                if "motor_source" in result:
                    selected = result["motor_source"]
                    self.motor_reviewed_source[selected] = result["end"]
                    self.motor_review_next = "student" if selected == "macro" else "macro"
                self.motor_history.append(
                    dict(
                        goal=result["goal"],
                        start=result["start"],
                        end=result["end"],
                        instance=result["instance"],
                        actions=result["actions"],
                        result={-2: "unknown", -1: "farther", 0: "same", 1: "closer"}[result["within"]],
                    )
                )
                self.tables["clip_labels"].append(
                    t_start=result["start"],
                    t_end=result["end"],
                    instance=result["instance"],
                    end_state=-1,
                    within=result["within"],
                    camera_only=-1,
                    damage=result["damage"],
                    weight=1.0,
                    kind=2,
                    query_t=self.source.t,
                    caption=result["reviews"][0]["answer"].get("evidence", "").encode()[:160]
                    if result["reviews"][0]["answer"]
                    else b"",
                )
        elif kind in ("LIVE", "STRATEGY_ROOT", "RETRO", "HUD_READ", "HUD_FOLLOWUP") and not job["payload"].get("retry"):
            self.push(dict(kind=kind, forced=True, payload={**job["payload"], "retry": True}))
        elif kind == "STRATEGY_ROOT":
            self.root["done"] = True
        elif kind == "HUD_SCHEMA":
            self.hud_push_t = None
        elif kind == "POINT":
            self.points.append(
                dict(t=job["payload"]["t"], label=None, box=None, n_in=0, cos_in=0.0, cos_out=0.0, passed=False)
            )
            self.point_mode()
        self.write_log(job, reply)
        return True

    def write_log(self, job, reply):
        summary = json.dumps(reply.obj) if reply.obj is not None else (reply.text or "")
        rec = dict(
            kind=job["kind"],
            tag=job["tag"],
            t_query=job["t_query"],
            seconds=reply.seconds,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            ok=bool(reply.ok),
            finish=reply.finish,
            aborted=bool(reply.aborted),
            verdict=job.get("verdict", ""),
            result=summary,
            raw_result=reply.text or "",
            motor_review=job.get("motor_review"),
        )
        if "grounding" in job:
            rec["grounding"] = job["grounding"]
        if "hud_source" in job:
            rec["hud_source"] = job["hud_source"]
        if "mechanics" in job:
            rec["mechanics"] = job["mechanics"]
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def handle(self, kind, js, job):
        t, p, tag = self.source.t, job["payload"], job["tag"]
        if kind in HUD and p.get("schema_t", self.hud_schema_t) != self.hud_schema_t:
            job["verdict"] = "stale HUD schema"
            return
        if kind == "LIVE":
            self.live(js, job, t)
        elif kind == "RETRO":
            if "first" not in p:
                self.push(dict(kind="RETRO", payload={**p, "a": p["b"], "b": p["a"], "first": js}))
            else:
                first = p["first"]
                consistent = [first["preferred"] == {"A": "B", "B": "A", "equal": "equal"}[js["preferred"]]]
                consistent += [
                    first[a][key] == js[b][key] for key in ("within", "end_state") for a, b in (("A", "B"), ("B", "A"))
                ]
                for order, answer, spans, cm in (
                    (0, first, (p["b"], p["a"]), consistent),
                    (1, js, (p["a"], p["b"]), [consistent[i] for i in (0, 2, 1, 4, 3)]),
                ):
                    ids = [
                        self.clip_row(answer[x], span, t, cm[i + 1], cm[i + 3], (js if order == 0 else first)["BA"[i]])
                        for i, (x, span) in enumerate(zip(("A", "B"), spans, strict=True))
                    ]
                    self.tables["pair_labels"].append(
                        clip_a=ids[0],
                        clip_b=ids[1],
                        preferred=PREFERRED[answer["preferred"]],
                        query_t=t,
                        consistent=cm,
                        order=order,
                    )
        elif kind == "VERIFY":
            self.tables["verify_labels"].append(
                instance=p["instance"],
                before_t=p["before_t"],
                after_t=p["after_t"],
                answer=ANSWER[js["achieved"]],
                query_t=t,
            )
            if p["instance"] == -1 and js["achieved"] == "no":
                self.root_before = p["after_t"]
        elif kind == "HUD_CHANGE":
            cur, _ = self.source.crops(p["t"], self.boxes)
            self.hud_change.rereference(cur, [p["slot"]])
            if js["changed"]:
                self.push(dict(kind="HUD_READ", payload=p.copy()))
        elif kind in ("HUD_READ", "HUD_FOLLOWUP"):
            if "hud_source" in job:
                job["hud_source"]["query_t"] = t
            self.comparative(js, p, t, kind == "HUD_FOLLOWUP")
        elif kind == "HUD_SCHEMA":
            self.hud_schema(js, tag["t"])
            self.write_hud_schema()
        elif kind == "STRATEGY_ROOT":
            self.root.update(elems=list(js.get("root_elems") or []), verify_text=js.get("root_verify_text"), done=True)
            self.root["slots"] = [i for i, e in enumerate(self.elements) if e["name"] in self.root["elems"]]
            self.narrative.d["root_schema"] = f"root elements: {self.root['elems']}; verify: {self.root['verify_text']}"
            self.write_hud_schema()
        elif kind == "STRATEGY":
            avoid = p.get("avoid", [])
            if (
                avoid
                and np.max(np.asarray([r["e_g"] for r in avoid]) @ self.embed([js["plan"][0]["text"]])[0])
                > self.schemas.merge_cos
            ):
                job["verdict"] = "strategy repeats a recent schema"
                if not p.get("retry"):
                    self.push(dict(kind="STRATEGY", forced=True, payload=dict(stuck=True, retry=True)))
                else:
                    self.push(dict(kind="LIVE", forced=True, payload=dict(stuck=True, reason=job["verdict"])))
                return
            until = t + self.tc["guards"]["shelve_min"] * 60 * self.hz
            self.narrative.replace(js, until)
            self.narrative.d["plan_source"] = dict(
                kind="STRATEGY",
                query_t=job["t_query"],
                result_t=t,
                sha256=hashlib.sha256(json.dumps(js["plan"], sort_keys=True).encode()).hexdigest(),
            )
            for s in js.get("shelve") or []:
                near = self.schemas.nearest(self.embed([s["schema_text"]])[0], 1)
                if near and near[0][1] > self.cfg["schemas"]["merge_cos"]:
                    self.shelved[(near[0][0], self.schemas.row(near[0][0])["last_args"])] = until
            self.restart.append((t, bool(js.get("restart"))))
            write_json(
                self.run_dir / "strategy.json",
                dict(
                    t=t,
                    restart=bool(js.get("restart")),
                    shelved=[[sid, args, end] for (sid, args), end in self.shelved.items() if end > t],
                ),
            )
            self.narrative.save(self.run_dir / "narrative.json")
        elif kind == "CONTROLS":
            c = self.controls or dict(controls=[], confirm=None, pause=None, camera=[])
            if p.get("summary"):
                c.update(
                    confirm=js.get("confirm"), pause=js.get("pause"), back=js.get("back"), camera=js.get("camera") or []
                )
            else:
                c["controls"] += js["controls"]
            self.controls = c
            self.narrative.d["controls"] = self.controls_str()
            if p.get("summary"):
                write_json(self.run_dir / "controls.json", c)
        elif kind == "POINT":
            box = js["box_2d"] if js.get("box_2d") else som_box(js["cell"])
            R, C = self.source.grid
            point = dict(t=p["t"], label=js.get("label"), box=box, **coherence(self.source.F(p["t"]), box, R, C))
            point["overlay"] = guards.overlay(box, self.boxes, self.cfg["perception"]["tracker"]["reject_overlay_frac"])
            point["passed"] &= not point["overlay"]
            self.points.append(point)
            self.point_mode()

    def write_hud_schema(self):
        d = dict(t=self.hud_schema_t, schema_t=self.hud_schema_t, elements=self.elements, root_elems=self.root["elems"])
        d.update(root_slots=self.root["slots"], root_verify_text=self.root["verify_text"])
        write_json(self.run_dir / "hud_schema.json", d)

    def point_mode(self):
        pp = self.tc["pointing_probe"]
        if len(self.points) == pp["frames"]:
            self.mode = "box" if np.mean([x["passed"] for x in self.points]) >= pp["pass_rate"] else "som"

    def done(self, cur):
        led, snap = self.source.ledger(), self.source.snapshot()

        def hops(a, b):
            return -1 if snap is None or not (snap.known([a])[0] and snap.known([b])[0]) else snap.hops(a, b)

        return [] if led is None else led.done_for_guards(cur, hops)

    def shelved_now(self, t):
        a = self.source.rows("attempts")
        for r in a[a["shelved_until"] > t]:
            self.shelved[(int(r["schema_id"]), args_of(r))] = int(r["shelved_until"])
        return self.shelved

    def guard_ctx(self, job, t):
        snap, cur, stats = self.source.snapshot(), self.source.node(job["tag"]["t"]), self.source.stats()
        R, C = self.source.grid
        vals, mask, _ = self.hud.current(t)
        a = self.source.active(t)
        active = self.proposals.get(int(a["proposal_id"])) if a is not None and a["source"] == TEACHER else None

        def known(node):
            return snap is not None and snap.known([node])[0] and snap.created_t[node] <= t

        def hops(node):
            if snap is None or not (0 <= cur < snap.next_id):
                return None
            return snap.hops(cur, int(node)) if known(node) else -1

        return dict(
            t=t,
            hz=self.hz,
            tag=job["tag"],
            embed=self.embed,
            schemas=self.schemas,
            hud=[e["name"] for e in self.elements],
            hud_boxes=self.boxes,
            reject_overlay_frac=self.cfg["perception"]["tracker"]["reject_overlay_frac"],
            hud_vals={e["name"]: float(vals[i]) for i, e in enumerate(self.elements) if mask[i]},
            done=self.done(cur),
            shelved=self.shelved_now(t),
            active=active,
            active_instance=0 if a is None else int(a["instance"]),
            macro_controls=self.macro_controls,
            action_spec=self.spec,
            motor=self.tc.get("motor", {}).get("enabled", False),
            target_rows=self.tables["contracts"].rows,
            track_counts=self.track_counts,
            idm_armed=stats.get("idm_armed", False),
            ctrl=stats.get("ctrl", 0),
            nocontrol=stats.get("nocontrol", False),
            pause_recent=t - stats.get("last_pause_t", -(10**9)) <= self.tc["guards"]["menu_pause_grace_s"] * self.hz,
            full_contract=self.tc.get("live_full_contract", False),
            tracked=stats.get("target_tracked", False),
            tracked_box=stats.get("target_box")
            if a is not None and stats.get("active_instance") == int(a["instance"])
            else None,
            lost=bool(job["payload"].get("lost", False)),
            hops=hops,
            desc=lambda node: np.asarray(snap.views[node, 0], np.float32) if known(node) else None,
            cur_node=cur,
            next_instance_id=lambda: len(self.tables["contracts"]),
            replay_F=lambda i: self.source.F(i) if 0 <= i <= self.source.t else None,
            R=R,
            C=C,
        )

    def ground_labels(self, js, job, t):
        if "ground_labels" not in self.tables or not job.get("grounding"):
            return
        contract, tag = js.get("contract", {}), job["tag"]
        if contract.get("action") == "new" and contract.get("text") and contract.get("type") in TYPE:
            text, type_ = contract["text"], TYPE.index(contract["type"])
            e_g = self.embed([text])[0]
        elif contract.get("action") == "keep":
            attempts = self.source.rows("attempts")
            source = attempts[(attempts["instance"] == tag["instance"]) & (attempts["t_start"] <= tag["t"])]
            if not len(source):
                return
            row = source[-1]
            text, type_, e_g = row["text"].decode(errors="replace"), int(row["type"]), row["e_g"]
        else:
            return
        digest = hashlib.sha256(self.source.jpeg(tag["t"])).hexdigest()
        for record in job["grounding"]:
            if record.get("kind", "GROUND") != "GROUND":
                continue
            reply, label = record["reply"], record["label"]
            answer = reply.get("obj") or {}
            absent = answer.get("visible") is False and answer.get("box_2d") is None
            if not reply["ok"] or reply["aborted"] or not (record["accepted"] or absent):
                continue
            if record["source_sha256"] != digest or len(text.encode()) > 480 or len(label.encode()) > 512:
                continue
            table = self.tables["ground_labels"]
            table.append(
                query_id=len(table),
                sent_frame_t=tag["t"],
                issued_t=t,
                source_instance=tag["instance"],
                type=type_,
                visible=int(record["accepted"]),
                e_g=e_g,
                box=answer["box_2d"] if record["accepted"] else [-1] * 4,
                source_sha256=digest.encode(),
                target_text=label.encode(),
                goal_text=text.encode(),
            )

    def live(self, js, job, t):
        menu_verified = False
        tag, p, lv = job["tag"], job["payload"], self.tc["live"]
        ledger = self.source.rows("ledger")
        resets = ledger[(ledger["kind"] == LEDGER_KIND.index("reset")) & (ledger["t"] <= t)]
        if len(resets) and tag["t"] < int(resets["t"].max()):
            reason = "stale source: frame predates reset"
            job["verdict"] = reason
            self.verdicts.append((t, reason))
            self.n["rejected"] += 1
            self.n["requeried"] += 1
            self.push(dict(kind="LIVE", forced=True, payload=dict(requery=True, reason=reason)))
            return
        grounding = self.tc.get("grounding", {})
        invalid = [r for r in job.get("grounding", []) if r.get("kind") == "GROUND_LABEL" and not r["accepted"]]
        if grounding.get("enabled") and invalid:
            digest = hashlib.sha256(self.source.jpeg(tag["t"])).hexdigest()
            invalid = [r for r in invalid if r["source_sha256"] == digest]
            if invalid:
                reason = "target label invalid"
                job["verdict"] = reason
                self.verdicts.append((t, reason))
                self.n["rejected"] += 1
                self.n["requeried"] += 1
                self.push(dict(kind="LIVE", forced=True, payload=dict(requery=True, reason=invalid[0]["reason"])))
                return
        contract = js.get("contract", {})
        if contract.get("action") == "keep":
            contract = job.get("active_contract") or {}
        if grounding.get("enabled") and contract.get("type") == "interact":
            from couch.teacher.grounding import absent_target

            missing = absent_target(job.get("grounding", []), self.source.jpeg(tag["t"]))
            if missing:
                reason = "interaction target absent"
                self.ground_labels(js, job, t)
                job["verdict"] = reason
                self.verdicts.append((t, reason))
                self.n["rejected"] += 1
                self.n["requeried"] += 1
                self.push(
                    dict(
                        kind="LIVE",
                        forced=True,
                        payload=dict(
                            requery=True,
                            reason="The current-frame check did not find the named interaction target "
                            + missing
                            + "; inspect or search the current scene before attempting that interaction.",
                        ),
                    )
                )
                return
        if grounding.get("enabled") and grounding.get("menu_check"):
            contract = js.get("contract", {})
            if contract.get("action") == "keep":
                contract = job.get("active_contract") or {}
            if contract.get("type") == "menu" or (contract.get("success") or {}).get("type") == "menu_cleared":
                digest = hashlib.sha256(self.source.jpeg(tag["t"])).hexdigest()
                checks = [
                    r
                    for r in job.get("grounding", [])
                    if r.get("kind") == "MENU_VISIBLE" and r.get("source_sha256") == digest
                ]
                if not any(r["accepted"] for r in checks):
                    absent = any(r["explicit_absence"] for r in checks)
                    reason = "menu absent" if absent else "menu unverified"
                    job["verdict"] = reason
                    self.verdicts.append((t, reason))
                    self.n["rejected"] += 1
                    self.n["requeried"] += 1
                    line = (
                        "the current-frame check found no visible menu or dialog; propose a visible world goal"
                        if absent
                        else "the current-frame check could not verify a menu or dialog; inspect again"
                    )
                    self.push(dict(kind="LIVE", forced=True, payload=dict(requery=True, reason=line)))
                    return
                menu_verified = True
                if grounding.get("remember_dialogue"):
                    for check in checks:
                        if check["accepted"]:
                            text = check["reply"]["obj"]["text"][:240]
                            self.menu_history = [r for r in self.menu_history if r["text"] != text]
                            self.menu_history.append(dict(t_s=tag["t"] / self.hz, text=text))
                            self.menu_history = self.menu_history[-4:]
        self.ground_labels(js, job, t)
        if job.get("som"):
            js = js | {
                key: [
                    {k: v for k, v in target.items() if k != "cell"} | dict(box_2d=som_box(target["cell"]))
                    if "cell" in target
                    else target
                    for target in js.get(key) or []
                ]
                for key in ("targets", "hazards")
            }
        if (
            self.root["verify_text"]
            and not self.root["elems"]
            and tag["t"] - self.root_before >= self.tc["verify"]["min_gap_s"] * self.hz
            and not any(j["kind"] == "VERIFY" and j["payload"].get("instance") == -1 for j in self.admission.queue)
        ):
            self.push(
                dict(
                    kind="VERIFY",
                    payload=dict(
                        instance=-1,
                        before_t=self.root_before,
                        after_t=tag["t"],
                        goal="Root objective",
                        evidence=self.root["verify_text"],
                    ),
                )
            )
        if tag["instance"] > 0 and not job.get("mechanics", {}).get("selected"):
            self.tables["clip_labels"].append(
                t_start=max(0, tag["t"] - lv["clip_span_s"] * self.hz),
                t_end=tag["t"],
                instance=tag["instance"],
                end_state=END_STATE[js["progress"]],
                within=-2,
                camera_only=-1,
                damage=DAMAGE.get(js.get("damage"), -1),
                weight=self.tc["live_progress_label_weight"],
                kind=1,
                query_t=t,
                caption=js["situation"].encode()[:160],
            )
        if js.get("hud_changed") and "HUD_SCHEMA" not in self.queued:
            self.hud_push_t = t
            self.push(dict(kind="HUD_SCHEMA", forced=True))
        self.narrative.patch(js.get("narrative_delta") or {})
        self.narrative.save(self.run_dir / "narrative.json")
        a = self.source.active(t)
        if (
            not self.tc["verify"].get("transition_review_s", 0)
            and js["progress"] == "achieved"
            and a is not None
            and a["instance"] == tag["instance"]
        ):
            if a["success"] == VERIFY_IDX and t - a["t_start"] >= self.tc["verify"]["min_gap_s"] * self.hz:
                text = a["text"].decode(errors="replace")
                ev = a["evidence"].decode(errors="replace") or text
                pl = dict(instance=int(a["instance"]), before_t=int(a["t_start"]), after_t=t, goal=text, evidence=ev)
                self.push(dict(kind="VERIFY", payload=pl))
        ctx = self.guard_ctx(job, t)
        ctx["menu_verified"] = menu_verified
        c, reason = guards.apply(js, ctx)
        macro = guards.guarded_macro(js.get("macro"), ctx["tracked"], ctx.get("motor", False))
        if reason == "keep" and (macro or js.get("targets")) and tag["instance"] > 0:
            encoded = json.dumps(macro or [], separators=(",", ":")).encode()
            if len(encoded) <= 320:
                boxes, feats, valid = (
                    np.full((6, 4), -1, np.int16),
                    np.zeros((6, 128), np.float16),
                    np.zeros(6, np.uint8),
                )
                F = ctx["replay_F"](tag["t"])
                for i, tg in [(j, o) for j, o in enumerate(js.get("targets") or [])] + [
                    (j + 3, o) for j, o in enumerate(js.get("hazards") or [])
                ]:
                    if "box_2d" in tg:
                        tg = guards.target(tg, F, tag["t"], ctx["R"], ctx["C"])
                        boxes[i], feats[i], valid[i] = tg["box"], tg["tgt_feat"], tg["valid"]
                self.tables["macros"].append(
                    t=t,
                    instance=tag["instance"],
                    macro=encoded,
                    sent_frame_t=tag["t"],
                    boxes=boxes,
                    tgt_feats=feats,
                    tgt_valid=valid,
                )
        job["verdict"] = reason
        self.verdicts.append((t, reason))
        if c is None and reason != "keep":
            self.n["rejected"] += 1
            if not p.get("requery"):
                self.n["requeried"] += 1
                line = f"your previous proposal was rejected ({reason}); propose a different goal"
                self.push(dict(kind="LIVE", forced=True, payload=dict(requery=True, reason=line)))
            elif reason.startswith("requery"):
                soft = {
                    **js["contract"],
                    "success": {"type": "teacher_verify", "completion_evidence": js["contract"].get("text", "")},
                }
                c, reason = guards.apply({**js, "contract": soft}, self.guard_ctx(job, t))
        if c is not None:
            self.propose(c, job, t)
        attempts = self.source.rows("attempts")
        source = attempts[attempts["instance"] == tag["instance"]]
        if len(source) and source[-1]["source"] == SOURCE.index("self"):
            self.self_audit += 1
            self.self_status["audits"].append([self.self_audit, tag["t"], js["progress"]])
        write_json(self.run_dir / "self_mode.json", self.self_status)

    def propose(self, c, job, t):
        self.schemas.save(self.run_dir / "schemas")
        tag, a = job["tag"], self.source.rows("attempts")
        src = a[a["instance"] == tag["instance"]] if tag["instance"] > 0 else a[:0]
        ended = int(src["t_end"][-1]) / self.hz if len(src) and src["t_end"][-1] >= 0 else None
        stale = guards.stale(ended, t / self.hz, self.tc["live"]["stale_commit_window_s"])
        boxes, feats, valid = np.full((6, 4), -1, np.int16), np.zeros((6, 128), np.float16), np.zeros(6, np.uint8)
        for i, tg in list(enumerate(c.targets[:3])) + [(3 + j, h) for j, h in enumerate(c.hazards[:3])]:
            boxes[i], feats[i], valid[i] = tg["box"], tg["tgt_feat"], tg["valid"]
        pre = c.preconditions
        at = next((int(q["at_node"]) for q in pre if q.get("at_node") is not None), -1)
        ce = next((q["counter_elem"] for q in pre if self.slot(q.get("counter_elem")) >= 0), None)
        cm = next((q.get("counter_min") or 0 for q in pre if q.get("counter_elem") == ce), 0) if ce else 0
        macro = list(c.macro or [])
        while len(mj := json.dumps(macro, separators=(",", ":")) if macro else "") > 320:
            macro.pop()
        pid = len(self.tables["contracts"])
        self.tables["contracts"].append(
            proposal_id=pid,
            schema_id=c.schema_id,
            issued_t=t,
            sent_frame_t=tag["t"],
            tag_instance=tag["instance"],
            ttl_s=c.ttl_s,
            source=c.source,
            family=c.family,
            type=c.type,
            success=c.success["type"],
            elem=self.slot(c.success.get("elem")),
            elem_name=(c.success.get("elem") or "").encode()[:40],
            k=c.success.get("k") or 0,
            node=-1 if c.success.get("node") is None else int(c.success["node"]),
            target_node=c.target_node,
            target_track=c.target_track,
            hops_at_start=c.hops_at_start,
            parent=c.parent_instance_id,
            pre_at_node=at,
            pre_elem=self.slot(ce),
            pre_min=cm,
            stale=int(stale),
            menu_verified=int(c.menu_verified and not stale),
            justification=c.justification.encode()[:80],
            text=c.text.encode()[:120],
            evidence=c.success["evidence"].encode()[:160],
            macro=mj.encode(),
            e_g=c.e_g,
            encoder_inputs=c.encoder_inputs,
            boxes=boxes,
            tgt_feats=feats,
            tgt_valid=valid,
        )
        self.proposals[pid] = c
        self.n["proposed"], self.n["stale"] = self.n["proposed"] + 1, self.n["stale"] + int(stale)
        intent = tag.get("intent")
        if intent is not None:
            cos = float(np.asarray(intent, np.float32) @ c.e_g)
            self.agree.append(cos)
            self.admission.agreement(cos)
            self.self_status["agreement"] = (self.self_status["agreement"] + [self.admission.agree])[
                -self.tc["self_mode"]["n_queries"] :
            ]

    def clip_row(self, c, span, t, within_valid, end_valid, other):
        return self.tables["clip_labels"].append(
            t_start=span[0],
            t_end=span[1],
            instance=self.source.instance_at(span[1]),
            end_state=int(c["end_state"]) if end_valid else -1,
            within=WITHIN[c["within"]] if within_valid else -2,
            camera_only=-1,
            damage=DAMAGE[c["damage"]] if c["damage"] == other["damage"] else -1,
            weight=1.0,
            kind=0,
            query_t=t,
            caption=c["caption"].encode()[:160],
        )

    def comparative(self, js, p, query_t, followup):
        t, slot = p["t"], p["slot"]
        before_t = p.get(
            "before_t", max(0, p.get("t_inc", t) - round(self.cfg["perception"]["hud"]["read_before_s"] * self.hz))
        )
        before, after = js["before"], js["after"] if js["changed"] else None
        chain, last_t = self.hud.chain[slot][0], int(self.hud.label_t[slot])
        last = chain[-1][1] if chain and before_t >= last_t else None
        if before is not None:
            self.label(before_t, slot, float(before), query_t)
            if not js["changed"] and not followup:
                self.label(t, slot, float(before), query_t)
        if after is not None:
            self.label(t, slot, float(after), query_t, followup)
        for t_inc, old, new in ((before_t, last, before), (t, before, after)):
            if followup or old is None or new is None or new == old:
                continue
            root_inc = slot in self.root["slots"] and new > old
            life_dec = self.elements[slot].get("lives") and new < old
            if (root_inc or life_dec) and not any(f[1:3] == (slot, t_inc) for f in self.followups):
                self.n["root_increments"] += int(root_inc)
                self.followups += [
                    (t_inc + round(d * self.hz), slot, t_inc) for d in self.cfg["ledger"]["root"]["followup_reads_s"]
                ]
        if before is not None or after is not None:
            cur, _ = self.source.crops(t, self.boxes)
            self.hud_change.rereference(cur, [slot])
        self.hud_reads += 1

    def label(self, t, slot, v, query_t, followup=False):
        self.hud.label(t, slot, v)
        vals, mask = np.zeros(8, np.float32), np.zeros(8, np.uint8)
        vals[slot], mask[slot] = v, 1
        self.tables["hud_labels"].append(
            t=t,
            vals=vals,
            mask=mask,
            hud_changed=2 * followup,
            query_t=query_t,
            schema_t=self.hud_schema_t if self.hud_schema_t is not None else -1,
        )

    def hud_schema(self, js, tq):
        els = list(js["elements"])[: self.cfg["perception"]["hud"]["max_elements"]]
        self.elements, self.boxes = els, [e["box_2d"] for e in els]
        self.hud = hud.HudSource(self.cfg["perception"]["hud"]["source"], self.hz)
        self.hud.schema(els)
        self.hud_change, self.hud_schema_t = hud.Change(), tq
        self.stale_read.clear()
        self.followups.clear()
        self.queued.difference_update(HUD)
        self.admission.queue = [j for j in self.admission.queue if j["kind"] not in HUD]
        self.pending = [j for j in self.pending if j["kind"] not in HUD]
        self.root["slots"] = [i for i, e in enumerate(els) if e["name"] in self.root["elems"]]
        for i, e in enumerate(els):
            if e["type"] in ("counter", "timer", "bar"):
                self.push(dict(kind="HUD_READ", payload=dict(t=tq, slot=i)))

    def run(self, stop):
        self.source.start()
        while not stop():
            self.triggers()
            if not self.step():
                self.sleep(0.05)
        self.memory_t = -1
        self.memory(self.source.t)
        self.narrative.save(self.run_dir / "narrative.json")
        self.schemas.save(self.run_dir / "schemas")
        self.log.close()

    def report(self):
        c, st = self.counts, self.admission.stats()
        att = sum(v["attempted"] - v["aborted"] for v in c.values())
        return dict(
            counts=c,
            json_validity=sum(v["ok"] for v in c.values()) / max(1, att),
            json_validity_per_kind={k: v["ok"] / max(1, v["attempted"] - v["aborted"]) for k, v in c.items()},
            service_s=st["service"],
            delta_live=st["delta_trace"],
            utilization=st["utilization"],
            raise_events=st["events"],
            skipped_live=st["skipped_live"],
            strategy_windows=st["strategy_windows"],
            admission_counts=st["counts"],
            contracts=self.n,
            target_tracks=self.track_counts,
            verdicts=self.verdicts,
            pointing=dict(
                pass_rate=float(np.mean([x["passed"] for x in self.points])) if self.points else None,
                mode=self.mode,
                points=self.points,
            ),
            root_schema=self.root,
            hud_schema=self.elements,
            controls=self.controls,
            agreement=dict(cos=self.agree, ema=st["agreement"]),
            self_mode=self.self_status,
            restart=self.restart,
            retro_pairs_left=len(self.retro_pairs),
            comparative_hud_reads=self.hud_reads,
        )


def main(run_dir, url="http://127.0.0.1:8090", playback=False, retro_pairs=None, verify_jobs=()):
    from couch.adapter.sm64 import SPEC, Sm64
    from couch.teacher.client import Client
    from couch.teacher.embed import Embedder, recover_embedding

    run_dir = Path(run_dir)
    cfg = load("sm64", run_dir)
    embedder, t0 = Embedder(), time.monotonic()
    recover_embedding(run_dir, embedder)
    source = Source(run_dir, cfg["runtime"]["tick_hz"], playback)
    admission = Admission(cfg["teacher"], lambda: time.monotonic() - t0)
    client = Client(url)
    (run_dir / "teacher_model.json").write_text(json.dumps(client.model()))
    loop = TeacherLoop(
        cfg,
        source,
        client,
        embedder,
        admission,
        cfg["brief"],
        SPEC,
        run_dir,
        retro_pairs,
        control_hints=asdict(Sm64.control_hints),
    )
    for before_t, after_t, goal, evidence in verify_jobs:
        loop.push(
            dict(
                kind="VERIFY", t=after_t, payload=dict(before_t=before_t, after_t=after_t, goal=goal, evidence=evidence)
            )
        )
    stop = (lambda: source.t >= len(source.replay) - 1) if playback else (lambda: (run_dir / "STOP").exists())
    loop.run(stop)
    rep = dict(loop.report(), wall_s=time.monotonic() - t0, ticks=len(source.replay))
    (run_dir / "teacher_report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep
