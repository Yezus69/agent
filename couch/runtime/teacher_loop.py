import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from couch.adapter.base import STICK
from couch.configs import load
from couch.memory.replay import TABLES, Replay, Table
from couch.memory.schemas import SchemaTable
from couch.memory.topomap import Snapshot
from couch.perception import hud
from couch.runtime import probe
from couch.teacher import guards, prompts
from couch.teacher.admission import Admission
from couch.teacher.client import som_box
from couch.teacher.guards import OUTCOME, SUCCESS, TYPE
from couch.teacher.schema import enum_schema

PATCH, CONTROLS_CHUNK = 16, 1
LIVE0_S, HUD0_S, HUD_EVERY_S, CONTROLS_S, POINT_SPAN_S, RETRO_RECENT_S = 5, 20, 600, 100, (60, 150), 600
NARRATIVE_CHARS = 2400
POINT_MARGIN, POINT_MIN = 0.15, 2
STICK_NAME = {v: k for k, v in STICK.items()}
END_STATE = {"regressed": 0, "none": 1, "partial": 2, "achieved": 3}
WITHIN = {"closer": 1, "same": 0, "farther": -1}
DAMAGE = {"none": 0, "damage": 1, "death": 2}
ANSWER = {"no": 0, "yes": 1, "unknown": 2}
PREFERRED = {"A": 0, "B": 1, "equal": 2}
VERIFY_IDX = SUCCESS.index("teacher_verify")


def jpeg_bytes(rgb):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def coherence(F, box, R, C):
    y, x = (np.arange(R) + 0.5) / R * 1000, (np.arange(C) + 0.5) / C * 1000
    yy, xx = np.meshgrid(y, x, indexing="ij")
    inside = ((yy >= box[0]) & (xx >= box[1]) & (yy <= box[2]) & (xx <= box[3])).ravel()
    n_in = int(inside.sum())
    if n_in < POINT_MIN or n_in == len(inside):
        return dict(n_in=n_in, cos_in=0.0, cos_out=0.0, passed=False)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    m = Fn[inside].mean(0)
    m /= np.linalg.norm(m) + 1e-6
    cin, cout = float((Fn[inside] @ m).mean()), float((Fn[~inside] @ m).mean())
    return dict(n_in=n_in, cos_in=cin, cos_out=cout, passed=bool(cin - cout >= POINT_MARGIN))


class Source:
    def __init__(self, run_dir, hz, playback=False, clock=time.monotonic):
        self.run_dir, self.hz, self.playback, self.clock = Path(run_dir), hz, playback, clock
        self.replay = Replay.open(self.run_dir / "replay", "r")
        self.t0, self.snap, self.snap_mtime, self.R, self.C = clock(), None, None, None, None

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

    def text(self):
        d = {**self.d, "places": list(self.d["places"]), "hazards": list(self.d["hazards"])}
        while len(s := json.dumps(d)) > NARRATIVE_CHARS and (d["hazards"] or d["places"]):
            (d["hazards"] or d["places"]).pop(0)
        return s

    def save(self, path):
        Path(path).write_text(json.dumps(self.d))

    def load(self, path):
        self.d.update(json.loads(Path(path).read_text()))


class TeacherLoop:
    def __init__(
        self, cfg, source, client, embedder, admission, brief, action_spec, run_dir, retro_pairs=None, sleep=time.sleep
    ):
        self.cfg, self.tc, self.hz = cfg, cfg["teacher"], cfg["runtime"]["tick_hz"]
        self.source, self.client, self.embed, self.admission, self.sleep = source, client, embedder, admission, sleep
        self.brief, self.spec, self.run_dir = brief, action_spec, Path(run_dir)
        self.retro_pairs = list(retro_pairs or [])
        self.tables = {k: Table.open(self.run_dir / "replay", k, "w") for k in TABLES}
        self.narrative, self.schemas = Narrative(), SchemaTable(cfg["schemas"])
        self.hud = hud.HudSource(cfg["perception"]["hud"]["source"], self.hz)
        self.elements, self.boxes, self.hud_t, self.hud_last, self.labelled = [], [], -1, {}, set()
        self.hud_change = hud.Change()
        self.hud_schema_t, self.hud_push_t = None, None
        self.root = {"elems": [], "slots": [], "verify_text": None, "done": False}
        self.controls, self.controls_done, self.restart = None, 0, []
        self.active, self.active_row, self.issued_t, self.sent_t = None, -1, 0, 0
        self.attempts, self.shelved, self.ended, self.done = {}, {}, {}, []
        self.instance, self.epoch, self.prev_e_g, self.agree, self.verdicts = 0, 0, None, [], []
        self.mode, self.points = "box", []
        self.log = open(self.run_dir / "teacher.log", "w")
        self.counts, self.n = {}, dict(committed=0, stale=0, rejected=0, requeried=0, root_increments=0)
        self.queued, self.pending, self.followups, self.in_flight, self.preempted = set(), [], [], None, False
        self.lock = threading.Lock()
        self.booted, self.map_t, self.last_event, self.stuck_t = set(), -1, -1, -1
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

    def next_instance(self):
        self.instance += 1
        return self.instance

    def pair(self, c):
        return (c.schema_id, c.args)

    def slot(self, name):
        return next((i for i, e in enumerate(self.elements) if e["name"] == name), -1)

    def contract_at(self, t):
        r = self.tables["contracts"].rows
        end = np.where(r["outcome"] < 0, self.source.t, r["t_end"])
        ok = np.flatnonzero((r["stale"] == 0) & (r["issued_t"] <= t) & (t <= end))
        return None if not len(ok) else r[ok[-1]]

    def triggers(self):
        t = self.source.t
        if t < 0:
            return
        s, hz = t / self.hz, self.hz
        self.admission.tick()
        held, self.pending = self.pending, []
        for j in held:
            self.push(j)
        if "LIVE" not in self.booted and s >= LIVE0_S:
            self.booted.add("LIVE")
            self.push(dict(kind="LIVE", forced=True))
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
        for td, slot in due:
            self.push(dict(kind="HUD_FOLLOWUP", forced=True, payload=dict(t=td, slot=slot)))
        self.hud_check(t)
        self.ttl_check(t)
        self.stuck_check(t)
        if self.root["done"] and "LIVE" not in self.queued:
            self.push(dict(kind="LIVE"))
        if "STRATEGY" not in self.queued:
            self.push(dict(kind="STRATEGY"))
        if "RETRO" not in self.queued and self.retro_pair(t, False) is not None:
            self.push(dict(kind="RETRO"))

    def hud_check(self, t):
        if not self.elements or t == self.hud_t:
            return
        cur, mask = self.source.crops(t, self.boxes)
        for s in np.flatnonzero(self.hud_change(cur, mask)):
            self.push(dict(kind="HUD_CHANGE", payload=dict(t=t, slot=int(s))))
        self.hud_t = t

    def ttl_check(self, t):
        c, g = self.active, self.tc["guards"]
        if c is None or t - self.issued_t < c.ttl_s * self.hz:
            return
        pair = self.pair(c)
        n = self.attempts[pair] = self.attempts.get(pair, 0) + 1
        self.close(OUTCOME.index("timeout"), t)
        reason = f"the previous goal '{c.text}' timed out (attempt {n} of {g['max_attempts']})"
        if n >= g["max_attempts"]:
            self.shelved[pair] = t + g["shelve_min"] * 60 * self.hz
            reason += "; that schema is now shelved: the next goal must be a different schema"
        self.push(dict(kind="LIVE", forced=True, payload=dict(reason=reason)))

    def stuck_check(self, t):
        if self.map_t < 0:
            if self.source.node(t) >= 0:
                self.map_t = t
            return
        w = self.tc["guards"]["stuck_s"] * self.hz
        if t - max(self.map_t, self.last_event, self.stuck_t) < w:
            return
        if np.asarray(self.source.replay.m["new_node"][t - w : t + 1]).any():
            return
        self.stuck_t = t
        self.push(dict(kind="LIVE", forced=True, payload=dict(stuck=True, reason="the policy is stuck")))

    def retro_pair(self, t, take):
        L = self.tc["retro"]["clip_s"] * self.hz
        if self.retro_pairs:
            a, b, goal = p = self.retro_pairs[0]
            if max(a[1], b[1]) > t:
                return None
            if take:
                self.retro_pairs.pop(0)
            return a, b, goal, p
        rows = self.tables["contracts"].rows
        end = np.where(rows["outcome"] < 0, t, rows["t_end"])
        ok = np.flatnonzero((rows["stale"] == 0) & (end - rows["issued_t"] >= 2 * L))
        if not len(ok):
            return None
        recent = ok[rows["issued_t"][ok] >= t - RETRO_RECENT_S * self.hz]
        pool = recent if len(recent) and self.rng.random() < self.tc["retro"]["recent_frac"] else ok
        i = int(self.rng.choice(pool))
        a = int(self.rng.integers(rows["issued_t"][i], end[i] - 2 * L + 1))
        b = int(self.rng.integers(a + L, end[i] - L + 1))
        spans = [(a, a + L), (b, b + L)]
        self.rng.shuffle(spans)
        return spans[0], spans[1], rows["text"][i].decode(), None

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

    def done_str(self):
        return [
            f"{self.schemas.text[d['schema_id']]}: completed at t={d['t'] / self.hz:.0f} s, node {d['node']}"
            for d in self.done
        ]

    def controls_str(self):
        names = [n for n, _ in self.control_frames]
        if self.controls is None:
            return "control names (effects unknown yet): " + ", ".join(names)
        c = self.controls
        s = "; ".join(f"{x['control']}: {x['effect']}" for x in c["controls"])
        return f"{s}. confirm: {c['confirm']}; pause: {c['pause']}; camera: {', '.join(c['camera'])}"

    def active_str(self, t, p):
        c = self.active
        if c is None:
            s = "none"
        else:
            su = c.success
            parts = [SUCCESS[su["type"]]] + [f"{k}={su[k]}" for k in ("elem", "k", "node") if su.get(k) is not None]
            age, n = (t - self.issued_t) / self.hz, self.attempts.get(self.pair(c), 0)
            s = f"goal #{c.instance_id}: '{c.text}' ({TYPE[c.type]}; success {' '.join(parts)}); "
            s += f"age {age:.0f} s of {c.ttl_s:.0f} s; attempts {n}"
        return s + (f"\n{p['reason']}" if p.get("reason") else "")

    def stats_str(self, t):
        snap, cur = self.source.snapshot(), self.source.node(t)
        nodes = 0 if snap is None else int(((snap.merged_into == -1) & (snap.created_t <= t)).sum())
        a = "n/a" if not self.agree else f"{float(np.mean(self.agree[-10:])):.2f}"
        macro = bool(self.active is not None and self.active.macro)
        q, n, to = self.counts.get("LIVE", {}).get("attempted", 0), self.n["committed"], sum(self.attempts.values())
        return (
            f"t={t / self.hz:.0f} s; map nodes {nodes}, current node {cur}; LIVE queries {q}; agreement {a}; "
            f"contracts committed {n}, timeouts {to}; macro in active goal: {macro}"
        )

    def ledger_str(self):
        o = self.tables["contracts"].rows["outcome"]
        by = ", ".join(f"{k} {int((o == i).sum())}" for i, k in enumerate(OUTCOME))
        return (
            f"contracts issued {len(o)}: {by}, open {int((o < 0).sum())}; root increments {self.n['root_increments']}"
        )

    def failure_clips(self):
        r, lv = self.tables["contracts"].rows, self.tc["live"]
        ends = r["t_end"][r["outcome"] == OUTCOME.index("timeout")][-3:]
        return [self.source.clip(int(e), lv["clip_frames"], lv["clip_span_s"]) for e in ends]

    def named(self):
        return [q["node"] for q in self.narrative.d["places"]]

    def ctx(self, job):
        k, p, t = job["kind"], job["payload"], self.source.t
        job["tag"] = dict(instance=self.active.instance_id if self.active else 0, epoch=self.epoch, t=p.get("t", t))
        job["t_query"] = t
        if k == "LIVE":
            cur, lv, n = self.source.node(t), self.tc["live"], self.cfg["map"]["landmarks"]["live"]
            snap = self.source.snapshot()
            ids = [cur] if snap is not None and 0 <= cur < snap.next_id else []
            ids += [i for i in self.source.landmarks(n + 1, self.named()) if i != cur][:n]
            return dict(
                narrative=self.narrative.text(),
                brief=self.brief,
                controls=self.controls_str(),
                hud=self.hud_str(t),
                done=self.done_str(),
                active=self.active_str(t, p),
                stats=self.stats_str(t),
                thumbs=self.source.thumbs(ids),
                clip=self.source.clip(t, lv["clip_frames"], lv["clip_span_s"]),
                current=self.source.jpeg(t),
                stuck=bool(p.get("stuck")),
                failure_clips=self.failure_clips() if p.get("stuck") else [],
            )
        if k == "RETRO":
            pair = self.retro_pair(t, True)
            if pair is None:
                return None
            a, b, goal, src = pair
            job["payload"], rt = dict(a=a, b=b, goal=goal, pair=src), self.tc["retro"]
            clips = [self.source.clip(int(x[1]), rt["frames"], rt["clip_s"]) for x in (a, b)]
            return dict(goal=goal, A=clips[0], B=clips[1])
        if k == "VERIFY":
            r = self.contract_at(p["after_t"])
            p.setdefault("instance", 0 if r is None else int(r["instance_id"]))
            before, after = self.source.jpeg(p["before_t"]), self.source.jpeg(p["after_t"])
            return dict(goal=p["goal"], evidence=p["evidence"], before=before, after=after)
        if k == "STRATEGY":
            ids = self.source.landmarks(self.cfg["map"]["landmarks"]["strategy"], self.named())
            return dict(
                narrative=self.narrative.text(),
                brief=self.brief,
                ledger_summary=self.ledger_str(),
                thumbs=self.source.thumbs(ids),
                failure_clips=self.failure_clips() if p.get("stuck") else [],
            )
        if k == "STRATEGY_ROOT":
            return dict(brief=self.brief, current=self.source.jpeg(t), hud=self.hud_str(t))
        if k == "HUD_SCHEMA":
            return dict(current=self.source.jpeg(t), hud=self.hud_str(t, values=False))
        if k in ("HUD_CHANGE", "HUD_FOLLOWUP"):
            if p["slot"] >= len(self.elements):
                return None
            crops, _ = self.source.crops(p["t"], self.boxes)
            e = self.elements[p["slot"]]
            return dict(crop=jpeg_bytes(crops[p["slot"]]), name=e["name"], type=e["type"])
        if k == "CONTROLS":
            if p.get("summary"):
                eff = "; ".join(f"{x['control']}: {x['effect']}" for x in self.controls["controls"])
                return dict(controls=[], effects=eff, names=[n for n, _ in self.control_frames])
            ref = [self.source.jpeg(i) for i in self.reference_ticks]
            return dict(
                controls=[(name, [self.source.jpeg(i) for i in ticks]) for name, ticks in p["controls"]], reference=ref
            )
        if k == "POINT":
            return dict(current=self.source.jpeg(p["t"]), som=self.mode == "som")
        raise ValueError(k)

    def query_kind(self, kind):
        if kind == "HUD_FOLLOWUP":
            return "HUD_CHANGE"
        return "POINT_SOM" if kind == "POINT" and self.mode == "som" else kind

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
        msgs = prompts.messages(qk, ctx)
        if qk == "STRATEGY_ROOT":
            names = [e["name"] for e in self.elements]
        elif qk == "CONTROLS":
            names = [n for n, _ in ctx["controls"]]
        else:
            names = []
        schema = enum_schema(qk, names) if names else None

        def work():
            r = self.client.chat(msgs, qk, schema)
            with self.lock:
                self.in_flight = None
                out.append(r)

        th = threading.Thread(target=work, daemon=True)
        self.in_flight, self.preempted = job, False
        th.start()
        while th.is_alive():
            self.triggers()
            th.join(0.05)
        reply = out[0]
        c = self.counts.setdefault(kind, dict(attempted=0, ok=0, aborted=0))
        c["attempted"], c["ok"], c["aborted"] = (
            c["attempted"] + 1,
            c["ok"] + int(reply.ok),
            c["aborted"] + int(reply.aborted),
        )
        if reply.aborted:
            if job["payload"].get("pair") is not None:
                self.retro_pairs.insert(0, job["payload"]["pair"])
            if self.preempted:
                job["payload"] = {} if kind == "RETRO" else job["payload"]
                self.queued.add(kind)
            elif not job.get("retried"):
                self.push({**job, "retried": True, "payload": {} if kind == "RETRO" else job["payload"]})
            self.write_log(job, reply)
            return True
        self.admission.record(kind, reply.seconds)
        if kind == "CONTROLS" and not job["payload"].get("summary"):
            self.controls_done += 1
            if self.controls_done == len(self.control_frames):
                self.push(dict(kind="CONTROLS", forced=True, payload=dict(summary=True)))
        if reply.ok:
            self.handle(kind, reply.obj, job)
        elif kind in ("LIVE", "STRATEGY_ROOT") and not job["payload"].get("retry"):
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
        summary = (json.dumps(reply.obj) if reply.obj is not None else (reply.text or ""))[:200]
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
        )
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def handle(self, kind, js, job):
        t, p, tag = self.source.t, job["payload"], job["tag"]
        if kind == "LIVE":
            self.live(js, job, t)
        elif kind == "RETRO":
            ids = [self.clip_row(js[x], p[x.lower()], t) for x in ("A", "B")]
            self.tables["pair_labels"].append(
                clip_a=ids[0], clip_b=ids[1], preferred=PREFERRED[js["preferred"]], query_t=t
            )
        elif kind == "VERIFY":
            ans = ANSWER[js["achieved"]]
            self.tables["verify_labels"].append(
                instance=p["instance"], before_t=p["before_t"], after_t=p["after_t"], answer=ans, query_t=t
            )
            c = self.active
            if ans == 1 and c is not None and c.instance_id == p["instance"]:
                self.done.append(
                    dict(schema_id=c.schema_id, args=c.args, t=t, node=self.source.node(t), soft=1, undone=0)
                )
                self.last_event = t
                self.close(OUTCOME.index("success"), t)
        elif kind in ("HUD_CHANGE", "HUD_FOLLOWUP"):
            if js.get("value") is not None:
                self.label(p["t"], p["slot"], float(js["value"]), t)
        elif kind == "HUD_SCHEMA":
            self.hud_schema(js, tag["t"], t)
        elif kind == "STRATEGY_ROOT":
            self.root.update(elems=list(js.get("root_elems") or []), verify_text=js.get("root_verify_text"), done=True)
            self.root["slots"] = [i for i, e in enumerate(self.elements) if e["name"] in self.root["elems"]]
            self.narrative.d["root_schema"] = f"root elements: {self.root['elems']}; verify: {self.root['verify_text']}"
        elif kind == "STRATEGY":
            until = t + self.tc["guards"]["shelve_min"] * 60 * self.hz
            self.narrative.replace(js, until)
            for s in js.get("shelve") or []:
                near = self.schemas.nearest(self.embed([s["schema_text"]])[0], 1)
                if near and near[0][1] > self.cfg["schemas"]["merge_cos"]:
                    self.shelved[(near[0][0], self.schemas.row(near[0][0])["last_args"])] = until
            self.restart.append((t, bool(js.get("restart"))))
        elif kind == "CONTROLS":
            c = self.controls or dict(controls=[], confirm=None, pause=None, camera=[])
            if p.get("summary"):
                c.update(confirm=js.get("confirm"), pause=js.get("pause"), camera=js.get("camera") or [])
            else:
                c["controls"] += js["controls"]
            self.controls = c
            self.narrative.d["controls"] = self.controls_str()
        elif kind == "POINT":
            box = js["box_2d"] if js.get("box_2d") else som_box(js["cell"])
            R, C = self.source.grid
            self.points.append(
                dict(t=p["t"], label=js.get("label"), box=box, **coherence(self.source.F(p["t"]), box, R, C))
            )
            self.point_mode()

    def point_mode(self):
        pp = self.tc["pointing_probe"]
        if len(self.points) == pp["frames"]:
            self.mode = "box" if np.mean([x["passed"] for x in self.points]) >= pp["pass_rate"] else "som"

    def guard_ctx(self, job, t):
        snap, cur = self.source.snapshot(), self.source.node(job["tag"]["t"])
        R, C = self.source.grid
        vals, mask, _ = self.hud.current(t)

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
            hud_vals={e["name"]: float(vals[i]) for i, e in enumerate(self.elements) if mask[i]},
            done=self.done,
            shelved=self.shelved,
            active=self.active,
            hops=hops,
            desc=lambda node: np.asarray(snap.views[node, 0], np.float32) if known(node) else None,
            cur_node=cur,
            next_instance_id=self.next_instance,
            replay_F=lambda i: self.source.F(i) if 0 <= i <= self.source.t else None,
            R=R,
            C=C,
        )

    def live(self, js, job, t):
        tag, p, lv = job["tag"], job["payload"], self.tc["live"]
        if tag["instance"] > 0:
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
        for name, v in (js.get("hud_reads") or {}).items():
            if v is not None and self.slot(name) >= 0:
                self.label(tag["t"], self.slot(name), float(v), t, row=False)
        if js.get("hud_changed") and "HUD_SCHEMA" not in self.queued:
            self.hud_push_t = t
            self.push(dict(kind="HUD_SCHEMA", forced=True))
        self.narrative.patch(js.get("narrative_delta") or {})
        c = self.active
        if js["progress"] == "achieved" and c is not None and c.instance_id == tag["instance"]:
            if c.success["type"] == VERIFY_IDX and t - self.sent_t >= self.tc["verify"]["min_gap_s"] * self.hz:
                ev = c.success["evidence"] or c.text
                pl = dict(instance=c.instance_id, before_t=self.sent_t, after_t=t, goal=c.text, evidence=ev)
                self.push(dict(kind="VERIFY", payload=pl))
        c, reason = guards.apply(js, self.guard_ctx(job, t))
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
            self.commit(c, job, t)

    def commit(self, c, job, t):
        tag, w = job["tag"], self.tc["live"]["stale_commit_window_s"]
        src = tag["instance"]
        live = src == 0 or (self.active is not None and self.active.instance_id == src)
        ended = None if live else self.ended.get(src, t)
        stale = guards.stale(None if ended is None else ended / self.hz, t / self.hz, w)
        tg = c.targets[0] if c.targets else None
        row = dict(
            instance_id=c.instance_id,
            schema_id=c.schema_id,
            issued_t=t,
            sent_frame_t=tag["t"],
            ttl_s=c.ttl_s,
            source=c.source,
            family=c.family,
            type=c.type,
            success=c.success["type"],
            elem=self.slot(c.success.get("elem")),
            k=c.success.get("k") or 0,
            target_node=c.target_node,
            stale=int(stale),
            outcome=OUTCOME.index("superseded") if stale else -1,
            t_end=t if stale else -1,
            attempts=self.attempts.get(self.pair(c), 0),
            macro_ms=sum(m["ms"] for m in c.macro or []),
            text=c.text.encode()[:120],
            evidence=c.success["evidence"].encode()[:160],
            e_g=c.e_g,
            encoder_inputs=c.encoder_inputs,
            box=[-1] * 4 if tg is None else tg["box"],
            tgt_feat=np.zeros(128, np.float16) if tg is None else tg["tgt_feat"],
            cx=0.0 if tg is None else tg["cx"],
            cy=0.0 if tg is None else tg["cy"],
            area=0.0 if tg is None else tg["area"],
        )
        if stale:
            self.tables["contracts"].append(**row)
            self.n["stale"] += 1
            return
        if self.active is not None:
            self.close(OUTCOME.index("superseded"), t)
        self.active_row = self.tables["contracts"].append(**row)
        self.active, self.issued_t, self.sent_t = c, t, tag["t"]
        self.n["committed"], self.epoch = self.n["committed"] + 1, self.epoch + 1
        e = np.asarray(c.e_g, np.float32)
        if self.prev_e_g is not None:
            cos = float(self.prev_e_g @ e)
            self.agree.append(cos)
            self.admission.agreement(cos)
        self.prev_e_g = e

    def close(self, outcome, t):
        r = self.tables["contracts"].rows
        r["outcome"][self.active_row], r["t_end"][self.active_row] = outcome, t
        self.ended[self.active.instance_id] = t
        self.active, self.active_row = None, -1

    def clip_row(self, c, span, t):
        r = self.contract_at(span[1])
        return self.tables["clip_labels"].append(
            t_start=span[0],
            t_end=span[1],
            instance=0 if r is None else int(r["instance_id"]),
            end_state=int(c["end_state"]),
            within=WITHIN[c["within"]],
            camera_only=int(bool(c["camera_only"])),
            damage=DAMAGE[c["damage"]],
            weight=1.0,
            kind=0,
            query_t=t,
            caption=c["caption"].encode()[:160],
        )

    def label(self, t, slot, v, query_t, row=True):
        self.hud.label(t, slot, v)
        prev, self.hud_last[slot] = self.hud_last.get(slot), v
        if prev is not None and v > prev and (slot in self.root["slots"] or self.elements[slot].get("lives")):
            if slot in self.root["slots"]:
                self.last_event, self.n["root_increments"] = t, self.n["root_increments"] + 1
            if not any(s == slot for _, s in self.followups):
                self.followups += [
                    (t + round(d * self.hz), slot) for d in self.cfg["ledger"]["root"]["followup_reads_s"]
                ]
        if row:
            vals, mask = np.zeros(8, np.float32), np.zeros(8, np.uint8)
            vals[slot], mask[slot] = v, 1
            self.tables["hud_labels"].append(t=t, vals=vals, mask=mask, hud_changed=0, query_t=query_t)
            self.crops_row(t)

    def crops_row(self, t):
        if t in self.labelled:
            return
        crops, mask = self.source.crops(t, self.boxes)
        self.tables["hud_crops"].append(t=t, crops=crops, mask=mask)
        self.labelled.add(t)

    def hud_schema(self, js, tq, t):
        els = list(js["elements"])[: self.cfg["perception"]["hud"]["max_elements"]]
        self.elements, self.boxes = els, [e["box_2d"] for e in els]
        self.hud.schema(els)
        self.hud_change, self.hud_last, self.hud_schema_t = hud.Change(), {}, t
        self.root["slots"] = [i for i, e in enumerate(els) if e["name"] in self.root["elems"]]
        vals, mask = np.zeros(8, np.float32), np.zeros(8, np.uint8)
        for i, e in enumerate(els):
            if e.get("value") is not None:
                vals[i], mask[i], self.hud_last[i] = e["value"], 1, float(e["value"])
                self.hud.label(tq, i, float(e["value"]))
        self.tables["hud_labels"].append(
            t=tq, vals=vals, mask=mask, hud_changed=int(bool(js.get("hud_changed"))), query_t=t
        )
        if els:
            self.crops_row(tq)

    def run(self, stop):
        self.source.start()
        while not stop():
            self.triggers()
            if not self.step():
                self.sleep(0.05)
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
            verdicts=self.verdicts,
            attempts=sum(self.attempts.values()),
            pointing=dict(
                pass_rate=float(np.mean([x["passed"] for x in self.points])) if self.points else None,
                mode=self.mode,
                points=self.points,
            ),
            root_schema=self.root,
            hud_schema=self.elements,
            controls=self.controls,
            agreement=dict(cos=self.agree, ema=st["agreement"]),
            restart=self.restart,
            retro_pairs_left=len(self.retro_pairs),
        )


def main(run_dir, url="http://127.0.0.1:8090", playback=False, retro_pairs=None, verify_jobs=()):
    from couch.adapter.sm64 import SPEC
    from couch.teacher.client import Client
    from couch.teacher.embed import Embedder

    cfg, run_dir = load("sm64"), Path(run_dir)
    embedder, t0 = Embedder(cfg["runtime"]["actor_device"]), time.monotonic()
    source = Source(run_dir, cfg["runtime"]["tick_hz"], playback)
    admission = Admission(cfg["teacher"], lambda: time.monotonic() - t0)
    loop = TeacherLoop(cfg, source, Client(url), embedder, admission, cfg["brief"], SPEC, run_dir, retro_pairs)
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
